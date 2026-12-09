"""Single-file SQLite storage engine with FTS5 (BM25) + sqlite-vec (cosine KNN)."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sqlite_vec

from corpusvault.chunker import Chunk
from corpusvault.cleaner import CleanedDocument
from corpusvault.embedder import Embedder
from corpusvault.retrieval import (
    FTS_TOKENIZER_SPECS,
    MAX_TOP_K,
    SEARCH_MODES,
    VECTOR_MODES,
    ChunkContext,
    SearchResponse,
    StoredChunk,
    execute_search,
    require_non_negative_int,
    require_positive_int,
    safe_fts_query,
    serialize_vec,
    validate_fts_tokenizer,
    validate_model_name,
    validate_non_negative_float,
    validate_vector,
)

# Compatibility aliases for internal callers and tests importing from corpusvault.store.
_FTS_TOKENIZER_SPECS = FTS_TOKENIZER_SPECS
_safe_fts_query = safe_fts_query
_require_positive_int = require_positive_int
_require_non_negative_int = require_non_negative_int

SCHEMA_VERSION = "2"
_SUPPORTED_SCHEMA_VERSIONS = frozenset({"1", "2"})
_REQUIRED_TABLES = frozenset({"meta", "documents", "chunks", "chunks_fts", "chunks_vec"})


def _sqlite_ro_uri(path: Path, *, immutable: bool = False) -> str:
    raw = path.resolve().as_posix()
    escaped = raw.replace("%", "%25").replace("?", "%3f").replace("#", "%23")
    suffix = "&immutable=1" if immutable else ""
    return f"file:{escaped}?mode=ro{suffix}"


class CorpusVaultStore:
    """SQLite-backed hybrid vector + full-text document store."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        read_only: bool = False,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        self._schema_verified = False
        self._meta_cache: dict[str, str] | None = None
        self._has_fingerprint_col: bool | None = None
        self._has_corpus_root_col: bool | None = None
        self._chunk_count_cache: tuple[int, int] | None = None
        self.close_warnings: list[str] = []
        self._closed = False

        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.db_path.exists() and os.name == "posix":
                flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(self.db_path, flags, 0o600)
                try:
                    os.fchmod(fd, 0o600)
                finally:
                    os.close(fd)
            self.conn = self._open_configured(
                str(self.db_path), uri=False, busy_timeout_ms=busy_timeout_ms, read_only=False
            )
            return

        if not self.db_path.is_file():
            raise FileNotFoundError(f"CorpusVault database not found: {self.db_path}")

        try:
            self._open_verified_ro(busy_timeout_ms=busy_timeout_ms, immutable=False)
        except sqlite3.OperationalError:
            wal_path = Path(f"{self.db_path}-wal")
            if wal_path.exists() and wal_path.stat().st_size > 0:
                raise
            # Read-only directory without an active WAL sidecar: open safely with immutable=1.
            self._open_verified_ro(busy_timeout_ms=busy_timeout_ms, immutable=True)

    @staticmethod
    def _open_configured(
        target: str, *, uri: bool, busy_timeout_ms: int, read_only: bool
    ) -> sqlite3.Connection:
        conn = sqlite3.connect(target, uri=uri, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            for flag_name, enabled in (
                ("SQLITE_DBCONFIG_DEFENSIVE", True),
                ("SQLITE_DBCONFIG_TRUSTED_SCHEMA", False),
                ("SQLITE_DBCONFIG_ENABLE_TRIGGER", False),
                ("SQLITE_DBCONFIG_ENABLE_VIEW", False),
            ):
                flag_id = getattr(sqlite3, flag_name, None)
                if flag_id is not None:
                    conn.setconfig(flag_id, enabled)
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
            if read_only:
                conn.execute("PRAGMA query_only=ON")
            else:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA foreign_keys=ON")
        except Exception:
            conn.close()
            raise
        return conn

    def _open_verified_ro(self, *, busy_timeout_ms: int, immutable: bool) -> None:
        self.conn = self._open_configured(
            _sqlite_ro_uri(self.db_path, immutable=immutable),
            uri=True,
            busy_timeout_ms=busy_timeout_ms,
            read_only=True,
        )
        try:
            self._verify_existing_schema()
        except Exception:
            self.conn.close()
            raise

    @contextmanager
    def _tx(self) -> Iterator[None]:
        if self.read_only:
            raise sqlite3.OperationalError("Cannot start write transaction on read-only store")
        self._chunk_count_cache = None
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.conn.execute("COMMIT")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        finally:
            self._chunk_count_cache = None

    def _existing_tables(self) -> set[str]:
        rows = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        return {str(r[0]) for r in rows}

    def _assert_no_views_or_triggers(self) -> None:
        bad = self.conn.execute(
            "SELECT type, name FROM sqlite_master WHERE type IN ('view', 'trigger') LIMIT 1"
        ).fetchone()
        if bad is not None:
            raise ValueError(
                f"Refusing database {self.db_path}: untrusted SQLite {bad['type']} "
                f"{bad['name']!r} is not permitted."
            )

    def _verify_existing_schema(self) -> None:
        catalog = self.conn.execute(
            "SELECT type, name FROM sqlite_master WHERE type IN ('table', 'view', 'trigger')"
        ).fetchall()
        for row in catalog:
            if row["type"] in ("view", "trigger"):
                raise ValueError(
                    f"Refusing database {self.db_path}: untrusted SQLite {row['type']} "
                    f"{row['name']!r} is not permitted."
                )
        tables = {str(r["name"]) for r in catalog if r["type"] == "table"}
        if not _REQUIRED_TABLES.issubset(tables):
            raise ValueError(f"{self.db_path} is not a valid CorpusVault database.")

        meta = {
            str(r["key"]): str(r["value"])
            for r in self.conn.execute("SELECT key, value FROM meta").fetchall()
        }
        emb_model = meta.get("embedding_model")
        if emb_model is None:
            raise ValueError(f"{self.db_path} is not a valid CorpusVault database.")
        validate_model_name(emb_model)

        schema_ver = meta.get("schema_version")
        if schema_ver not in _SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported CorpusVault schema_version {schema_ver!r} in {self.db_path} "
                f"(supported: {sorted(_SUPPORTED_SCHEMA_VERSIONS)})."
            )

        dims_raw = meta.get("dimensions")
        try:
            dims = int(dims_raw or 0)
        except ValueError as exc:
            raise ValueError(f"Invalid dimensions metadata {dims_raw!r} in {self.db_path}.") from exc
        if dims <= 0:
            raise ValueError(f"Invalid dimensions metadata {dims_raw!r} in {self.db_path}.")

        stored_tok = meta.get("fts_tokenizer")
        if stored_tok is not None and stored_tok not in FTS_TOKENIZER_SPECS:
            raise ValueError(
                f"Unsupported fts_tokenizer {stored_tok!r} in {self.db_path} "
                f"(supported: {sorted(FTS_TOKENIZER_SPECS)})."
            )

        raw_rec_dist = meta.get("recommended_max_distance")
        if raw_rec_dist is not None:
            try:
                rec_val = validate_non_negative_float(
                    float(raw_rec_dist), "recommended_max_distance"
                )
            except ValueError as exc:
                raise ValueError(
                    f"Invalid recommended_max_distance metadata {raw_rec_dist!r} in {self.db_path}."
                ) from exc
            if rec_val > 2.0:
                raise ValueError(
                    f"Invalid recommended_max_distance metadata {raw_rec_dist!r} in {self.db_path}."
                )

        self._meta_cache = meta
        self._schema_verified = True

    def ensure_verified(self) -> None:
        """Verify database schema, views/triggers, and required metadata once per connection."""
        if not self._schema_verified:
            self._verify_existing_schema()

    def _cached_chunk_count(self) -> int:
        data_ver = int(self.conn.execute("PRAGMA data_version").fetchone()[0])
        if self._chunk_count_cache is not None and self._chunk_count_cache[0] == data_ver:
            return self._chunk_count_cache[1]
        count = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        self._chunk_count_cache = (data_ver, count)
        return count

    def _document_columns(self) -> set[str]:
        return {
            str(r["name"])
            for r in self.conn.execute("PRAGMA table_info(documents)").fetchall()
        }

    def _warn_close(self, message: str) -> None:
        self.close_warnings.append(message)
        print(f"warning: {message}", file=sys.stderr)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self.read_only:
            self._checkpoint_on_close()
        self.conn.close()

    def _checkpoint_on_close(self) -> None:
        """Flatten the WAL so the `.db` file alone is a complete vault.

        A plain file copy taken while `-wal` still holds frames is not a usable
        vault, so a checkpoint that cannot finish has to be visible, not swallowed.
        """
        if self.conn.in_transaction:
            return
        backup_hint = (
            f'use `sqlite3 {self.db_path} ".backup <copy>"` or VACUUM INTO '
            "instead of copying the .db file alone"
        )
        try:
            row = self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        except sqlite3.Error as exc:
            self._warn_close(
                f"WAL checkpoint on close failed for {self.db_path}: {exc}. "
                f"A plain copy taken now may be incomplete or unopenable; {backup_hint}."
            )
            return
        if row is not None and int(row[0]):
            total_frames, done_frames = int(row[1]), int(row[2])
            self._warn_close(
                f"WAL checkpoint on close did not complete for {self.db_path} "
                f"(busy: {done_frames} of {total_frames} WAL frames flushed). "
                f"Committed data may still be in {self.db_path.name}-wal; {backup_hint}."
            )
            return
        try:
            mode = str(self.conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0])
        except sqlite3.Error as exc:
            self._warn_close(
                f"Could not return {self.db_path} to journal_mode=DELETE: {exc}. "
                f"The vault may still need its -wal file; {backup_hint}."
            )
            return
        if mode.lower() != "delete":
            self._warn_close(
                f"{self.db_path} stayed in journal_mode={mode} after close. "
                f"A plain .db copy may miss recent data; {backup_hint}."
            )

    def __enter__(self) -> CorpusVaultStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _verify_or_migrate_existing(
        self,
        *,
        embedding_model: str,
        dimensions: int,
        chunker: str,
        cleaner: str,
        chunker_config: str,
        fts_tokenizer: str,
    ) -> None:
        self._verify_existing_schema()
        existing_model = self.get_meta("embedding_model")
        existing_dims = self.get_meta("dimensions")
        if existing_model != embedding_model or int(existing_dims or 0) != dimensions:
            raise ValueError(
                f"Database {self.db_path} was initialized with model "
                f"{existing_model!r} (dims={existing_dims}), not "
                f"{embedding_model!r} (dims={dimensions})."
            )

        for key, expected in (("chunker", chunker), ("cleaner", cleaner)):
            actual = self.get_meta(key)
            if actual is not None and actual != expected:
                raise ValueError(
                    f"Database {self.db_path} was initialized with {key} "
                    f"{actual!r}, cannot index with {key} {expected!r}."
                )

        stored_tok = self.get_meta("fts_tokenizer")
        effective_tok = stored_tok or "porter"
        if effective_tok != fts_tokenizer:
            raise ValueError(
                f"Database {self.db_path} was initialized with fts_tokenizer "
                f"{effective_tok!r}, cannot index with fts_tokenizer {fts_tokenizer!r}."
            )
        needs_tok_backfill = stored_tok is None

        needs_cfg_backfill = False
        if chunker_config:
            actual_cfg = self.get_meta("chunker_config")
            if actual_cfg is None:
                needs_cfg_backfill = True
            elif actual_cfg != chunker_config:
                legacy_compatible = False
                try:
                    act_obj = json.loads(actual_cfg)
                    exp_obj = json.loads(chunker_config)
                    if (
                        isinstance(act_obj, dict)
                        and isinstance(exp_obj, dict)
                        and "extensions" not in act_obj
                        and {**act_obj, "extensions": [".md", ".txt"]} == exp_obj
                    ):
                        legacy_compatible = True
                        needs_cfg_backfill = True
                except json.JSONDecodeError:
                    pass
                if not legacy_compatible:
                    raise ValueError(
                        f"Database {self.db_path} was initialized with chunker_config "
                        f"{actual_cfg!r}, cannot index with chunker_config {chunker_config!r}."
                    )

        doc_cols = self._document_columns()
        has_fp_col = "fingerprint" in doc_cols
        has_root_col = "corpus_root" in doc_cols
        needs_migration = self.get_meta("schema_version") == "1" or not has_fp_col
        if not (needs_migration or needs_cfg_backfill or needs_tok_backfill or not has_root_col):
            self._has_fingerprint_col = has_fp_col
            self._has_corpus_root_col = has_root_col
            return

        with self._tx():
            if not has_fp_col:
                self.conn.execute(
                    "ALTER TABLE documents ADD COLUMN fingerprint TEXT NOT NULL DEFAULT ''"
                )
            if not has_root_col:
                self.conn.execute(
                    "ALTER TABLE documents ADD COLUMN corpus_root TEXT NOT NULL DEFAULT ''"
                )
            if needs_migration:
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
                    (SCHEMA_VERSION,),
                )
            if needs_cfg_backfill:
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('chunker_config', ?)",
                    (chunker_config,),
                )
            if needs_tok_backfill:
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('fts_tokenizer', ?)",
                    (fts_tokenizer,),
                )

        if self._meta_cache is not None:
            if needs_migration:
                self._meta_cache["schema_version"] = SCHEMA_VERSION
            if needs_cfg_backfill:
                self._meta_cache["chunker_config"] = chunker_config
            if needs_tok_backfill:
                self._meta_cache["fts_tokenizer"] = fts_tokenizer
        self._has_fingerprint_col = True
        self._has_corpus_root_col = True

    def _create_schema(
        self,
        *,
        embedding_model: str,
        dimensions: int,
        chunker: str,
        cleaner: str,
        chunker_config: str,
        fts_tokenizer: str,
    ) -> None:
        fts_spec = FTS_TOKENIZER_SPECS[fts_tokenizer]
        meta_rows = [
            ("schema_version", SCHEMA_VERSION),
            ("embedding_model", embedding_model),
            ("dimensions", str(dimensions)),
            ("chunker", chunker),
            ("cleaner", cleaner),
            ("fts_tokenizer", fts_tokenizer),
        ]
        if chunker_config:
            meta_rows.append(("chunker_config", chunker_config))

        with self._tx():
            self.conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self.conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta_rows)

            self.conn.execute(
                """
                CREATE TABLE documents (
                    id INTEGER PRIMARY KEY,
                    doc_id TEXT UNIQUE NOT NULL,
                    source_path TEXT NOT NULL,
                    corpus_root TEXT NOT NULL DEFAULT '',
                    sha256 TEXT NOT NULL,
                    fingerprint TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    author TEXT NOT NULL,
                    language TEXT NOT NULL,
                    category TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    indexed_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute("CREATE INDEX idx_documents_category ON documents(category)")
            self.conn.execute(
                "CREATE UNIQUE INDEX idx_documents_source_path ON documents(source_path)"
            )

            self.conn.execute(
                """
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    section TEXT NOT NULL,
                    text TEXT NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    word_count INTEGER NOT NULL
                )
                """
            )
            self.conn.execute("CREATE INDEX idx_chunks_document_id ON chunks(document_id)")

            self.conn.execute(
                f"""
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    text,
                    section,
                    title,
                    tokenize='{fts_spec}'
                )
                """
            )
            self.conn.execute(
                f"""
                CREATE VIRTUAL TABLE chunks_vec USING vec0(
                    chunk_id INTEGER PRIMARY KEY,
                    embedding float[{dimensions}] distance_metric=cosine
                )
                """
            )
        self._meta_cache = dict(meta_rows)
        self._has_fingerprint_col = True
        self._has_corpus_root_col = True
        self._schema_verified = True

    def initialize(
        self,
        *,
        embedding_model: str,
        dimensions: int,
        chunker: str = "structured",
        cleaner: str = "auto",
        chunker_config: str = "",
        fts_tokenizer: str = "porter",
    ) -> None:
        """Atomically create or migrate schema and verify compatibility on existing DBs."""
        require_positive_int(dimensions, "dimensions")
        validate_model_name(embedding_model.strip() if embedding_model else None)
        norm_tokenizer = validate_fts_tokenizer(fts_tokenizer)
        self._assert_no_views_or_triggers()

        if "meta" in self._existing_tables():
            self._verify_or_migrate_existing(
                embedding_model=embedding_model,
                dimensions=dimensions,
                chunker=chunker,
                cleaner=cleaner,
                chunker_config=chunker_config,
                fts_tokenizer=norm_tokenizer,
            )
            return

        self._create_schema(
            embedding_model=embedding_model,
            dimensions=dimensions,
            chunker=chunker,
            cleaner=cleaner,
            chunker_config=chunker_config,
            fts_tokenizer=norm_tokenizer,
        )

    def get_meta(self, key: str) -> str | None:
        if self._meta_cache is not None:
            return self._meta_cache.get(key)
        if "meta" not in self._existing_tables():
            return None
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def resolve_embedding_model(
        self, model_override: str | None = None, *, required: bool = True
    ) -> str | None:
        """Validate an optional model override against DB metadata and return model name."""
        stored_model = self.get_meta("embedding_model")
        if model_override is not None and stored_model is not None and model_override != stored_model:
            raise ValueError(
                f"Requested embedding model {model_override!r} does not match database "
                f"embedding model {stored_model!r}."
            )
        model_name = model_override or stored_model
        if required and not model_name:
            raise ValueError(f"Database {self.db_path} is missing embedding_model metadata.")
        return model_name

    def resolve_max_distance(
        self,
        *,
        mode: str,
        max_distance: float | None = None,
        auto_threshold: bool = False,
    ) -> float | None:
        """Resolve explicit max_distance or persisted calibrated threshold for search."""
        if auto_threshold and max_distance is not None:
            raise ValueError(
                "Cannot combine max_distance with auto_threshold; specify one, not both."
            )
        if not auto_threshold:
            return max_distance
        if mode.strip().lower() == "bm25":
            raise ValueError(
                "auto_threshold is not supported for mode='bm25' "
                "(cosine distance applies only to vector and hybrid modes)."
            )
        calibrated = self.get_recommended_max_distance()
        if calibrated is None:
            raise ValueError(
                f"Database {self.db_path} has no calibrated threshold; "
                f"run 'corpusvault calibrate --db {self.db_path} --write-meta' first "
                f"or specify max_distance explicitly."
            )
        return calibrated

    def get_recommended_max_distance(self) -> float | None:
        """Return persisted calibrated max_cosine_distance from meta, if present."""
        raw = self.get_meta("recommended_max_distance")
        if raw is None:
            return None
        val = validate_non_negative_float(float(raw), "recommended_max_distance")
        if val > 2.0:
            raise ValueError(f"recommended_max_distance cannot exceed 2.0, got {val!r}.")
        return round(val, 4)

    def set_recommended_max_distance(self, value: float) -> float:
        """Persist calibrated recommended_max_distance in meta and return the rounded value."""
        val = validate_non_negative_float(value, "recommended_max_distance")
        if val > 2.0:
            raise ValueError(f"recommended_max_distance cannot exceed 2.0, got {val!r}.")
        self.ensure_verified()
        rounded = round(val, 4)
        formatted = f"{rounded:.4f}"
        with self._tx():
            self.conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('recommended_max_distance', ?)",
                (formatted,),
            )
        if self._meta_cache is not None:
            self._meta_cache["recommended_max_distance"] = formatted
        return rounded

    def get_document_state_by_source(self, source_path: str) -> tuple[str, str, str] | None:
        """Return (doc_id, sha256, fingerprint) for an indexed source_path, if present."""
        self.ensure_verified()
        if self._has_fingerprint_col is None:
            self._has_fingerprint_col = "fingerprint" in self._document_columns()
        has_fp = self._has_fingerprint_col
        cols = "doc_id, sha256, fingerprint" if has_fp else "doc_id, sha256"
        row = self.conn.execute(
            f"SELECT {cols} FROM documents WHERE source_path = ?", (source_path,)
        ).fetchone()
        if row is None:
            return None
        return str(row["doc_id"]), str(row["sha256"]), str(row["fingerprint"]) if has_fp else ""

    def get_source_path_for_doc_id(self, doc_id: str) -> str | None:
        """Return the indexed source_path currently owning doc_id, if any."""
        self.ensure_verified()
        row = self.conn.execute(
            "SELECT source_path FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return str(row["source_path"]) if row is not None else None

    def list_documents(self) -> list[tuple[str, str]]:
        """Return ordered (doc_id, source_path) pairs for all indexed documents."""
        self.ensure_verified()
        rows = self.conn.execute(
            "SELECT doc_id, source_path FROM documents ORDER BY doc_id"
        ).fetchall()
        return [(str(r["doc_id"]), str(r["source_path"])) for r in rows]

    def _require_corpus_root_col(self) -> None:
        self.ensure_verified()
        if self._has_corpus_root_col is None:
            self._has_corpus_root_col = "corpus_root" in self._document_columns()
        if not self._has_corpus_root_col:
            raise ValueError(
                f"Database {self.db_path} has no corpus_root column; re-run index to migrate it."
            )

    def list_document_ids_for_corpus_root(self, corpus_root: str) -> list[str]:
        """Return doc_ids recorded as belonging to `corpus_root`, ordered by doc_id."""
        self._require_corpus_root_col()
        rows = self.conn.execute(
            "SELECT doc_id FROM documents WHERE corpus_root = ? ORDER BY doc_id",
            (corpus_root,),
        ).fetchall()
        return [str(r["doc_id"]) for r in rows]

    def count_documents_without_corpus_root(self) -> int:
        """Return how many documents predate corpus-root tracking (unknown root)."""
        self._require_corpus_root_col()
        row = self.conn.execute(
            "SELECT COUNT(*) FROM documents WHERE corpus_root = ''"
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def assign_corpus_root(self, doc_ids: Sequence[str], corpus_root: str) -> int:
        """Record `corpus_root` for existing doc_ids. Returns rows changed."""
        self._require_corpus_root_col()
        ids = [str(doc_id) for doc_id in doc_ids]
        if not ids:
            return 0
        try:
            var_limit = int(self.conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER))
        except (AttributeError, sqlite3.Error):
            var_limit = 900
        # Two parameters carry corpus_root, so keep the id batch under the bind limit.
        batch_size = max(1, min(900, var_limit - 2))
        changed = 0
        with self._tx():
            for start in range(0, len(ids), batch_size):
                batch = ids[start : start + batch_size]
                placeholders = ",".join("?" for _ in batch)
                cur = self.conn.execute(
                    f"UPDATE documents SET corpus_root = ? "
                    f"WHERE doc_id IN ({placeholders}) AND corpus_root != ?",
                    (corpus_root, *batch, corpus_root),
                )
                changed += int(cur.rowcount or 0)
        return changed

    def single_chunk_doc_ids(self) -> frozenset[str]:
        """Return doc_ids of indexed documents that consist of exactly one chunk."""
        self.ensure_verified()
        rows = self.conn.execute(
            """
            SELECT d.doc_id
            FROM documents d
            JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            HAVING COUNT(c.id) = 1
            """
        ).fetchall()
        return frozenset(str(r["doc_id"]) for r in rows)

    def _delete_matching_in_tx(self, where_clause: str, params: Sequence[Any]) -> int:
        doc_pks = [
            int(r["id"])
            for r in self.conn.execute(
                f"SELECT id FROM documents WHERE {where_clause}", params
            ).fetchall()
        ]
        if not doc_pks:
            return 0
        placeholders = ",".join("?" for _ in doc_pks)
        chunk_id_params = [
            (int(r["id"]),)
            for r in self.conn.execute(
                f"SELECT id FROM chunks WHERE document_id IN ({placeholders})", doc_pks
            ).fetchall()
        ]
        if chunk_id_params:
            self.conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", chunk_id_params)
            self.conn.executemany("DELETE FROM chunks_vec WHERE chunk_id = ?", chunk_id_params)
            self.conn.execute(
                f"DELETE FROM chunks WHERE document_id IN ({placeholders})", doc_pks
            )
        self.conn.execute(f"DELETE FROM documents WHERE id IN ({placeholders})", doc_pks)
        return len(doc_pks)

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its chunks/vectors/FTS entries. Returns True if found."""
        self.ensure_verified()
        with self._tx():
            return self._delete_matching_in_tx("doc_id = ?", (doc_id,)) > 0

    def delete_document_by_source_path(self, source_path: str) -> int:
        """Delete any document matching source_path. Returns rows deleted."""
        self.ensure_verified()
        with self._tx():
            return self._delete_matching_in_tx("source_path = ?", (source_path,))

    def upsert_document(
        self,
        doc: CleanedDocument,
        *,
        sha256: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[np.ndarray],
        fingerprint: str = "",
        corpus_root: str = "",
    ) -> int:
        """Atomically insert or replace a document, its chunks, FTS entries, and vectors."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths")
        self.ensure_verified()

        expected_dims = int(self.get_meta("dimensions") or 0)
        validated_vecs = [
            serialize_vec(validate_vector(emb, expected_dims=expected_dims, name="embedding"))
            for emb in embeddings
        ]

        now = datetime.now(timezone.utc).isoformat()
        with self._tx():
            self._delete_matching_in_tx(
                "doc_id = ? OR source_path = ?", (doc.doc_id, doc.source_path)
            )
            cur = self.conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_path, corpus_root, sha256, fingerprint, title, author,
                    language, category, metadata_json, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.doc_id,
                    doc.source_path,
                    corpus_root,
                    sha256,
                    fingerprint,
                    doc.title,
                    doc.author,
                    doc.language,
                    doc.category,
                    json.dumps(doc.metadata, sort_keys=True),
                    now,
                ),
            )
            document_pk = int(cur.lastrowid)

            if chunks:
                self.conn.executemany(
                    """
                    INSERT INTO chunks (
                        document_id, chunk_index, section, text,
                        char_start, char_end, word_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            document_pk,
                            ch.chunk_index,
                            ch.section,
                            ch.text,
                            ch.char_start,
                            ch.char_end,
                            ch.word_count,
                        )
                        for ch in chunks
                    ],
                )
                chunk_ids = [
                    int(r["id"])
                    for r in self.conn.execute(
                        "SELECT id FROM chunks WHERE document_id = ? ORDER BY id ASC",
                        (document_pk,),
                    ).fetchall()
                ]
                self.conn.executemany(
                    "INSERT INTO chunks_fts (rowid, text, section, title) VALUES (?, ?, ?, ?)",
                    [
                        (cid, ch.text, ch.section, doc.title)
                        for cid, ch in zip(chunk_ids, chunks, strict=True)
                    ],
                )
                self.conn.executemany(
                    "INSERT INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                    list(zip(chunk_ids, validated_vecs, strict=True)),
                )

        return len(chunks)

    def stats(self) -> dict[str, Any]:
        """Return database summary metrics."""
        self.ensure_verified()
        doc_count = int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunk_count = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        word_count = int(
            self.conn.execute("SELECT COALESCE(SUM(word_count), 0) FROM chunks").fetchone()[0]
        )
        categories = {
            str(r["category"]): int(r["cnt"])
            for r in self.conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM documents GROUP BY category ORDER BY cnt DESC"
            ).fetchall()
        }
        size_bytes = 0
        for suffix in ("", "-wal", "-shm"):
            try:
                size_bytes += Path(f"{self.db_path}{suffix}").stat().st_size
            except FileNotFoundError:
                pass
        return {
            "db_path": str(self.db_path),
            "db_size_bytes": size_bytes,
            "schema_version": self.get_meta("schema_version"),
            "embedding_model": self.get_meta("embedding_model"),
            "dimensions": int(self.get_meta("dimensions") or 0),
            "chunker": self.get_meta("chunker"),
            "cleaner": self.get_meta("cleaner"),
            "fts_tokenizer": self.get_meta("fts_tokenizer") or "porter",
            "recommended_max_distance": self.get_recommended_max_distance(),
            "documents": doc_count,
            "chunks": chunk_count,
            "total_words": word_count,
            "categories": categories,
        }

    def get_chunk_context(
        self,
        *,
        chunk_id: int | None = None,
        doc_id: str | None = None,
        chunk_index: int | None = None,
        window: int = 1,
    ) -> ChunkContext:
        """Fetch a target chunk and ±window neighboring chunks in document order."""
        self.ensure_verified()
        require_non_negative_int(window, "window", max_value=MAX_TOP_K)

        by_id = chunk_id is not None and doc_id is None and chunk_index is None
        by_doc = chunk_id is None and doc_id is not None and chunk_index is not None
        if not (by_id or by_doc):
            raise ValueError(
                "Specify either chunk_id alone or both doc_id and chunk_index."
            )

        if by_id:
            assert chunk_id is not None
            require_positive_int(chunk_id, "chunk_id")
            target_row = self.conn.execute(
                """
                SELECT c.id AS chunk_id, c.document_id, c.chunk_index,
                       d.doc_id, d.title, d.author, d.language, d.category,
                       d.source_path, d.metadata_json
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id = ?
                """,
                (chunk_id,),
            ).fetchone()
            if target_row is None:
                raise ValueError(f"Chunk id {chunk_id} not found in {self.db_path}.")
        else:
            assert doc_id is not None and chunk_index is not None
            clean_doc_id = doc_id.strip()
            if not clean_doc_id:
                raise ValueError("doc_id must be a non-empty string.")
            require_non_negative_int(chunk_index, "chunk_index")
            target_row = self.conn.execute(
                """
                SELECT c.id AS chunk_id, c.document_id, c.chunk_index,
                       d.doc_id, d.title, d.author, d.language, d.category,
                       d.source_path, d.metadata_json
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.doc_id = ? AND c.chunk_index = ?
                """,
                (clean_doc_id, chunk_index),
            ).fetchone()
            if target_row is None:
                raise ValueError(
                    f"Chunk index {chunk_index} for doc_id {clean_doc_id!r} "
                    f"not found in {self.db_path}."
                )

        doc_pk = int(target_row["document_id"])
        target_cid = int(target_row["chunk_id"])
        target_idx = int(target_row["chunk_index"])

        total_doc_chunks = int(
            self.conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (doc_pk,)
            ).fetchone()[0]
        )
        lo = max(0, target_idx - window)
        hi = target_idx + window
        neighbor_rows = self.conn.execute(
            """
            SELECT id AS chunk_id, chunk_index, section, text,
                   char_start, char_end, word_count
            FROM chunks
            WHERE document_id = ? AND chunk_index BETWEEN ? AND ?
            ORDER BY chunk_index ASC
            """,
            (doc_pk, lo, hi),
        ).fetchall()

        try:
            raw_meta = json.loads(str(target_row["metadata_json"] or "{}"))
            doc_meta = raw_meta if isinstance(raw_meta, dict) else {}
        except json.JSONDecodeError:
            doc_meta = {}

        chunks = [
            StoredChunk(
                chunk_id=int(r["chunk_id"]),
                chunk_index=int(r["chunk_index"]),
                section=str(r["section"]),
                text=str(r["text"]),
                char_start=int(r["char_start"]),
                char_end=int(r["char_end"]),
                word_count=int(r["word_count"]),
                is_target=int(r["chunk_id"]) == target_cid,
            )
            for r in neighbor_rows
        ]

        return ChunkContext(
            doc_id=str(target_row["doc_id"]),
            title=str(target_row["title"]),
            author=str(target_row["author"]),
            language=str(target_row["language"]),
            category=str(target_row["category"]),
            source_path=str(target_row["source_path"]),
            metadata=doc_meta,
            target_chunk_id=target_cid,
            target_chunk_index=target_idx,
            window=window,
            total_document_chunks=total_doc_chunks,
            chunks=chunks,
        )

    def search(
        self,
        query: str,
        *,
        query_vector: np.ndarray | None = None,
        top_k: int = 5,
        mode: str = "hybrid",
        category: str | None = None,
        author: str | None = None,
        doc_id: str | None = None,
        max_cosine_distance: float | None = None,
        rrf_k: int = 60,
    ) -> SearchResponse:
        """Search the vault using 'vector', 'bm25', or 'hybrid' (RRF) mode."""
        self.ensure_verified()
        total_chunks = (
            self._cached_chunk_count() if any((category, author, doc_id)) else None
        )
        return execute_search(
            self.conn,
            query,
            expected_dims=int(self.get_meta("dimensions") or 0),
            fts_tokenizer=self.get_meta("fts_tokenizer") or "porter",
            query_vector=query_vector,
            top_k=top_k,
            mode=mode,
            category=category,
            author=author,
            doc_id=doc_id,
            max_cosine_distance=max_cosine_distance,
            rrf_k=rrf_k,
            total_chunks=total_chunks,
        )


EmbedderFactory = Callable[[str, int | None], Embedder]


def run_search(
    store: CorpusVaultStore,
    query: str,
    *,
    mode: str = "hybrid",
    top_k: int = 5,
    category: str | None = None,
    author: str | None = None,
    doc_id: str | None = None,
    max_distance: float | None = None,
    auto_threshold: bool = False,
    model_override: str | None = None,
    embedder: Embedder | EmbedderFactory | None = None,
    rrf_k: int = 60,
) -> tuple[SearchResponse, float | None]:
    """Unified search flow across CLI, MCP, and evaluation: validate, embed, and query."""
    store.ensure_verified()
    normalized_mode = mode.strip().lower()
    if normalized_mode not in SEARCH_MODES:
        raise ValueError(f"Unknown search mode: {mode!r}")

    uses_vectors = normalized_mode in VECTOR_MODES
    model_name = store.resolve_embedding_model(model_override, required=uses_vectors)
    effective_max_dist = store.resolve_max_distance(
        mode=normalized_mode,
        max_distance=max_distance,
        auto_threshold=auto_threshold,
    )

    q_vec: np.ndarray | None = None
    if uses_vectors:
        if embedder is None:
            raise ValueError(f"embedder is required for mode={normalized_mode!r}")
        if hasattr(embedder, "embed_query"):
            resolved_embedder: Embedder = embedder  # type: ignore[assignment]
        else:
            stored_dims = int(store.get_meta("dimensions") or 0) or None
            resolved_embedder = embedder(str(model_name), stored_dims)  # type: ignore[misc]
        q_vec = resolved_embedder.embed_query(query)

    resp = store.search(
        query,
        query_vector=q_vec,
        top_k=top_k,
        mode=normalized_mode,
        category=category,
        author=author,
        doc_id=doc_id,
        max_cosine_distance=effective_max_dist,
        rrf_k=rrf_k,
    )
    return resp, effective_max_dist
