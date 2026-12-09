"""Corpus ingestion pipeline: discover text files, clean, chunk, embed, and store."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from corpusvault.chunker import Chunk, Chunker, get_chunker
from corpusvault.cleaner import (
    CleanedDocument,
    TextCleaner,
    cleaner_metadata_aliases,
    decode_text_bytes,
    get_cleaner,
)
from corpusvault.embedder import Embedder
from corpusvault.retrieval import require_positive_int
from corpusvault.store import SCHEMA_VERSION, CorpusVaultStore

DEFAULT_MAX_FILE_BYTES = 100 * 1024 * 1024  # 100 MiB per document
MAX_METADATA_BYTES = 50 * 1024 * 1024       # 50 MiB metadata JSON/CSV cap


DEFAULT_EXTENSIONS: tuple[str, ...] = (".txt", ".md")


@dataclass(frozen=True)
class IndexSummary:
    """Statistics produced by an indexing run."""

    files_seen: int
    files_indexed: int
    files_skipped_unchanged: int
    files_skipped_empty: int
    chunks_written: int
    elapsed_seconds: float
    files_skipped_duplicate: int = 0
    documents_pruned: int = 0
    prune_skipped: bool = False
    files_failed: int = 0
    duplicates: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            **asdict(self),
            "duplicates": list(self.duplicates),
            "errors": list(self.errors),
        }


def _read_regular_file_bounded(
    path: Path, *, max_bytes: int, root: Path | None = None
) -> bytes:
    """Open `path` without following symlinks, verify regular-file containment, and cap bytes."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"Refusing non-regular file: {path}")
        if st.st_size > max_bytes:
            raise OSError(
                f"File size ({st.st_size} bytes) exceeds max_file_bytes ({max_bytes})"
            )
        if root is not None:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root):
                raise OSError(f"Refusing path escaping corpus root: {path}")
            resolved_st = os.stat(resolved, follow_symlinks=False)
            if (resolved_st.st_dev, resolved_st.st_ino) != (st.st_dev, st.st_ino):
                raise OSError(f"Concurrent path swap detected while opening: {path}")
        with os.fdopen(fd, "rb") as f:
            fd = -1  # Ownership transferred to file object
            data = f.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)

    if len(data) > max_bytes:
        raise OSError(f"File exceeded max_file_bytes ({max_bytes}) while reading")
    return data


_PRIMARY_METADATA_KEYS = ("source_path", "rel_path", "local_file", "doc_id")


def _load_metadata_map(
    metadata_path: Path | None, *, cleaner_label: str = "auto"
) -> dict[str, dict[str, Any]]:
    """Load optional external metadata from JSON (list or dict) or CSV."""
    if metadata_path is None:
        return {}
    if metadata_path.is_file() and metadata_path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError(
            f"Metadata file exceeds {MAX_METADATA_BYTES} bytes: {metadata_path}"
        )
    suffix = metadata_path.suffix.lower()
    mapping: dict[str, dict[str, Any]] = {}
    fallback_counts: dict[str, int] = {}
    fallback_entries: dict[str, dict[str, Any]] = {}

    def _add_fallback(key: str, item: dict[str, Any]) -> None:
        fallback_counts[key] = fallback_counts.get(key, 0) + 1
        fallback_entries[key] = item

    def _register_row(item: dict[str, Any], *, explicit_key: str | None = None) -> None:
        if explicit_key is not None:
            mapping[explicit_key] = item
        for primary in _PRIMARY_METADATA_KEYS:
            val = item.get(primary)
            if val is not None and str(val):
                if explicit_key is not None:
                    mapping.setdefault(str(val), item)
                else:
                    mapping[str(val)] = item
        primary_aliases, fallback_aliases = cleaner_metadata_aliases(cleaner_label, item)
        for alias in primary_aliases:
            mapping.setdefault(alias, item)
        for fb_alias in fallback_aliases:
            _add_fallback(fb_alias, item)
        if item.get("filename") is not None and str(item["filename"]):
            _add_fallback(str(item["filename"]), item)

    if suffix == ".json":
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, dict):
                    _register_row(v, explicit_key=str(k))
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    _register_row(item)
        else:
            raise ValueError(f"Metadata JSON root must be an object or array: {metadata_path}")
    elif suffix == ".csv":
        with metadata_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                _register_row({k: v for k, v in row.items() if k is not None and v != ""})
    else:
        raise ValueError(f"Unsupported metadata file format: {metadata_path}")

    for key, count in fallback_counts.items():
        if count == 1 and key not in mapping:
            mapping[key] = fallback_entries[key]
    return mapping


def _resolve_overrides(
    meta_map: dict[str, dict[str, Any]],
    *,
    rel_path: str,
    file_path: Path,
    doc_id: str | None = None,
) -> dict[str, Any] | None:
    keys: tuple[str, ...] = (rel_path, file_path.name, file_path.stem)
    if doc_id is not None:
        keys = (*keys, doc_id)
    for key in keys:
        if key in meta_map:
            return meta_map[key]
    return None


def normalize_extensions(extensions: Sequence[str]) -> tuple[str, ...]:
    """Normalize and validate file extensions (e.g. ('txt', '.MD') -> ('.txt', '.md'))."""
    if not extensions:
        raise ValueError("extensions must contain at least one file extension.")
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_ext in extensions:
        cleaned = raw_ext.strip().lower()
        if not cleaned or cleaned == "." or "/" in cleaned or "\\" in cleaned:
            raise ValueError(f"Invalid file extension: {raw_ext!r}.")
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        if cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return tuple(normalized)


def _chunker_config_json(
    chunker_obj: Chunker, *, extensions: Sequence[str] = DEFAULT_EXTENSIONS
) -> str:
    norm_exts = sorted(set(normalize_extensions(extensions)))
    cfg: dict[str, Any] = {
        **chunker_obj.config_dict(),
        "name": chunker_obj.name,
        "extensions": norm_exts,
    }
    return json.dumps(cfg, sort_keys=True)


def _compute_fingerprint(
    *,
    raw_sha256: str,
    cleaner_label: str,
    chunker_cfg_json: str,
    overrides: dict[str, Any] | None,
) -> str:
    payload = json.dumps(
        {
            "schema": SCHEMA_VERSION,
            "sha256": raw_sha256,
            "cleaner": cleaner_label,
            "chunker": chunker_cfg_json,
            "overrides": overrides or {},
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _map_chunk_offsets(chunk: Chunk, doc: CleanedDocument) -> Chunk:
    mapped_start, mapped_end = doc.map_span(chunk.char_start, chunk.char_end)
    return Chunk(
        chunk_index=chunk.chunk_index,
        section=chunk.section,
        text=chunk.text,
        char_start=mapped_start,
        char_end=mapped_end,
        word_count=chunk.word_count,
    )


def _fast_unchanged_doc_id(
    store: CorpusVaultStore,
    *,
    rel_path: str,
    file_path: Path,
    raw_sha256: str,
    cleaner_label: str,
    chunker_cfg: str,
    meta_map: dict[str, dict[str, Any]],
) -> str | None:
    """Return existing `doc_id` when `rel_path` is already indexed with matching fingerprint."""
    existing_state = store.get_document_state_by_source(rel_path)
    if existing_state is None:
        return None
    ex_doc_id, _ex_sha, ex_fp = existing_state
    if not ex_fp:
        return None
    if "\n" in ex_fp:
        lookup_doc_id, ex_digest = ex_fp.split("\n", 1)
    else:
        lookup_doc_id, ex_digest = ex_doc_id, ex_fp
    ex_overrides = _resolve_overrides(
        meta_map, rel_path=rel_path, file_path=file_path, doc_id=lookup_doc_id
    )
    candidate_digest = _compute_fingerprint(
        raw_sha256=raw_sha256,
        cleaner_label=cleaner_label,
        chunker_cfg_json=chunker_cfg,
        overrides=ex_overrides,
    )
    return ex_doc_id if ex_digest == candidate_digest else None


def discover_text_files(
    corpus_dir: Path,
    *,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
    limit: int | None = None,
    walk_errors: list[str] | None = None,
) -> list[Path]:
    """Deterministically discover text files under corpus_dir (skipping hidden dirs)."""
    if limit is not None:
        require_positive_int(limit, "limit")
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus path does not exist: {corpus_dir}")

    norm_exts = normalize_extensions(extensions)
    files: list[Path] = []
    if corpus_dir.is_file():
        return [corpus_dir]

    def _walk(current: Path) -> None:
        if limit is not None and len(files) >= limit:
            return
        try:
            with os.scandir(current) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            if walk_errors is not None:
                walk_errors.append(f"{current}: {exc}")
            return
        for entry in entries:
            if limit is not None and len(files) >= limit:
                return
            if entry.name.startswith("."):
                continue
            if entry.is_dir(follow_symlinks=False):
                _walk(Path(entry.path))
            elif (
                entry.is_file(follow_symlinks=False)
                and Path(entry.name).suffix.lower() in norm_exts
            ):
                files.append(Path(entry.path))

    _walk(corpus_dir)
    return files


@dataclass
class _IndexState:
    """Mutable counters and duplicate tracking for a single index_corpus run."""

    total: int
    progress_cb: Callable[[int, int, str], None] | None = None
    files_indexed: int = 0
    files_skipped_unchanged: int = 0
    files_skipped_empty: int = 0
    files_skipped_duplicate: int = 0
    files_failed: int = 0
    documents_pruned: int = 0
    prune_skipped: bool = False
    chunks_written: int = 0
    duplicates: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    seen_doc_ids: dict[str, str] = field(default_factory=dict)
    root_adoptions: set[str] = field(default_factory=set)

    def notify(self, index: int, message: str) -> None:
        if self.progress_cb is not None:
            self.progress_cb(index, self.total, message)

    def record_duplicate(self, doc_id: str, owner: str, index: int, rel_path: str) -> None:
        self.files_skipped_duplicate += 1
        self.duplicates.append(
            f"{rel_path}: duplicate doc_id {doc_id!r} (already claimed by {owner})"
        )
        self.notify(index, f"skip (duplicate doc_id={doc_id}): {rel_path}")

    def record_duplicate_if_claimed(self, doc_id: str, index: int, rel_path: str) -> bool:
        owner = self.seen_doc_ids.get(doc_id)
        if owner is None:
            return False
        self.record_duplicate(doc_id, owner, index, rel_path)
        return True

    def record_failure(self, rel_path: str, index: int, exc: BaseException) -> None:
        self.files_failed += 1
        self.errors.append(f"{rel_path}: {exc}")
        self.notify(index, f"error (unreadable content): {rel_path}")

    def mark_unchanged(self, doc_id: str, index: int, rel_path: str) -> None:
        self.seen_doc_ids[doc_id] = rel_path
        self.root_adoptions.add(doc_id)
        self.files_skipped_unchanged += 1
        self.notify(index, f"skip (unchanged): {rel_path}")

    def to_summary(self, *, files_seen: int, elapsed_seconds: float) -> IndexSummary:
        return IndexSummary(
            files_seen=files_seen,
            files_indexed=self.files_indexed,
            files_skipped_unchanged=self.files_skipped_unchanged,
            files_skipped_empty=self.files_skipped_empty,
            chunks_written=self.chunks_written,
            elapsed_seconds=elapsed_seconds,
            files_skipped_duplicate=self.files_skipped_duplicate,
            documents_pruned=self.documents_pruned,
            prune_skipped=self.prune_skipped,
            files_failed=self.files_failed,
            duplicates=tuple(self.duplicates),
            errors=tuple(self.errors),
        )


def _existing_owner_still_claims_doc_id(
    store: CorpusVaultStore,
    *,
    doc_id: str,
    existing_owner: str,
    base_dir: Path,
    containment_root: Path | None,
    norm_exts: tuple[str, ...],
    max_file_bytes: int,
    cleaner_obj: TextCleaner,
    cleaner_label: str,
    chunker_obj: Chunker,
    chunker_cfg: str,
    meta_map: dict[str, dict[str, Any]],
) -> bool:
    """Return True if `existing_owner` still exists on disk and still claims `doc_id`."""
    rel_parts = Path(existing_owner).parts
    if not rel_parts or any(part.startswith(".") for part in rel_parts):
        return False
    owner_path = base_dir / existing_owner
    if owner_path.suffix.lower() not in norm_exts:
        return False
    try:
        owner_bytes = _read_regular_file_bounded(
            owner_path, max_bytes=max_file_bytes, root=containment_root
        )
    except OSError:
        return False

    owner_sha = hashlib.sha256(owner_bytes).hexdigest()
    fast_id = _fast_unchanged_doc_id(
        store,
        rel_path=existing_owner,
        file_path=owner_path,
        raw_sha256=owner_sha,
        cleaner_label=cleaner_label,
        chunker_cfg=chunker_cfg,
        meta_map=meta_map,
    )
    if fast_id == doc_id:
        return True

    try:
        raw_text, _enc = decode_text_bytes(owner_bytes)
        owner_cleaned = cleaner_obj.clean(
            raw_text, source_path=owner_path, rel_path=existing_owner
        )
        owner_overrides = _resolve_overrides(
            meta_map,
            rel_path=existing_owner,
            file_path=owner_path,
            doc_id=owner_cleaned.doc_id,
        )
        if owner_overrides is not None:
            owner_cleaned = owner_cleaned.with_overrides(owner_overrides)
        return owner_cleaned.doc_id == doc_id and bool(chunker_obj.chunk(owner_cleaned.text))
    except (UnicodeError, ValueError):
        # The recorded owner can no longer be decoded, so it cannot prove it still
        # claims this doc_id; let the newcomer take ownership instead of aborting.
        return False


def _process_file(
    file_path: Path,
    *,
    index: int,
    single_file: bool,
    root: Path,
    corpus_root: str,
    containment_root: Path | None,
    norm_exts: tuple[str, ...],
    max_file_bytes: int,
    store: CorpusVaultStore,
    embedder: Embedder,
    cleaner_obj: TextCleaner,
    cleaner_label: str,
    chunker_obj: Chunker,
    chunker_cfg: str,
    meta_map: dict[str, dict[str, Any]],
    state: _IndexState,
) -> None:
    rel_path = file_path.name if single_file else file_path.relative_to(root).as_posix()
    try:
        raw_bytes = _read_regular_file_bounded(
            file_path, max_bytes=max_file_bytes, root=containment_root
        )
    except OSError as exc:
        state.files_failed += 1
        state.errors.append(f"{rel_path}: {exc}")
        state.notify(index, f"error (read failed): {rel_path}")
        return

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    unchanged_doc_id = _fast_unchanged_doc_id(
        store,
        rel_path=rel_path,
        file_path=file_path,
        raw_sha256=sha256,
        cleaner_label=cleaner_label,
        chunker_cfg=chunker_cfg,
        meta_map=meta_map,
    )
    if unchanged_doc_id is not None:
        if not state.record_duplicate_if_claimed(unchanged_doc_id, index, rel_path):
            state.mark_unchanged(unchanged_doc_id, index, rel_path)
        return

    try:
        raw_text, encoding = decode_text_bytes(raw_bytes)
        cleaned = cleaner_obj.clean(
            raw_text,
            source_path=file_path,
            rel_path=rel_path,
        )
    except (UnicodeError, ValueError) as exc:
        state.record_failure(rel_path, index, exc)
        return
    raw_doc_id = cleaned.doc_id
    overrides = _resolve_overrides(
        meta_map, rel_path=rel_path, file_path=file_path, doc_id=raw_doc_id
    )
    if overrides is not None:
        cleaned = cleaned.with_overrides(overrides)
    cleaned.metadata.setdefault("encoding", encoding)

    if state.record_duplicate_if_claimed(cleaned.doc_id, index, rel_path):
        return

    existing_owner = store.get_source_path_for_doc_id(cleaned.doc_id)
    if existing_owner is not None and existing_owner != rel_path:
        base_dir = file_path.parent if single_file else root
        if _existing_owner_still_claims_doc_id(
            store,
            doc_id=cleaned.doc_id,
            existing_owner=existing_owner,
            base_dir=base_dir,
            containment_root=containment_root,
            norm_exts=norm_exts,
            max_file_bytes=max_file_bytes,
            cleaner_obj=cleaner_obj,
            cleaner_label=cleaner_label,
            chunker_obj=chunker_obj,
            chunker_cfg=chunker_cfg,
            meta_map=meta_map,
        ):
            state.record_duplicate(cleaned.doc_id, existing_owner, index, rel_path)
            return

    try:
        raw_chunks = chunker_obj.chunk(cleaned.text)
    except (UnicodeError, ValueError) as exc:
        state.record_failure(rel_path, index, exc)
        return
    if not raw_chunks:
        store.delete_document_by_source_path(rel_path)
        state.files_skipped_empty += 1
        state.notify(index, f"skip (empty): {rel_path}")
        return

    digest = _compute_fingerprint(
        raw_sha256=sha256,
        cleaner_label=cleaner_label,
        chunker_cfg_json=chunker_cfg,
        overrides=overrides,
    )
    fingerprint = f"{raw_doc_id}\n{digest}" if raw_doc_id != cleaned.doc_id else digest
    state.seen_doc_ids[cleaned.doc_id] = rel_path
    chunks = [_map_chunk_offsets(c, cleaned) for c in raw_chunks]
    embeddings = embedder.embed_documents([c.text for c in chunks])
    state.chunks_written += store.upsert_document(
        cleaned,
        sha256=sha256,
        chunks=chunks,
        embeddings=embeddings,
        fingerprint=fingerprint,
        corpus_root=corpus_root,
    )
    state.files_indexed += 1
    state.notify(index, f"indexed {len(chunks)} chunks: {cleaned.title}")


def index_corpus(
    corpus_dir: str | Path,
    db_path: str | Path,
    *,
    embedder: Embedder,
    cleaner: TextCleaner | str = "auto",
    chunker: Chunker | str = "structured",
    fts_tokenizer: str = "porter",
    metadata_path: str | Path | None = None,
    limit: int | None = None,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
    prune: bool = False,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> IndexSummary:
    """Index a directory of text files into a single SQLite CorpusVault database."""
    require_positive_int(max_file_bytes, "max_file_bytes")
    if prune and limit is not None:
        raise ValueError(
            "Cannot enable prune when limit is set (partial scan would delete unvisited documents)."
        )

    t0 = time.monotonic()
    root = Path(corpus_dir).expanduser().resolve()
    single_file = root.is_file()
    if prune and single_file:
        raise ValueError(
            "Cannot enable prune for a single-file corpus "
            "(a partial scan would delete every other document)."
        )
    norm_exts = normalize_extensions(extensions)
    cleaner_obj = get_cleaner(cleaner) if isinstance(cleaner, str) else cleaner
    chunker_obj = get_chunker(chunker) if isinstance(chunker, str) else chunker
    cleaner_label = (
        cleaner.strip().lower()
        if isinstance(cleaner, str)
        else getattr(cleaner_obj, "name", cleaner_obj.__class__.__name__)
    )
    chunker_cfg = _chunker_config_json(chunker_obj, extensions=norm_exts)
    meta_map = _load_metadata_map(
        Path(metadata_path) if metadata_path else None,
        cleaner_label=cleaner_label,
    )

    walk_errors: list[str] = []
    files = discover_text_files(
        root, extensions=norm_exts, limit=limit, walk_errors=walk_errors
    )
    state = _IndexState(
        total=len(files),
        progress_cb=progress_cb,
        errors=list(walk_errors),
    )

    corpus_root_key = str(root.parent if single_file else root)
    with CorpusVaultStore(db_path) as store:
        store.initialize(
            embedding_model=embedder.model_name,
            dimensions=embedder.dimensions,
            chunker=chunker_obj.name,
            cleaner=cleaner_label,
            chunker_config=chunker_cfg,
            fts_tokenizer=fts_tokenizer,
        )

        if prune and not files:
            existing_docs = store.list_documents()
            if existing_docs:
                raise ValueError(
                    f"Cannot enable prune: the scan of {root} found no files, but the vault "
                    f"holds {len(existing_docs)} documents. Refusing to delete them; check the "
                    "corpus path or mount point."
                )

        containment_root = None if single_file else root
        for i, file_path in enumerate(files, start=1):
            _process_file(
                file_path,
                index=i,
                single_file=single_file,
                root=root,
                corpus_root=corpus_root_key,
                containment_root=containment_root,
                norm_exts=norm_exts,
                max_file_bytes=max_file_bytes,
                store=store,
                embedder=embedder,
                cleaner_obj=cleaner_obj,
                cleaner_label=cleaner_label,
                chunker_obj=chunker_obj,
                chunker_cfg=chunker_cfg,
                meta_map=meta_map,
                state=state,
            )

        if state.root_adoptions:
            store.assign_corpus_root(sorted(state.root_adoptions), corpus_root_key)

        if prune:
            if walk_errors or state.files_failed > 0:
                state.prune_skipped = True
                state.notify(
                    len(files),
                    "prune skipped due to file read/walk errors (preserving existing index entries)",
                )
            else:
                for existing_doc_id in store.list_document_ids_for_corpus_root(
                    corpus_root_key
                ):
                    if existing_doc_id in state.seen_doc_ids:
                        continue
                    if store.delete_document(existing_doc_id):
                        state.documents_pruned += 1
                        state.notify(len(files), f"pruned doc_id={existing_doc_id}")
                legacy = store.count_documents_without_corpus_root()
                if legacy:
                    state.notify(
                        len(files),
                        f"{legacy} documents indexed before corpus-root tracking were left "
                        "untouched; re-index their corpus without --prune to adopt them",
                    )

    return state.to_summary(
        files_seen=len(files),
        elapsed_seconds=round(time.monotonic() - t0, 2),
    )
