"""Regression tests for defects found in the 2026-12-02 code review.

Each test is named after the defect it pins down. They were written to fail
against the pre-fix code and pass after the fixes.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from corpusvault import cli
from corpusvault.chunker import Chunk, NaiveFixedChunker, StructuredChunker, is_heading
from corpusvault.cleaner import CleanedDocument, get_cleaner
from corpusvault.embedder import HashEmbedder
from corpusvault.eval import load_eval_queries
from corpusvault.pipeline import index_corpus
from corpusvault.store import CorpusVaultStore
from _helpers import norm_ws, write_corpus

MAX_TOP_K_PROBED = 200  # Exceeds sqlite-vec 4096 when multiplied by filter factor 6 * 4 = 24 -> 4800

E = HashEmbedder(dimensions=64)
SENT = (
    "The practitioner studies the old texts carefully and records every "
    "observation in a notebook. "
)


def prose(word: str, reps: int = 4) -> str:
    return (f"{word} " + SENT) * reps


def pg_book(ebook_id: int, title: str, body: str) -> str:
    return (
        f"The Project Gutenberg eBook of {title}\n\n"
        f"Title: {title}\nAuthor: Someone\nLanguage: English\n"
        f"Release date: May 1, 2001 [eBook #{ebook_id}]\n\n"
        f"*** START OF THE PROJECT GUTENBERG EBOOK {title.upper()} ***\n\n"
        f"{body}\n\n"
        f"*** END OF THE PROJECT GUTENBERG EBOOK {title.upper()} ***\n"
        "License footer text.\n"
    )


def chunk_rows(db: Path) -> list[sqlite3.Row]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT c.text, c.char_start, c.char_end, c.section, d.source_path "
        "FROM chunks c JOIN documents d ON d.id = c.document_id ORDER BY c.id"
    ).fetchall()
    con.close()
    return rows


# --- 1/2: provenance offsets -------------------------------------------------


def test_structured_chunk_offsets_map_back_to_text():
    text = "\n\n".join(f"Paragraph {i}. " + SENT * 6 for i in range(6))
    chunks = StructuredChunker(target_chars=700).chunk(text)
    assert len(chunks) >= 4
    for c in chunks:
        assert 0 <= c.char_start < c.char_end <= len(text)
        assert norm_ws(text[c.char_start : c.char_end]) == norm_ws(c.text)
    starts = [c.char_start for c in chunks]
    assert starts == sorted(set(starts)), "chunk starts must strictly increase"


def test_structured_offsets_survive_long_sentence_hard_split():
    long_sentence = " ".join(f"word{i}" for i in range(600)) + "."
    text = SENT * 3 + "\n\n" + long_sentence + "\n\n" + SENT * 3
    for c in StructuredChunker(max_chars=900, target_chars=700, min_words=5).chunk(text):
        assert norm_ws(text[c.char_start : c.char_end]) == norm_ws(c.text)


def test_naive_chunk_offsets_are_exact():
    text = "  " + ("alpha beta gamma delta " * 80) + "  \n"
    for c in NaiveFixedChunker(chunk_size=300, overlap=50).chunk(text):
        assert text[c.char_start : c.char_end] == c.text


def test_indexed_offsets_point_into_source_file(tmp_path: Path):
    body = "CHAPTER I\n\n" + "\n\n".join(f"Paragraph {i}. " + SENT * 6 for i in range(4))
    raw = ("\ufeff" + pg_book(4242, "Offset Book", body)).replace("\n", "\r\n")
    corpus = write_corpus(tmp_path / "c", {"book.txt": raw.encode("utf-8")})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E)
    decoded = (corpus / "book.txt").read_bytes().decode("utf-8-sig")
    rows = chunk_rows(db)
    assert len(rows) >= 2
    for r in rows:
        assert norm_ws(decoded[r["char_start"] : r["char_end"]]) == norm_ws(r["text"])


# --- 3: doc_id collisions ----------------------------------------------------


def test_duplicate_doc_id_is_reported_not_thrashed(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c",
        {
            "a.txt": pg_book(777, "Edition A", prose("alpha")),
            "b.txt": pg_book(777, "Edition B", prose("beta")),
        },
    )
    db = tmp_path / "v.db"
    first = index_corpus(corpus, db, embedder=E)
    assert first.files_indexed == 1
    assert first.files_skipped_duplicate == 1
    assert any("b.txt" in d for d in first.duplicates)

    second = index_corpus(corpus, db, embedder=E)
    assert second.files_indexed == 0
    assert second.files_skipped_unchanged == 1
    assert second.files_skipped_duplicate == 1
    with CorpusVaultStore(db, read_only=True) as st:
        docs = st.list_documents()
    assert docs == [("pg777", "a.txt")]


# --- 4/5/6: filtered search, confidence gate, k limit --------------------------


@pytest.fixture(scope="module")
def outlier_db(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("outlier")
    docs = {f"common{i:03d}.txt": prose("practitioner notebook") for i in range(300)}
    docs["zzz_target.txt"] = prose("kubernetes yaml helm observation")
    corpus = write_corpus(root / "c", docs)
    db = root / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    return db


def test_filtered_vector_search_finds_document_outside_global_knn(outlier_db: Path):
    q = "practitioner notebook observation"
    with CorpusVaultStore(outlier_db) as st:
        resp = st.search(q, query_vector=E.embed_query(q), top_k=3, mode="vector",
                         doc_id="zzz_target.txt")
    assert [r.doc_id for r in resp.results] == ["zzz_target.txt"]
    assert resp.best_cosine_distance is not None


def test_hybrid_threshold_applies_to_every_result(outlier_db: Path):
    q = "practitioner notebook observation"
    qv = E.embed_query(q)
    with CorpusVaultStore(outlier_db) as st:
        strict = st.search(q, query_vector=qv, top_k=3, mode="hybrid",
                           doc_id="zzz_target.txt", max_cosine_distance=0.01)
        loose = st.search(q, query_vector=qv, top_k=10, mode="hybrid",
                          max_cosine_distance=0.5)
    assert strict.results == []
    assert strict.rejected_as_low_confidence
    assert loose.results
    assert all(r.cosine_distance is not None and r.cosine_distance <= 0.5
               for r in loose.results)


def test_bm25_mode_rejects_distance_threshold(outlier_db: Path):
    with CorpusVaultStore(outlier_db) as st:
        with pytest.raises(ValueError, match="max_cosine_distance"):
            st.search("practitioner", mode="bm25", max_cosine_distance=0.3)


@pytest.fixture(scope="module")
def big_db(tmp_path_factory) -> Path:
    db = tmp_path_factory.mktemp("big") / "big.db"
    emb = HashEmbedder(dimensions=8)
    rng = np.random.default_rng(0)
    with CorpusVaultStore(db) as st:
        st.initialize(embedding_model=emb.model_name, dimensions=8)
        for d in range(2):
            n = 2600
            chunks = [Chunk(i, "", f"chunk {d} {i}", i * 10, i * 10 + 9, 3) for i in range(n)]
            vecs = [v / np.linalg.norm(v) for v in rng.standard_normal((n, 8)).astype(np.float32)]
            doc = CleanedDocument(f"doc{d}", f"doc{d}.txt", "T", "A", "en", f"cat{d}", "")
            st.upsert_document(doc, sha256="x", chunks=chunks, embeddings=vecs)
    return db


def test_large_top_k_with_filter_stays_within_sqlite_vec_limit(big_db: Path):
    qv = np.ones(8, dtype=np.float32)
    with CorpusVaultStore(big_db) as st:
        filtered = st.search("chunk", query_vector=qv, top_k=MAX_TOP_K_PROBED, mode="vector",
                             category="cat1")
        unfiltered = st.search("chunk", query_vector=qv, top_k=MAX_TOP_K_PROBED, mode="hybrid")
    assert len(filtered.results) == MAX_TOP_K_PROBED
    assert {r.category for r in filtered.results} == {"cat1"}
    assert len(unfiltered.results) == MAX_TOP_K_PROBED


@pytest.mark.parametrize("top_k", [0, -1, 5000])
def test_invalid_top_k_raises(outlier_db: Path, top_k: int):
    with CorpusVaultStore(outlier_db) as st:
        with pytest.raises(ValueError, match="top_k"):
            st.search("practitioner", mode="bm25", top_k=top_k)


# --- 7/8: config and metadata changes -----------------------------------------


def test_metadata_change_triggers_reindex(tmp_path: Path):
    corpus = write_corpus(tmp_path / "c", {"m.txt": prose("alpha")})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"m.txt": {"category": "law"}}), encoding="utf-8")
    summary = index_corpus(corpus, db, embedder=E, cleaner="generic", metadata_path=meta)
    assert summary.files_indexed == 1
    with CorpusVaultStore(db, read_only=True) as st:
        assert st.stats()["categories"] == {"law": 1}


def test_mixed_chunker_in_existing_db_is_rejected(tmp_path: Path):
    corpus = write_corpus(tmp_path / "c", {"l1.txt": prose("alpha")})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic", chunker="structured")
    with pytest.raises(ValueError, match="chunker"):
        index_corpus(corpus, db, embedder=E, cleaner="generic", chunker="naive")


def test_legacy_v1_database_is_migrated_and_reindexed(tmp_path: Path):
    corpus = write_corpus(tmp_path / "c", {"a.txt": prose("alpha")})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    con = sqlite3.connect(db)
    con.execute("ALTER TABLE documents DROP COLUMN fingerprint")
    con.execute("DELETE FROM meta WHERE key = 'chunker_config'")
    con.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    con.commit()
    con.close()
    summary = index_corpus(corpus, db, embedder=E, cleaner="generic")
    assert summary.files_indexed == 1
    with CorpusVaultStore(db, read_only=True) as st:
        assert st.get_meta("schema_version") == "2"


# --- 9: deleted files ----------------------------------------------------------


def test_prune_removes_deleted_files(tmp_path: Path):
    corpus = write_corpus(tmp_path / "c", {"o1.txt": prose("alpha"), "o2.txt": prose("beta")})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    (corpus / "o2.txt").unlink()

    kept = index_corpus(corpus, db, embedder=E, cleaner="generic")
    assert kept.documents_pruned == 0
    pruned = index_corpus(corpus, db, embedder=E, cleaner="generic", prune=True)
    assert pruned.documents_pruned == 1
    with CorpusVaultStore(db, read_only=True) as st:
        assert st.list_documents() == [("o1.txt", "o1.txt")]
        assert st.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 1
        assert st.conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0] == 1


def test_prune_with_limit_is_refused(tmp_path: Path):
    corpus = write_corpus(tmp_path / "c", {"o1.txt": prose("alpha")})
    with pytest.raises(ValueError, match="prune"):
        index_corpus(corpus, tmp_path / "v.db", embedder=E, limit=1, prune=True)


def test_prune_refuses_empty_scan_against_populated_vault(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c", {"keep1.txt": prose("alpha"), "keep2.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(ValueError, match="no files"):
        index_corpus(empty, db, embedder=E, cleaner="generic", prune=True)

    with CorpusVaultStore(db, read_only=True) as st:
        assert len(st.list_documents()) == 2


def test_prune_refuses_single_file_corpus(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c", {"a.txt": prose("alpha"), "b.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    with pytest.raises(ValueError, match="single-file"):
        index_corpus(corpus / "a.txt", db, embedder=E, cleaner="generic", prune=True)

    with CorpusVaultStore(db, read_only=True) as st:
        assert [d for d, _ in st.list_documents()] == ["a.txt", "b.txt"]


def test_prune_reports_each_deleted_doc_id(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c", {"o1.txt": prose("alpha"), "o2.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    (corpus / "o2.txt").unlink()

    messages: list[str] = []
    summary = index_corpus(
        corpus,
        db,
        embedder=E,
        cleaner="generic",
        prune=True,
        progress_cb=lambda _i, _total, msg: messages.append(msg),
    )

    assert summary.documents_pruned == 1
    assert any("pruned doc_id=o2.txt" in msg for msg in messages)


def test_prune_leaves_documents_without_recorded_root_untouched(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c", {"o1.txt": prose("alpha"), "o2.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    # Simulate a vault indexed before corpus-root tracking existed.
    con = sqlite3.connect(db)
    con.execute("UPDATE documents SET corpus_root = ''")
    con.commit()
    con.close()

    (corpus / "o2.txt").unlink()
    summary = index_corpus(corpus, db, embedder=E, cleaner="generic", prune=True)

    assert summary.documents_pruned == 0
    with CorpusVaultStore(db, read_only=True) as st:
        assert len(st.list_documents()) == 2


def test_reindex_adopts_corpus_root_for_unchanged_documents(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c", {"o1.txt": prose("alpha"), "o2.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    con = sqlite3.connect(db)
    con.execute("UPDATE documents SET corpus_root = ''")
    con.commit()
    con.close()

    summary = index_corpus(corpus, db, embedder=E, cleaner="generic")

    assert summary.files_skipped_unchanged == 2
    with CorpusVaultStore(db, read_only=True) as st:
        assert st.count_documents_without_corpus_root() == 0


def test_prune_preserves_documents_from_other_corpus_roots(tmp_path: Path):
    a = write_corpus(
        tmp_path / "corpusA", {"a1.txt": prose("apple"), "a2.txt": prose("apricot")}
    )
    b = write_corpus(
        tmp_path / "corpusB", {"b1.txt": prose("banana"), "b2.txt": prose("blueberry")}
    )
    db = tmp_path / "v.db"
    index_corpus(a, db, embedder=E, cleaner="generic")
    index_corpus(b, db, embedder=E, cleaner="generic")

    (a / "a2.txt").unlink()
    summary = index_corpus(a, db, embedder=E, cleaner="generic", prune=True)

    assert summary.documents_pruned == 1
    with CorpusVaultStore(db, read_only=True) as st:
        assert [d for d, _ in st.list_documents()] == ["a1.txt", "b1.txt", "b2.txt"]



# --- 9b: malformed encodings -------------------------------------------------


def test_malformed_utf16_file_is_contained_not_fatal(tmp_path: Path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "good.txt").write_text(prose("alpha") * 3, encoding="utf-8")
    # UTF-16 BOM followed by an odd number of bytes -> UnicodeDecodeError on decode.
    (corpus / "bad.txt").write_bytes(b"\xff\xfe" + b"a\x00b")

    db = tmp_path / "v.db"
    summary = index_corpus(corpus, db, embedder=E, cleaner="generic")

    assert summary.files_indexed == 1
    assert summary.files_failed == 1
    assert any("bad.txt" in err for err in summary.errors)
    with CorpusVaultStore(db, read_only=True) as st:
        assert [d for d, _ in st.list_documents()] == ["good.txt"]


def test_prune_is_skipped_when_decode_fails(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c", {"keep.txt": prose("alpha"), "gone.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    (corpus / "gone.txt").unlink()
    (corpus / "bad.txt").write_bytes(b"\xff\xfe" + b"a\x00b")

    summary = index_corpus(corpus, db, embedder=E, cleaner="generic", prune=True)

    assert summary.files_failed == 1
    assert summary.prune_skipped is True
    assert summary.documents_pruned == 0
    with CorpusVaultStore(db, read_only=True) as st:
        assert [d for d, _ in st.list_documents()] == ["gone.txt", "keep.txt"]


def test_corrupt_owner_file_does_not_abort_duplicate_resolution(tmp_path: Path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(prose("alpha"), encoding="utf-8")
    metadata = tmp_path / "meta.json"
    metadata.write_text(
        json.dumps({"a.txt": {"doc_id": "shared"}, "b.txt": {"doc_id": "shared"}}),
        encoding="utf-8",
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic", metadata_path=metadata)

    # The owner file becomes undecodable, then a newcomer claims the same doc_id.
    (corpus / "a.txt").write_bytes(b"\xff\xfe" + b"a\x00b")
    (corpus / "b.txt").write_text(prose("beta"), encoding="utf-8")

    summary = index_corpus(corpus, db, embedder=E, cleaner="generic", metadata_path=metadata)

    assert summary.files_failed == 1
    assert summary.files_indexed == 1
    with CorpusVaultStore(db, read_only=True) as st:
        assert st.list_documents() == [("shared", "b.txt")]


def test_corpus_root_assignment_respects_low_sqlite_variable_limit(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c", {"o1.txt": prose("alpha"), "o2.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    con = sqlite3.connect(db)
    con.execute("UPDATE documents SET corpus_root = ''")
    con.commit()
    con.close()

    with CorpusVaultStore(db) as st:
        # Some SQLite builds cap bind variables at 32k (or lower); the update must
        # split across statements instead of building one huge IN (...).
        st.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 100)
        ids = ["o1.txt", "o2.txt", *[f"missing-{i}" for i in range(500)]]
        assert st.assign_corpus_root(ids, str(corpus)) == 2
        assert st.count_documents_without_corpus_root() == 0


# --- 9c: per-file cleaner/chunker containment -------------------------------


class _FailingCleaner:
    name = "failing-cleaner"

    def __init__(self) -> None:
        self._inner = get_cleaner("generic")

    def clean(self, raw_text, *, source_path, rel_path, overrides=None):
        if "BOOM" in raw_text:
            raise ValueError("simulated cleaner failure")
        return self._inner.clean(
            raw_text, source_path=source_path, rel_path=rel_path, overrides=overrides
        )


class _FailingChunker:
    name = "failing-chunker"

    def __init__(self) -> None:
        self._inner = StructuredChunker()

    def config_dict(self) -> dict:
        return {"name": self.name}

    def chunk(self, text):
        if "BOOM" in text:
            raise ValueError("simulated chunker failure")
        return self._inner.chunk(text)


def test_cleaner_failure_is_contained_per_file(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c",
        {"boom.txt": "BOOM " + prose("beta"), "good.txt": prose("alpha") * 2},
    )
    summary = index_corpus(
        corpus, tmp_path / "v.db", embedder=E, cleaner=_FailingCleaner()
    )

    assert summary.files_indexed == 1
    assert summary.files_failed == 1
    assert any("boom.txt" in err for err in summary.errors)


def test_chunker_failure_is_contained_per_file(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c",
        {"boom.txt": "BOOM " + prose("beta"), "good.txt": prose("alpha") * 2},
    )
    summary = index_corpus(
        corpus, tmp_path / "v.db", embedder=E, cleaner="generic", chunker=_FailingChunker()
    )

    assert summary.files_indexed == 1
    assert summary.files_failed == 1
    assert any("boom.txt" in err for err in summary.errors)


# --- 9d: backup / WAL honesty ------------------------------------------------


def test_close_warns_when_checkpoint_is_blocked(tmp_path: Path, capsys):
    corpus = write_corpus(
        tmp_path / "c", {"o1.txt": prose("alpha"), "o2.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    store = CorpusVaultStore(db)
    store.assign_corpus_root(["o1.txt"], str(tmp_path / "elsewhere"))
    wal = Path(f"{db}-wal")
    assert wal.exists(), "writer should be in WAL mode with a live sidecar"

    # Another process holding a read transaction blocks a TRUNCATE checkpoint.
    reader = sqlite3.connect(db)
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM documents").fetchone()
    try:
        store.close()
        wal_after_close = wal.exists()  # still blocked by the reader at this point
    finally:
        reader.rollback()
        reader.close()

    joined = " ".join(store.close_warnings).lower()
    assert store.close_warnings, "a blocked checkpoint must not be silent"
    assert "wal" in joined and "checkpoint" in joined
    assert "warning:" in capsys.readouterr().err.lower()
    assert wal_after_close, "an unfinished checkpoint leaves the sidecar behind"


def test_clean_close_checkpoints_so_a_plain_copy_is_valid(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c", {"o1.txt": prose("alpha"), "o2.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    with CorpusVaultStore(db) as st:
        st.assign_corpus_root(["o1.txt"], str(tmp_path / "elsewhere"))
        assert st.close_warnings == []

    assert not Path(f"{db}-wal").exists(), "clean close must checkpoint and drop the WAL"
    copy = tmp_path / "copy.db"
    shutil.copyfile(db, copy)
    with CorpusVaultStore(copy, read_only=True) as st:
        assert len(st.list_documents()) == 2


def test_vacuum_into_backup_is_valid_while_writer_is_open(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c", {"o1.txt": prose("alpha"), "o2.txt": prose("beta")}
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    store = CorpusVaultStore(db)
    store.assign_corpus_root(["o1.txt"], str(tmp_path / "elsewhere"))
    assert Path(f"{db}-wal").exists()

    # The documented recipe: a SQLite backup, not a copy of the .db file alone.
    copy = tmp_path / "backup.db"
    other = sqlite3.connect(db)
    try:
        other.execute("VACUUM INTO ?", (str(copy),))
    finally:
        other.close()

    with CorpusVaultStore(copy, read_only=True) as st:
        assert len(st.list_documents()) == 2
        assert st.count_documents_without_corpus_root() == 0
    assert not Path(f"{copy}-wal").exists()

    store.close()
    assert store.close_warnings == []


def test_close_is_idempotent(tmp_path: Path):
    corpus = write_corpus(tmp_path / "c", {"o1.txt": prose("alpha")})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    store = CorpusVaultStore(db)
    store.close()
    store.close()  # a second close must be a no-op, not a crash
    assert store.close_warnings == []


# --- 10: unicode BM25 --------------------------------------------------------

@pytest.mark.parametrize("query", ["Gödel", "naïve", "σοφία"])
def test_bm25_unicode_query(tmp_path: Path, query: str):
    text = ("Gödel proved incompleteness. Naïve café. Ελληνική σοφία. " + SENT) * 3
    corpus = write_corpus(tmp_path / "c", {"u.txt": text})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    with CorpusVaultStore(db) as st:
        assert len(st.search(query, mode="bm25").results) == 1


# --- 11: heading detection ---------------------------------------------------


def test_sentence_starting_with_heading_keyword_is_kept():
    line = "Conclusion of the matter came when the witnesses finally testified under oath"
    assert not is_heading(line)
    chunks = StructuredChunker().chunk("\n\n".join([SENT * 3, line, SENT * 3]))
    assert any("witnesses" in c.text for c in chunks)
    assert all(c.section == "" for c in chunks)


def test_two_line_chapter_heading_becomes_section():
    chunks = StructuredChunker().chunk("CHAPTER I\nTHE BEGINNING\n\n" + SENT * 3)
    assert len(chunks) == 1
    assert "CHAPTER I" in chunks[0].section and "THE BEGINNING" in chunks[0].section
    assert chunks[0].text.startswith("The practitioner")


def test_chapter_heading_followed_by_prose_in_same_block():
    text = "CHAPTER II\n" + SENT * 3
    chunks = StructuredChunker().chunk(text)
    assert len(chunks) == 1
    assert chunks[0].section == "CHAPTER II"
    assert not chunks[0].text.startswith("CHAPTER")
    assert norm_ws(text[chunks[0].char_start : chunks[0].char_end]) == norm_ws(chunks[0].text)


# --- 12: eval loader validation --------------------------------------------------


@pytest.mark.parametrize(
    "items, message",
    [
        ([{"id": "x", "query": "q", "expected_doc_ids": "pg10000"}], "list"),
        ([{"id": "x", "expected_doc_ids": ["pg1"]}], "query"),
        ([{"id": "x", "query": "q", "expected_doc_ids": ["a"]},
          {"id": "x", "query": "r", "expected_doc_ids": ["b"]}], "duplicate"),
        ([{"id": "x", "query": "q", "kind": "positive"}], "expected"),
    ],
)
def test_eval_loader_rejects_malformed_queries(tmp_path: Path, items, message):
    path = tmp_path / "q.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_eval_queries(path)


# --- 14 / P: query vector validation ------------------------------------------------


@pytest.mark.parametrize(
    "vec",
    [np.zeros(64, dtype=np.float32), np.ones(32, dtype=np.float32),
     np.full(64, np.nan, dtype=np.float32)],
    ids=["zero", "wrong-dims", "nan"],
)
def test_bad_query_vectors_raise_value_error(outlier_db: Path, vec):
    with CorpusVaultStore(outlier_db) as st:
        with pytest.raises(ValueError, match="query_vector"):
            st.search("x", query_vector=vec, mode="vector")


# --- E: schema initialisation ------------------------------------------------------


def test_initialize_rejects_nonpositive_dimensions(tmp_path: Path):
    with CorpusVaultStore(tmp_path / "e.db") as st:
        with pytest.raises(ValueError, match="dimensions"):
            st.initialize(embedding_model="m", dimensions=0)


def test_failed_initialize_rolls_back_completely(tmp_path: Path):
    db = tmp_path / "e.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE chunks_fts_config (k PRIMARY KEY, v)")  # collides with FTS5 shadow table
    con.commit()
    con.close()
    with CorpusVaultStore(db) as st:
        with pytest.raises(sqlite3.Error):
            st.initialize(embedding_model="m", dimensions=8)
    con = sqlite3.connect(db)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert names == {"chunks_fts_config"}


# --- D: read-only commands ---------------------------------------------------------


def test_read_commands_do_not_create_database(tmp_path: Path, capsys):
    missing = tmp_path / "typo_dir" / "nope.db"
    assert cli.main(["stats", "--db", str(missing)]) == 2
    assert "error" in capsys.readouterr().err.lower()
    assert not missing.parent.exists()
    with pytest.raises(FileNotFoundError):
        CorpusVaultStore(missing, read_only=True)


def test_read_only_open_rejects_non_corpusvault_db(tmp_path: Path):
    db = tmp_path / "other.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE something (x)")
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="CorpusVault"):
        CorpusVaultStore(db, read_only=True)


def test_search_cli_rejects_model_override_mismatch(outlier_db: Path, capsys):
    rc = cli.main(["search", "--db", str(outlier_db), "--model", "some/other-model", "q"])
    assert rc == 2
    assert "model" in capsys.readouterr().err


# --- R: encodings ------------------------------------------------------------------


def test_cp1252_file_is_decoded_as_cp1252(tmp_path: Path):
    body = ("\u201cSmart quotes\u201d and an em dash \u2014 here. " + SENT * 3).encode("cp1252")
    corpus = write_corpus(tmp_path / "c", {"r.txt": body})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    text = chunk_rows(db)[0]["text"]
    assert text.startswith("\u201cSmart quotes\u201d")
    with CorpusVaultStore(db, read_only=True) as st:
        meta = json.loads(st.conn.execute("SELECT metadata_json FROM documents").fetchone()[0])
    assert meta["encoding"] == "cp1252"


def test_utf16_bom_file_is_decoded_cleanly(tmp_path: Path):
    body = ("UTF-16 legal deposition transcript. " + SENT * 3).encode("utf-16")
    corpus = write_corpus(tmp_path / "c", {"u16.txt": body})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    text = chunk_rows(db)[0]["text"]
    assert text.startswith("UTF-16 legal deposition transcript.")
    assert "\x00" not in text


def test_rejected_toc_does_not_leak_overlap_into_next_chunk():
    toc = "\n".join(
        [
            "Chapter I .................... 12.",
            "Chapter II ................... 34.",
            "Chapter III .................. 56.",
            "Chapter IV ................... 78.",
            "Chapter V .................... 99.",
            "Chapter VI ................... 110.",
            "Chapter VII .................. 125.",
            "Chapter VIII ................. 140.",
        ]
    )
    text = toc + "\n\n" + (SENT * 5)
    chunks = StructuredChunker(target_chars=250).chunk(text)
    assert chunks
    assert "Chapter VIII" not in chunks[0].text
    assert "......" not in chunks[0].text


def test_author_filter_escapes_sql_like_wildcards(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c",
        {
            "a.txt": prose("alpha"),
            "b.txt": prose("beta"),
        },
    )
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "a.txt": {"author": "100% Genuine_Author"},
                "b.txt": {"author": "1000 GenuineXAuthor"},
            }
        ),
        encoding="utf-8",
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic", metadata_path=meta)
    with CorpusVaultStore(db) as st:
        bm25_res = st.search("practitioner", mode="bm25", author="100% Genuine_Author")
        vec_res = st.search(
            "practitioner",
            query_vector=E.embed_query("practitioner"),
            mode="vector",
            author="100% Genuine_Author",
        )
    assert [r.doc_id for r in bm25_res.results] == ["a.txt"]
    assert [r.doc_id for r in vec_res.results] == ["a.txt"]


def test_upsert_replaces_chunks_without_fts_or_vec_orphans(tmp_path: Path):
    corpus = write_corpus(tmp_path / "c", {"doc.txt": "\n\n".join(prose(f"p{i}") for i in range(6))})
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic", chunker=StructuredChunker(target_chars=400))
    # Shrink file to 1 chunk and re-index
    (corpus / "doc.txt").write_text(prose("updated"), encoding="utf-8")
    index_corpus(corpus, db, embedder=E, cleaner="generic", chunker=StructuredChunker(target_chars=400))
    with CorpusVaultStore(db) as st:
        c_cnt = st.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        f_cnt = st.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        v_cnt = st.conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0]
        assert c_cnt == f_cnt == v_cnt == 1
        assert st.search("p0", mode="bm25").results == []
        assert len(st.search("updated", mode="bm25").results) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_chars": 0},
        {"max_chars": 100, "target_chars": 200},
        {"min_chars": -1},
        {"min_words": -1},
        {"overlap_sentences": -1},
    ],
)
def test_structured_chunker_validates_parameters(kwargs):
    with pytest.raises(ValueError):
        StructuredChunker(**kwargs)


@pytest.mark.parametrize(
    "hostile_query",
    [
        "",
        "   ... --- !!! ???   ",
        '"unclosed quote * NEAR/3 (foo OR NOT bar) ^5 col:val',
        "AND OR NOT NEAR",
        "practitioner) OR (title:secret*",
    ],
)
def test_fts_sanitizer_handles_hostile_syntax(outlier_db: Path, hostile_query: str):
    with CorpusVaultStore(outlier_db, read_only=True) as st:
        resp = st.search(hostile_query, mode="bm25")
    assert isinstance(resp.results, list)


def test_cli_bm25_mode_never_instantiates_fast_embedder(outlier_db: Path, monkeypatch, capsys):
    def _boom(*_args, **_kwargs):
        raise AssertionError("FastEmbedder should not be constructed in bm25 mode")

    monkeypatch.setattr(cli, "FastEmbedder", _boom)
    rc = cli.main(["search", "--db", str(outlier_db), "--mode", "bm25", "--json", "practitioner"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "bm25"
    assert len(payload["results"]) >= 1


def test_auto_cleaner_does_not_misclassify_generic_doc_mentioning_gutenberg(tmp_path: Path):
    from corpusvault.cleaner import AutoCleaner

    raw = (
        "LEGAL MEMORANDUM\n\n"
        "Unlike public-domain archives such as Project Gutenberg, these discovery exhibits "
        "contain privileged corporate correspondence."
    )
    doc = AutoCleaner().clean(raw, source_path=Path("memo.txt"), rel_path="legal/memo.txt")
    assert doc.doc_id == "legal/memo.txt"
    assert "privileged corporate correspondence" in doc.text


# --- Phase 2.1: configurable FTS5 tokenizers ---------------------------------


def test_fts_tokenizer_persists_in_meta_and_rejects_mismatch_on_reindex(
    tmp_path: Path, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "FastEmbedder", lambda **_kw: E)
    corpus = write_corpus(tmp_path / "c", {"doc.txt": prose("alpha")})
    db = tmp_path / "tok.db"

    rc1 = cli.main(
        [
            "index",
            "--corpus",
            str(corpus),
            "--db",
            str(db),
            "--fts-tokenizer",
            "unicode61",
            "--quiet",
        ]
    )
    assert rc1 == 0
    capsys.readouterr()

    with CorpusVaultStore(db, read_only=True) as st:
        assert st.get_meta("fts_tokenizer") == "unicode61"
        assert st.stats()["fts_tokenizer"] == "unicode61"

    # Re-running with matching tokenizer skips unchanged cleanly.
    rc2 = cli.main(
        [
            "index",
            "--corpus",
            str(corpus),
            "--db",
            str(db),
            "--fts-tokenizer",
            "unicode61",
            "--quiet",
        ]
    )
    assert rc2 == 0
    assert json.loads(capsys.readouterr().out)["files_skipped_unchanged"] == 1

    # Re-running with different --fts-tokenizer fails with exit code 2.
    rc_mismatch = cli.main(
        [
            "index",
            "--corpus",
            str(corpus),
            "--db",
            str(db),
            "--fts-tokenizer",
            "trigram",
            "--quiet",
        ]
    )
    assert rc_mismatch == 2
    assert "fts_tokenizer" in capsys.readouterr().err


def test_trigram_tokenizer_supports_substring_and_identifier_search(tmp_path: Path):
    corpus = write_corpus(
        tmp_path / "c",
        {
            "k8s.txt": (
                "Configure HorizontalPodAutoscaler thresholds alongside max_cosine_distance "
                "and model revision bge-small-en-v1.5 to prevent ERR_42 timeouts in production."
            ),
            "other.txt": (
                "Long distance runners measure cadence across marathon training blocks "
                "without touching cluster autoscaling settings."
            ),
        },
    )
    db = tmp_path / "trigram.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic", fts_tokenizer="trigram")

    with CorpusVaultStore(db, read_only=True) as st:
        assert st.get_meta("fts_tokenizer") == "trigram"
        for sub_q in ("PodAutoscaler", "cosine_distance", "v1.5", "ERR_42"):
            hits = st.search(sub_q, mode="bm25").results
            assert [r.doc_id for r in hits] == ["k8s.txt"], f"failed query {sub_q!r}"


def test_non_porter_and_quoted_queries_preserve_stopword_homographs(tmp_path: Path):
    from corpusvault.store import _safe_fts_query

    corpus = write_corpus(
        tmp_path / "fr",
        {
            "gold.txt": (
                "Les alchimistes médiévaux étudiaient la transmutation du plomb en or pur "
                "et notaient chaque réaction dans un registre secret."
            ),
            "lead.txt": (
                "Les artisans médiévaux travaillaient le plomb massif pour les vitraux "
                "des cathédrales gothiques."
            ),
        },
    )
    db = tmp_path / "fr.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic", fts_tokenizer="unicode61")

    with CorpusVaultStore(db, read_only=True) as st:
        # "or" means gold in French; unicode61 must NOT strip it as an English stopword!
        hits = st.search("plomb or", mode="bm25").results
        assert hits[0].doc_id == "gold.txt"

        de_la_hits = st.search("de la transmutation", mode="bm25").results
        assert [r.doc_id for r in de_la_hits] == ["gold.txt"]

    # Direct query builder checks for porter vs unicode61 vs quoted tokens in porter mode.
    q_uni = _safe_fts_query("transmutation en or", fts_tokenizer="unicode61")
    assert '"or"' in q_uni

    q_porter_unquoted = _safe_fts_query("configure settings in YAML", fts_tokenizer="porter")
    assert '"in"' not in q_porter_unquoted.lower()

    q_porter_quoted = _safe_fts_query('search "in" operator semantics', fts_tokenizer="porter")
    assert '"in"' in q_porter_quoted.lower()
