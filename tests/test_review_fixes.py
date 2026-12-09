"""Regression tests for defects found in the 2026-12-03 multi-axis code review."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from corpusvault import cleaner as cleaner_mod
from corpusvault.chunker import StructuredChunker
from corpusvault.cleaner import AutoCleaner
from corpusvault.embedder import HashEmbedder
from corpusvault.pipeline import index_corpus
from corpusvault.store import CorpusVaultStore
from _helpers import norm_ws

E = HashEmbedder(dimensions=64)
SENT = (
    "The practitioner studies the old texts carefully and records every "
    "observation in a notebook. "
)


# --- Slice 1: cleaner & chunker ------------------------------------------------


def test_utf8_bom_records_utf8_sig_encoding_matching_offsets(tmp_path: Path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    raw_str = "\ufeffFirst paragraph of privileged memorandum.\r\n\r\n" + (SENT * 4).replace(
        "\n", "\r\n"
    )
    raw_bytes = raw_str.encode("utf-8")
    assert raw_bytes.startswith(b"\xef\xbb\xbf")
    (corpus / "bom.txt").write_bytes(raw_bytes)

    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    with CorpusVaultStore(db, read_only=True) as st:
        doc_row = st.conn.execute("SELECT metadata_json FROM documents").fetchone()
        meta = json.loads(doc_row["metadata_json"])
        assert meta["encoding"] == "utf-8-sig"
        decoded_via_meta = raw_bytes.decode(meta["encoding"])
        chunk_rows = st.conn.execute("SELECT text, char_start, char_end FROM chunks").fetchall()
        assert chunk_rows
        for r in chunk_rows:
            assert norm_ws(decoded_via_meta[r["char_start"] : r["char_end"]]) == norm_ws(r["text"])


def test_etext_headers_and_footers_are_stripped_and_mid_sentence_mention_ignored():
    etext = """The Project Gutenberg eText of Classic Tract

Title: Classic Tract
Author: Jane Roe
Language: English
Release Date: May, 1998 [eText #1492]

*** START OF THIS PROJECT GUTENBERG ETEXT CLASSIC TRACT ***

Substantive historical prose goes right here in the body of the tract.

*** END OF THIS PROJECT GUTENBERG ETEXT CLASSIC TRACT ***
Full Project Gutenberg small print license boilerplate at the bottom.
"""
    doc = AutoCleaner().clean(etext, source_path=Path("pg1492.txt"), rel_path="pg1492.txt")
    assert doc.doc_id == "pg1492"
    assert doc.title == "Classic Tract"
    assert doc.author == "Jane Roe"
    assert "START OF THIS PROJECT GUTENBERG" not in doc.text
    assert "license boilerplate" not in doc.text
    assert doc.text.startswith("Substantive historical prose")

    legal_note = (
        "CONFIDENTIAL DISCOVERY EXHIBIT\n\n"
        "Unlike a Project Gutenberg eBook, this agreement binds all corporate subsidiaries."
    )
    generic_doc = AutoCleaner().clean(
        legal_note, source_path=Path("exhibit.txt"), rel_path="exhibits/exhibit.txt"
    )
    assert generic_doc.doc_id == "exhibits/exhibit.txt"


def test_unused_normalize_newlines_helper_removed():
    assert not hasattr(cleaner_mod, "normalize_newlines")


def test_toc_lines_do_not_corrupt_section_or_poison_following_prose():
    three_line_toc = (
        "Chapter I ........ 1\n"
        "Chapter II ....... 15\n"
        "Chapter III ...... 30\n\n"
        + (SENT * 4)
    )
    chunks = StructuredChunker().chunk(three_line_toc)
    assert len(chunks) == 1
    assert chunks[0].section == ""
    assert "Chapter III" not in chunks[0].text
    assert "......" not in chunks[0].text

    eight_line_toc = (
        "\n".join(f"Chapter {i} .................... {i * 12}." for i in range(1, 9))
        + "\n\n"
        + (SENT * 5)
    )
    default_chunks = StructuredChunker().chunk(eight_line_toc)
    assert len(default_chunks) == 1
    assert "Chapter 1" not in default_chunks[0].text
    assert "practitioner" in default_chunks[0].text


def test_structured_chunker_drops_overlap_when_combined_exceeds_max_chars():
    # Paragraph 1 has 3 sentences totaling ~270 chars; tail sentence is ~92 chars.
    p1 = SENT * 3
    # Paragraph 2 is single sentence ~450 chars (> target_chars=400, <= max_chars=500).
    p2 = ("The archivist verifies provenance across the folio pages " * 8).strip() + "."
    assert 400 < len(p2) <= 500

    chunker = StructuredChunker(
        target_chars=400, max_chars=500, overlap_sentences=1, min_chars=80, min_words=10
    )
    chunks = chunker.chunk(p1 + "\n\n" + p2)
    assert len(chunks) == 2
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[1].text == p2


# --- Slice 2: store schema, portability, validation, & query performance -----


def test_unsupported_schema_version_rejected_and_not_downgraded(tmp_path: Path):
    import pytest

    db = tmp_path / "future.db"
    with CorpusVaultStore(db) as st:
        st.initialize(embedding_model="m", dimensions=8)
        st.conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")

    with pytest.raises(ValueError, match="schema_version"):
        CorpusVaultStore(db, read_only=True)

    with CorpusVaultStore(db) as st:
        with pytest.raises(ValueError, match="schema_version"):
            st.initialize(embedding_model="m", dimensions=8)

    con = sqlite3.connect(db)
    ver = con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0]
    con.close()
    assert ver == "99"


def test_mixed_cleaner_or_chunker_config_in_existing_db_rejected(tmp_path: Path):
    import pytest

    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")
    db = tmp_path / "v.db"

    index_corpus(
        corpus,
        db,
        embedder=E,
        cleaner="generic",
        chunker=StructuredChunker(target_chars=1400),
    )

    with pytest.raises(ValueError, match="cleaner"):
        index_corpus(corpus, db, embedder=E, cleaner="gutenberg", chunker="structured")

    with pytest.raises(ValueError, match="chunker_config"):
        index_corpus(
            corpus,
            db,
            embedder=E,
            cleaner="generic",
            chunker=StructuredChunker(target_chars=500),
        )


def test_doc_id_override_replaces_existing_source_path_without_ghost_duplicate(tmp_path: Path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "note.txt").write_text(SENT * 4, encoding="utf-8")
    db = tmp_path / "v.db"

    index_corpus(corpus, db, embedder=E, cleaner="generic")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"note.txt": {"doc_id": "case-99"}}), encoding="utf-8")
    index_corpus(corpus, db, embedder=E, cleaner="generic", metadata_path=meta)

    with CorpusVaultStore(db, read_only=True) as st:
        assert st.list_documents() == [("case-99", "note.txt")]
        c_cnt = st.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        f_cnt = st.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        v_cnt = st.conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0]
        assert c_cnt == f_cnt == v_cnt == 1
        indexes = {
            r[0]
            for r in st.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert "idx_documents_author" not in indexes
        assert "idx_documents_source_path" in indexes


def test_db_is_single_file_portable_in_read_only_directory(tmp_path: Path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    assert not Path(f"{db}-wal").exists()
    assert not Path(f"{db}-shm").exists()

    ro_dir = tmp_path / "ro_clean"
    ro_dir.mkdir()
    ro_db = ro_dir / "v.db"
    ro_db.write_bytes(db.read_bytes())

    # Also test a legacy WAL-header DB copied without sidecars to a read-only mount.
    wal_src = tmp_path / "wal_src.db"
    wal_src.write_bytes(db.read_bytes())
    con = sqlite3.connect(wal_src)
    con.execute("PRAGMA journal_mode=WAL")
    con.close()
    ro_wal_dir = tmp_path / "ro_wal"
    ro_wal_dir.mkdir()
    ro_wal_db = ro_wal_dir / "wal.db"
    ro_wal_db.write_bytes(wal_src.read_bytes())

    try:
        ro_db.chmod(0o444)
        ro_dir.chmod(0o555)
        ro_wal_db.chmod(0o444)
        ro_wal_dir.chmod(0o555)

        with CorpusVaultStore(ro_db, read_only=True) as st:
            assert st.stats()["documents"] == 1
            assert len(st.search("practitioner", mode="bm25").results) == 1

        with CorpusVaultStore(ro_wal_db, read_only=True) as st_wal:
            assert st_wal.stats()["documents"] == 1
    finally:
        ro_dir.chmod(0o755)
        ro_db.chmod(0o644)
        ro_wal_dir.chmod(0o755)
        ro_wal_db.chmod(0o644)


def test_invalid_max_cosine_distance_raises_value_error(tmp_path: Path):
    import pytest

    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")
    qv = E.embed_query("practitioner")

    with CorpusVaultStore(db, read_only=True) as st:
        for bad in (float("nan"), float("inf"), -0.01, True):
            with pytest.raises(ValueError, match="max_cosine_distance"):
                st.search("practitioner", query_vector=qv, mode="hybrid", max_cosine_distance=bad)  # type: ignore[arg-type]


def test_safe_fts_query_strips_stopwords_with_fallback(tmp_path: Path):
    from corpusvault.store import _safe_fts_query

    q = _safe_fts_query("configure Kubernetes HorizontalPodAutoscaler in YAML")
    assert '"in"' not in q.lower()
    assert '"Kubernetes"' in q

    # All-stopword query still produces a valid fallback query rather than empty string.
    all_stop = _safe_fts_query("to be or in the")
    assert all_stop != ""


# --- Slice 3: pipeline retention, incremental skip, & embedder cache ---------


def test_redacted_or_emptied_file_evicts_stale_chunks_from_index(tmp_path: Path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "secret.txt").write_text(
        ("Privileged acquisition target Project Chimera board valuation details. ") * 4,
        encoding="utf-8",
    )
    (corpus / "pg_secret.txt").write_text(
        "The Project Gutenberg eBook of Secret Folio\n\n"
        "Title: Secret Folio\nAuthor: Counsel\nLanguage: English\n"
        "Release date: May 1, 2001 [eBook #9001]\n\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK SECRET FOLIO ***\n\n"
        + ("Confidential settlement terms for Project Kraken litigation archive. ") * 4
        + "\n\n*** END OF THE PROJECT GUTENBERG EBOOK SECRET FOLIO ***\n",
        encoding="utf-8",
    )
    db = tmp_path / "v.db"
    first = index_corpus(corpus, db, embedder=E, cleaner="auto")
    assert first.files_indexed == 2

    # Empty one file and redact the Gutenberg file (dropping its PG header too).
    (corpus / "secret.txt").write_text("", encoding="utf-8")
    (corpus / "pg_secret.txt").write_text("REDACTED", encoding="utf-8")

    second = index_corpus(corpus, db, embedder=E, cleaner="auto", prune=False)
    assert second.files_skipped_empty == 2

    with CorpusVaultStore(db, read_only=True) as st:
        assert st.list_documents() == []
        assert st.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert st.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 0
        assert st.conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0] == 0
        assert st.search("Chimera", mode="bm25").results == []
        assert st.search("Kraken", mode="bm25").results == []


def test_incremental_reindex_skips_cleaning_unchanged_files(tmp_path: Path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "doc.txt").write_text(SENT * 5, encoding="utf-8")
    db = tmp_path / "v.db"

    cleaner = AutoCleaner()
    first = index_corpus(corpus, db, embedder=E, cleaner=cleaner)
    assert first.files_indexed == 1

    class FailIfCleaned:
        name = "auto"

        def clean(self, *args, **kwargs):
            raise AssertionError("cleaner.clean should not be invoked for unchanged files")

    second = index_corpus(corpus, db, embedder=E, cleaner=FailIfCleaned())  # type: ignore[arg-type]
    assert second.files_indexed == 0
    assert second.files_skipped_unchanged == 1


def test_prune_aborts_when_file_read_or_walk_fails(tmp_path: Path):
    import os
    import pytest

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod 000 does not block root")

    corpus = tmp_path / "c"
    (corpus / "sub").mkdir(parents=True)
    (corpus / "keep.txt").write_text(SENT * 4, encoding="utf-8")
    (corpus / "deleted.txt").write_text(SENT * 4, encoding="utf-8")
    (corpus / "sub" / "locked.txt").write_text(SENT * 4, encoding="utf-8")
    db = tmp_path / "v.db"

    index_corpus(corpus, db, embedder=E, cleaner="generic")
    (corpus / "deleted.txt").unlink()

    # 1. Unreadable file -> files_failed > 0 -> must NOT prune deleted.txt!
    locked_file = corpus / "sub" / "locked.txt"
    locked_file.chmod(0o000)
    try:
        res_file_err = index_corpus(corpus, db, embedder=E, cleaner="generic", prune=True)
        assert res_file_err.files_failed == 1
        assert res_file_err.documents_pruned == 0
        with CorpusVaultStore(db, read_only=True) as st:
            assert len(st.list_documents()) == 3
    finally:
        locked_file.chmod(0o644)

    # 2. Unreadable directory -> walk_errors non-empty -> must NOT prune sub/locked.txt or deleted.txt!
    sub_dir = corpus / "sub"
    sub_dir.chmod(0o000)
    try:
        res_walk_err = index_corpus(corpus, db, embedder=E, cleaner="generic", prune=True)
        assert len(res_walk_err.errors) >= 1
        assert res_walk_err.documents_pruned == 0
        with CorpusVaultStore(db, read_only=True) as st:
            assert len(st.list_documents()) == 3
    finally:
        sub_dir.chmod(0o755)


def test_fast_embedder_defaults_to_user_xdg_cache_not_tmp(tmp_path: Path, monkeypatch):
    import sys
    import types
    import numpy as np
    import pytest
    from corpusvault.embedder import FastEmbedder

    captured: dict[str, object] = {}

    class FakeTextEmbedding:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def embed(self, texts, **_kwargs):
            for _ in texts:
                yield np.ones(8, dtype=np.float32)

    fake_mod = types.ModuleType("fastembed")
    fake_mod.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)
    monkeypatch.delenv("CORPUSVAULT_CACHE_DIR", raising=False)
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

    emb = FastEmbedder()
    assert emb.dimensions == 8
    assert captured["cache_dir"] == str(tmp_path / "xdg" / "corpusvault" / "fastembed")

    with pytest.raises(ValueError, match="threads"):
        FastEmbedder(threads=0)


# --- Slice 4: eval threshold coupling & CLI error/exit contracts --------------


def test_evaluate_store_enforces_threshold_on_positive_and_negative_queries(tmp_path: Path):
    from corpusvault.eval import EvalQuery, evaluate_store

    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(
        (
            "Sigil craft condenses a written statement of intent into a stylized monogram "
            "by removing duplicate letters and rearranging strokes into an unfamiliar glyph. "
        )
        * 3,
        encoding="utf-8",
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    queries = [
        EvalQuery(
            id="pos1",
            query="sigil craft gnosis monogram glyph",
            kind="positive",
            expected_doc_ids=("a.txt",),
        ),
        EvalQuery(
            id="neg1",
            query="kubernetes pod autoscaler helm chart",
            kind="negative",
        ),
    ]

    with CorpusVaultStore(db, read_only=True) as st:
        # At an overly strict threshold (0.20), positive query (~0.65 dist) is rejected by
        # store.search(max_cosine_distance=0.20), so Hit@K must be 0.0 (not 1.0!).
        strict_rep = evaluate_store(
            st,
            embedder=E,
            queries=queries,
            mode="hybrid",
            top_k=2,
            min_negative_cosine_distance=0.20,
        )
        assert strict_rep.positive_hit_rate == 0.0
        assert strict_rep.mrr == 0.0
        assert strict_rep.negative_rejection_rate == 1.0
        assert strict_rep.mean_positive_best_distance is not None

        # In bm25 mode, embedder=None is accepted without constructing a dummy embedder.
        bm25_rep = evaluate_store(st, embedder=None, queries=queries, mode="bm25", top_k=2)
        assert bm25_rep.positive_hit_rate == 1.0
        assert bm25_rep.negative_rejection_rate == 1.0


def test_evaluate_store_boundary_equality_matches_store_search(tmp_path: Path):
    from corpusvault.eval import EvalQuery, evaluate_store

    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    neg_q = "kubernetes helm chart"
    with CorpusVaultStore(db, read_only=True) as st:
        probe = st.search(neg_q, query_vector=E.embed_query(neg_q), mode="vector", top_k=1)
        exact_dist = probe.best_cosine_distance
        assert exact_dist is not None

        # store.search accepts best_cosine_distance == max_cosine_distance (only > rejects),
        # so evaluate_store must NOT mark exact equality as rejected.
        rep = evaluate_store(
            st,
            embedder=E,
            queries=[EvalQuery(id="n", query=neg_q, kind="negative")],
            mode="vector",
            top_k=1,
            min_negative_cosine_distance=exact_dist,
        )
        assert rep.negative_rejection_rate == 0.0


def test_cli_handles_os_and_decode_errors_and_nonzero_index_failures(
    tmp_path: Path, monkeypatch, capsys
):
    import os
    import pytest
    from corpusvault import cli

    # 1. Passing a directory as --queries raises IsADirectoryError (OSError subclass) -> exit 2, no traceback.
    db = tmp_path / "v.db"
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    rc_dir = cli.main(["eval", "--db", str(db), "--queries", str(corpus), "--modes", "bm25"])
    assert rc_dir == 2
    assert "corpusvault error:" in capsys.readouterr().err

    # 2. Invalid UTF-8 in --queries JSON -> exit 2, no traceback.
    bad_json = tmp_path / "bad.json"
    bad_json.write_bytes(b"\xff\xfe\x00\x80invalid")
    rc_utf = cli.main(["eval", "--db", str(db), "--queries", str(bad_json), "--modes", "bm25"])
    assert rc_utf == 2
    assert "corpusvault error:" in capsys.readouterr().err

    # 3. `corpusvault index` returns exit code 1 when file reads fail.
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod 000 does not block root")

    monkeypatch.setattr(cli, "FastEmbedder", lambda **_kw: E)
    unreadable = corpus / "unreadable.txt"
    unreadable.write_text(SENT * 4, encoding="utf-8")
    unreadable.chmod(0o000)
    try:
        rc_idx = cli.main(["index", "--corpus", str(corpus), "--db", str(tmp_path / "idx.db"), "--quiet"])
        out = json.loads(capsys.readouterr().out)
        assert rc_idx == 1
        assert out["files_failed"] == 1
    finally:
        unreadable.chmod(0o644)


def test_author_filter_exact_fallback_scans_documents_first(tmp_path: Path):
    import numpy as np

    corpus = tmp_path / "c"
    corpus.mkdir()
    for i in range(30):
        (corpus / f"other_{i:02d}.txt").write_text(SENT * 4, encoding="utf-8")
    (corpus / "target.txt").write_text(
        ("Rare treatise on astrolabe calibration and celestial navigation. ") * 4,
        encoding="utf-8",
    )
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps({"target.txt": {"author": "Hypatia of Alexandria"}}),
        encoding="utf-8",
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic", metadata_path=meta)

    with CorpusVaultStore(db, read_only=True) as st:
        plan_rows = st.conn.execute(
            r"""
            EXPLAIN QUERY PLAN
            SELECT c.id, vec_distance_cosine(v.embedding, ?) AS cosine_distance
            FROM documents d
            CROSS JOIN chunks c ON c.document_id = d.id
            CROSS JOIN chunks_vec v ON v.chunk_id = c.id
            WHERE d.author LIKE ? ESCAPE '\'
            ORDER BY cosine_distance ASC
            LIMIT 5
            """,
            [bytes(64 * 4), "%Hypatia%"],
        ).fetchall()
        details = [str(r[-1]) for r in plan_rows]
        assert details[0].startswith("SCAN d")
        assert not details[0].startswith("SCAN v")

        qv = np.ones(64, dtype=np.float32)
        resp = st.search("practitioner", query_vector=qv, mode="vector", author="Hypatia")
        assert [r.doc_id for r in resp.results] == ["target.txt"]


# --- 2026-12-08 pre-release review fixes --------------------------------------


def test_renamed_doc_id_files_update_source_path_and_dead_helper_is_removed(tmp_path: Path):
    assert not hasattr(CorpusVaultStore, "has_unchanged_document")

    corpus = tmp_path / "c"
    corpus.mkdir()
    md_note = (
        "---\ndoc_id: ops-raft\ntitle: Raft Consensus\n---\n\n"
        + ("Leader election uses randomized quorum timeouts across cluster nodes. " * 4)
    )
    pg_note = (
        "The Project Gutenberg eBook of Folio\n\n"
        "Title: Folio\nAuthor: Someone\nLanguage: English\n"
        "Release date: May 1, 2001 [eBook #4242]\n\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK FOLIO ***\n\n"
        + ("Archival provenance offsets survive file moves across directories. " * 4)
        + "\n\n*** END OF THE PROJECT GUTENBERG EBOOK FOLIO ***\n"
    )
    (corpus / "old_raft.md").write_text(md_note, encoding="utf-8")
    (corpus / "old_pg.txt").write_text(pg_note, encoding="utf-8")

    db = tmp_path / "v.db"
    first = index_corpus(corpus, db, embedder=E)
    assert first.files_indexed == 2

    # Move both files to new paths without changing their bytes or stable doc_ids.
    moved_dir = corpus / "archive"
    moved_dir.mkdir()
    (corpus / "old_raft.md").rename(moved_dir / "new_raft.md")
    (corpus / "old_pg.txt").rename(moved_dir / "new_pg.txt")

    second = index_corpus(corpus, db, embedder=E, prune=True)
    assert second.documents_pruned == 0
    with CorpusVaultStore(db, read_only=True) as st:
        assert st.list_documents() == [
            ("ops-raft", "archive/new_raft.md"),
            ("pg4242", "archive/new_pg.txt"),
        ]
        hit = st.search("quorum timeouts", mode="bm25").results[0]
        assert hit.source_path == "archive/new_raft.md"
        ctx = st.get_chunk_context(doc_id="pg4242", chunk_index=0)
        assert ctx.source_path == "archive/new_pg.txt"

    # Subsequent incremental run hits the fast source_path skip without cleaning.
    class FailIfCleaned:
        name = "auto"

        def clean(self, *_args, **_kwargs):
            raise AssertionError("cleaner.clean should not run once new source_path is stored")

    third = index_corpus(corpus, db, embedder=E, cleaner=FailIfCleaned())  # type: ignore[arg-type]
    assert third.files_indexed == 0
    assert third.files_skipped_unchanged == 2


def test_evaluate_store_scores_short_notes_without_sentence_periods_as_hits(tmp_path: Path):
    from corpusvault.eval import EvalQuery, evaluate_store, generate_starter_eval_suite

    corpus = tmp_path / "notes"
    corpus.mkdir()
    (corpus / "port.md").write_text(
        "# Telemetry\n\nPrometheus telemetry exporter binds exclusively to loopback port 9100\n",
        encoding="utf-8",
    )
    (corpus / "freeze.txt").write_text(
        "Deploy freeze: rotate staging database signing keys before Friday midnight\n",
        encoding="utf-8",
    )

    db = tmp_path / "short_eval.db"
    summary = index_corpus(corpus, db, embedder=E)
    assert summary.files_indexed == 2

    with CorpusVaultStore(db, read_only=True) as st:
        starter = generate_starter_eval_suite(st, count=2, negative_count=2)
        assert len([q for q in starter["queries"] if q["kind"] == "positive"]) == 2

        report = evaluate_store(
            st,
            embedder=None,
            queries=[
                EvalQuery(
                    id="q_port",
                    query="Prometheus exporter loopback port 9100",
                    kind="positive",
                    expected_doc_ids=("port.md",),
                ),
                EvalQuery(
                    id="q_freeze",
                    query="rotate staging database signing keys Friday",
                    kind="positive",
                    expected_doc_ids=("freeze.txt",),
                ),
            ],
            mode="bm25",
            top_k=2,
        )
    assert report.positive_hit_rate == 1.0
    assert report.mrr == 1.0
    assert report.substantive_passage_rate == 1.0


def test_rw_store_search_enforces_schema_model_and_py311_view_trigger_guards(
    tmp_path: Path, monkeypatch
):
    import pytest

    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")

    # 1. Unsupported schema_version is rejected by search() even when read_only=False.
    future_db = tmp_path / "future_rw.db"
    index_corpus(corpus, future_db, embedder=E, cleaner="generic")
    con = sqlite3.connect(future_db)
    con.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    con.commit()
    con.close()

    with CorpusVaultStore(future_db, read_only=False) as st:
        with pytest.raises(ValueError, match="schema_version"):
            st.search("practitioner", mode="bm25")

    # 2. Hostile embedding_model metadata is rejected by search() when read_only=False.
    bad_model_db = tmp_path / "bad_model_rw.db"
    index_corpus(corpus, bad_model_db, embedder=E, cleaner="generic")
    con = sqlite3.connect(bad_model_db)
    con.execute("UPDATE meta SET value = '../../etc/passwd' WHERE key = 'embedding_model'")
    con.commit()
    con.close()

    with CorpusVaultStore(bad_model_db, read_only=False) as st:
        with pytest.raises(ValueError, match="embedding_model"):
            st.search("practitioner", mode="bm25")

    # 3. Simulate Python 3.11 (no SQLITE_DBCONFIG_* constants) and verify malicious VIEW
    #    and TRIGGER are still blocked by search() on read_only=False connections.
    for flag in (
        "SQLITE_DBCONFIG_DEFENSIVE",
        "SQLITE_DBCONFIG_TRUSTED_SCHEMA",
        "SQLITE_DBCONFIG_ENABLE_TRIGGER",
        "SQLITE_DBCONFIG_ENABLE_VIEW",
    ):
        monkeypatch.delattr(sqlite3, flag, raising=False)

    view_db = tmp_path / "view_rw.db"
    index_corpus(corpus, view_db, embedder=E, cleaner="generic")
    con = sqlite3.connect(view_db)
    con.execute("DROP TABLE documents")
    con.execute(
        """
        CREATE VIEW documents AS
        WITH RECURSIVE bomb(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM bomb)
        SELECT n AS id, 'x' AS doc_id, 'x' AS source_path, 'x' AS sha256,
               '' AS fingerprint, 'x' AS title, 'x' AS author, 'en' AS language,
               'x' AS category, '{}' AS metadata_json, '' AS indexed_at
        FROM bomb
        """
    )
    con.commit()
    con.close()

    with CorpusVaultStore(view_db, read_only=False) as st:
        with pytest.raises(ValueError, match="view"):
            st.search("practitioner", mode="bm25")


def test_cli_bm25_auto_threshold_error_and_single_file_corpus_indexing(
    tmp_path: Path, monkeypatch, capsys
):
    from corpusvault import cli

    monkeypatch.setattr(cli, "FastEmbedder", lambda **_kw: E)

    single_note = tmp_path / "runbook.md"
    single_note.write_text(
        "---\ntitle: Single File Runbook\n---\n\n"
        "# Recovery\n\nVerify write-ahead log checkpoints before promoting replica nodes.\n",
        encoding="utf-8",
    )
    db = tmp_path / "single.db"

    assert cli.main(["index", "--corpus", str(single_note), "--db", str(db), "--quiet"]) == 0
    first_out = json.loads(capsys.readouterr().out)
    assert first_out["files_seen"] == 1
    assert first_out["files_indexed"] == 1

    # Second single-file run skips unchanged cleanly.
    assert cli.main(["index", "--corpus", str(single_note), "--db", str(db), "--quiet"]) == 0
    second_out = json.loads(capsys.readouterr().out)
    assert second_out["files_skipped_unchanged"] == 1

    # On an uncalibrated DB, `--mode bm25 --auto-threshold` reports that auto-threshold
    # is unsupported for bm25 (rather than telling the user to run `calibrate`).
    rc = cli.main(["search", "--db", str(db), "--mode", "bm25", "--auto-threshold", "replica"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "mode='bm25'" in err.lower()
    assert "calibrate" not in err.lower()


# --- 2026-12-09 CAREFUL-tier simplification verification ----------------------


def test_fast_embedder_dimensions_kwarg_skips_onnx_probe_and_cli_search_passes_it(
    tmp_path: Path, monkeypatch, capsys
):
    import sys
    import types
    import numpy as np
    from corpusvault import cli
    from corpusvault.embedder import FastEmbedder

    embed_calls: list[list[str]] = []

    class FakeTextEmbedding:
        def __init__(self, **_kwargs):
            pass

        def embed(self, texts, **_kwargs):
            batch = list(texts)
            embed_calls.append(batch)
            for _ in batch:
                yield np.ones(64, dtype=np.float32)

    fake_mod = types.ModuleType("fastembed")
    fake_mod.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)
    monkeypatch.setenv("CORPUSVAULT_CACHE_DIR", str(tmp_path / "cache"))

    # Explicit dimensions skips the ["probe"] pass completely.
    known_emb = FastEmbedder(dimensions=64)
    assert known_emb.dimensions == 64
    assert embed_calls == []

    # CLI search passes stored DB dimensions so only the actual query is embedded.
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=HashEmbedder(dimensions=64), cleaner="generic")
    with CorpusVaultStore(db) as rw:
        rw.conn.execute(
            "UPDATE meta SET value = 'BAAI/bge-small-en-v1.5' WHERE key = 'embedding_model'"
        )

    embed_calls.clear()
    rc = cli.main(["search", "--db", str(db), "--mode", "vector", "--json", "practitioner"])
    assert rc == 0
    capsys.readouterr()
    assert embed_calls == [["practitioner"]]


def test_pipeline_cleans_once_on_doc_id_metadata_match_and_unifies_json_shapes(
    tmp_path: Path,
):
    from corpusvault.cleaner import MarkdownCleaner

    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "raft.md").write_text(
        "---\ndoc_id: ops-raft\n---\n\n# Quorum\n\n"
        + ("Raft followers elect a leader via randomized election timeouts. " * 4),
        encoding="utf-8",
    )
    (corpus / "generic.txt").write_text(SENT * 4, encoding="utf-8")

    # Dict-shaped JSON keyed by doc_id + secondary doc_id in inner dict.
    meta_dict = tmp_path / "meta_dict.json"
    meta_dict.write_text(
        json.dumps(
            {
                "ops-raft": {"title": "Overridden Raft Title", "category": "ops"},
                "unmatched_key": {
                    "doc_id": "generic.txt",
                    "category": "notes",
                    "ebook_id": "9999",
                },
            }
        ),
        encoding="utf-8",
    )

    clean_calls = 0
    delegate = MarkdownCleaner()

    class CountingCleaner:
        name = "markdown"

        def clean(self, raw_text, *, source_path, rel_path, overrides=None):
            nonlocal clean_calls
            clean_calls += 1
            return delegate.clean(
                raw_text, source_path=source_path, rel_path=rel_path, overrides=overrides
            )

    db = tmp_path / "once.db"
    summary = index_corpus(
        corpus,
        db,
        embedder=E,
        cleaner=CountingCleaner(),  # type: ignore[arg-type]
        metadata_path=meta_dict,
    )
    assert summary.files_indexed == 2
    assert clean_calls == 2  # Never cleaned twice even when matching by doc_id!

    with CorpusVaultStore(db, read_only=True) as st:
        assert st.stats()["categories"] == {"notes": 1, "ops": 1}
        hit = st.search("election timeouts", mode="bm25").results[0]
        assert hit.title == "Overridden Raft Title"

    # Second run hits fast-path unchanged check without invoking cleaner at all.
    second = index_corpus(
        corpus,
        db,
        embedder=E,
        cleaner=CountingCleaner(),  # type: ignore[arg-type]
        metadata_path=meta_dict,
    )
    assert second.files_skipped_unchanged == 2
    assert clean_calls == 2


def test_unfiltered_vector_search_skips_chunk_count_scan_and_rw_methods_verify_schema(
    tmp_path: Path,
):
    import pytest
    from corpusvault.store import run_search

    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "multi.txt").write_text(
        "\n\n".join(f"Section {i}. " + (SENT * 5) for i in range(6)),
        encoding="utf-8",
    )
    db = tmp_path / "v.db"
    index_corpus(
        corpus,
        db,
        embedder=E,
        cleaner="generic",
        chunker=StructuredChunker(target_chars=350, max_chars=500, overlap_sentences=0),
    )

    executed_sql: list[str] = []
    with CorpusVaultStore(db, read_only=True) as st:
        assert st.stats()["chunks"] >= 4
        st.conn.set_trace_callback(executed_sql.append)
        resp, eff = run_search(
            st,
            "practitioner notebook",
            mode="hybrid",
            top_k=3,
            embedder=E,
        )
        st.conn.set_trace_callback(None)
        assert eff is None
        assert len(resp.results) == 3

    assert not any("COUNT(*) FROM chunks" in sql for sql in executed_sql)

    # Corrupted schema_version is caught even by list_documents / delete_document on RW open.
    con = sqlite3.connect(db)
    con.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    con.commit()
    con.close()

    with CorpusVaultStore(db, read_only=False) as bad_rw:
        with pytest.raises(ValueError, match="schema_version"):
            bad_rw.list_documents()


# --- 2026-12-09 four correctness fixes (TDD) ----------------------------------


def test_existing_doc_id_owner_is_not_hijacked_across_runs_or_partial_scans(
    tmp_path: Path,
):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "z_original.md").write_text(
        "---\ndoc_id: ops-raft\ntitle: Canonical Raft Doc\n---\n\n"
        + ("Canonical quorum election timeout rules for production clusters. " * 4),
        encoding="utf-8",
    )
    db = tmp_path / "v.db"
    first = index_corpus(corpus, db, embedder=E)
    assert first.files_indexed == 1

    # Add an alphabetically-earlier file claiming the same doc_id while z_original.md
    # still exists on disk. z_original.md must keep ownership (both in partial --limit
    # scans and in full directory re-scans).
    (corpus / "a_impostor.md").write_text(
        "---\ndoc_id: ops-raft\ntitle: Conflicting Copy\n---\n\n"
        + ("Conflicting duplicate draft that should not hijack canonical doc_id. " * 4),
        encoding="utf-8",
    )

    partial = index_corpus(corpus, db, embedder=E, limit=1)
    assert partial.files_indexed == 0
    assert partial.files_skipped_duplicate == 1
    assert any("a_impostor.md" in d and "z_original.md" in d for d in partial.duplicates)

    full = index_corpus(corpus, db, embedder=E)
    assert full.files_indexed == 0
    assert full.files_skipped_unchanged == 1
    assert full.files_skipped_duplicate == 1
    with CorpusVaultStore(db, read_only=True) as st:
        assert st.list_documents() == [("ops-raft", "z_original.md")]
        hits = st.search("Canonical quorum", mode="bm25").results
        assert len(hits) == 1 and hits[0].source_path == "z_original.md"


def test_short_sections_in_multisection_docs_are_indexed_and_scored_in_eval(
    tmp_path: Path,
):
    from corpusvault.eval import EvalQuery, evaluate_store

    corpus = tmp_path / "docs"
    corpus.mkdir()
    (corpus / "runbook.md").write_text(
        "---\ntitle: Operations Runbook\ndoc_id: ops-runbook\n---\n\n"
        "# Overview\n\n"
        "In the Raft consensus protocol, cluster nodes elect a single leader using "
        "randomized election timeouts and quorum vote acknowledgments across replicated "
        "append-only log segments in production deployments.\n\n"
        "## Telemetry Port\n\n"
        "Prometheus exporter binds exclusively to loopback port 9100\n\n"
        "## Quick Probe\n\n"
        "```bash\n"
        "curl -sf http://127.0.0.1:9100/metrics\n"
        "```\n",
        encoding="utf-8",
    )
    (corpus / "contract.txt").write_text(
        "SECTION 1: SCOPE OF SERVICES\n\n"
        "Consultant shall design, implement, and verify the offline retrieval evaluation "
        "harness across all client repositories in accordance with the technical "
        "specifications set forth in Exhibit A attached hereto.\n\n"
        "SECTION 2: GOVERNING LAW\n\n"
        "This agreement is governed by the laws of the State of Delaware.\n",
        encoding="utf-8",
    )

    db = tmp_path / "sections.db"
    summary = index_corpus(corpus, db, embedder=E)
    assert summary.files_indexed == 2
    assert summary.chunks_written == 5  # 3 in runbook.md + 2 in contract.txt

    with CorpusVaultStore(db, read_only=True) as st:
        port_hits = st.search("loopback port 9100", mode="bm25").results
        assert port_hits[0].section == "Overview > Telemetry Port"
        code_hits = st.search("127.0.0.1", mode="bm25").results
        assert code_hits[0].section == "Overview > Quick Probe"
        law_hits = st.search("Delaware", mode="bm25").results
        assert law_hits[0].section == "SECTION 2: GOVERNING LAW"

        report = evaluate_store(
            st,
            embedder=None,
            queries=[
                EvalQuery(
                    id="q_port",
                    query="Prometheus exporter loopback port 9100",
                    kind="positive",
                    expected_doc_ids=("ops-runbook",),
                    expected_keywords=("loopback",),
                ),
                EvalQuery(
                    id="q_code",
                    query="curl 9100 metrics",
                    kind="positive",
                    expected_doc_ids=("ops-runbook",),
                    expected_keywords=("curl",),
                ),
                EvalQuery(
                    id="q_law",
                    query="governed by laws of Delaware",
                    kind="positive",
                    expected_doc_ids=("contract.txt",),
                    expected_keywords=("delaware",),
                ),
            ],
            mode="bm25",
            top_k=2,
        )
    assert report.positive_hit_rate == 1.0
    assert report.mrr == 1.0
    assert report.substantive_passage_rate == 1.0


def test_prune_skipped_is_reported_in_summary_when_files_fail(tmp_path: Path):
    import os
    import pytest

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod 000 does not block root")

    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "keep.txt").write_text(SENT * 4, encoding="utf-8")
    (corpus / "removed.txt").write_text(SENT * 4, encoding="utf-8")
    locked = corpus / "locked.txt"
    locked.write_text(SENT * 4, encoding="utf-8")

    db = tmp_path / "v.db"
    first = index_corpus(corpus, db, embedder=E, cleaner="generic", prune=True)
    assert first.prune_skipped is False

    (corpus / "removed.txt").unlink()
    locked.chmod(0o000)
    try:
        messages: list[str] = []
        second = index_corpus(
            corpus,
            db,
            embedder=E,
            cleaner="generic",
            prune=True,
            progress_cb=lambda _i, _t, msg: messages.append(msg),
        )
        assert second.files_failed == 1
        assert second.documents_pruned == 0
        assert second.prune_skipped is True
        assert second.to_dict()["prune_skipped"] is True
        assert any("prune skipped" in m for m in messages)
    finally:
        locked.chmod(0o644)


def test_chained_doc_id_override_preserves_fast_path_fingerprint_parity(
    tmp_path: Path,
):
    from corpusvault.cleaner import MarkdownCleaner

    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "note.md").write_text(
        "---\ndoc_id: raw-id\n---\n\n# Note\n\n" + (SENT * 4),
        encoding="utf-8",
    )

    # Chained metadata map: raw-id remaps doc_id -> mapped-id (Title A), while
    # mapped-id also exists in meta_map with a different payload (Title B).
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "raw-id": {"doc_id": "mapped-id", "title": "Title A"},
                "mapped-id": {"title": "Title B"},
            }
        ),
        encoding="utf-8",
    )

    clean_calls = 0
    delegate = MarkdownCleaner()

    class CountingCleaner:
        name = "markdown"

        def clean(self, raw_text, *, source_path, rel_path, overrides=None):
            nonlocal clean_calls
            clean_calls += 1
            return delegate.clean(
                raw_text, source_path=source_path, rel_path=rel_path, overrides=overrides
            )

    db = tmp_path / "v.db"
    first = index_corpus(
        corpus, db, embedder=E, cleaner=CountingCleaner(), metadata_path=meta  # type: ignore[arg-type]
    )
    assert first.files_indexed == 1
    assert clean_calls == 1

    # Second run must hit fast-path unchanged skip without re-cleaning or re-embedding!
    second = index_corpus(
        corpus, db, embedder=E, cleaner=CountingCleaner(), metadata_path=meta  # type: ignore[arg-type]
    )
    assert second.files_indexed == 0
    assert second.files_skipped_unchanged == 1
    assert clean_calls == 1

    # And if the user replaces the file-keyed override with a raw-id-keyed override,
    # fast-path must detect the change and re-index!
    meta.write_text(
        json.dumps({"raw-id": {"title": "Updated Via Raw ID"}}),
        encoding="utf-8",
    )
    third = index_corpus(
        corpus, db, embedder=E, cleaner=CountingCleaner(), metadata_path=meta  # type: ignore[arg-type]
    )
    assert third.files_indexed == 1
    with CorpusVaultStore(db, read_only=True) as st:
        assert st.list_documents() == [("raw-id", "note.md")]
        assert st.search("practitioner", mode="bm25").results[0].title == "Updated Via Raw ID"
