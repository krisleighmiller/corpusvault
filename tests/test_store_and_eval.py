import json
from pathlib import Path

from corpusvault import cli
from corpusvault.chunker import StructuredChunker
from corpusvault.embedder import HashEmbedder
from corpusvault.eval import (
    calibrate_store,
    evaluate_store,
    format_ablation_markdown,
    load_eval_queries,
)
from corpusvault.pipeline import index_corpus
from corpusvault.store import CorpusVaultStore
from _helpers import write_corpus


def _write_sample_corpus(root: Path) -> None:
    write_corpus(
        root,
        {
            "book_a.txt": """The Project Gutenberg eBook of Practical Sigil Craft

Title: Practical Sigil Craft
Author: Austin Spare
Language: English
Release date: May 1, 2001 [eBook #1001]

*** START OF THE PROJECT GUTENBERG EBOOK PRACTICAL SIGIL CRAFT ***

CHAPTER I

Sigil craft condenses a written statement of intent into a stylized monogram
by removing duplicate letters and rearranging the remaining strokes into an
unfamiliar glyph. Once charged in a state of focused gnosis, the practitioner
banishes the conscious memory of the original phrase.

*** END OF THE PROJECT GUTENBERG EBOOK PRACTICAL SIGIL CRAFT ***
""",
            "book_b.txt": """The Project Gutenberg eBook of Hermetic Alchemy

Title: Hermetic Alchemy
Author: Hermes Trismegistus
Language: English
Release date: May 1, 2002 [eBook #1002]

*** START OF THE PROJECT GUTENBERG EBOOK HERMETIC ALCHEMY ***

CHAPTER I

Hermetic alchemy describes the transformation of base temperament into refined
philosophical gold through four classical stages: nigredo, albedo, citrinitas,
and rubedo. Each stage corresponds to both laboratory calcination and inner
contemplative purification.

*** END OF THE PROJECT GUTENBERG EBOOK HERMETIC ALCHEMY ***
""",
        },
    )


def test_index_incremental_and_hybrid_search(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_sample_corpus(corpus)

    db_path = tmp_path / "vault.db"
    embedder = HashEmbedder(dimensions=64)

    first = index_corpus(corpus, db_path, embedder=embedder, chunker="structured")
    assert first.files_indexed == 2
    assert first.chunks_written == 2

    # Second run skips unchanged files via SHA-256.
    second = index_corpus(corpus, db_path, embedder=embedder, chunker="structured")
    assert second.files_indexed == 0
    assert second.files_skipped_unchanged == 2

    with CorpusVaultStore(db_path) as store:
        stats = store.stats()
        assert stats["documents"] == 2
        assert stats["chunks"] == 2

        q_vec = embedder.embed_query("how does sigil craft charge a glyph in gnosis")
        resp = store.search(
            "how does sigil craft charge a glyph in gnosis",
            query_vector=q_vec,
            mode="hybrid",
            top_k=2,
        )
        assert not resp.rejected_as_low_confidence
        assert resp.results[0].doc_id == "pg1001"
        assert resp.results[0].section == "CHAPTER I"

        # Strict threshold rejects an unrelated query.
        neg_vec = embedder.embed_query("kubernetes ingress controller yaml manifest")
        neg_resp = store.search(
            "kubernetes ingress controller yaml manifest",
            query_vector=neg_vec,
            mode="hybrid",
            top_k=2,
            max_cosine_distance=0.30,
        )
        assert neg_resp.rejected_as_low_confidence
        assert neg_resp.results == []


def test_eval_harness_and_ablation_markdown(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_sample_corpus(corpus)

    db_path = tmp_path / "vault.db"
    embedder = HashEmbedder(dimensions=64)
    index_corpus(corpus, db_path, embedder=embedder, chunker="structured")

    queries_path = tmp_path / "queries.json"
    queries_path.write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "id": "q1",
                        "kind": "positive",
                        "query": "sigil craft gnosis monogram glyph",
                        "expected_doc_ids": ["pg1001"],
                    },
                    {
                        "id": "q2",
                        "kind": "positive",
                        "query": "nigredo albedo rubedo hermetic alchemy",
                        "expected_doc_ids": ["pg1002"],
                    },
                    {
                        "id": "neg1",
                        "kind": "negative",
                        "query": "kubernetes pod autoscaler helm chart",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    queries = load_eval_queries(queries_path)
    # HashEmbedder(64) produces ~0.46-0.77 cosine distance for positive token-overlap queries
    # and >1.10 for disjoint negative queries, so 0.85 separates positives from negatives.
    with CorpusVaultStore(db_path) as store:
        report = evaluate_store(
            store,
            embedder=embedder,
            queries=queries,
            mode="hybrid",
            top_k=2,
            min_negative_cosine_distance=0.85,
        )
    assert report.positive_hit_rate == 1.0
    assert report.mrr == 1.0
    assert report.substantive_passage_rate == 1.0
    assert report.negative_rejection_rate == 1.0

    md = format_ablation_markdown([report])
    assert "| Config | Mode | Hit@K |" in md
    assert "100.0%" in md


def test_get_chunk_context_and_cli_show_json_and_readonly_mount(tmp_path: Path, capsys):
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    sections = []
    for idx in range(5):
        sections.append(
            f"# Section {idx}\n\n"
            + (
                f"Passage {idx} explains deterministic provenance tracking across "
                f"document chunk boundaries and reproducible lexical indexing. "
            )
            * 3
        )
    (corpus / "guide.md").write_text(
        "---\ntitle: Architecture Guide\nauthor: Core Team\ncategory: docs\ndoc_id: guide-01\n---\n\n"
        + "\n\n".join(sections),
        encoding="utf-8",
    )
    (corpus / "other.md").write_text(
        "# Neighbor Document\n\n"
        + (
            "Unrelated neighbor document prose that must never leak into guide-01 "
            "window lookups at start or end boundaries. "
        )
        * 3,
        encoding="utf-8",
    )

    db = tmp_path / "vault.db"
    emb = HashEmbedder(dimensions=32)
    index_corpus(
        corpus,
        db,
        embedder=emb,
        chunker=StructuredChunker(target_chars=350, max_chars=500, overlap_sentences=0),
    )

    with CorpusVaultStore(db, read_only=True) as st:
        ctx_mid = st.get_chunk_context(doc_id="guide-01", chunk_index=2, window=1)
        assert ctx_mid.doc_id == "guide-01"
        assert ctx_mid.title == "Architecture Guide"
        assert ctx_mid.total_document_chunks == 5
        assert [c.chunk_index for c in ctx_mid.chunks] == [1, 2, 3]
        assert [c.is_target for c in ctx_mid.chunks] == [False, True, False]
        target_cid = ctx_mid.target_chunk_id

        # Clamping at start and end of document without leaking across documents.
        ctx_start = st.get_chunk_context(doc_id="guide-01", chunk_index=0, window=2)
        assert [c.chunk_index for c in ctx_start.chunks] == [0, 1, 2]
        assert all("Unrelated neighbor" not in c.text for c in ctx_start.chunks)

        ctx_end = st.get_chunk_context(doc_id="guide-01", chunk_index=4, window=1)
        assert [c.chunk_index for c in ctx_end.chunks] == [3, 4]

        ctx_zero = st.get_chunk_context(chunk_id=target_cid, window=0)
        assert [c.chunk_index for c in ctx_zero.chunks] == [2]

    # Copy DB into a read-only directory to verify `corpusvault show` works read-only.
    ro_dir = tmp_path / "ro_mount"
    ro_dir.mkdir()
    ro_db = ro_dir / "vault.db"
    ro_db.write_bytes(db.read_bytes())
    try:
        ro_db.chmod(0o444)
        ro_dir.chmod(0o555)

        rc_by_id = cli.main(
            ["show", "--db", str(ro_db), "--chunk-id", str(target_cid), "--window", "1", "--json"]
        )
        assert rc_by_id == 0
        payload_id = json.loads(capsys.readouterr().out)

        rc_by_doc = cli.main(
            [
                "show",
                "--db",
                str(ro_db),
                "--doc-id",
                "guide-01",
                "--chunk",
                "2",
                "--window",
                "1",
                "--json",
            ]
        )
        assert rc_by_doc == 0
        payload_doc = json.loads(capsys.readouterr().out)

        assert payload_id == payload_doc
        assert payload_id["doc_id"] == "guide-01"
        assert payload_id["target_chunk_index"] == 2
        assert [c["chunk_index"] for c in payload_id["chunks"]] == [1, 2, 3]
    finally:
        ro_dir.chmod(0o755)
        ro_db.chmod(0o644)


def test_cli_show_sanitizes_terminal_output_and_validates_inputs(tmp_path: Path, capsys):
    corpus = tmp_path / "c"
    corpus.mkdir()
    hostile_text = (
        "Safe lead \x1b]52;c;SGVsbG8=\x07 \x1b[31mALERT\x1b[0m \rSPOOF \u202eBIDI "
        + ("Ordinary archival verification sentence for passage context testing. ") * 4
    )
    (corpus / "hostile.txt").write_text(hostile_text, encoding="utf-8")
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps({"hostile.txt": {"doc_id": "h-1", "title": "Bad \x1b[2J\u202eTitle"}}),
        encoding="utf-8",
    )

    db = tmp_path / "h.db"
    index_corpus(corpus, db, embedder=HashEmbedder(dimensions=16), metadata_path=meta)

    rc_human = cli.main(["show", "--db", str(db), "--doc-id", "h-1", "--chunk", "0"])
    assert rc_human == 0
    human_out = capsys.readouterr().out
    assert "\x1b" not in human_out
    assert "\x07" not in human_out
    assert "\r" not in human_out
    assert "\u202e" not in human_out
    assert "Ordinary archival verification" in human_out

    rc_json = cli.main(["show", "--db", str(db), "--doc-id", "h-1", "--chunk", "0", "--json"])
    assert rc_json == 0
    raw_json = json.loads(capsys.readouterr().out)
    assert "\x1b" in raw_json["chunks"][0]["text"]

    # Invalid argument combinations and missing records return exit code 2 cleanly.
    bad_invocations = [
        ["show", "--db", str(db)],
        ["show", "--db", str(db), "--doc-id", "h-1"],
        ["show", "--db", str(db), "--chunk", "0"],
        ["show", "--db", str(db), "--chunk-id", "1", "--doc-id", "h-1", "--chunk", "0"],
        ["show", "--db", str(db), "--doc-id", "h-1", "--chunk", "0", "--window", "-1"],
        ["show", "--db", str(db), "--chunk-id", "99999"],
        ["show", "--db", str(db), "--doc-id", "missing", "--chunk", "0"],
    ]
    for argv in bad_invocations:
        assert cli.main(argv) == 2, f"expected exit 2 for {argv}"
        assert "error" in capsys.readouterr().err.lower()

    missing_db = tmp_path / "no_dir" / "missing.db"
    assert cli.main(["show", "--db", str(missing_db), "--chunk-id", "1"]) == 2
    capsys.readouterr()
    assert not missing_db.parent.exists()


def test_calibrate_store_percentiles_write_meta_and_auto_threshold(
    tmp_path: Path, monkeypatch, capsys
):
    emb = HashEmbedder(dimensions=128)
    monkeypatch.setattr(cli, "FastEmbedder", lambda **_kw: emb)

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_sample_corpus(corpus)

    db = tmp_path / "cal.db"
    index_corpus(corpus, db, embedder=emb, chunker="structured")

    # Before calibration, --auto-threshold fails cleanly with exit code 2.
    rc_uncal = cli.main(["search", "--db", str(db), "--auto-threshold", "sigil craft gnosis"])
    assert rc_uncal == 2
    assert "calibrate" in capsys.readouterr().err.lower()

    # Deterministic calibration report on read-only store.
    with CorpusVaultStore(db, read_only=True) as st:
        rep1 = calibrate_store(st, embedder=emb, samples=10)
        rep2 = calibrate_store(st, embedder=emb, samples=10)
        assert rep1.to_dict() == rep2.to_dict()
        for key in ("p50", "p90", "p95"):
            assert key in rep1.positive_percentiles
        for key in ("p05", "p10", "p50"):
            assert key in rep1.negative_percentiles
        assert rep1.positive_percentiles["p95"] < rep1.negative_percentiles["p05"]
        assert (
            rep1.positive_percentiles["p95"]
            <= rep1.recommended_max_distance
            <= rep1.negative_percentiles["p05"]
        )
        assert st.get_recommended_max_distance() is None

    # CLI `calibrate --write-meta --json` persists recommended_max_distance in meta.
    rc_cal = cli.main(
        ["calibrate", "--db", str(db), "--samples", "10", "--write-meta", "--json"]
    )
    assert rc_cal == 0
    cal_json = json.loads(capsys.readouterr().out)
    rec_thresh = cal_json["recommended_max_distance"]

    with CorpusVaultStore(db, read_only=True) as st:
        assert st.get_recommended_max_distance() == rec_thresh
        assert st.stats()["recommended_max_distance"] == rec_thresh

    # `search --auto-threshold` accepts in-domain query and rejects out-of-domain query.
    assert (
        cli.main(
            [
                "search",
                "--db",
                str(db),
                "--auto-threshold",
                "--json",
                "sigil craft gnosis monogram glyph",
            ]
        )
        == 0
    )
    pos_search = json.loads(capsys.readouterr().out)
    assert not pos_search["rejected_as_low_confidence"]
    assert pos_search["results"][0]["doc_id"] == "pg1001"

    assert (
        cli.main(
            [
                "search",
                "--db",
                str(db),
                "--auto-threshold",
                "--json",
                "kubernetes horizontal pod autoscaler ingress yaml",
            ]
        )
        == 0
    )
    neg_search = json.loads(capsys.readouterr().out)
    assert neg_search["rejected_as_low_confidence"]
    assert neg_search["results"] == []

    # `eval` without `--min-neg-distance` honors persisted `recommended_max_distance`
    # (whereas hardcoded 0.42 would fail HashEmbedder positive queries at ~0.55 distance).
    q_path = tmp_path / "q.json"
    q_path.write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "id": "p1",
                        "kind": "positive",
                        "query": "sigil craft gnosis monogram glyph",
                        "expected_doc_ids": ["pg1001"],
                    },
                    {
                        "id": "n1",
                        "kind": "negative",
                        "query": "kubernetes horizontal pod autoscaler ingress yaml",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cli.main(["eval", "--db", str(db), "--queries", str(q_path), "--modes", "hybrid", "--json"]) == 0
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out[0]["min_negative_cosine_distance"] == rec_thresh
    assert eval_out[0]["positive_hit_rate"] == 1.0
    assert eval_out[0]["negative_rejection_rate"] == 1.0


def test_end_to_end_markdown_index_calibrate_eval_init_and_ci_gates(
    tmp_path: Path, monkeypatch, capsys
):
    emb = HashEmbedder(dimensions=256)
    monkeypatch.setattr(cli, "FastEmbedder", lambda **_kw: emb)

    corpus = tmp_path / "md_vault"
    (corpus / "ops").mkdir(parents=True)
    (corpus / "security").mkdir(parents=True)
    (corpus / "storage").mkdir(parents=True)

    (corpus / "ops" / "raft.md").write_text(
        "---\ntitle: Raft Consensus Operations\ncategory: ops\ndoc_id: ops-raft\n---\n\n"
        "# Cluster Quorum\n\n## Leader Election\n\n"
        "Raft cluster nodes elect a single leader using randomized election timeouts "
        "and quorum vote acknowledgments across replicated append log entries.\n",
        encoding="utf-8",
    )
    (corpus / "security" / "mtls.md").write_text(
        "---\ntitle: Mutual TLS Rotation\ncategory: security\ndoc_id: sec-mtls\n---\n\n"
        "# Workload Identity\n\n## Certificate Renewal\n\n"
        "Mutual TLS workload certificates rotate every twenty four hours through "
        "ephemeral X509 signing requests validated by the internal certificate authority.\n",
        encoding="utf-8",
    )
    (corpus / "storage" / "wal.md").write_text(
        "---\ntitle: Write Ahead Log Checkpoints\ncategory: storage\ndoc_id: stor-wal\n---\n\n"
        "# Durability\n\n## Checkpoint Truncation\n\n"
        "Write ahead log checkpoint truncation flushes dirty pages back into the main "
        "btree file while concurrent readers inspect consistent snapshot frames.\n",
        encoding="utf-8",
    )
    # Short 13-word atomic note (<25 words) to verify short-doc eval end-to-end too.
    (corpus / "ops" / "port.md").write_text(
        "---\ntitle: Metrics Scrape Port\ncategory: ops\ndoc_id: ops-port\n---\n\n"
        "# Telemetry\n\nPrometheus telemetry exporter binds exclusively to loopback port nine thousand one hundred.\n",
        encoding="utf-8",
    )

    db = tmp_path / "md.db"

    # 1. Index Markdown vault.
    assert cli.main(["index", "--corpus", str(corpus), "--db", str(db), "--quiet"]) == 0
    idx_out = json.loads(capsys.readouterr().out)
    assert idx_out["files_indexed"] == 4

    # 2. Calibrate and persist recommended_max_distance.
    assert (
        cli.main(["calibrate", "--db", str(db), "--samples", "10", "--write-meta", "--json"])
        == 0
    )
    capsys.readouterr()

    # 3. Bootstrap starter eval suite with `eval --init`.
    suite_path = tmp_path / "eval_queries.json"
    assert (
        cli.main(
            ["eval", "--init", "--db", str(db), "--out", str(suite_path), "--count", "4"]
        )
        == 0
    )
    capsys.readouterr()
    assert suite_path.is_file()

    # Refuses accidental overwrite unless --force is passed.
    assert (
        cli.main(
            ["eval", "--init", "--db", str(db), "--out", str(suite_path), "--count", "4"]
        )
        == 2
    )
    capsys.readouterr()

    raw_suite = json.loads(suite_path.read_text(encoding="utf-8"))
    assert "_instructions" in raw_suite
    pos_items = [q for q in raw_suite["queries"] if q["kind"] == "positive"]
    neg_items = [q for q in raw_suite["queries"] if q["kind"] == "negative"]
    assert len(pos_items) == 4
    assert len(neg_items) >= 3
    for item in pos_items:
        assert item["query"] == ""
        assert "_source_preview" in item
        assert "_section" in item
        assert "_prompt_slot" in item
        assert len(item["expected_doc_ids"]) == 1

    # Unfilled template fails validation before queries are authored.
    import pytest

    with pytest.raises(ValueError, match="query"):
        load_eval_queries(suite_path)

    # Fill in query slots while leaving all `_`-prefixed helper fields untouched.
    authored_queries = {
        "ops-raft": "raft leader election randomized timeouts quorum append log",
        "sec-mtls": "mutual TLS workload certificate authority ephemeral X509 rotation",
        "stor-wal": "write ahead log checkpoint truncation dirty pages btree snapshot",
        "ops-port": "prometheus telemetry exporter loopback port nine thousand",
    }
    for item in pos_items:
        doc_id = item["expected_doc_ids"][0]
        item["query"] = authored_queries[doc_id]
    suite_path.write_text(json.dumps(raw_suite, indent=2), encoding="utf-8")

    parsed_queries = load_eval_queries(suite_path)
    assert len(parsed_queries) == len(pos_items) + len(neg_items)

    # 4. Run `eval` with passing CI gates (--min-hit-rate and --min-neg-reject-rate) -> exit 0.
    rc_pass = cli.main(
        [
            "eval",
            "--db",
            str(db),
            "--queries",
            str(suite_path),
            "--modes",
            "hybrid",
            "--min-hit-rate",
            "0.90",
            "--min-neg-reject-rate",
            "0.90",
            "--json",
        ]
    )
    assert rc_pass == 0
    rep_pass = json.loads(capsys.readouterr().out)
    assert rep_pass[0]["positive_hit_rate"] == 1.0
    assert rep_pass[0]["negative_rejection_rate"] >= 0.90

    # 5. Failing --min-hit-rate gate returns exit code 1.
    pos_items[0]["query"] = "zooxanthellae coral bleaching aragonite"
    pos_items[1]["query"] = "laminated croissant puff pastry butter"
    suite_path.write_text(json.dumps(raw_suite, indent=2), encoding="utf-8")

    rc_fail_hit = cli.main(
        [
            "eval",
            "--db",
            str(db),
            "--queries",
            str(suite_path),
            "--modes",
            "hybrid",
            "--min-hit-rate",
            "0.90",
        ]
    )
    assert rc_fail_hit == 1
    capsys.readouterr()

    # 6. Failing --min-neg-reject-rate gate returns exit code 1; out-of-range gate returns exit 2.
    rc_fail_neg = cli.main(
        [
            "eval",
            "--db",
            str(db),
            "--queries",
            str(suite_path),
            "--modes",
            "vector",
            "--min-neg-distance",
            "1.99",
            "--min-neg-reject-rate",
            "0.90",
        ]
    )
    assert rc_fail_neg == 1
    capsys.readouterr()

    assert (
        cli.main(
            [
                "eval",
                "--db",
                str(db),
                "--queries",
                str(suite_path),
                "--min-hit-rate",
                "1.5",
            ]
        )
        == 2
    )
    capsys.readouterr()
