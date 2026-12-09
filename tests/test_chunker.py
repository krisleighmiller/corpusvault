import json
from pathlib import Path

from corpusvault import cli
from corpusvault.chunker import (
    NaiveFixedChunker,
    StructuredChunker,
    is_heading,
    is_substantive_passage,
)
from corpusvault.embedder import HashEmbedder
from corpusvault.pipeline import index_corpus
from corpusvault.store import CorpusVaultStore


def test_heading_and_substantive_filters():
    assert is_heading("CHAPTER IV")
    assert is_heading("BOOK II: THE RITUAL")
    assert not is_heading("This is an ordinary sentence with a period at the end.")

    toc_block = "\n".join(
        [
            "Chapter I ...... 12",
            "Chapter II ..... 34",
            "Chapter III .... 56",
            "Chapter IV ..... 78",
            "Chapter V ...... 99",
        ]
    )
    assert not is_substantive_passage(toc_block)

    good_prose = (
        "In the practice of ceremonial magic, the practitioner constructs a symbolic "
        "framework that focuses intention, memory, and disciplined visualization. "
        "Rather than treating symbols as rigid dogma, the chaos tradition regards "
        "belief itself as a tool to be adopted and discarded at will."
    )
    assert is_substantive_passage(good_prose)


def test_structured_chunker_tracks_sections_and_drops_toc():
    text = """CONTENTS

Chapter I ........ 1
Chapter II ....... 15
Chapter III ...... 30
Chapter IV ....... 45
Chapter V ........ 60

CHAPTER I

Sigil magic operates by condensing a statement of desire into an abstract glyph
whose literal meaning is deliberately forgotten during activation. The practitioner
reaches a state of gnosis through concentration or exhaustion, allowing the symbol
to bypass conscious censorship and take root in deeper cognitive patterns.

CHAPTER II

Comparative mysticism across Hermetic, Taoist, and Tantric traditions frequently
converges on practical breath control, visualization of subtle geometries, and
the cultivation of non-dual awareness through sustained daily discipline.
"""
    chunks = StructuredChunker(target_chars=400).chunk(text)
    assert len(chunks) == 2
    assert chunks[0].section == "CHAPTER I"
    assert "Sigil magic" in chunks[0].text
    assert chunks[1].section == "CHAPTER II"
    assert "Comparative mysticism" in chunks[1].text


def test_naive_chunker_produces_fixed_windows():
    text = "word " * 500
    chunks = NaiveFixedChunker(chunk_size=300, overlap=50).chunk(text)
    assert len(chunks) >= 5
    assert all(len(c.text) <= 300 for c in chunks)


def test_structured_chunker_preserves_fenced_code_blocks_and_ignores_code_comments_as_headings():
    text = (
        "# Setup\n\n"
        "Configure the local indexing worker with the following script and ensure the "
        "virtual environment stays isolated from global system packages:\n\n"
        "```python\n"
        "def build_index(path: str) -> None:\n"
        "    # Internal helper comment that must NOT become a section heading\n"
        "    cfg = {'mode': 'hybrid'}\n\n"
        "    # Another comment after a blank line inside the same fence\n"
        "    return run_worker(path, cfg)\n"
        "```\n"
    )
    chunks = StructuredChunker(target_chars=1400).chunk(text)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.section == "Setup"
    assert "```python\ndef build_index(path: str) -> None:\n    # Internal helper comment" in c.text
    assert "\n\n    # Another comment after a blank line" in c.text
    assert " ".join(text[c.char_start : c.char_end].split()) == " ".join(c.text.split())


def test_structured_chunker_preserves_pipe_tables_and_lists():
    text = (
        "## Retrieval Modes\n\n"
        "The table below compares query latency and recall across retrieval modes "
        "on our reference corpus benchmark:\n\n"
        "| Mode | Latency | Recall@5 |\n"
        "| :--- | ---: | ---: |\n"
        "| bm25 | 0.8 ms | 0.74 |\n"
        "| vector | 2.1 ms | 0.92 |\n"
        "| hybrid | 2.7 ms | 0.97 |\n\n"
        "Follow these operational steps before shipping an updated database file:\n\n"
        "1. Run the deterministic corpus indexer against a clean staging path.\n"
        "2. Calibrate the cosine distance threshold against negative probes.\n"
        "3. Execute the evaluation suite to confirm zero recall regressions.\n"
        "4. Verify read-only SQLite mount permissions before publishing.\n"
    )
    chunks = StructuredChunker(target_chars=1600).chunk(text)
    assert len(chunks) == 1
    c = chunks[0]
    assert "| Mode | Latency | Recall@5 |\n| :--- | ---: | ---: |\n| bm25 |" in c.text
    assert (
        "1. Run the deterministic corpus indexer against a clean staging path.\n"
        "2. Calibrate the cosine distance threshold against negative probes."
    ) in c.text
    assert " ".join(text[c.char_start : c.char_end].split()) == " ".join(c.text.split())


def test_structured_chunker_maintains_hierarchical_markdown_breadcrumbs():
    prose = (
        "Deterministic local indexing guarantees that identical source documents "
        "always produce identical chunk boundaries, provenance spans, and hashes "
        "across developer workstations and continuous integration runners. "
    )
    text = (
        "# Guide\n\n"
        "## Setup\n\n"
        f"Setup overview. {prose}\n\n"
        "### Configuration\n\n"
        f"Configuration details. {prose}\n\n"
        "## Troubleshooting\n\n"
        f"Troubleshooting steps. {prose}\n\n"
        "# Appendix\n\n"
        f"Appendix notes. {prose}\n"
    )
    chunks = StructuredChunker(target_chars=500, overlap_sentences=0).chunk(text)
    assert [c.section for c in chunks] == [
        "Guide > Setup",
        "Guide > Setup > Configuration",
        "Guide > Troubleshooting",
        "Appendix",
    ]


def test_short_document_retention_keeps_atomic_notes_and_skips_empty_or_toc(tmp_path: Path):
    corpus = tmp_path / "notes"
    corpus.mkdir()

    # Two 12-word notes (well below default min_words=25 / min_chars=160).
    (corpus / "memo.md").write_text(
        "# Staging Secret\n\n"
        "Rotate the staging database signing secret before Friday's scheduled maintenance window closes.\n",
        encoding="utf-8",
    )
    (corpus / "reminder.txt").write_text(
        "Confirm that all client discovery exhibits are encrypted prior to courier pickup.\n",
        encoding="utf-8",
    )
    # Multi-heading short note must also retain exact char span provenance.
    (corpus / "two_sec.md").write_text(
        "# Incident\n\nCache node restarted unexpectedly.\n\n## Action\n\nPin memory limit in manifest.\n",
        encoding="utf-8",
    )

    # Non-substantive files that must still skip as empty.
    (corpus / "blank.md").write_text("   \n\n  \t  \n", encoding="utf-8")
    (corpus / "headings_only.md").write_text("# Title Only\n\n## Empty Section\n", encoding="utf-8")
    (corpus / "redacted.txt").write_text("REDACTED\n", encoding="utf-8")
    (corpus / "toc_only.txt").write_text(
        "CONTENTS\n\n"
        "Chapter I ........ 1\n"
        "Chapter II ....... 15\n"
        "Chapter III ...... 30\n"
        "Chapter IV ....... 45\n",
        encoding="utf-8",
    )

    db = tmp_path / "short.db"
    emb = HashEmbedder(dimensions=32)
    summary = index_corpus(corpus, db, embedder=emb)
    assert summary.files_indexed == 3
    assert summary.chunks_written == 3
    assert summary.files_skipped_empty == 4

    with CorpusVaultStore(db, read_only=True) as st:
        rows = st.conn.execute(
            "SELECT d.source_path, c.section, c.text, c.char_start, c.char_end "
            "FROM chunks c JOIN documents d ON d.id = c.document_id ORDER BY d.source_path"
        ).fetchall()
        assert len(rows) == 3
        for r in rows:
            raw = (corpus / r["source_path"]).read_text(encoding="utf-8")
            assert " ".join(raw[r["char_start"] : r["char_end"]].split()) == " ".join(
                r["text"].split()
            )


def test_all_caps_legal_clauses_pass_while_short_banners_are_rejected():
    legal_clause = (
        "LIMITATION OF LIABILITY. IN NO EVENT SHALL LICENSOR BE LIABLE FOR ANY "
        "INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES ARISING "
        "OUT OF THIS AGREEMENT. THIS LIMITATION SHALL APPLY EVEN IF LICENSOR HAS "
        "BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGES."
    )
    assert is_substantive_passage(legal_clause)
    chunks = StructuredChunker().chunk(legal_clause)
    assert len(chunks) == 1
    assert "CONSEQUENTIAL DAMAGES" in chunks[0].text

    title_banner = (
        "THE PROJECT GUTENBERG EBOOK OF THE SECRET DOCTRINE BY H. P. BLAVATSKY "
        "VOLUME ONE COSMOGENESIS LONDON THEOSOPHICAL PUBLISHING CO. LTD. 1888."
    )
    plate_banner = (
        "ILLUSTRATION PLATE XIV: THE HERMETIC TETRAGRAMMATON AND THE FOUR ELEMENTS "
        "OF THE GREAT WORK IN THE ALCHEMICAL LABORATORY OF HEINRICH KHUNRATH"
    )
    assert not is_substantive_passage(title_banner)
    assert not is_substantive_passage(plate_banner)
    assert StructuredChunker().chunk(title_banner) == []


def test_cli_extensions_and_chunker_flags_persist_and_guard_reindexing(
    tmp_path: Path, monkeypatch, capsys
):
    emb = HashEmbedder(dimensions=32)
    monkeypatch.setattr(cli, "FastEmbedder", lambda **_kw: emb)

    corpus = tmp_path / "docs"
    corpus.mkdir()
    sample_prose = (
        "Deterministic hybrid retrieval combines lexical BM25 exact token matching "
        "with dense vector similarity via reciprocal rank fusion over SQLite tables. "
    ) * 2
    (corpus / "a.txt").write_text(sample_prose, encoding="utf-8")
    (corpus / "b.md").write_text("---\ntitle: Markdown Doc\n---\n\n" + sample_prose, encoding="utf-8")
    (corpus / "c.rst").write_text("RST Heading\n===========\n\n" + sample_prose, encoding="utf-8")
    (corpus / "ignored.log").write_text(sample_prose, encoding="utf-8")

    db = tmp_path / "custom.db"
    base_cmd = [
        "index",
        "--corpus",
        str(corpus),
        "--db",
        str(db),
        "--extensions",
        ".txt",
        ".md",
        ".rst",
        "--target-chars",
        "500",
        "--max-chars",
        "700",
        "--min-chars",
        "80",
        "--min-words",
        "12",
        "--quiet",
    ]
    assert cli.main(base_cmd) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["files_seen"] == 3
    assert out1["files_indexed"] == 3

    with CorpusVaultStore(db, read_only=True) as st:
        cfg = json.loads(st.get_meta("chunker_config") or "{}")
        assert cfg["extensions"] == [".md", ".rst", ".txt"]
        assert cfg["target_chars"] == 500
        assert cfg["max_chars"] == 700
        assert cfg["min_chars"] == 80
        assert cfg["min_words"] == 12

    # Identical flags skip unchanged files cleanly.
    assert cli.main(base_cmd) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["files_skipped_unchanged"] == 3

    # Mismatched --extensions on incremental re-index is rejected with exit code 2.
    rc_ext = cli.main(
        [
            "index",
            "--corpus",
            str(corpus),
            "--db",
            str(db),
            "--extensions",
            ".txt",
            ".md",
            "--target-chars",
            "500",
            "--max-chars",
            "700",
            "--min-chars",
            "80",
            "--min-words",
            "12",
            "--quiet",
        ]
    )
    assert rc_ext == 2
    assert "chunker_config" in capsys.readouterr().err

    # Mismatched --target-chars on incremental re-index is rejected with exit code 2.
    rc_cfg = cli.main(
        [
            "index",
            "--corpus",
            str(corpus),
            "--db",
            str(db),
            "--extensions",
            ".txt",
            ".md",
            ".rst",
            "--target-chars",
            "600",
            "--max-chars",
            "700",
            "--min-chars",
            "80",
            "--min-words",
            "12",
            "--quiet",
        ]
    )
    assert rc_cfg == 2
    assert "chunker_config" in capsys.readouterr().err

    # Passing structured-only flags with --chunker naive fails cleanly with exit code 2.
    rc_naive = cli.main(
        [
            "index",
            "--corpus",
            str(corpus),
            "--db",
            str(tmp_path / "naive.db"),
            "--chunker",
            "naive",
            "--target-chars",
            "500",
            "--quiet",
        ]
    )
    assert rc_naive == 2
    capsys.readouterr()
