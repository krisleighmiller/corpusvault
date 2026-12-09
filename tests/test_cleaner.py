from pathlib import Path

from corpusvault.chunker import StructuredChunker
from corpusvault.cleaner import (
    AutoCleaner,
    GenericTextCleaner,
    GutenbergCleaner,
    MarkdownCleaner,
    get_cleaner,
)


def test_gutenberg_cleaner_strips_boilerplate_and_extracts_metadata():
    raw = """\ufeffThe Project Gutenberg eBook of The Secret Doctrine

Title: The Secret Doctrine
Author: H. P. Blavatsky
Language: English
Release date: January 1, 2005 [eBook #4242]

*** START OF THE PROJECT GUTENBERG EBOOK THE SECRET DOCTRINE ***

CHAPTER I

Actual esoteric text begins right here and should be preserved cleanly.

*** END OF THE PROJECT GUTENBERG EBOOK THE SECRET DOCTRINE ***

Full terms of the Project Gutenberg License are included in this footer that must be stripped.
"""
    doc = GutenbergCleaner().clean(
        raw, source_path=Path("pg4242.txt"), rel_path="4242/pg4242.txt"
    )
    assert doc.doc_id == "pg4242"
    assert doc.title == "The Secret Doctrine"
    assert doc.author == "H. P. Blavatsky"
    assert doc.language == "English"
    assert doc.metadata["ebook_id"] == "4242"
    assert doc.metadata["release_date"] == "January 1, 2005"
    assert "Project Gutenberg License" not in doc.text
    assert "must be stripped" not in doc.text
    assert "Actual esoteric text begins right here" in doc.text


def test_auto_cleaner_falls_back_to_generic_for_plain_legal_text():
    raw = "MEMORANDUM OF UNDERSTANDING\r\n\r\nSection 1. Confidentiality obligations apply."
    doc = AutoCleaner().clean(
        raw,
        source_path=Path("client_nda_2026.txt"),
        rel_path="clients/client_nda_2026.txt",
        overrides={"category": "contracts"},
    )
    assert doc.doc_id == "clients/client_nda_2026.txt"
    assert doc.title == "client nda 2026"
    assert doc.category == "contracts"
    assert "\r" not in doc.text
    assert "Confidentiality obligations" in doc.text


def test_generic_cleaner_respects_overrides():
    doc = GenericTextCleaner().clean(
        "Body text.",
        source_path=Path("note.txt"),
        rel_path="note.txt",
        overrides={"doc_id": "case-99", "title": "Discovery Summary", "author": "Counsel"},
    )
    assert doc.doc_id == "case-99"
    assert doc.title == "Discovery Summary"
    assert doc.author == "Counsel"


def test_markdown_cleaner_extracts_frontmatter_and_preserves_offsets_with_bom_and_crlf():
    md_unix = (
        "\ufeff---\n"
        "# YAML frontmatter comment\n"
        'title: "Distributed Raft Consensus"\n'
        "author: Ada Lovelace\n"
        "category: distributed-systems\n"
        "language: en\n"
        "doc_id: note-raft-01\n"
        "tags:\n"
        "  - consensus\n"
        "  - replication\n"
        "status: verified\n"
        "---\n\n"
        "# Leader Election\n\n"
        "In the Raft consensus protocol, every server exists in one of three states: "
        "leader, follower, or candidate. Randomized election timeouts prevent split "
        "votes from stalling cluster recovery indefinitely when network partitions heal.\n"
    )
    raw = md_unix.replace("\n", "\r\n")

    cleaner = get_cleaner("markdown")
    assert isinstance(cleaner, MarkdownCleaner)
    doc = cleaner.clean(raw, source_path=Path("raft.md"), rel_path="notes/raft.md")

    assert doc.doc_id == "note-raft-01"
    assert doc.title == "Distributed Raft Consensus"
    assert doc.author == "Ada Lovelace"
    assert doc.category == "distributed-systems"
    assert doc.language == "en"
    assert doc.metadata["tags"] == ["consensus", "replication"]
    assert doc.metadata["status"] == "verified"
    assert "title:" not in doc.text
    assert "consensus\n  - replication" not in doc.text
    assert doc.text.startswith("# Leader Election")

    chunks = StructuredChunker().chunk(doc.text)
    assert len(chunks) == 1
    raw_s, raw_e = doc.map_span(chunks[0].char_start, chunks[0].char_end)
    assert " ".join(raw[raw_s:raw_e].split()) == " ".join(chunks[0].text.split())


def test_auto_cleaner_handles_markdown_frontmatter_h1_fallback_and_hr_safety():
    auto = AutoCleaner()

    # 1. Markdown without frontmatter derives title from top H1 and respects overrides.
    md_no_fm = (
        "# Storage Engine Architecture\n\n"
        "Write-ahead logging separates sequential durability appends from background "
        "checkpoint flushes so concurrent readers never block active transactions.\n"
    )
    doc_h1 = auto.clean(md_no_fm, source_path=Path("001_note.md"), rel_path="docs/001_note.md")
    assert doc_h1.title == "Storage Engine Architecture"
    assert doc_h1.doc_id == "docs/001_note.md"

    doc_ov = auto.clean(
        md_no_fm,
        source_path=Path("001_note.md"),
        rel_path="docs/001_note.md",
        overrides={"title": "Custom Override Title"},
    )
    assert doc_ov.title == "Custom Override Title"

    # 2. .txt file starting with valid YAML frontmatter is cleaned via MarkdownCleaner.
    txt_with_fm = (
        "---\n"
        "title: Field Observation Log\n"
        "author: [Dr. Lin, Dr. Patel]\n"
        "---\n\n"
        "Barometric pressure dropped steadily across the northern ridge station.\n"
    )
    doc_txt_fm = auto.clean(txt_with_fm, source_path=Path("obs.txt"), rel_path="obs.txt")
    assert doc_txt_fm.title == "Field Observation Log"
    assert doc_txt_fm.author == "Dr. Lin, Dr. Patel"
    assert "---" not in doc_txt_fm.text

    # 3. Document starting with a horizontal rule `---` followed by prose is NOT misparsed as YAML.
    hr_doc = (
        "---\n\n"
        "First section after a decorative thematic break at the top of the document.\n\n"
        "---\n\n"
        "Second section after another horizontal rule must remain completely intact.\n"
    )
    doc_hr = auto.clean(hr_doc, source_path=Path("hr.md"), rel_path="hr.md")
    assert "First section after a decorative thematic break" in doc_hr.text
    assert "Second section after another horizontal rule" in doc_hr.text
