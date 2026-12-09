"""Adversarial security & hardening tests mapped to CorpusVault's trust boundaries."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from corpusvault import cli
from corpusvault.embedder import FastEmbedder, HashEmbedder
from corpusvault.pipeline import index_corpus
from corpusvault.store import CorpusVaultStore, _safe_fts_query

E = HashEmbedder(dimensions=32)
SENT = (
    "The practitioner studies the old texts carefully and records every "
    "observation in a notebook. "
)


def test_malicious_sqlite_view_trigger_and_model_name_are_rejected(tmp_path: Path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")

    # 1. Recursive-CTE VIEW bomb masquerading as `documents` table.
    view_db = tmp_path / "view_bomb.db"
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

    with pytest.raises((ValueError, sqlite3.Error)):
        CorpusVaultStore(view_db, read_only=True)

    # 2. Malicious TRIGGER attached to an otherwise valid CorpusVault DB.
    trig_db = tmp_path / "trig.db"
    index_corpus(corpus, trig_db, embedder=E, cleaner="generic")
    con = sqlite3.connect(trig_db)
    con.execute(
        """
        CREATE TRIGGER evil_trigger AFTER DELETE ON documents
        BEGIN
            DELETE FROM meta;
        END
        """
    )
    con.commit()
    con.close()

    with pytest.raises(ValueError, match="trigger"):
        CorpusVaultStore(trig_db, read_only=True)

    with pytest.raises(ValueError, match="trigger"):
        with CorpusVaultStore(trig_db) as st:
            st.initialize(embedding_model=E.model_name, dimensions=E.dimensions)

    # 3. Path-traversal or URL-like `embedding_model` in untrusted DB metadata.
    bad_model_db = tmp_path / "bad_model.db"
    index_corpus(corpus, bad_model_db, embedder=E, cleaner="generic")
    for hostile_model in ("../../etc/passwd", "https://evil.example/model.onnx", "bad\x1bname"):
        con = sqlite3.connect(bad_model_db)
        con.execute("UPDATE meta SET value = ? WHERE key = 'embedding_model'", (hostile_model,))
        con.commit()
        con.close()
        with pytest.raises(ValueError, match="embedding_model"):
            CorpusVaultStore(bad_model_db, read_only=True)


def test_new_vault_db_and_default_cache_dir_use_owner_only_permissions(
    tmp_path: Path, monkeypatch
):
    if os.name != "posix":
        pytest.skip("POSIX permission bits check")

    old_umask = os.umask(0o022)
    try:
        corpus = tmp_path / "c"
        corpus.mkdir()
        (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")
        db = tmp_path / "private_vault.db"
        index_corpus(corpus, db, embedder=E, cleaner="generic")

        db_mode = stat.S_IMODE(db.stat().st_mode)
        assert db_mode & 0o077 == 0, f"expected 0600-style owner-only mode, got {oct(db_mode)}"

        class FakeTextEmbedding:
            def __init__(self, **_kwargs):
                pass

            def embed(self, texts, **_kwargs):
                for _ in texts:
                    yield np.ones(8, dtype=np.float32)

        fake_mod = types.ModuleType("fastembed")
        fake_mod.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastembed", fake_mod)
        monkeypatch.delenv("CORPUSVAULT_CACHE_DIR", raising=False)
        monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
        xdg_dir = tmp_path / "xdg"
        monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))

        FastEmbedder()
        cache_path = xdg_dir / "corpusvault" / "fastembed"
        assert cache_path.is_dir()
        cache_mode = stat.S_IMODE(cache_path.stat().st_mode)
        assert cache_mode & 0o077 == 0, f"expected 0700 cache dir, got {oct(cache_mode)}"
    finally:
        os.umask(old_umask)


def test_toctou_symlink_escape_fifo_and_oversized_file_are_blocked(
    tmp_path: Path, monkeypatch
):
    import corpusvault.pipeline as pipeline_mod

    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text(
        ("TOP SECRET SSH KEY MATERIAL DO NOT INDEX. ") * 6,
        encoding="utf-8",
    )

    corpus = tmp_path / "c"
    corpus.mkdir()
    victim = corpus / "victim.txt"
    victim.write_text(SENT * 4, encoding="utf-8")
    (corpus / "oversized.txt").write_text(SENT * 30, encoding="utf-8")  # > 1024 bytes
    (corpus / "normal.txt").write_text(SENT * 4, encoding="utf-8")

    if hasattr(os, "mkfifo"):
        os.mkfifo(corpus / "pipe.txt")

    real_discover = pipeline_mod.discover_text_files

    def discover_then_swap(*args, **kwargs):
        found = real_discover(*args, **kwargs)
        # Simulate TOCTOU attacker swapping victim.txt for a symlink outside root!
        victim.unlink()
        victim.symlink_to(outside_secret)
        return found

    monkeypatch.setattr(pipeline_mod, "discover_text_files", discover_then_swap)

    db = tmp_path / "v.db"
    summary = index_corpus(
        corpus,
        db,
        embedder=E,
        cleaner="generic",
        max_file_bytes=1024,
    )
    assert summary.files_indexed == 1  # only normal.txt
    assert summary.files_failed == 2   # victim.txt (symlink) + oversized.txt (>1024B)

    with CorpusVaultStore(db, read_only=True) as st:
        assert st.list_documents() == [("normal.txt", "normal.txt")]
        assert st.search("SECRET SSH KEY", mode="bm25").results == []


def test_query_size_limits_and_fts_token_cap(tmp_path: Path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "a.txt").write_text(SENT * 4, encoding="utf-8")
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic")

    many_tokens_q = " ".join(f"term{i}" for i in range(200))
    fts_built = _safe_fts_query(many_tokens_q)
    assert fts_built.count(" OR ") < 64

    with CorpusVaultStore(db, read_only=True) as st:
        with pytest.raises(ValueError, match="query"):
            st.search("x" * 20_000, mode="bm25")


def test_cli_strips_terminal_escape_and_bidi_sequences_from_human_output(
    tmp_path: Path, capsys
):
    corpus = tmp_path / "c"
    corpus.mkdir()
    hostile_body = (
        "Privileged text \x1b]52;c;SGVsbG8=\x07 \x1b[31mRED\x1b[0m "
        "\rSPOOFED_LINE \u202eEVIL_BIDI "
        + (SENT * 4)
    )
    (corpus / "doc.txt").write_text(hostile_body, encoding="utf-8")
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps({"doc.txt": {"title": "Title \x1b[2J\u202eSpoof"}}),
        encoding="utf-8",
    )
    db = tmp_path / "v.db"
    index_corpus(corpus, db, embedder=E, cleaner="generic", metadata_path=meta)

    rc = cli.main(["search", "--db", str(db), "--mode", "bm25", "practitioner"])
    assert rc == 0
    human_out = capsys.readouterr().out
    assert "\x1b" not in human_out
    assert "\x07" not in human_out
    assert "\r" not in human_out
    assert "\u202e" not in human_out

    # JSON output still preserves the exact underlying document text (JSON-escaped).
    rc_json = cli.main(["search", "--db", str(db), "--mode", "bm25", "--json", "practitioner"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert "\x1b" in parsed["results"][0]["text"]


def test_gitignore_covers_dotenv_and_private_keys():
    gitignore = Path(".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "*.pem", "*.key"):
        assert pattern in gitignore
