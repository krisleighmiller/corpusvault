"""Verification tests for the 260-book Project Gutenberg benchmark suite and examples."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from corpusvault.eval import load_eval_queries

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks" / "gutenberg"
WORD_RE = re.compile(r"[a-z0-9]+")


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    toks = WORD_RE.findall(text.lower())
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _load_fetch_module():
    spec = importlib.util.spec_from_file_location(
        "fetch_corpus", BENCH_DIR / "fetch_corpus.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gutenberg_manifest_and_eval_queries_schema_and_ordering():
    manifest = json.loads((BENCH_DIR / "manifest.json").read_text(encoding="utf-8"))
    works = manifest["works"]
    assert 250 <= len(works) <= 300
    assert manifest["count"] == len(works)

    ebook_ids = [int(w["ebook_id"]) for w in works]
    assert ebook_ids == sorted(set(ebook_ids)), "manifest works must be unique and in ascending order"

    doc_ids = {w["doc_id"] for w in works}
    for w in works:
        assert w["doc_id"] == f"pg{w['ebook_id']}"
        assert w["rel_path"] == f"{w['ebook_id']}/pg{w['ebook_id']}.txt"
        assert len(w["sha256"]) == 64

    queries = load_eval_queries(BENCH_DIR / "eval_queries.json")
    positives = [q for q in queries if q.kind == "positive"]
    negatives = [q for q in queries if q.kind == "negative"]
    assert 25 <= len(positives) <= 30
    assert len(negatives) == 10

    for q in positives:
        assert set(q.expected_doc_ids).issubset(doc_ids)

    # Also verify the custom schema example under examples/.
    example_queries = load_eval_queries(REPO_ROOT / "examples" / "custom_eval_queries.json")
    assert len(example_queries) >= 4
    assert not (REPO_ROOT / "examples" / "sample_eval_queries.json").exists()


def test_fetch_corpus_stages_from_local_mirror_and_enforces_sha256(tmp_path: Path):
    fetch_mod = _load_fetch_module()

    body_a = b"Project Gutenberg sample text A"
    body_b = b"Project Gutenberg sample text B"
    mirror = tmp_path / "mirror"
    (mirror / "101").mkdir(parents=True)
    (mirror / "202").mkdir(parents=True)
    (mirror / "101" / "pg101.txt").write_bytes(body_a)
    (mirror / "202" / "pg202.txt").write_bytes(body_b)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "name": "mini",
                "count": 2,
                "works": [
                    {
                        "ebook_id": "101",
                        "doc_id": "pg101",
                        "rel_path": "101/pg101.txt",
                        "title": "Work A",
                        "sha256": hashlib.sha256(body_a).hexdigest(),
                    },
                    {
                        "ebook_id": "202",
                        "doc_id": "pg202",
                        "rel_path": "202/pg202.txt",
                        "title": "Work B",
                        "sha256": hashlib.sha256(body_b).hexdigest(),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "staged"
    first = fetch_mod.stage_corpus(
        manifest_path=manifest_path, out_dir=out_dir, local_mirror=mirror, workers=2
    )
    assert first["staged_new"] == 2
    assert first["skipped_verified"] == 0

    # Idempotent re-run skips already verified files.
    second = fetch_mod.stage_corpus(
        manifest_path=manifest_path, out_dir=out_dir, local_mirror=mirror, workers=2
    )
    assert second["staged_new"] == 0
    assert second["skipped_verified"] == 2

    # Tampered mirror file triggers strict SHA-256 ValueError when re-staging.
    (out_dir / "202" / "pg202.txt").unlink()
    (mirror / "202" / "pg202.txt").write_bytes(b"corrupted bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_mod.stage_corpus(
            manifest_path=manifest_path, out_dir=out_dir, local_mirror=mirror, workers=2
        )


def test_fetch_corpus_rejects_path_traversal_bad_ebook_id_and_oversized_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import io

    fetch_mod = _load_fetch_module()
    mirror = tmp_path / "mirror"
    (mirror / "101").mkdir(parents=True)
    body = b"Project Gutenberg sample text"
    (mirror / "101" / "pg101.txt").write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()

    # 1. Path traversal in rel_path must be refused before touching disk outside out_dir.
    escape_target = tmp_path / "escaped.txt"
    bad_rel_manifest = tmp_path / "bad_rel.json"
    bad_rel_manifest.write_text(
        json.dumps(
            {
                "name": "bad-rel",
                "count": 1,
                "works": [
                    {
                        "ebook_id": "101",
                        "doc_id": "pg101",
                        "rel_path": "../escaped.txt",
                        "title": "Escape",
                        "sha256": digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="rel_path"):
        fetch_mod.stage_corpus(
            manifest_path=bad_rel_manifest,
            out_dir=tmp_path / "staged",
            local_mirror=mirror,
            strict_hashes=False,
        )
    assert not escape_target.exists()

    # 2. Non-numeric ebook_id must be refused.
    bad_id_manifest = tmp_path / "bad_id.json"
    bad_id_manifest.write_text(
        json.dumps(
            {
                "name": "bad-id",
                "count": 1,
                "works": [
                    {
                        "ebook_id": "../101",
                        "doc_id": "pg101",
                        "rel_path": "101/pg101.txt",
                        "title": "Bad ID",
                        "sha256": digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ebook_id"):
        fetch_mod.stage_corpus(
            manifest_path=bad_id_manifest,
            out_dir=tmp_path / "staged2",
            local_mirror=mirror,
            strict_hashes=False,
        )

    # 3. Oversized HTTP response must be bounded rather than read without limit.
    class _FakeOversizedResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(
        fetch_mod.urllib.request,
        "urlopen",
        lambda *_a, **_kw: _FakeOversizedResp(b"x" * 2048),
    )
    with pytest.raises(ValueError, match="exceeds maximum download size"):
        fetch_mod._download_pg_bytes("101", max_bytes=1024)


def test_benchmark_queries_contain_zero_verbatim_5grams_from_target_books():
    staged_root = REPO_ROOT / "data" / "gutenberg_benchmark"
    if not staged_root.is_dir():
        pytest.skip("data/gutenberg_benchmark not staged locally")

    queries = load_eval_queries(BENCH_DIR / "eval_queries.json")
    positives = [q for q in queries if q.kind == "positive"]

    target_5grams: dict[str, set[tuple[str, ...]]] = {}
    for q in positives:
        for doc_id in q.expected_doc_ids:
            if doc_id not in target_5grams:
                eid = doc_id.removeprefix("pg")
                book_file = staged_root / eid / f"pg{eid}.txt"
                if book_file.is_file():
                    target_5grams[doc_id] = _ngrams(
                        book_file.read_text(encoding="utf-8", errors="ignore"), 5
                    )
        q_5grams = _ngrams(q.query, 5)
        for doc_id in q.expected_doc_ids:
            overlap = q_5grams & target_5grams.get(doc_id, set())
            assert not overlap, f"{q.id} shares verbatim 5-gram {overlap} with {doc_id}"
