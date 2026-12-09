"""Tests for the optional read-only CorpusVault MCP server (`corpusvault mcp`)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from corpusvault.cli import main as cli_main
from corpusvault.embedder import HashEmbedder
from corpusvault.eval import calibrate_store
from corpusvault.mcp_server import (
    CorpusVaultMCPService,
    MissingMCPDependencyError,
    create_mcp_server,
)
from corpusvault.pipeline import index_corpus

HAS_MCP = importlib.util.find_spec("mcp") is not None


@pytest.fixture()
def sample_mcp_vault(tmp_path: Path) -> tuple[Path, Path, HashEmbedder]:
    """Create a multi-document indexed SQLite vault using deterministic HashEmbedder."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()

    (corpus_dir / "raft.md").write_text(
        "---\n"
        "title: Consensus Runbook\n"
        "author: Ada Lovelace\n"
        "category: systems\n"
        "doc_id: ops/raft\n"
        "---\n"
        "# Leader Election\n\n"
        "When follower nodes stop receiving periodic heartbeat append entries from the "
        "active leader within the randomized election timeout window, a follower increments "
        "its term counter and requests votes from a quorum majority.\n\n"
        "# Log Replication\n\n"
        "Committed state machine commands are appended sequentially across quorum peers "
        "before acknowledging client writes so split-brain primaries cannot diverge.\n",
        encoding="utf-8",
    )
    (corpus_dir / "botany.md").write_text(
        "---\n"
        "title: Alpine Flora Notes\n"
        "author: Carl Linnaeus\n"
        "category: science\n"
        "doc_id: bio/flora\n"
        "---\n"
        "# Cushion Plants\n\n"
        "High-altitude tundra perennials grow in compact hemispherical mats close to rocky "
        "scree slopes to trap solar warmth and resist desiccating mountain winds.\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "vault.db"
    embedder = HashEmbedder(dimensions=64)
    summary = index_corpus(
        corpus_dir,
        db_path,
        embedder=embedder,
        cleaner="auto",
        chunker="structured",
    )
    assert summary.files_indexed == 2
    assert summary.errors == ()
    return db_path, corpus_dir, embedder


def test_cli_mcp_without_optional_dependency_exits_2_cleanly(
    sample_mcp_vault: tuple[Path, Path, HashEmbedder],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path, _, _ = sample_mcp_vault

    # Simulate an environment where `mcp` is not installed.
    for mod_name in list(sys.modules):
        if mod_name == "mcp" or mod_name.startswith("mcp."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "mcp", None)

    # Core CLI commands still work without `mcp`.
    rc_stats = cli_main(["stats", "--db", str(db_path)])
    assert rc_stats == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["documents"] == 2

    # `corpusvault mcp` prints a clear install message to stderr (zero stdout) and exits 2.
    rc_mcp = cli_main(["mcp", "--db", str(db_path)])
    captured = capsys.readouterr()
    assert rc_mcp == 2
    assert captured.out == ""
    assert 'pip install "corpusvault[mcp]"' in captured.err

    with pytest.raises(MissingMCPDependencyError, match=r'pip install "corpusvault\[mcp\]"'):
        create_mcp_server(db_path)


def test_mcp_service_tools_and_confidence_thresholds(
    sample_mcp_vault: tuple[Path, Path, HashEmbedder],
) -> None:
    db_path, corpus_dir, embedder = sample_mcp_vault
    svc = CorpusVaultMCPService(db_path, embedder=embedder)

    # 1. corpusvault_stats
    stats = svc.stats()
    assert stats["documents"] == 2
    assert stats["chunks"] >= 2
    assert stats["categories"] == {"science": 1, "systems": 1}
    assert stats["recommended_max_distance"] is None

    # 2. corpusvault_search (hybrid + metadata filters)
    hit = svc.search(
        "heartbeat election timeout quorum majority leader",
        top_k=3,
        mode="hybrid",
        category="systems",
    )
    assert hit["mode"] == "hybrid"
    assert hit["rejected_as_low_confidence"] is False
    assert len(hit["results"]) >= 1
    top = hit["results"][0]
    assert top["doc_id"] == "ops/raft"
    assert top["author"] == "Ada Lovelace"
    assert top["cosine_distance"] is not None

    # Verify character-span provenance matches raw file slice.
    raw_raft = (corpus_dir / "raft.md").read_text(encoding="utf-8")
    assert raw_raft[top["char_start"] : top["char_end"]].strip() != ""

    # 3. corpusvault_show (by chunk_id and by doc_id + chunk_index)
    shown_by_id = svc.show(chunk_id=top["chunk_id"], window=1)
    assert shown_by_id["doc_id"] == "ops/raft"
    assert shown_by_id["target_chunk_id"] == top["chunk_id"]
    assert any(ch["is_target"] for ch in shown_by_id["chunks"])

    shown_by_doc = svc.show(doc_id="ops/raft", chunk_index=0, window=1)
    assert shown_by_doc["doc_id"] == "ops/raft"
    assert shown_by_doc["target_chunk_index"] == 0

    # 4. Explicit max_distance confidence rejection
    rejected = svc.search(
        "quantum chromodynamics gluon lattice gauge theory",
        mode="vector",
        max_distance=0.0001,
    )
    assert rejected["rejected_as_low_confidence"] is True
    assert rejected["results"] == []
    assert rejected["effective_max_distance"] == 0.0001

    # 5. auto_threshold before calibration fails with actionable guidance
    with pytest.raises(ValueError, match="no calibrated threshold"):
        svc.search("leader election quorum", auto_threshold=True)

    with pytest.raises(ValueError, match="not both"):
        svc.search("leader election", max_distance=0.4, auto_threshold=True)

    with pytest.raises(ValueError, match="not supported for mode='bm25'"):
        svc.search("leader election", mode="bm25", auto_threshold=True)

    # Calibrate and write recommended_max_distance into DB meta, then verify auto_threshold.
    from corpusvault.store import CorpusVaultStore

    with CorpusVaultStore(db_path, read_only=False) as rw_store:
        report = calibrate_store(rw_store, embedder=embedder, samples=10, write_meta=True)

    auto_resp = svc.search(
        "heartbeat election timeout quorum majority leader",
        mode="hybrid",
        auto_threshold=True,
    )
    assert auto_resp["effective_max_distance"] == pytest.approx(
        report.recommended_max_distance, abs=1e-4
    )
    assert svc.stats()["recommended_max_distance"] == pytest.approx(
        report.recommended_max_distance, abs=1e-4
    )


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="POSIX non-root chmod test")
def test_mcp_service_enforces_strict_read_only_on_immutable_dir(
    sample_mcp_vault: tuple[Path, Path, HashEmbedder],
    tmp_path: Path,
) -> None:
    db_path, _, embedder = sample_mcp_vault
    ro_dir = tmp_path / "ro_mount"
    ro_dir.mkdir()
    ro_db = ro_dir / "vault.db"
    ro_db.write_bytes(db_path.read_bytes())

    digest_before = hashlib.sha256(ro_db.read_bytes()).hexdigest()
    ro_db.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        svc = CorpusVaultMCPService(ro_db, embedder=embedder)
        with svc._open_ro_store() as store:
            assert store.read_only is True
            query_only = int(store.conn.execute("PRAGMA query_only").fetchone()[0])
            assert query_only == 1

        assert svc.stats()["documents"] == 2
        res = svc.search("tundra perennials rocky scree slopes", mode="hybrid")
        assert len(res["results"]) >= 1
        assert res["results"][0]["doc_id"] == "bio/flora"
        ctx = svc.show(chunk_id=res["results"][0]["chunk_id"], window=1)
        assert ctx["doc_id"] == "bio/flora"

        # No -wal or -shm sidecars created, and database bytes remain untouched.
        assert [p.name for p in ro_dir.iterdir()] == ["vault.db"]
        assert hashlib.sha256(ro_db.read_bytes()).hexdigest() == digest_before
    finally:
        ro_dir.chmod(0o755)
        ro_db.chmod(0o644)


@pytest.mark.skipif(not HAS_MCP, reason="Optional mcp extra is not installed")
def test_mcp_server_registration_and_stdio_protocol_cleanliness(
    sample_mcp_vault: tuple[Path, Path, HashEmbedder],
) -> None:
    import anyio

    db_path, _, embedder = sample_mcp_vault
    server = create_mcp_server(db_path, embedder=embedder)

    async def _exercise_in_memory() -> None:
        tools = await server.list_tools()
        by_name = {t.name: t for t in tools}
        assert set(by_name) == {"corpusvault_search", "corpusvault_show", "corpusvault_stats"}
        for tool in by_name.values():
            if tool.annotations is not None:
                assert tool.annotations.read_only_hint is True
                assert tool.annotations.destructive_hint is False

        raw_stats = await server.call_tool("corpusvault_stats", {})
        stats_payload = _extract_tool_dict(raw_stats)
        assert stats_payload["documents"] == 2

        raw_search = await server.call_tool(
            "corpusvault_search",
            {"query": "heartbeat election timeout quorum", "top_k": 2, "mode": "hybrid"},
        )
        search_payload = _extract_tool_dict(raw_search)
        assert search_payload["results"][0]["doc_id"] == "ops/raft"

        cid = search_payload["results"][0]["chunk_id"]
        raw_show = await server.call_tool("corpusvault_show", {"chunk_id": cid, "window": 1})
        show_payload = _extract_tool_dict(raw_show)
        assert show_payload["target_chunk_id"] == cid

    anyio.run(_exercise_in_memory)

    # Spawn `python -m corpusvault.cli mcp --db ...` over real pipes and verify that EVERY
    # byte written to stdout is a valid JSON-RPC 2.0 frame (zero stray stdout logging).
    proc = subprocess.Popen(
        [sys.executable, "-m", "corpusvault.cli", "mcp", "--db", str(db_path), "--offline"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    frames_by_id: dict[int, dict[str, Any]] = {}
    try:
        assert proc.stdin is not None and proc.stdout is not None

        def _send(msg: dict[str, Any]) -> None:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()

        def _recv_frame() -> dict[str, Any]:
            assert proc.stdout is not None
            line = proc.stdout.readline()
            assert line, f"Unexpected EOF from mcp server; stderr={proc.stderr.read() if proc.stderr else ''}"
            parsed = json.loads(line)  # Fails immediately if any non-JSON text leaked to stdout
            assert parsed.get("jsonrpc") == "2.0"
            return dict(parsed)

        _send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-stdio-probe", "version": "0.1.0"},
                },
            }
        )
        frames_by_id[1] = _recv_frame()
        _send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        for req in (
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "corpusvault_stats", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "corpusvault_search",
                    "arguments": {"query": "election quorum", "mode": "bm25", "top_k": 2},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "corpusvault_show",
                    "arguments": {"doc_id": "ops/raft", "chunk_index": 0, "window": 1},
                },
            },
        ):
            _send(req)
            resp = _recv_frame()
            frames_by_id[int(resp["id"])] = resp

        proc.stdin.close()
        extra_tail = proc.stdout.read()
        for tail_line in extra_tail.splitlines():
            if tail_line.strip():
                tail_parsed = json.loads(tail_line)
                assert tail_parsed.get("jsonrpc") == "2.0"
        rc = proc.wait(timeout=10)
        stderr_out = proc.stderr.read() if proc.stderr else ""
        assert rc == 0, f"mcp server exited {rc}: {stderr_out}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert {1, 2, 3, 4, 5}.issubset(frames_by_id)
    listed_names = {t["name"] for t in frames_by_id[2]["result"]["tools"]}
    assert listed_names == {"corpusvault_search", "corpusvault_show", "corpusvault_stats"}

    wire_stats = json.loads(frames_by_id[3]["result"]["content"][0]["text"])
    assert wire_stats["documents"] == 2

    wire_search = json.loads(frames_by_id[4]["result"]["content"][0]["text"])
    assert wire_search["mode"] == "bm25"
    assert wire_search["results"][0]["doc_id"] == "ops/raft"

    wire_show = json.loads(frames_by_id[5]["result"]["content"][0]["text"])
    assert wire_show["doc_id"] == "ops/raft"
    assert wire_show["target_chunk_index"] == 0


@pytest.mark.semantic
@pytest.mark.skipif(not HAS_MCP, reason="Optional mcp extra is not installed")
def test_mcp_stdio_hybrid_fastembedder_emits_zero_stray_stdout(tmp_path: Path) -> None:
    from corpusvault.embedder import FastEmbedder

    offline_only = os.environ.get("CORPUSVAULT_OFFLINE_TESTS") == "1"
    try:
        fast_emb = FastEmbedder("BAAI/bge-small-en-v1.5", local_files_only=offline_only)
    except Exception as exc:
        pytest.skip(f"FastEmbed model BAAI/bge-small-en-v1.5 unavailable: {exc}")

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "raft.md").write_text(
        "# Consensus\n\nRaft leader election uses randomized timeouts and quorum votes.\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "fast_mcp.db"
    index_corpus(corpus_dir, db_path, embedder=fast_emb)

    proc = subprocess.Popen(
        [sys.executable, "-m", "corpusvault.cli", "mcp", "--db", str(db_path), "--offline"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest-hybrid-probe", "version": "0.1.0"},
                    },
                }
            )
            + "\n"
        )
        proc.stdin.flush()
        init_frame = json.loads(proc.stdout.readline())
        assert init_frame.get("jsonrpc") == "2.0"

        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "corpusvault_search",
                        "arguments": {"query": "quorum leader election", "mode": "hybrid", "top_k": 1},
                    },
                }
            )
            + "\n"
        )
        proc.stdin.flush()
        call_frame = json.loads(proc.stdout.readline())
        assert call_frame.get("jsonrpc") == "2.0"
        payload = json.loads(call_frame["result"]["content"][0]["text"])
        assert payload["mode"] == "hybrid"
        assert payload["results"][0]["doc_id"] == "raft.md"

        proc.stdin.close()
        extra_tail = proc.stdout.read()
        for tail_line in extra_tail.splitlines():
            if tail_line.strip():
                assert json.loads(tail_line).get("jsonrpc") == "2.0"
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def _extract_tool_dict(call_result: Any) -> dict[str, Any]:
    """Normalize tool return value across mcp 1.x and mcp 2.x call_tool APIs."""
    if hasattr(call_result, "structured_content") and isinstance(
        call_result.structured_content, dict
    ):
        return dict(call_result.structured_content)
    if hasattr(call_result, "content") and call_result.content:
        return dict(json.loads(call_result.content[0].text))
    if isinstance(call_result, tuple) and len(call_result) == 2 and isinstance(call_result[1], dict):
        return dict(call_result[1])
    if isinstance(call_result, list) and call_result:
        return dict(json.loads(call_result[0].text))
    raise AssertionError(f"Unexpected call_tool result shape: {call_result!r}")
