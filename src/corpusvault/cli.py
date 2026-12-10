"""Command-line interface for corpusvault."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from corpusvault import __version__
from corpusvault.chunker import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHARS,
    DEFAULT_MIN_WORDS,
    DEFAULT_TARGET_CHARS,
    Chunker,
    StructuredChunker,
)
from corpusvault.embedder import FastEmbedder
from corpusvault.eval import (
    DEFAULT_MIN_NEGATIVE_DISTANCE,
    calibrate_store,
    evaluate_store,
    format_ablation_markdown,
    format_calibration_summary,
    generate_starter_eval_suite,
    load_eval_queries,
    load_negative_probes,
)
from corpusvault.mcp_server import MissingMCPDependencyError, run_mcp_server
from corpusvault.pipeline import DEFAULT_EXTENSIONS, index_corpus
from corpusvault.retrieval import VECTOR_MODES
from corpusvault.store import (
    ChunkContext,
    CorpusVaultStore,
    SearchResponse,
    run_search,
    validate_non_negative_float,
)

_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u200e\u200f\u061c]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _make_embedder(
    args: argparse.Namespace,
    model_name: str,
    *,
    dimensions: int | None = None,
    **kwargs: Any,
) -> FastEmbedder:
    if dimensions is not None:
        kwargs["dimensions"] = dimensions
    return FastEmbedder(
        model_name=model_name,
        cache_dir=args.cache_dir,
        local_files_only=args.offline,
        **kwargs,
    )


def _sanitize_terminal_text(text: str) -> str:
    """Strip terminal escape sequences, control chars, and BiDi overrides for safe display."""
    cleaned = _ANSI_OSC_RE.sub("", text)
    cleaned = _ANSI_CSI_RE.sub("", cleaned)
    cleaned = _BIDI_OVERRIDE_RE.sub("", cleaned)
    return _CONTROL_CHAR_RE.sub(" ", cleaned)


def _build_cli_chunker(args: argparse.Namespace) -> Chunker | str:
    custom_vals = (args.target_chars, args.max_chars, args.min_chars, args.min_words)
    if all(v is None for v in custom_vals):
        return str(args.chunker)
    if args.chunker != "structured":
        raise ValueError(
            "--target-chars, --max-chars, --min-chars, and --min-words "
            "apply only when --chunker is 'structured'."
        )
    if args.target_chars is not None and args.max_chars is not None:
        target_chars, max_chars = args.target_chars, args.max_chars
    elif args.target_chars is not None:
        target_chars = args.target_chars
        max_chars = max(DEFAULT_MAX_CHARS, target_chars)
    elif args.max_chars is not None:
        max_chars = args.max_chars
        target_chars = (
            min(DEFAULT_TARGET_CHARS, max_chars)
            if max_chars > 0
            else DEFAULT_TARGET_CHARS
        )
    else:
        target_chars, max_chars = DEFAULT_TARGET_CHARS, DEFAULT_MAX_CHARS

    min_chars = DEFAULT_MIN_CHARS if args.min_chars is None else args.min_chars
    min_words = DEFAULT_MIN_WORDS if args.min_words is None else args.min_words
    return StructuredChunker(
        target_chars=target_chars,
        max_chars=max_chars,
        min_chars=min_chars,
        min_words=min_words,
    )


def _cmd_index(args: argparse.Namespace) -> int:
    chunker = _build_cli_chunker(args)
    embedder = _make_embedder(args, args.model, batch_size=args.batch_size)

    def _progress(i: int, total: int, msg: str) -> None:
        if not args.quiet:
            print(f"[{i}/{total}] {_sanitize_terminal_text(msg)}", file=sys.stderr)

    summary = index_corpus(
        args.corpus,
        args.db,
        embedder=embedder,
        cleaner=args.cleaner,
        chunker=chunker,
        fts_tokenizer=args.fts_tokenizer,
        metadata_path=args.metadata,
        limit=args.limit,
        extensions=tuple(args.extensions),
        prune=args.prune,
        max_file_bytes=args.max_file_mb * 1024 * 1024,
        progress_cb=_progress,
    )
    print(
        json.dumps(
            {"db": str(Path(args.db).resolve()), **summary.to_dict()},
            indent=2,
        )
    )
    return 1 if summary.errors else 0


def _print_search_response(
    resp: SearchResponse, *, as_json: bool, max_distance: float | None
) -> None:
    if as_json:
        print(json.dumps(resp.to_dict(), indent=2))
        return

    if resp.rejected_as_low_confidence:
        best_str = (
            f"{resp.best_cosine_distance:.3f}"
            if resp.best_cosine_distance is not None
            else "n/a"
        )
        print(
            f"No confident match in corpus (best cosine distance={best_str} "
            f"> threshold={max_distance:.3f})."
        )
        return

    if not resp.results:
        print("No matching passages found.")
        return

    for rank, r in enumerate(resp.results, start=1):
        dist_str = f"cos_dist={r.cosine_distance:.3f}" if r.cosine_distance is not None else "bm25"
        title = _sanitize_terminal_text(r.title)
        doc_id = _sanitize_terminal_text(r.doc_id)
        sec_str = f" | {_sanitize_terminal_text(r.section)}" if r.section else ""
        src_path = _sanitize_terminal_text(r.source_path)
        print(f"[{rank}] {title} ({doc_id}){sec_str}  [{dist_str}, score={r.score:.4f}]")
        print(
            f"    source: {src_path} (chunk #{r.chunk_index}, id={r.chunk_id}, "
            f"chars {r.char_start}-{r.char_end})"
        )
        snippet = _sanitize_terminal_text(r.text.replace("\n", " "))
        if len(snippet) > 360:
            snippet = snippet[:357] + "..."
        print(f"    {snippet}\n")


def _cmd_search(args: argparse.Namespace) -> int:
    with CorpusVaultStore(args.db, read_only=True) as store:
        resp, effective_max_dist = run_search(
            store,
            args.query,
            mode=args.mode,
            top_k=args.top_k,
            category=args.category,
            author=args.author,
            doc_id=args.doc_id,
            max_distance=args.max_distance,
            auto_threshold=args.auto_threshold,
            model_override=args.model,
            embedder=lambda model, dims: _make_embedder(args, model, dimensions=dims),
        )

    _print_search_response(resp, as_json=args.json, max_distance=effective_max_dist)
    return 0


def _print_chunk_context(ctx: ChunkContext, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(ctx.to_dict(), indent=2))
        return

    title = _sanitize_terminal_text(ctx.title)
    doc_id = _sanitize_terminal_text(ctx.doc_id)
    author = _sanitize_terminal_text(ctx.author)
    category = _sanitize_terminal_text(ctx.category)
    src_path = _sanitize_terminal_text(ctx.source_path)
    print(f"{title} ({doc_id}) — author: {author} | category: {category}")
    print(f"source: {src_path} | total chunks: {ctx.total_document_chunks}\n")

    for ch in ctx.chunks:
        marker = ">>>" if ch.is_target else "---"
        target_tag = " [target]" if ch.is_target else ""
        sec_str = f" | {_sanitize_terminal_text(ch.section)}" if ch.section else ""
        print(
            f"{marker} chunk #{ch.chunk_index} (id={ch.chunk_id}, "
            f"chars {ch.char_start}-{ch.char_end}){sec_str}{target_tag}"
        )
        print(_sanitize_terminal_text(ch.text))
        print()


def _cmd_show(args: argparse.Namespace) -> int:
    with CorpusVaultStore(args.db, read_only=True) as store:
        ctx = store.get_chunk_context(
            chunk_id=args.chunk_id,
            doc_id=args.doc_id,
            chunk_index=args.chunk_index,
            window=args.window,
        )
    _print_chunk_context(ctx, as_json=args.json)
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    with CorpusVaultStore(args.db, read_only=True) as store:
        print(json.dumps(store.stats(), indent=2))
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    return run_mcp_server(
        args.db,
        model=args.model,
        cache_dir=args.cache_dir,
        offline=args.offline,
    )


def _cmd_calibrate(args: argparse.Namespace) -> int:
    db_file = Path(args.db)
    if not db_file.is_file():
        raise FileNotFoundError(f"CorpusVault database not found: {db_file}")

    negatives = load_negative_probes(args.negatives) if args.negatives else None
    with CorpusVaultStore(db_file, read_only=not args.write_meta) as store:
        model_name = store.resolve_embedding_model(args.model, required=True)
        stored_dims = int(store.get_meta("dimensions") or 0) or None
        embedder = _make_embedder(args, str(model_name), dimensions=stored_dims)
        report = calibrate_store(
            store,
            embedder=embedder,
            samples=args.samples,
            negative_queries=negatives,
            write_meta=args.write_meta,
        )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(_sanitize_terminal_text(format_calibration_summary(report)))
    return 0


def _validate_rate_gate(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    val = validate_non_negative_float(value, name)
    if val > 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0, got {value!r}.")
    return val


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.init:
        if len(args.db) != 1:
            raise ValueError("--init requires exactly one --db path.")
        if not args.out:
            raise ValueError("--init requires --out <path>.")
        if args.queries is not None:
            raise ValueError("Cannot combine --init with --queries.")
        out_path = Path(args.out)
        if out_path.exists() and not args.force:
            raise FileExistsError(
                f"Refusing to overwrite existing eval file {out_path} (pass --force to overwrite)."
            )
        with CorpusVaultStore(args.db[0], read_only=True) as store:
            suite = generate_starter_eval_suite(store, count=args.count)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "out": str(out_path.resolve()),
                    "queries_written": len(suite["queries"]),
                },
                indent=2,
            )
        )
        return 0

    min_hit = _validate_rate_gate(args.min_hit_rate, "--min-hit-rate")
    min_neg_rej = _validate_rate_gate(args.min_neg_reject_rate, "--min-neg-reject-rate")
    if not args.queries:
        raise ValueError("--queries is required unless --init is specified.")

    queries = load_eval_queries(args.queries)
    reports = []
    embedder_cache: dict[str, FastEmbedder] = {}

    for db_path in args.db:
        with CorpusVaultStore(db_path, read_only=True) as store:
            model_name = str(store.resolve_embedding_model(required=True))
            need_embedder = any(m in VECTOR_MODES for m in args.modes)
            embedder: FastEmbedder | None = None
            if need_embedder:
                if model_name not in embedder_cache:
                    stored_dims = int(store.get_meta("dimensions") or 0) or None
                    embedder_cache[model_name] = _make_embedder(
                        args, model_name, dimensions=stored_dims
                    )
                embedder = embedder_cache[model_name]

            chunker_name = store.get_meta("chunker") or Path(db_path).stem
            for mode in args.modes:
                reports.append(
                    evaluate_store(
                        store,
                        embedder=embedder,
                        queries=queries,
                        mode=mode,
                        top_k=args.top_k,
                        min_negative_cosine_distance=args.min_neg_distance,
                        label=f"{Path(db_path).stem} ({chunker_name})",
                    )
                )

    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        print(format_ablation_markdown(reports))

    gate_failures: list[str] = []
    for rep in reports:
        if min_hit is not None and rep.positive_count > 0 and rep.positive_hit_rate < min_hit:
            gate_failures.append(
                f"{rep.label} [{rep.mode}]: Hit@{rep.top_k}={rep.positive_hit_rate:.4f} "
                f"< --min-hit-rate {min_hit:.4f}"
            )
        if (
            min_neg_rej is not None
            and rep.negative_count > 0
            and rep.negative_rejection_rate < min_neg_rej
        ):
            gate_failures.append(
                f"{rep.label} [{rep.mode}]: NegReject={rep.negative_rejection_rate:.4f} "
                f"< --min-neg-reject-rate {min_neg_rej:.4f}"
            )
    if gate_failures:
        for msg in gate_failures:
            print(
                f"corpusvault quality gate failed: {_sanitize_terminal_text(msg)}",
                file=sys.stderr,
            )
        return 1
    return 0


def _add_model_cache_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--cache-dir", default=None, help="Local directory for cached ONNX models."
    )
    subparser.add_argument(
        "--offline",
        action="store_true",
        help="Require cached local model files only (never contact Hugging Face).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="corpusvault",
        description="Local, zero-leakage hybrid semantic search & retrieval evaluation (SQLite).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"corpusvault {__version__}",
        help="Print the installed version and exit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Index a directory of text files into a SQLite vault.")
    p_idx.add_argument("--corpus", required=True, help="Directory (or file) of text/Markdown files.")
    p_idx.add_argument("--db", required=True, help="Output SQLite database path.")
    p_idx.add_argument(
        "--cleaner",
        default="auto",
        choices=["auto", "gutenberg", "markdown", "generic"],
        help="Text cleaner mode (default: auto).",
    )
    p_idx.add_argument(
        "--chunker", default="structured", choices=["structured", "naive"],
        help="Chunking strategy (default: structured).",
    )
    p_idx.add_argument(
        "--fts-tokenizer",
        default="porter",
        choices=["porter", "unicode61", "trigram"],
        help="FTS5 tokenizer for BM25 lexical search (default: porter).",
    )
    p_idx.add_argument(
        "--extensions",
        nargs="+",
        default=list(DEFAULT_EXTENSIONS),
        help="File extensions to discover and index (default: .txt .md).",
    )
    p_idx.add_argument(
        "--target-chars",
        type=int,
        default=None,
        help=(
            f"Target chunk size in characters for structured chunker "
            f"(default: {DEFAULT_TARGET_CHARS})."
        ),
    )
    p_idx.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help=(
            f"Maximum chunk size in characters for structured chunker "
            f"(default: {DEFAULT_MAX_CHARS})."
        ),
    )
    p_idx.add_argument(
        "--min-chars",
        type=int,
        default=None,
        help=(
            f"Minimum multi-paragraph chunk size in characters "
            f"(default: {DEFAULT_MIN_CHARS})."
        ),
    )
    p_idx.add_argument(
        "--min-words",
        type=int,
        default=None,
        help=(
            f"Minimum multi-paragraph chunk length in words "
            f"(default: {DEFAULT_MIN_WORDS})."
        ),
    )
    p_idx.add_argument("--metadata", default=None, help="Optional JSON or CSV metadata file.")
    p_idx.add_argument("--model", default="BAAI/bge-small-en-v1.5", help="FastEmbed model name.")
    p_idx.add_argument("--batch-size", type=int, default=16, help="Embedding batch size.")
    p_idx.add_argument("--limit", type=int, default=None, help="Optional max files to index.")
    p_idx.add_argument(
        "--max-file-mb",
        type=int,
        default=100,
        help="Maximum size per corpus file in MiB (default: 100).",
    )
    p_idx.add_argument(
        "--prune", action="store_true",
        help=(
            "Remove indexed documents from this corpus root whose source files are gone. "
            "Refused for single-file corpora and for scans that find no files."
        ),
    )
    _add_model_cache_args(p_idx)
    p_idx.add_argument("--quiet", action="store_true", help="Suppress per-file progress output.")
    p_idx.set_defaults(func=_cmd_index)

    p_search = sub.add_parser("search", help="Query a CorpusVault SQLite database.")
    p_search.add_argument("--db", required=True, help="SQLite database path.")
    p_search.add_argument("query", help="Search query string.")
    p_search.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5).")
    p_search.add_argument(
        "--mode", default="hybrid", choices=["hybrid", "vector", "bm25"],
        help="Retrieval mode (default: hybrid).",
    )
    p_search.add_argument("--category", default=None, help="Filter by document category.")
    p_search.add_argument("--author", default=None, help="Filter by author substring.")
    p_search.add_argument("--doc-id", default=None, help="Filter by exact doc_id.")
    p_search.add_argument(
        "--max-distance", type=float, default=None,
        help="Reject results if best cosine distance exceeds this threshold.",
    )
    p_search.add_argument(
        "--auto-threshold",
        action="store_true",
        help="Use calibrated recommended_max_distance persisted in database metadata.",
    )
    p_search.add_argument("--model", default=None, help="Override embedding model name.")
    _add_model_cache_args(p_search)
    p_search.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_search.set_defaults(func=_cmd_search)

    p_show = sub.add_parser(
        "show",
        help="Inspect a stored passage chunk and its surrounding document context.",
    )
    p_show.add_argument("--db", required=True, help="SQLite database path.")
    p_show.add_argument(
        "--chunk-id", type=int, default=None, help="Target chunk_id from search output."
    )
    p_show.add_argument(
        "--doc-id", default=None, help="Target document ID (use together with --chunk)."
    )
    p_show.add_argument(
        "--chunk",
        "--chunk-index",
        dest="chunk_index",
        type=int,
        default=None,
        help="Target 0-based chunk index within --doc-id.",
    )
    p_show.add_argument(
        "--window",
        type=int,
        default=1,
        help="Neighboring chunks to include before and after target (default: 1).",
    )
    p_show.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_show.set_defaults(func=_cmd_show)

    p_stats = sub.add_parser("stats", help="Show vault statistics.")
    p_stats.add_argument("--db", required=True, help="SQLite database path.")
    p_stats.set_defaults(func=_cmd_stats)

    p_cal = sub.add_parser(
        "calibrate",
        help="Calibrate a corpus-specific out-of-domain cosine distance threshold.",
    )
    p_cal.add_argument("--db", required=True, help="SQLite database path.")
    p_cal.add_argument(
        "--samples",
        type=int,
        default=50,
        help="Number of positive corpus chunks to sample (default: 50).",
    )
    p_cal.add_argument(
        "--negatives",
        default=None,
        help="Optional JSON or text file of out-of-domain negative queries.",
    )
    p_cal.add_argument(
        "--write-meta",
        action="store_true",
        help="Persist recommended_max_distance into the database meta table.",
    )
    p_cal.add_argument("--model", default=None, help="Override embedding model name.")
    _add_model_cache_args(p_cal)
    p_cal.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_eval = sub.add_parser(
        "eval",
        help="Run retrieval evaluation & ablation (or --init a starter eval suite).",
    )
    p_eval.add_argument("--db", required=True, nargs="+", help="One or more SQLite vault paths.")
    p_eval.add_argument(
        "--queries", default=None, help="Path to JSON eval query suite (required unless --init)."
    )
    p_eval.add_argument(
        "--init",
        action="store_true",
        help="Bootstrap a starter JSON evaluation template sampled from --db.",
    )
    p_eval.add_argument(
        "--out", default=None, help="Output JSON path when running with --init."
    )
    p_eval.add_argument(
        "--count",
        type=int,
        default=15,
        help="Number of positive passage slots to sample with --init (default: 15).",
    )
    p_eval.add_argument(
        "--force",
        action="store_true",
        help="Overwrite --out if it already exists when running with --init.",
    )
    p_eval.add_argument(
        "--modes", nargs="+", default=["vector", "bm25", "hybrid"],
        choices=["vector", "bm25", "hybrid"],
        help="Modes to evaluate (default: vector bm25 hybrid).",
    )
    p_eval.add_argument("--top-k", type=int, default=5, help="Top-K cutoff (default: 5).")
    p_eval.add_argument(
        "--min-neg-distance",
        type=float,
        default=None,
        help="Minimum best cosine distance required to pass negative queries "
        f"(defaults to DB calibrated recommended_max_distance, or "
        f"{DEFAULT_MIN_NEGATIVE_DISTANCE} if uncalibrated).",
    )
    p_eval.add_argument(
        "--min-hit-rate",
        type=float,
        default=None,
        help="CI quality gate: exit 1 if positive Hit@K falls below this ratio (0.0-1.0).",
    )
    p_eval.add_argument(
        "--min-neg-reject-rate",
        type=float,
        default=None,
        help="CI quality gate: exit 1 if negative rejection rate falls below this ratio (0.0-1.0).",
    )
    _add_model_cache_args(p_eval)
    p_eval.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_eval.set_defaults(func=_cmd_eval)

    p_mcp = sub.add_parser(
        "mcp",
        help="Run a read-only Model Context Protocol (MCP) server over stdio (requires corpusvault[mcp]).",
    )
    p_mcp.add_argument("--db", required=True, help="SQLite database path (opened read-only).")
    p_mcp.add_argument("--model", default=None, help="Override embedding model name.")
    _add_model_cache_args(p_mcp)
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        OSError,
        ValueError,
        sqlite3.Error,
        json.JSONDecodeError,
        csv.Error,
        UnicodeError,
        MissingMCPDependencyError,
    ) as exc:
        print(f"corpusvault error: {_sanitize_terminal_text(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
