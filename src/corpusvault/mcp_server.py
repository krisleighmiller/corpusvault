"""Optional read-only MCP (Model Context Protocol) stdio server for CorpusVault.

Exposes three read-only tools over stdio (`corpusvault_search`, `corpusvault_show`,
and `corpusvault_stats`) backed by `CorpusVaultStore(..., read_only=True)`.
Core `corpusvault` imports never require `mcp`; installing `corpusvault[mcp]` enables
`corpusvault mcp --db vault.db`.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Literal

from corpusvault import __version__
from corpusvault.embedder import Embedder, FastEmbedder
from corpusvault.store import CorpusVaultStore, run_search

MCP_INSTALL_HINT = (
    'Optional MCP server dependencies are not installed. '
    'Install them with: pip install "corpusvault[mcp]"'
)


class MissingMCPDependencyError(RuntimeError):
    """Raised when `corpusvault mcp` is invoked without `corpusvault[mcp]` installed."""


def _load_mcp_sdk() -> tuple[Any, Any]:
    """Dynamically import the official `mcp` SDK (compatible with mcp 1.x and 2.x)."""
    try:
        import mcp  # noqa: F401
    except ImportError as exc:
        raise MissingMCPDependencyError(MCP_INSTALL_HINT) from exc

    server_cls: Any = None
    try:
        from mcp.server.mcpserver import MCPServer

        server_cls = MCPServer
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP  # type: ignore[no-redef]

            server_cls = FastMCP
        except ImportError as exc:
            raise MissingMCPDependencyError(MCP_INSTALL_HINT) from exc

    tool_annotations: Any = None
    try:
        from mcp.types import ToolAnnotations

        tool_annotations = ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    except Exception:
        tool_annotations = None

    return server_cls, tool_annotations


def _redirect_stdout_loggers_to_stderr() -> None:
    """Ensure no Python logging StreamHandler writes to stdout during stdio MCP."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    visited: set[int] = set()
    loggers: list[logging.Logger] = [logging.getLogger()]
    for logger_obj in logging.root.manager.loggerDict.values():
        if isinstance(logger_obj, logging.Logger):
            loggers.append(logger_obj)

    for lgr in loggers:
        for handler in lgr.handlers:
            if id(handler) in visited:
                continue
            visited.add(id(handler))
            if isinstance(handler, logging.StreamHandler) and getattr(
                handler, "stream", None
            ) is sys.stdout:
                handler.setStream(sys.stderr)


class CorpusVaultMCPService:
    """Thread-safe, strictly read-only tool handlers over a CorpusVault SQLite database."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        model: str | None = None,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        embedder: Embedder | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._model_override = model
        self._cache_dir = cache_dir
        self._offline = offline
        self._injected_embedder = embedder
        self._cached_embedder: Embedder | None = embedder
        self._embedder_lock = threading.Lock()

        # Fail fast at startup: verify database exists, passes schema checks,
        # opens cleanly in read-only mode, and matches any requested --model.
        with CorpusVaultStore(self.db_path, read_only=True) as store:
            stored_model = store.get_meta("embedding_model")
            store.resolve_embedding_model(self._model_override, required=False)
            if (
                self._injected_embedder is not None
                and stored_model is not None
                and self._injected_embedder.model_name != stored_model
            ):
                raise ValueError(
                    f"Injected embedder {self._injected_embedder.model_name!r} does not match "
                    f"database embedding model {stored_model!r}."
                )

    def _open_ro_store(self) -> CorpusVaultStore:
        return CorpusVaultStore(self.db_path, read_only=True)

    def _get_or_create_embedder(
        self, model_name: str, dimensions: int | None
    ) -> Embedder:
        with self._embedder_lock:
            if self._injected_embedder is not None:
                return self._injected_embedder
            if (
                self._cached_embedder is None
                or self._cached_embedder.model_name != model_name
            ):
                self._cached_embedder = FastEmbedder(
                    model_name=model_name,
                    dimensions=dimensions,
                    cache_dir=self._cache_dir,
                    local_files_only=self._offline,
                )
            return self._cached_embedder

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        category: str | None = None,
        author: str | None = None,
        doc_id: str | None = None,
        max_distance: float | None = None,
        auto_threshold: bool = False,
    ) -> dict[str, Any]:
        """Search indexed passages using hybrid (RRF), vector (cosine), or bm25 mode."""
        with self._open_ro_store() as store:
            resp, effective_max_dist = run_search(
                store,
                query,
                mode=mode,
                top_k=top_k,
                category=category,
                author=author,
                doc_id=doc_id,
                max_distance=max_distance,
                auto_threshold=auto_threshold,
                model_override=self._model_override,
                embedder=self._get_or_create_embedder,
            )

        return resp.to_dict(
            include_effective_max_distance=True,
            effective_max_distance=effective_max_dist,
            round_best_distance=True,
        )

    def show(
        self,
        *,
        chunk_id: int | None = None,
        doc_id: str | None = None,
        chunk_index: int | None = None,
        window: int = 1,
    ) -> dict[str, Any]:
        """Fetch a passage chunk and ±window neighboring chunks in document order."""
        with self._open_ro_store() as store:
            ctx = store.get_chunk_context(
                chunk_id=chunk_id,
                doc_id=doc_id,
                chunk_index=chunk_index,
                window=window,
            )
        return ctx.to_dict()

    def stats(self) -> dict[str, Any]:
        """Return database summary metadata, document/chunk counts, and calibrated threshold."""
        with self._open_ro_store() as store:
            return store.stats()


def create_mcp_server(
    db_path: str | Path,
    *,
    model: str | None = None,
    cache_dir: str | Path | None = None,
    offline: bool = False,
    embedder: Embedder | None = None,
    server_name: str = "corpusvault",
) -> Any:
    """Build an MCP stdio server exposing read-only CorpusVault tools."""
    server_cls, tool_annotations = _load_mcp_sdk()
    service = CorpusVaultMCPService(
        db_path,
        model=model,
        cache_dir=cache_dir,
        offline=offline,
        embedder=embedder,
    )

    init_params = inspect.signature(server_cls.__init__).parameters
    server_kwargs: dict[str, Any] = {}
    if "instructions" in init_params:
        server_kwargs["instructions"] = (
            "Read-only local semantic and full-text search vault backed by SQLite "
            "(FTS5 + sqlite-vec). Use corpusvault_stats to inspect corpus metadata and "
            "calibrated thresholds, corpusvault_search to find passages with exact "
            "character-span provenance, and corpusvault_show to read surrounding context."
        )
    if "version" in init_params:
        server_kwargs["version"] = __version__
    if "log_level" in init_params:
        server_kwargs["log_level"] = "WARNING"

    server = server_cls(server_name, **server_kwargs)
    supports_annotations = (
        tool_annotations is not None
        and "annotations" in inspect.signature(server.tool).parameters
    )

    def _register_tool(name: str, description: str, fn: Any) -> None:
        kwargs: dict[str, Any] = {"name": name, "description": description}
        if supports_annotations:
            kwargs["annotations"] = tool_annotations
        server.tool(**kwargs)(fn)

    def corpusvault_search(
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
        category: str | None = None,
        author: str | None = None,
        doc_id: str | None = None,
        max_distance: float | None = None,
        auto_threshold: bool = False,
    ) -> dict[str, Any]:
        """Query the CorpusVault SQLite index for relevant passages with provenance."""
        return service.search(
            query,
            top_k=top_k,
            mode=mode,
            category=category,
            author=author,
            doc_id=doc_id,
            max_distance=max_distance,
            auto_threshold=auto_threshold,
        )

    def corpusvault_show(
        chunk_id: int | None = None,
        doc_id: str | None = None,
        chunk_index: int | None = None,
        window: int = 1,
    ) -> dict[str, Any]:
        """Read a target passage chunk and ±window neighboring chunks in document order."""
        return service.show(
            chunk_id=chunk_id,
            doc_id=doc_id,
            chunk_index=chunk_index,
            window=window,
        )

    def corpusvault_stats() -> dict[str, Any]:
        """Return corpus statistics, schema metadata, and calibrated distance threshold."""
        return service.stats()

    _register_tool(
        "corpusvault_search",
        "Search the read-only CorpusVault SQLite index using hybrid (RRF), vector (cosine KNN), "
        "or bm25 (FTS5) retrieval, with optional metadata filters and confidence thresholding.",
        corpusvault_search,
    )
    _register_tool(
        "corpusvault_show",
        "Inspect a stored passage chunk (by chunk_id or doc_id + chunk_index) along with "
        "its ±window neighboring chunks and character-span provenance.",
        corpusvault_show,
    )
    _register_tool(
        "corpusvault_stats",
        "Return document/chunk counts, categories, FTS5 tokenizer, embedding model, "
        "and calibrated recommended_max_distance for this CorpusVault database.",
        corpusvault_stats,
    )
    return server


def run_mcp_server(
    db_path: str | Path,
    *,
    model: str | None = None,
    cache_dir: str | Path | None = None,
    offline: bool = False,
) -> int:
    """Validate arguments and run the read-only CorpusVault MCP server over stdio."""
    server = create_mcp_server(
        db_path,
        model=model,
        cache_dir=cache_dir,
        offline=offline,
    )
    _redirect_stdout_loggers_to_stderr()
    server.run(transport="stdio")
    return 0
