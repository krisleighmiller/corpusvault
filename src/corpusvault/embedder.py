"""Local embedding backends (FastEmbed ONNX + deterministic test embedder)."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from corpusvault.retrieval import FTS_TOKEN_RE, require_positive_int


class Embedder(Protocol):
    """Protocol for local text embedding models."""

    model_name: str
    dimensions: int

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


class FastEmbedder:
    """Local CPU/ONNX embedder powered by fastembed (default: BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        dimensions: int | None = None,
        threads: int | None = None,
        batch_size: int = 16,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        require_positive_int(batch_size, "batch_size")
        if threads is not None:
            require_positive_int(threads, "threads")
        if dimensions is not None:
            require_positive_int(dimensions, "dimensions")
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.batch_size = batch_size
        effective_threads = threads or max(1, min((os.cpu_count() or 8) // 2 or 4, 8))

        resolved_cache: str | Path | None = (
            cache_dir
            or os.environ.get("CORPUSVAULT_CACHE_DIR")
            or os.environ.get("FASTEMBED_CACHE_PATH")
        )
        if resolved_cache is None:
            xdg_root = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
            lex_cache_parent = xdg_root / "corpusvault"
            default_cache = lex_cache_parent / "fastembed"
            lex_cache_parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            default_cache.mkdir(parents=True, exist_ok=True, mode=0o700)
            if os.name == "posix":
                lex_cache_parent.chmod(0o700)
                default_cache.chmod(0o700)
            resolved_cache = default_cache

        kwargs: dict[str, Any] = {
            "model_name": model_name,
            "threads": effective_threads,
            "cache_dir": str(Path(resolved_cache).expanduser()),
        }
        if local_files_only:
            kwargs["local_files_only"] = True

        self._model = TextEmbedding(**kwargs)
        if dimensions is not None:
            self.dimensions = dimensions
        else:
            probe = next(self._model.embed(["probe"]))
            self.dimensions = int(len(probe))

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        if not texts:
            return []
        # Sort by character length before batching to minimize ONNX padding waste,
        # then restore the caller's exact input order.
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        sorted_texts = [texts[idx] for idx in order]
        sorted_vecs = [
            _l2_normalize(v)
            for v in self._model.embed(sorted_texts, batch_size=self.batch_size)
        ]
        restored: list[np.ndarray] = [sorted_vecs[0]] * len(texts)
        for orig_idx, vec in zip(order, sorted_vecs, strict=True):
            restored[orig_idx] = vec
        return restored

    def embed_query(self, text: str) -> np.ndarray:
        if hasattr(self._model, "query_embed"):
            vec = next(self._model.query_embed(text))
        else:
            vec = next(self._model.embed([text]))
        return _l2_normalize(vec)


class HashEmbedder:
    """Deterministic local token-hash embedder for fast, offline unit tests."""

    def __init__(self, dimensions: int = 64) -> None:
        require_positive_int(dimensions, "dimensions")
        self.model_name = f"hash-test-{dimensions}"
        self.dimensions = dimensions

    def _encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        tokens = FTS_TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) else -1.0
            vec[idx] += sign
        # Guard against exact hash cancellation producing an all-zero vector.
        if float(np.linalg.norm(vec)) == 0.0:
            vec[0] = 1.0
            return vec
        return _l2_normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(text)
