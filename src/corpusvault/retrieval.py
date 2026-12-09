"""Retrieval result models, input validators, FTS5 query builder, and RRF fusion."""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

SQLITE_VEC_MAX_K = 4096
MAX_TOP_K = 1000
MAX_QUERY_CHARS = 16_384
_MAX_FTS_TOKENS = 64
SEARCH_MODES = frozenset({"vector", "bm25", "hybrid"})
VECTOR_MODES = frozenset({"vector", "hybrid"})
_CANDIDATE_COLUMNS = """
    c.id AS chunk_id, c.chunk_index, c.section, c.text,
    c.char_start, c.char_end,
    d.doc_id, d.title, d.author, d.category, d.source_path
"""
FTS_TOKENIZER_SPECS: dict[str, str] = {
    "porter": "porter unicode61",
    "unicode61": "unicode61",
    "trigram": "trigram",
}
_SAFE_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{0,127}$")
FTS_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FTS_TOKEN_RE = FTS_TOKEN_RE
_FTS_TRIGRAM_TOKEN_RE = re.compile(r"[^\s\"'(),;!?\[\]{}<>]+", re.UNICODE)
_QUOTED_SPAN_RE = re.compile(r'"([^"]+)"')
FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "into", "is", "it", "its", "of", "on", "or",
        "that", "the", "their", "this", "to", "was", "were", "what",
        "when", "where", "which", "who", "will", "with",
    }
)


@dataclass(frozen=True)
class SearchResult:
    """A single retrieved passage with provenance and scoring details."""

    chunk_id: int
    doc_id: str
    title: str
    author: str
    category: str
    source_path: str
    section: str
    chunk_index: int
    char_start: int
    char_end: int
    text: str
    score: float
    cosine_distance: float | None = None
    bm25_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "author": self.author,
            "category": self.category,
            "source_path": self.source_path,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "score": round(self.score, 5),
            "cosine_distance": (
                round(self.cosine_distance, 4)
                if self.cosine_distance is not None
                else None
            ),
            "text": self.text,
        }


@dataclass(frozen=True)
class SearchResponse:
    """Structured search output including confidence / no-match signaling."""

    query: str
    mode: str
    results: list[SearchResult]
    best_cosine_distance: float | None
    rejected_as_low_confidence: bool

    def to_dict(
        self,
        *,
        include_effective_max_distance: bool = False,
        effective_max_distance: float | None = None,
        round_best_distance: bool = False,
    ) -> dict[str, Any]:
        best_dist = (
            round(self.best_cosine_distance, 4)
            if (round_best_distance and self.best_cosine_distance is not None)
            else self.best_cosine_distance
        )
        payload: dict[str, Any] = {
            "query": self.query,
            "mode": self.mode,
        }
        if include_effective_max_distance:
            payload["effective_max_distance"] = effective_max_distance
        payload["best_cosine_distance"] = best_dist
        payload["rejected_as_low_confidence"] = self.rejected_as_low_confidence
        payload["results"] = [r.to_dict() for r in self.results]
        return payload


@dataclass(frozen=True)
class StoredChunk:
    """A stored passage chunk with document-order and provenance metadata."""

    chunk_id: int
    chunk_index: int
    section: str
    text: str
    char_start: int
    char_end: int
    word_count: int
    is_target: bool = False


@dataclass(frozen=True)
class ChunkContext:
    """Target passage and surrounding ±window chunks within its parent document."""

    doc_id: str
    title: str
    author: str
    language: str
    category: str
    source_path: str
    metadata: dict[str, Any]
    target_chunk_id: int
    target_chunk_index: int
    window: int
    total_document_chunks: int
    chunks: list[StoredChunk]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "author": self.author,
            "language": self.language,
            "category": self.category,
            "source_path": self.source_path,
            "metadata": dict(self.metadata),
            "target_chunk_id": self.target_chunk_id,
            "target_chunk_index": self.target_chunk_index,
            "window": self.window,
            "total_document_chunks": self.total_document_chunks,
            "chunks": [
                {
                    "chunk_id": ch.chunk_id,
                    "chunk_index": ch.chunk_index,
                    "section": ch.section,
                    "char_start": ch.char_start,
                    "char_end": ch.char_end,
                    "word_count": ch.word_count,
                    "is_target": ch.is_target,
                    "text": ch.text,
                }
                for ch in self.chunks
            ],
        }


def _require_int_in_range(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int | None,
    unbounded_label: str,
) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < min_value
        or (max_value is not None and value > max_value)
    ):
        if max_value is not None:
            raise ValueError(
                f"{name} must be an integer between {min_value} and {max_value}, got {value!r}."
            )
        raise ValueError(f"{name} must be a {unbounded_label} integer, got {value!r}.")
    return value


def require_positive_int(value: Any, name: str, *, max_value: int | None = None) -> int:
    return _require_int_in_range(
        value, name, min_value=1, max_value=max_value, unbounded_label="positive"
    )


def require_non_negative_int(value: Any, name: str, *, max_value: int | None = None) -> int:
    return _require_int_in_range(
        value, name, min_value=0, max_value=max_value, unbounded_label="non-negative"
    )


def validate_non_negative_float(value: Any, name: str) -> float:
    """Validate that `value` is a finite, non-negative real number (excluding bool)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}.")
    return float(value)


def validate_model_name(model_name: str | None) -> str:
    if (
        not model_name
        or ".." in model_name
        or not _SAFE_MODEL_NAME_RE.match(model_name)
    ):
        raise ValueError(f"Invalid embedding_model identifier: {model_name!r}.")
    return model_name


def validate_fts_tokenizer(fts_tokenizer: str) -> str:
    normalized = fts_tokenizer.strip().lower()
    if normalized not in FTS_TOKENIZER_SPECS:
        raise ValueError(
            f"Unknown fts_tokenizer: {fts_tokenizer!r}. "
            f"Expected one of {sorted(FTS_TOKENIZER_SPECS)}."
        )
    return normalized


def serialize_vec(vec: np.ndarray) -> bytes:
    return np.ascontiguousarray(vec, dtype="<f4").tobytes()


def validate_vector(vec: np.ndarray, *, expected_dims: int, name: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or (expected_dims > 0 and arr.shape[0] != expected_dims):
        raise ValueError(
            f"{name} dimension mismatch: expected ({expected_dims},), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    if float(np.linalg.norm(arr)) == 0.0:
        raise ValueError(f"{name} must have non-zero norm for cosine similarity.")
    return arr


def safe_fts_query(query: str, *, fts_tokenizer: str = "porter") -> str:
    """Convert arbitrary Unicode user input into a safe FTS5 OR query."""
    tok_mode = validate_fts_tokenizer(fts_tokenizer)

    if tok_mode == "trigram":
        raw_tokens = _FTS_TRIGRAM_TOKEN_RE.findall(query)
        tokens = [
            cleaned
            for raw in raw_tokens
            if (cleaned := raw.strip(".:+*^~=-/\\|@#$%&"))
            and any(c.isalnum() for c in cleaned)
        ]
    else:
        tokens = _FTS_TOKEN_RE.findall(query)

    if not tokens:
        return ""

    seen: set[str] = set()
    unique: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            unique.append(tok)

    if tok_mode == "porter":
        quoted_words: set[str] = set()
        if query.count('"') >= 2 and query.count('"') % 2 == 0:
            for m in _QUOTED_SPAN_RE.finditer(query):
                quoted_words.update(w.lower() for w in _FTS_TOKEN_RE.findall(m.group(1)))
        content = [
            tok
            for tok in unique
            if tok.lower() not in FTS_STOPWORDS or tok.lower() in quoted_words
        ]
        chosen = (content if content else unique)[:_MAX_FTS_TOKENS]
    else:
        chosen = unique[:_MAX_FTS_TOKENS]

    return " OR ".join(f'"{tok.replace(chr(34), chr(34) * 2)}"' for tok in chosen)


def escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def row_to_result(
    row: sqlite3.Row,
    *,
    score: float,
    cosine_distance: float | None,
    bm25_score: float | None,
) -> SearchResult:
    return SearchResult(
        chunk_id=int(row["chunk_id"]),
        doc_id=str(row["doc_id"]),
        title=str(row["title"]),
        author=str(row["author"]),
        category=str(row["category"]),
        source_path=str(row["source_path"]),
        section=str(row["section"]),
        chunk_index=int(row["chunk_index"]),
        char_start=int(row["char_start"]),
        char_end=int(row["char_end"]),
        text=str(row["text"]),
        score=score,
        cosine_distance=cosine_distance,
        bm25_score=bm25_score,
    )


def fuse_hybrid_results(
    *,
    vec_hits: Sequence[tuple[sqlite3.Row, float]],
    bm25_hits: Sequence[tuple[sqlite3.Row, float]],
    cos_map: dict[int, float],
    max_cosine_distance: float | None,
    rrf_k: int,
    top_k: int,
) -> list[SearchResult]:
    """Combine vector and BM25 rankings via Reciprocal Rank Fusion (RRF)."""
    by_id: dict[int, sqlite3.Row] = {}
    rrf_scores: dict[int, float] = {}
    bm25_map: dict[int, float] = {}

    for rank, (row, _dist) in enumerate(vec_hits, start=1):
        cid = int(row["chunk_id"])
        by_id[cid] = row
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    for rank, (row, bm25_val) in enumerate(bm25_hits, start=1):
        cid = int(row["chunk_id"])
        by_id[cid] = row
        bm25_map[cid] = bm25_val
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
    within_threshold = [
        (cid, score)
        for cid, score in ranked
        if max_cosine_distance is None
        or (cid in cos_map and cos_map[cid] <= max_cosine_distance)
    ]
    return [
        row_to_result(
            by_id[cid],
            score=score,
            cosine_distance=cos_map.get(cid),
            bm25_score=bm25_map.get(cid),
        )
        for cid, score in within_threshold[:top_k]
    ]


def _metadata_filter_sql(
    *,
    category: str | None,
    author: str | None,
    doc_id: str | None,
) -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if category:
        clauses.append("d.category = ?")
        params.append(category)
    if author:
        clauses.append(r"d.author LIKE ? ESCAPE '\'")
        params.append(f"%{escape_like(author)}%")
    if doc_id:
        clauses.append("d.doc_id = ?")
        params.append(doc_id)
    return clauses, params


def _vector_candidates(
    conn: sqlite3.Connection,
    query_vec: np.ndarray,
    *,
    limit: int,
    total_chunks: int | None = None,
    category: str | None = None,
    author: str | None = None,
    doc_id: str | None = None,
) -> list[tuple[sqlite3.Row, float]]:
    resolved_total = total_chunks
    if resolved_total == 0:
        return []

    vec_bytes = serialize_vec(query_vec)
    has_filter = any((category, author, doc_id))
    filter_clauses, filter_params = _metadata_filter_sql(
        category=category, author=author, doc_id=doc_id
    )
    where_sql = f"WHERE {' AND '.join(filter_clauses)}" if filter_clauses else ""

    exact_sql = f"""
        SELECT {_CANDIDATE_COLUMNS}, vec_distance_cosine(v.embedding, ?) AS cosine_distance
        FROM documents d
        CROSS JOIN chunks c ON c.document_id = d.id
        CROSS JOIN chunks_vec v ON v.chunk_id = c.id
        {where_sql}
        ORDER BY cosine_distance ASC
        LIMIT ?
    """

    filtered_total = 0
    if has_filter:
        if resolved_total is None:
            resolved_total = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        if resolved_total == 0:
            return []
        filtered_total = int(
            conn.execute(
                f"SELECT COUNT(*) FROM documents d CROSS JOIN chunks c ON c.document_id = d.id {where_sql}",
                filter_params,
            ).fetchone()[0]
        )
        if filtered_total == 0:
            return []

    # Direct filtered scan is both exact and faster when the filter narrows the corpus by >=2x.
    if has_filter and resolved_total is not None and filtered_total * 2 <= resolved_total:
        rows = conn.execute(exact_sql, [vec_bytes, *filter_params, limit]).fetchall()
    else:
        knn_cap = (
            min(resolved_total, SQLITE_VEC_MAX_K)
            if resolved_total is not None
            else SQLITE_VEC_MAX_K
        )
        knn_k = min(max(limit * (6 if has_filter else 1), limit), knn_cap)
        knn_sql = f"""
            WITH knn AS (
                SELECT chunk_id, distance
                FROM chunks_vec
                WHERE embedding MATCH ? AND k = ?
            )
            SELECT {_CANDIDATE_COLUMNS}, knn.distance AS cosine_distance
            FROM knn
            JOIN chunks c ON c.id = knn.chunk_id
            JOIN documents d ON d.id = c.document_id
            {where_sql}
            ORDER BY knn.distance ASC
            LIMIT ?
        """
        rows = conn.execute(knn_sql, [vec_bytes, knn_k, *filter_params, limit]).fetchall()
        if has_filter and len(rows) < min(limit, filtered_total):
            rows = conn.execute(exact_sql, [vec_bytes, *filter_params, limit]).fetchall()

    return [
        (r, float(r["cosine_distance"]))
        for r in rows
        if r["cosine_distance"] is not None
    ]


def _distances_for_chunks(
    conn: sqlite3.Connection, query_vec: np.ndarray, chunk_ids: Sequence[int]
) -> dict[int, float]:
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" for _ in chunk_ids)
    sql = f"""
        SELECT chunk_id, vec_distance_cosine(embedding, ?) AS cosine_distance
        FROM chunks_vec
        WHERE chunk_id IN ({placeholders})
    """
    rows = conn.execute(sql, [serialize_vec(query_vec), *chunk_ids]).fetchall()
    return {
        int(r["chunk_id"]): float(r["cosine_distance"])
        for r in rows
        if r["cosine_distance"] is not None
    }


def _bm25_candidates(
    conn: sqlite3.Connection,
    query: str,
    *,
    fts_tokenizer: str,
    limit: int,
    category: str | None = None,
    author: str | None = None,
    doc_id: str | None = None,
) -> list[tuple[sqlite3.Row, float]]:
    fts_q = safe_fts_query(query, fts_tokenizer=fts_tokenizer)
    if not fts_q:
        return []

    filter_clauses, filter_params = _metadata_filter_sql(
        category=category, author=author, doc_id=doc_id
    )
    where_clauses = ["chunks_fts MATCH ?", *filter_clauses]
    sql = f"""
        SELECT {_CANDIDATE_COLUMNS}, bm25(chunks_fts, 1.0, 0.5, 0.5) AS bm25_score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE {' AND '.join(where_clauses)}
        ORDER BY bm25_score ASC
        LIMIT ?
    """
    rows = conn.execute(sql, [fts_q, *filter_params, limit]).fetchall()
    return [(r, float(r["bm25_score"])) for r in rows]


def execute_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    expected_dims: int,
    fts_tokenizer: str,
    query_vector: np.ndarray | None = None,
    top_k: int = 5,
    mode: str = "hybrid",
    category: str | None = None,
    author: str | None = None,
    doc_id: str | None = None,
    max_cosine_distance: float | None = None,
    rrf_k: int = 60,
    total_chunks: int | None = None,
) -> SearchResponse:
    """Execute vector, BM25, or hybrid (RRF) retrieval against a verified connection."""
    require_positive_int(top_k, "top_k", max_value=MAX_TOP_K)
    require_positive_int(rrf_k, "rrf_k")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query exceeds maximum length of {MAX_QUERY_CHARS} characters.")

    normalized_mode = mode.strip().lower()
    if normalized_mode not in SEARCH_MODES:
        raise ValueError(f"Unknown search mode: {mode!r}")

    if max_cosine_distance is not None:
        if normalized_mode == "bm25":
            raise ValueError("max_cosine_distance is not supported for mode='bm25'.")
        validate_non_negative_float(max_cosine_distance, "max_cosine_distance")

    validated_qvec: np.ndarray | None = None
    if normalized_mode in VECTOR_MODES:
        if query_vector is None:
            raise ValueError(f"query_vector is required for mode={normalized_mode!r}")
        validated_qvec = validate_vector(
            query_vector, expected_dims=expected_dims, name="query_vector"
        )

    candidate_limit = min(max(top_k * 4, 20), SQLITE_VEC_MAX_K)
    vec_hits = (
        _vector_candidates(
            conn,
            validated_qvec,
            limit=candidate_limit,
            total_chunks=total_chunks,
            category=category,
            author=author,
            doc_id=doc_id,
        )
        if validated_qvec is not None
        else []
    )
    bm25_hits = (
        _bm25_candidates(
            conn,
            query,
            fts_tokenizer=fts_tokenizer,
            limit=candidate_limit,
            category=category,
            author=author,
            doc_id=doc_id,
        )
        if normalized_mode in {"bm25", "hybrid"}
        else []
    )

    cos_map: dict[int, float] = {int(r["chunk_id"]): dist for r, dist in vec_hits}
    if normalized_mode == "hybrid" and validated_qvec is not None and bm25_hits:
        missing_ids = [
            int(r["chunk_id"]) for r, _ in bm25_hits if int(r["chunk_id"]) not in cos_map
        ]
        if missing_ids:
            cos_map.update(_distances_for_chunks(conn, validated_qvec, missing_ids))

    best_cosine_distance = min(cos_map.values()) if cos_map else None

    if max_cosine_distance is not None and normalized_mode in VECTOR_MODES:
        if (vec_hits or bm25_hits) and (
            best_cosine_distance is None or best_cosine_distance > max_cosine_distance
        ):
            return SearchResponse(
                query=query,
                mode=normalized_mode,
                results=[],
                best_cosine_distance=best_cosine_distance,
                rejected_as_low_confidence=True,
            )

    if normalized_mode == "vector":
        results = [
            row_to_result(r, score=1.0 - dist, cosine_distance=dist, bm25_score=None)
            for r, dist in vec_hits
            if max_cosine_distance is None or dist <= max_cosine_distance
        ][:top_k]
    elif normalized_mode == "bm25":
        results = [
            row_to_result(r, score=-bm25_val, cosine_distance=None, bm25_score=bm25_val)
            for r, bm25_val in bm25_hits[:top_k]
        ]
    else:
        results = fuse_hybrid_results(
            vec_hits=vec_hits,
            bm25_hits=bm25_hits,
            cos_map=cos_map,
            max_cosine_distance=max_cosine_distance,
            rrf_k=rrf_k,
            top_k=top_k,
        )

    return SearchResponse(
        query=query,
        mode=normalized_mode,
        results=results,
        best_cosine_distance=best_cosine_distance,
        rejected_as_low_confidence=False,
    )
