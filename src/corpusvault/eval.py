"""Retrieval evaluation, calibration, and ablation harness for CorpusVault indexes."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from corpusvault.chunker import (
    DEFAULT_MIN_CHARS,
    DEFAULT_MIN_WORDS,
    is_short_document_prose,
    is_substantive_section_passage,
)
from corpusvault.embedder import Embedder
from corpusvault.retrieval import (
    FTS_STOPWORDS,
    SEARCH_MODES,
    VECTOR_MODES,
    SearchResponse,
    require_positive_int,
    validate_non_negative_float,
)
from corpusvault.store import MAX_TOP_K, CorpusVaultStore, run_search

DEFAULT_MIN_NEGATIVE_DISTANCE = 0.42
_CONTENT_WORD_RE = re.compile(r"[^\W_]{4,}", re.UNICODE)
_FENCE_STRIP_RE = re.compile(r"(?ms)^[ \t]{0,3}(`{3,}|~{3,}).*?^[ \t]{0,3}\1[ \t]*$")
_MD_SYNTAX_LINE_RE = re.compile(r"(?m)^(?:#{1,6}\s+|\s*\|?\s*:?-{2,}.*\|\s*$)")

_DEFAULT_NEGATIVE_PROBES: tuple[str, ...] = (
    "kubectl horizontal pod autoscaler YAML ingress manifest",
    "quark gluon plasma lattice gauge renormalization group",
    "laminated croissant butter puff pastry fermentation proofing temperature",
    "dual clutch planetary gearset torque converter hydraulic solenoid",
    "worsted merino rib stitch circular needle gauge swatch",
    "earned run average bullpen slider spin rate infield shift",
    "molar root canal gutta percha obturation apex locator",
    "argent chevron rampant gules blazon coat of arms escutcheon",
    "verilog flip flop clock domain crossing metastability timing closure",
    "zooxanthellae scleractinian coral bleaching aragonite calcification",
    "reverse triangular merger dissenting stockholder appraisal rights",
    "antarctic ice shelf grounding line basal melt firn compaction",
    "burr grinder portafilter channeling nine bar espresso puck",
    "anterior cruciate ligament arthroscopic autograft tibial tunnel",
    "tritone substitution altered dominant thirteenth chord voicing",
    "basidiomycete spore print gill attachment chanterelle mycelium",
    "hohmann transfer delta v periapsis inclination maneuver",
    "stoneware reduction kiln cone ten celadon glaze crazing",
    "lepidoptera chrysalis instar metamorphosis pheromone antenna",
    "akkadian clay tablet syllabary Gilgamesh scribal colophon",
)


@dataclass(frozen=True)
class EvalQuery:
    """Single positive or negative retrieval test case."""

    id: str
    query: str
    kind: str  # "positive" or "negative"
    expected_doc_ids: tuple[str, ...] = ()
    expected_keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryOutcome:
    """Per-query diagnostic result."""

    id: str
    kind: str
    query: str
    passed: bool
    reciprocal_rank: float
    substantive_rate: float
    best_cosine_distance: float | None
    top_doc_ids: list[str]
    notes: str = ""


@dataclass(frozen=True)
class EvalReport:
    """Aggregated retrieval quality metrics for one (index, mode) run."""

    label: str
    mode: str
    top_k: int
    min_negative_cosine_distance: float
    positive_count: int
    negative_count: int
    positive_hit_rate: float
    mrr: float
    substantive_passage_rate: float
    negative_rejection_rate: float
    mean_positive_best_distance: float | None
    mean_negative_best_distance: float | None
    outcomes: list[QueryOutcome]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationReport:
    """Cosine-distance distribution summary and recommended rejection threshold."""

    db_path: str
    embedding_model: str
    positive_samples: int
    negative_samples: int
    positive_percentiles: dict[str, float]
    negative_percentiles: dict[str, float]
    recommended_max_distance: float
    estimated_positive_recall: float
    estimated_negative_rejection: float
    persisted_to_meta: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mean_or_none(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _validate_str_list(value: Any, *, field_name: str, query_id: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
        raise ValueError(
            f"Eval query {query_id!r}: {field_name!r} must be a list of non-empty strings."
        )
    return [x.strip() for x in value]


MAX_EVAL_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB


def load_eval_queries(path: str | Path) -> list[EvalQuery]:
    """Load and validate an evaluation query suite from JSON."""
    eval_path = Path(path)
    if eval_path.is_file() and eval_path.stat().st_size > MAX_EVAL_FILE_BYTES:
        raise ValueError(f"Eval query file exceeds {MAX_EVAL_FILE_BYTES} bytes: {eval_path}")
    raw = json.loads(eval_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "queries" not in raw or not isinstance(raw["queries"], list):
            raise ValueError("Eval JSON object must contain a 'queries' list.")
        items = raw["queries"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Eval JSON root must be an object or a list of queries.")

    queries: list[EvalQuery] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Eval query at index {idx} must be a JSON object.")

        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"Eval query at index {idx} is missing a non-empty 'id'.")
        qid = raw_id.strip()
        if qid in seen_ids:
            raise ValueError(f"Invalid eval suite: duplicate query id {qid!r}.")
        seen_ids.add(qid)

        raw_query = item.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise ValueError(f"Eval query {qid!r} is missing a non-empty 'query' string.")

        kind = str(item.get("kind") or item.get("type") or "positive").strip().lower()
        if kind not in {"positive", "negative"}:
            raise ValueError(f"Invalid query kind {kind!r} in query {qid!r}.")

        doc_ids = _validate_str_list(
            item.get("expected_doc_ids"), field_name="expected_doc_ids", query_id=qid
        )
        keywords = [
            kw.lower()
            for kw in _validate_str_list(
                item.get("expected_keywords"), field_name="expected_keywords", query_id=qid
            )
        ]

        if kind == "positive" and not doc_ids and not keywords:
            raise ValueError(
                f"Positive eval query {qid!r} must define expected_doc_ids or expected_keywords."
            )

        queries.append(
            EvalQuery(
                id=qid,
                query=raw_query.strip(),
                kind=kind,
                expected_doc_ids=tuple(doc_ids),
                expected_keywords=tuple(keywords),
            )
        )
    return queries


def _score_positive_query(
    q: EvalQuery,
    resp: SearchResponse,
    *,
    threshold: float,
    min_chars: int = DEFAULT_MIN_CHARS,
    min_words: int = DEFAULT_MIN_WORDS,
    single_chunk_docs: frozenset[str] = frozenset(),
) -> tuple[QueryOutcome, float, float]:
    """Score a positive query, returning (outcome, reciprocal_rank, substantive_rate)."""
    def _res_substantive(res_item: Any) -> bool:
        is_md_doc = Path(res_item.source_path).suffix.lower() in {".md", ".markdown", ".mdx"}
        is_md_sec = bool(res_item.section) and (is_md_doc or " > " in res_item.section)
        if is_substantive_section_passage(
            res_item.text,
            min_chars=min_chars,
            min_words=min_words,
            is_markdown_section=is_md_sec,
            section=res_item.section,
        ):
            return True
        if res_item.doc_id in single_chunk_docs:
            return is_short_document_prose(
                res_item.text,
                min_chars=min_chars,
                min_words=min_words,
            )
        return False

    substantive_flags = [_res_substantive(r) for r in resp.results]
    sub_rate = (
        sum(1 for f in substantive_flags if f) / len(substantive_flags)
        if substantive_flags
        else 0.0
    )

    rr = 0.0
    for rank, (res, is_sub) in enumerate(zip(resp.results, substantive_flags), start=1):
        candidate_ids = {res.doc_id, Path(res.source_path).stem}
        doc_match = (not q.expected_doc_ids) or bool(
            candidate_ids.intersection(q.expected_doc_ids)
        )
        kw_match = (not q.expected_keywords) or any(
            kw in res.text.lower() for kw in q.expected_keywords
        )
        if doc_match and kw_match and is_sub:
            rr = 1.0 / rank
            break

    best_dist = resp.best_cosine_distance
    note = (
        f"rejected by threshold (dist={best_dist:.3f} > {threshold:.3f})"
        if resp.rejected_as_low_confidence and best_dist is not None
        else ""
    )
    outcome = QueryOutcome(
        id=q.id,
        kind=q.kind,
        query=q.query,
        passed=rr > 0.0,
        reciprocal_rank=round(rr, 4),
        substantive_rate=round(sub_rate, 4),
        best_cosine_distance=round(best_dist, 4) if best_dist is not None else None,
        top_doc_ids=[r.doc_id for r in resp.results],
        notes=note,
    )
    return outcome, rr, sub_rate


def _score_negative_query(
    q: EvalQuery, resp: SearchResponse, *, mode: str, threshold: float
) -> QueryOutcome:
    """Score an out-of-domain negative query for honest rejection."""
    best_dist = resp.best_cosine_distance
    if mode in VECTOR_MODES and best_dist is not None:
        passed = resp.rejected_as_low_confidence or len(resp.results) == 0
        note = (
            "rejected"
            if passed
            else f"false confident match (dist={best_dist:.3f} <= {threshold:.3f})"
        )
    else:
        passed = len(resp.results) == 0
        note = "no BM25 hits" if passed else f"returned {len(resp.results)} BM25 hits"

    return QueryOutcome(
        id=q.id,
        kind=q.kind,
        query=q.query,
        passed=passed,
        reciprocal_rank=0.0,
        substantive_rate=0.0,
        best_cosine_distance=round(best_dist, 4) if best_dist is not None else None,
        top_doc_ids=[r.doc_id for r in resp.results],
        notes=note,
    )


def _store_substantive_thresholds(store: CorpusVaultStore) -> tuple[int, int, frozenset[str]]:
    min_chars, min_words = DEFAULT_MIN_CHARS, DEFAULT_MIN_WORDS
    raw_cfg = store.get_meta("chunker_config")
    if raw_cfg:
        try:
            cfg = json.loads(raw_cfg)
            if isinstance(cfg, dict):
                if isinstance(cfg.get("min_chars"), int):
                    min_chars = int(cfg["min_chars"])
                if isinstance(cfg.get("min_words"), int):
                    min_words = int(cfg["min_words"])
        except json.JSONDecodeError:
            pass
    return min_chars, min_words, store.single_chunk_doc_ids()


def evaluate_store(
    store: CorpusVaultStore,
    *,
    embedder: Embedder | None = None,
    queries: list[EvalQuery],
    mode: str = "hybrid",
    top_k: int = 5,
    min_negative_cosine_distance: float | None = None,
    label: str | None = None,
) -> EvalReport:
    """Run positive and negative retrieval checks against a CorpusVaultStore."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in SEARCH_MODES:
        raise ValueError(f"Unknown eval mode: {mode!r}")
    if min_negative_cosine_distance is None:
        persisted = store.get_recommended_max_distance()
        raw_threshold = (
            persisted if persisted is not None else DEFAULT_MIN_NEGATIVE_DISTANCE
        )
    else:
        raw_threshold = min_negative_cosine_distance
    threshold = validate_non_negative_float(
        raw_threshold, "min_negative_cosine_distance"
    )
    uses_vectors = normalized_mode in VECTOR_MODES
    if uses_vectors and embedder is None:
        raise ValueError(f"embedder is required for eval mode={normalized_mode!r}.")

    min_chars, min_words, single_chunk_docs = _store_substantive_thresholds(store)

    outcomes: list[QueryOutcome] = []
    pos_hits = 0
    pos_rr_sum = 0.0
    pos_substantive_rates: list[float] = []
    pos_best_dists: list[float] = []
    neg_pass = 0
    neg_best_dists: list[float] = []

    for q in queries:
        resp, _ = run_search(
            store,
            q.query,
            mode=normalized_mode,
            top_k=top_k,
            max_distance=threshold if uses_vectors else None,
            embedder=embedder,
        )

        if q.kind == "positive":
            outcome, rr, sub_rate = _score_positive_query(
                q,
                resp,
                threshold=threshold,
                min_chars=min_chars,
                min_words=min_words,
                single_chunk_docs=single_chunk_docs,
            )
            pos_substantive_rates.append(sub_rate)
            if resp.best_cosine_distance is not None:
                pos_best_dists.append(resp.best_cosine_distance)
            if outcome.passed:
                pos_hits += 1
            pos_rr_sum += rr
        else:
            outcome = _score_negative_query(
                q, resp, mode=normalized_mode, threshold=threshold
            )
            if uses_vectors and resp.best_cosine_distance is not None:
                neg_best_dists.append(resp.best_cosine_distance)
            if outcome.passed:
                neg_pass += 1

        outcomes.append(outcome)

    pos_n = sum(1 for q in queries if q.kind == "positive")
    neg_n = sum(1 for q in queries if q.kind == "negative")
    return EvalReport(
        label=label or f"{store.get_meta('chunker') or 'unknown'}/{normalized_mode}",
        mode=normalized_mode,
        top_k=top_k,
        min_negative_cosine_distance=threshold,
        positive_count=pos_n,
        negative_count=neg_n,
        positive_hit_rate=round(pos_hits / pos_n, 4) if pos_n else 0.0,
        mrr=round(pos_rr_sum / pos_n, 4) if pos_n else 0.0,
        substantive_passage_rate=_mean_or_none(pos_substantive_rates) or 0.0,
        negative_rejection_rate=round(neg_pass / neg_n, 4) if neg_n else 0.0,
        mean_positive_best_distance=_mean_or_none(pos_best_dists),
        mean_negative_best_distance=_mean_or_none(neg_best_dists),
        outcomes=outcomes,
    )


def load_negative_probes(path: str | Path) -> list[str]:
    """Load custom out-of-domain negative queries from JSON or newline-delimited text."""
    neg_path = Path(path)
    if neg_path.is_file() and neg_path.stat().st_size > MAX_EVAL_FILE_BYTES:
        raise ValueError(f"Negative query file exceeds {MAX_EVAL_FILE_BYTES} bytes: {neg_path}")
    raw_text = neg_path.read_text(encoding="utf-8")
    if neg_path.suffix.lower() == ".json":
        parsed = json.loads(raw_text)
        items = parsed["queries"] if isinstance(parsed, dict) and "queries" in parsed else parsed
        if not isinstance(items, list):
            raise ValueError(f"Negative JSON file must contain a list of queries: {neg_path}")
        probes: list[str] = []
        for idx, item in enumerate(items):
            if isinstance(item, str) and item.strip():
                probes.append(item.strip())
            elif isinstance(item, dict):
                kind = str(item.get("kind") or "negative").strip().lower()
                q_str = item.get("query")
                if kind == "negative" and isinstance(q_str, str) and q_str.strip():
                    probes.append(q_str.strip())
            else:
                raise ValueError(f"Invalid negative query entry at index {idx} in {neg_path}")
    else:
        probes = [
            ln.strip()
            for ln in raw_text.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
    if not probes:
        raise ValueError(f"No negative queries found in {neg_path}")
    return probes


def _even_stride_order(items: Sequence[Any]) -> list[Any]:
    """Deterministically interleave sorted items so prefixes span the full range."""
    n = len(items)
    if n <= 2:
        return list(items)
    # Deterministic coprime/halving stride via bit-reversal-like midpoint queue.
    out: list[Any] = []
    queue: list[tuple[int, int]] = [(0, n)]
    idx = 0
    while idx < len(queue):
        lo, hi = queue[idx]
        idx += 1
        if lo >= hi:
            continue
        mid = (lo + hi) // 2
        out.append(items[mid])
        queue.append((lo, mid))
        queue.append((mid + 1, hi))
    return out


def _sample_diverse_chunks(store: CorpusVaultStore, limit: int) -> list[sqlite3.Row]:
    """Deterministically sample up to `limit` chunks stratified across categories and documents."""
    store.ensure_verified()
    meta_rows = store.conn.execute(
        """
        SELECT c.id AS chunk_id, c.word_count, d.doc_id, d.category
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY d.category ASC, d.doc_id ASC, c.chunk_index ASC
        """
    ).fetchall()
    if not meta_rows:
        return []

    by_cat_doc: dict[str, dict[str, list[sqlite3.Row]]] = {}
    for r in meta_rows:
        cat = str(r["category"])
        did = str(r["doc_id"])
        by_cat_doc.setdefault(cat, {}).setdefault(did, []).append(r)

    selected_ids: list[int] = []
    used_ids: set[int] = set()

    # Round-robin across categories, striding across the full document range in each category.
    cat_doc_queues: list[list[list[sqlite3.Row]]] = [
        _even_stride_order(list(doc_map.values())) for doc_map in by_cat_doc.values()
    ]
    doc_cursor = 0
    while len(selected_ids) < limit:
        added_any = False
        for doc_lists in cat_doc_queues:
            if doc_cursor < len(doc_lists):
                doc_chunks = doc_lists[doc_cursor]
                substantive_pool = [
                    c for c in doc_chunks if int(c["word_count"]) >= DEFAULT_MIN_WORDS
                ]
                pool = substantive_pool if substantive_pool else doc_chunks
                mid_row = pool[len(pool) // 2]
                cid = int(mid_row["chunk_id"])
                if cid not in used_ids:
                    selected_ids.append(cid)
                    used_ids.add(cid)
                    added_any = True
                    if len(selected_ids) >= limit:
                        break
        if not added_any:
            break
        doc_cursor += 1

    if len(selected_ids) < limit:
        remaining = [r for r in meta_rows if int(r["chunk_id"]) not in used_ids]
        sub_rem = [r for r in remaining if int(r["word_count"]) >= DEFAULT_MIN_WORDS]
        rem_pool = sub_rem if len(sub_rem) >= (limit - len(selected_ids)) else remaining
        need = min(limit - len(selected_ids), len(rem_pool))
        for i in range(need):
            idx = int(i * len(rem_pool) / need)
            selected_ids.append(int(rem_pool[idx]["chunk_id"]))

    placeholders = ",".join("?" for _ in selected_ids)
    fetched = store.conn.execute(
        f"""
        SELECT c.id AS chunk_id, c.chunk_index, c.section, c.text, c.word_count,
               d.doc_id, d.title, d.category
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.id IN ({placeholders})
        """,
        selected_ids,
    ).fetchall()
    by_id = {int(r["chunk_id"]): r for r in fetched}
    return [by_id[cid] for cid in selected_ids if cid in by_id]


def _extract_positive_probe(chunk_text: str, *, offset_shift: int = 0) -> str:
    """Extract a realistic 5-6 content-word topic probe from a chunk."""
    stripped_fences = _FENCE_STRIP_RE.sub(" ", chunk_text)
    cleaned = _MD_SYNTAX_LINE_RE.sub(" ", stripped_fences)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        cleaned = re.sub(r"\s+", " ", chunk_text).strip()

    content_words = [
        w for w in _CONTENT_WORD_RE.findall(cleaned) if w.lower() not in FTS_STOPWORDS
    ]
    seen: set[str] = set()
    uniq: list[str] = []
    for w in content_words:
        lw = w.lower()
        if lw not in seen:
            seen.add(lw)
            uniq.append(w)

    if not uniq:
        raw_words = cleaned.split()
        if len(raw_words) <= 1:
            return cleaned
        return " ".join(raw_words[: max(1, len(raw_words) // 2)])

    if len(uniq) <= 6:
        return " ".join(uniq[: max(1, len(uniq) - 1)])

    k = 6
    step = len(uniq) / k
    return " ".join(uniq[(int(i * step) + offset_shift) % len(uniq)] for i in range(k))


def _select_negative_probes(
    store: CorpusVaultStore, custom_negatives: Sequence[str] | None
) -> list[str]:
    if custom_negatives is not None:
        cleaned = [q.strip() for q in custom_negatives if q.strip()]
        if not cleaned:
            raise ValueError("custom_negatives must contain at least one non-empty query.")
        return cleaned

    scored: list[tuple[float, str]] = []
    for probe in _DEFAULT_NEGATIVE_PROBES:
        hits = store.search(probe, mode="bm25", top_k=1).results
        top_bm25 = hits[0].score if hits else 0.0
        scored.append((top_bm25, probe))

    zero_hit = [p for score, p in scored if score == 0.0]
    if len(zero_hit) >= 8:
        return zero_hit
    scored.sort(key=lambda item: item[0])
    return [p for _score, p in scored[:10]]


def _recommend_threshold(
    pos_dists: Sequence[float], neg_dists: Sequence[float]
) -> tuple[float, dict[str, float], dict[str, float]]:
    pos_arr = np.asarray(sorted(pos_dists), dtype=np.float64)
    neg_arr = np.asarray(sorted(neg_dists), dtype=np.float64)

    pos_pct = {
        "p50": round(float(np.percentile(pos_arr, 50)), 4),
        "p90": round(float(np.percentile(pos_arr, 90)), 4),
        "p95": round(float(np.percentile(pos_arr, 95)), 4),
        "max": round(float(pos_arr[-1]), 4),
    }
    neg_pct = {
        "min": round(float(neg_arr[0]), 4),
        "p05": round(float(np.percentile(neg_arr, 5)), 4),
        "p10": round(float(np.percentile(neg_arr, 10)), 4),
        "p50": round(float(np.percentile(neg_arr, 50)), 4),
    }

    if pos_pct["p95"] < neg_pct["p05"]:
        rec = 0.35 * pos_pct["p95"] + 0.65 * neg_pct["p05"]
        return round(float(np.clip(rec, 0.05, 1.95)), 4), pos_pct, neg_pct

    combined = np.unique(np.concatenate([pos_arr, neg_arr]))
    if len(combined) == 1:
        midpoints = combined
    else:
        midpoints = np.concatenate(
            [combined, 0.5 * (combined[:-1] + combined[1:])]
        )
        midpoints.sort()

    best_score = -2.0
    best_candidates: list[float] = []
    for cand in midpoints:
        tpr = float(np.mean(pos_arr <= cand))
        tnr = float(np.mean(neg_arr > cand))
        # Slight preference for negative rejection on ties to keep noise out.
        score = tpr + 1.05 * tnr - 1.0
        if score > best_score + 1e-9:
            best_score = score
            best_candidates = [float(cand)]
        elif abs(score - best_score) <= 1e-9:
            best_candidates.append(float(cand))

    chosen = 0.5 * (best_candidates[0] + best_candidates[-1]) if best_candidates else DEFAULT_MIN_NEGATIVE_DISTANCE
    return round(float(np.clip(chosen, 0.05, 1.95)), 4), pos_pct, neg_pct


def calibrate_store(
    store: CorpusVaultStore,
    *,
    embedder: Embedder,
    samples: int = 50,
    negative_queries: Sequence[str] | None = None,
    write_meta: bool = False,
) -> CalibrationReport:
    """Calibrate positive vs out-of-domain cosine distances for a specific vault DB."""
    store.ensure_verified()
    require_positive_int(samples, "samples", max_value=MAX_TOP_K)

    sampled_rows = _sample_diverse_chunks(store, samples)
    if not sampled_rows:
        raise ValueError(f"Cannot calibrate empty database: {store.db_path}")

    pos_probes = [_extract_positive_probe(str(r["text"])) for r in sampled_rows]
    pos_probes = [p for p in pos_probes if p]
    if not pos_probes:
        raise ValueError(f"Could not construct calibration probes from {store.db_path}")

    neg_probes = _select_negative_probes(store, negative_queries)

    def _probe_best_distances(probes: Sequence[str]) -> list[float]:
        dists: list[float] = []
        for probe in probes:
            resp, _ = run_search(
                store, probe, mode="vector", top_k=5, embedder=embedder
            )
            if resp.best_cosine_distance is not None:
                dists.append(resp.best_cosine_distance)
        return dists

    pos_dists = _probe_best_distances(pos_probes)
    neg_dists = _probe_best_distances(neg_probes)

    if not pos_dists or not neg_dists:
        raise ValueError(f"Insufficient vector distances produced during calibration of {store.db_path}")

    rec_thresh, pos_pct, neg_pct = _recommend_threshold(pos_dists, neg_dists)
    est_recall = round(sum(1 for d in pos_dists if d <= rec_thresh) / len(pos_dists), 4)
    est_reject = round(sum(1 for d in neg_dists if d > rec_thresh) / len(neg_dists), 4)

    persisted = False
    if write_meta:
        rec_thresh = store.set_recommended_max_distance(rec_thresh)
        persisted = True

    return CalibrationReport(
        db_path=str(store.db_path),
        embedding_model=str(store.get_meta("embedding_model") or embedder.model_name),
        positive_samples=len(pos_dists),
        negative_samples=len(neg_dists),
        positive_percentiles=pos_pct,
        negative_percentiles=neg_pct,
        recommended_max_distance=rec_thresh,
        estimated_positive_recall=est_recall,
        estimated_negative_rejection=est_reject,
        persisted_to_meta=persisted,
    )


def format_calibration_summary(report: CalibrationReport) -> str:
    """Format a CalibrationReport for human-readable terminal display."""
    pp = report.positive_percentiles
    npct = report.negative_percentiles
    saved_note = " (saved to DB meta)" if report.persisted_to_meta else ""
    return "\n".join(
        [
            f"Calibration summary for {report.db_path} (model: {report.embedding_model})",
            f"  Positive probes (n={report.positive_samples}): "
            f"p50={pp['p50']:.4f}  p90={pp['p90']:.4f}  p95={pp['p95']:.4f}  max={pp['max']:.4f}",
            f"  Negative probes (n={report.negative_samples}): "
            f"min={npct['min']:.4f}  p05={npct['p05']:.4f}  p10={npct['p10']:.4f}  p50={npct['p50']:.4f}",
            f"  Recommended --max-distance: {report.recommended_max_distance:.4f}{saved_note}",
            f"  Estimated probe separation: "
            f"positive recall={report.estimated_positive_recall * 100:.1f}%, "
            f"negative rejection={report.estimated_negative_rejection * 100:.1f}%",
        ]
    )


def generate_starter_eval_suite(
    store: CorpusVaultStore,
    *,
    count: int = 15,
    negative_count: int = 5,
) -> dict[str, Any]:
    """Bootstrap a starter evaluation JSON template sampled across categories and documents."""
    store.ensure_verified()
    require_positive_int(count, "count", max_value=MAX_TOP_K)
    require_positive_int(negative_count, "negative_count", max_value=MAX_TOP_K)

    sampled = _sample_diverse_chunks(store, count)
    if not sampled:
        raise ValueError(f"Cannot initialize eval suite from empty database: {store.db_path}")

    queries: list[dict[str, Any]] = []
    for idx, row in enumerate(sampled, start=1):
        preview = re.sub(r"\s+", " ", str(row["text"])).strip()
        if len(preview) > 220:
            preview = preview[:217] + "..."
        queries.append(
            {
                "id": f"pos_{idx:03d}",
                "kind": "positive",
                "query": "",
                "expected_doc_ids": [str(row["doc_id"])],
                "_prompt_slot": (
                    "Write a conceptual question answered by _source_preview "
                    "(avoid copying verbatim 5+ word phrases)."
                ),
                "_title": str(row["title"]),
                "_category": str(row["category"]),
                "_section": str(row["section"]),
                "_chunk_index": int(row["chunk_index"]),
                "_source_preview": preview,
            }
        )

    neg_probes = _select_negative_probes(store, None)[:negative_count]
    for idx, neg_q in enumerate(neg_probes, start=1):
        queries.append(
            {
                "id": f"neg_{idx:03d}",
                "kind": "negative",
                "query": neg_q,
            }
        )

    return {
        "description": f"Retrieval evaluation suite bootstrapped from {store.db_path.name}.",
        "_instructions": (
            "Fill in each positive item's 'query' field with a conceptual question or "
            "paraphrase answered by '_source_preview' without copying verbatim phrases. "
            "All '_'-prefixed helper fields are ignored automatically by 'corpusvault eval'."
        ),
        "queries": queries,
    }


def format_ablation_markdown(reports: list[EvalReport]) -> str:
    """Render one or more EvalReports as a clean GitHub-flavored Markdown table."""
    lines = [
        "| Config | Mode | Hit@K | MRR | Substantive% | Neg Reject% | Pos Dist | Neg Dist |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        pos_d = (
            f"{r.mean_positive_best_distance:.3f}"
            if r.mean_positive_best_distance is not None
            else "n/a"
        )
        neg_d = (
            f"{r.mean_negative_best_distance:.3f}"
            if r.mean_negative_best_distance is not None
            else "n/a"
        )
        safe_label = r.label.replace("|", "\\|")
        lines.append(
            f"| {safe_label} | {r.mode} | {r.positive_hit_rate * 100:.1f}% | "
            f"{r.mrr:.3f} | {r.substantive_passage_rate * 100:.1f}% | "
            f"{r.negative_rejection_rate * 100:.1f}% | {pos_d} | {neg_d} |"
        )
    return "\n".join(lines)
