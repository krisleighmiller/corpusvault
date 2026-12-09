"""Real FastEmbedder semantic paraphrase retrieval test (zero lexical overlap)."""

from __future__ import annotations

import os

import pytest

from corpusvault.embedder import FastEmbedder
from corpusvault.eval import EvalQuery, calibrate_store, evaluate_store
from corpusvault.pipeline import index_corpus
from corpusvault.retrieval import FTS_STOPWORDS, FTS_TOKEN_RE
from corpusvault.store import CorpusVaultStore


def _content_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in FTS_TOKEN_RE.findall(text)
        if len(tok) >= 3 and tok.lower() not in FTS_STOPWORDS
    }


def _prefix_stems(tokens: set[str], prefix_len: int = 4) -> set[str]:
    return {t[:prefix_len] for t in tokens if len(t) >= prefix_len}


# 16 multi-domain passages (2 close distractors per domain).
CORPUS_DOCS: dict[str, tuple[str, str]] = {
    "doc_01.md": (
        "Commercial Excuse Clause",
        "Neither signatory shall be held in breach when earthquakes, typhoons, "
        "trade embargoes, armed insurrection, or regional power blackouts render "
        "scheduled delivery impossible, provided written notice is dispatched promptly.",
    ),
    "doc_02.md": (
        "Executive Departure Covenant",
        "Following voluntary resignation, former vice presidents may not solicit "
        "existing enterprise accounts or join competing software vendors within "
        "the same territory for twelve consecutive calendar months.",
    ),
    "doc_03.md": (
        "Photometric Companion Survey",
        "Astronomers uncover unseen worlds circling distant suns by recording tiny, "
        "periodic dimming intervals whenever an orbiting body passes across the "
        "bright stellar disk.",
    ),
    "doc_04.md": (
        "Core Collapse Nucleosynthesis",
        "When a supergiant star exhausts nuclear fuel, gravitational implosion "
        "triggers a cataclysmic blast wave that scatters newly forged iron and "
        "nickel across surrounding interstellar clouds.",
    ),
    "doc_05.md": (
        "Subterranean Symbiosis",
        "Threadlike subterranean fungi wrap around conifer roots, trading dissolved "
        "soil phosphorus and trace minerals in return for carbohydrates synthesized "
        "in sunlit needles.",
    ),
    "doc_06.md": (
        "Epidermal Pore Regulation",
        "Microscopic openings on leaf undersides bordered by paired guard cells "
        "shut tightly during arid heatwaves to prevent excessive moisture evaporation "
        "while balancing carbon dioxide uptake.",
    ),
    "doc_07.md": (
        "Agency and Externals",
        "Serenity arises from separating our own deliberate judgments, intentions, "
        "and desires from external fortune such as public reputation, bodily "
        "illness, or material wealth beyond our command.",
    ),
    "doc_08.md": (
        "Morning Mortality Reflection",
        "Contemplating the brevity of human lifespan upon waking strips away "
        "petty resentment, idle procrastination, and anxious vanity throughout "
        "the remainder of the day.",
    ),
    "doc_09.md": (
        "Downstream Fault Isolation",
        "After consecutive remote procedure timeouts against an overloaded "
        "payment service, the caller trips an open switch and fails fast locally "
        "so thread-pool saturation cannot cascade cluster-wide.",
    ),
    "doc_10.md": (
        "Digest-Addressed Storage",
        "Immutable binary objects are stored under keys derived from cryptographic "
        "SHA-256 hashes, enabling automatic deduplication of identical payloads "
        "and instant corruption detection upon retrieval.",
    ),
    "doc_11.md": (
        "Jettison Contribution Rule",
        "When mariners deliberately heave deck containers overboard during a "
        "violent gale to keep a listing freighter afloat, all surviving cargo "
        "owners share the resulting financial sacrifice proportionally.",
    ),
    "doc_12.md": (
        "Coastal Towage Award",
        "Independent tugboat crews who voluntarily secure lines to a rudderless "
        "tanker drifting toward rocky shoals earn an equitable maritime reward "
        "once the vessel reaches safe anchorage.",
    ),
    "doc_13.md": (
        "Nocturnal Hormone Entrainment",
        "Dimming ambient light in the evening stimulates pineal melatonin release, "
        "gradually resynchronizing the hypothalamic master clock after rapid "
        "eastward travel across multiple time zones.",
    ),
    "doc_14.md": (
        "Immunological Recall",
        "Following initial exposure to weakened viral proteins, specialized "
        "lymphocytes persist in lymphoid tissues and mount rapid neutralizing "
        "antibody production years later upon real infection.",
    ),
    "doc_15.md": (
        "Insulated Risk Behavior",
        "Institutions take reckless financial gambles whenever government bailout "
        "promises or comprehensive coverage shield executives from personally "
        "absorbing the downside losses of failure.",
    ),
    "doc_16.md": (
        "Specialization Opportunity Cost",
        "Two nations both prosper through bilateral commerce even if one produces "
        "every commodity with fewer labor hours, provided each concentrates on "
        "goods with the lowest domestic sacrifice.",
    ),
}

# Pure conceptual paraphrases sharing ZERO content words (and zero 4-char stems)
# with their expected target document's title or body.
PARAPHRASE_POSITIVES: tuple[tuple[str, str, str], ...] = (
    (
        "para_contracts",
        "natural disasters halting contractual obligations without liability",
        "doc_01.md",
    ),
    (
        "para_astronomy",
        "finding exoplanets via recurring starlight dips",
        "doc_03.md",
    ),
    (
        "para_botany",
        "woodland flora exchanging sweet sap with woodland mushrooms for nourishment",
        "doc_05.md",
    ),
    (
        "para_stoic",
        "stoic distinction between controllable choices versus fate",
        "doc_07.md",
    ),
    (
        "para_systems",
        "halting microservice traffic to prevent systemic backend outages",
        "doc_09.md",
    ),
    (
        "para_maritime",
        "splitting expenses among merchants after throwing crates into the sea in a storm",
        "doc_11.md",
    ),
    (
        "para_medicine",
        "resetting biological sleep rhythms caused by jetlag",
        "doc_13.md",
    ),
    (
        "para_econ",
        "excessive speculation induced by safety nets protecting against bankruptcy",
        "doc_15.md",
    ),
)

OUT_OF_DOMAIN_NEGATIVES: tuple[tuple[str, str], ...] = (
    ("neg_pastry", "laminated croissant butter puff pastry proofing temperature"),
    ("neg_baseball", "left-handed bullpen pitcher slider spin rate batting average"),
    ("neg_knitting", "worsted merino wool circular knitting needle rib stitch"),
    ("neg_ceramics", "stoneware reduction kiln celadon pottery glaze crazing"),
    ("neg_chess", "sicilian defense najdorf variation queenside castling pawn storm"),
)


@pytest.fixture(scope="module")
def fast_embedder() -> FastEmbedder:
    offline_only = os.environ.get("CORPUSVAULT_OFFLINE_TESTS") == "1"
    try:
        return FastEmbedder("BAAI/bge-small-en-v1.5", local_files_only=offline_only)
    except Exception as exc:
        if offline_only:
            pytest.skip(f"Cached FastEmbed model unavailable in offline mode: {exc}")
        # Retry strictly offline check vs network restriction
        pytest.skip(f"FastEmbed model BAAI/bge-small-en-v1.5 unavailable: {exc}")


@pytest.mark.semantic
def test_zero_lexical_overlap_paraphrase_retrieval_beats_bm25(
    tmp_path_factory: pytest.TempPathFactory, fast_embedder: FastEmbedder
) -> None:
    # 1. Programmatically prove zero content-word AND zero 4-char stem overlap
    #    between every positive query and its target document.
    for qid, query_text, target_doc in PARAPHRASE_POSITIVES:
        title, body = CORPUS_DOCS[target_doc]
        q_tokens = _content_tokens(query_text)
        d_tokens = _content_tokens(f"{title} {body}")
        exact_overlap = q_tokens & d_tokens
        stem_overlap = _prefix_stems(q_tokens) & _prefix_stems(d_tokens)
        assert not exact_overlap, f"{qid} shares exact content words {exact_overlap} with {target_doc}"
        assert not stem_overlap, f"{qid} shares 4-char stems {stem_overlap} with {target_doc}"

    work_dir = tmp_path_factory.mktemp("semantic_paraphrase")
    corpus_dir = work_dir / "corpus"
    corpus_dir.mkdir()
    for filename, (title, body) in CORPUS_DOCS.items():
        (corpus_dir / filename).write_text(
            f"---\ntitle: {title}\ndoc_id: {filename}\n---\n\n# {title}\n\n{body}\n",
            encoding="utf-8",
        )

    db_path = work_dir / "semantic.db"
    summary = index_corpus(corpus_dir, db_path, embedder=fast_embedder)
    assert summary.files_indexed == len(CORPUS_DOCS)

    eval_queries = [
        EvalQuery(id=qid, query=qtext, kind="positive", expected_doc_ids=(doc_id,))
        for qid, qtext, doc_id in PARAPHRASE_POSITIVES
    ] + [
        EvalQuery(id=nid, query=ntext, kind="negative")
        for nid, ntext in OUT_OF_DOMAIN_NEGATIVES
    ]

    with CorpusVaultStore(db_path) as store:
        cal = calibrate_store(store, embedder=fast_embedder, samples=16, write_meta=True)
        assert store.get_recommended_max_distance() == cal.recommended_max_distance

        bm25_rep = evaluate_store(store, embedder=None, queries=eval_queries, mode="bm25", top_k=3)
        vec_rep = evaluate_store(
            store, embedder=fast_embedder, queries=eval_queries, mode="vector", top_k=3
        )
        hyb_rep = evaluate_store(
            store, embedder=fast_embedder, queries=eval_queries, mode="hybrid", top_k=3
        )

    # BM25 cannot match any zero-overlap conceptual paraphrase (0% Hit@3).
    assert bm25_rep.positive_hit_rate == 0.0
    # Dense vector and hybrid RRF achieve 100% Hit@3 and 100% negative rejection.
    assert vec_rep.positive_hit_rate == 1.0
    assert vec_rep.negative_rejection_rate == 1.0
    assert hyb_rep.positive_hit_rate == 1.0
    assert hyb_rep.negative_rejection_rate == 1.0
