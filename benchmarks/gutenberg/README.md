# Project Gutenberg 260-Book Reference Benchmark

Reproducible multi-domain retrieval and chunking-ablation benchmark for `corpusvault` over **260 public-domain English Project Gutenberg works** (`19.79 MB`, `pg1` through `pg76645`), sampled in ascending eBook ID order across genres (history, philosophy, theology, constitutional law, natural history, ethnology, folklore, cookery, craft manuals, and literature).

## Contents

- `manifest.json` — 260 ordered Project Gutenberg eBook IDs with titles, authors, byte lengths, and SHA-256 digests.
- `fetch_corpus.py` — deterministic corpus stager supporting both local Project Gutenberg mirrors (`--local-mirror`) and polite HTTPS downloads from `gutenberg.org`.
- `eval_queries.json` — 28 conceptual/paraphrased positive queries (zero verbatim 5-gram quotes copied from target works, including multi-book relevance sets across close genre distractors) + 10 out-of-domain modern technical negative queries.

## Reproducing the Benchmark

```bash
# 1. Stage the 260 works (from a local mirror or via HTTPS from Project Gutenberg)
python benchmarks/gutenberg/fetch_corpus.py --out data/gutenberg_benchmark
# (Or with a local mirror: --local-mirror /path/to/gutenberg/mirror)

# 2. Index with both structured and naive chunkers
corpusvault index \
  --corpus data/gutenberg_benchmark \
  --db runs/gutenberg_260_structured.db \
  --cleaner gutenberg \
  --chunker structured

corpusvault index \
  --corpus data/gutenberg_benchmark \
  --db runs/gutenberg_260_naive.db \
  --cleaner gutenberg \
  --chunker naive

# 3. Calibrate out-of-domain cosine-distance thresholds into each DB's metadata
corpusvault calibrate --db runs/gutenberg_260_structured.db --samples 60 --write-meta
corpusvault calibrate --db runs/gutenberg_260_naive.db --samples 60 --write-meta

# 4. Run 6-way retrieval & chunking ablation (vector, bm25, hybrid x structured, naive)
corpusvault eval \
  --db runs/gutenberg_260_structured.db runs/gutenberg_260_naive.db \
  --queries benchmarks/gutenberg/eval_queries.json
```

## Measured Reference Results (`BAAI/bge-small-en-v1.5`, Top-5)

- **Corpus:** 260 works (`19.79 MB`, ascending eBook IDs `pg1`–`pg76645`)
- **Index sizes:** `structured` = `13,167` chunks; `naive` = `16,837` chunks (`+27.9%` chunks)
- **Thresholds:** Calibrated automatically per index via `corpusvault calibrate --samples 60 --write-meta`

| Config | Mode | Hit@K | MRR | Substantive% | Neg Reject% | Pos Dist | Neg Dist |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| gutenberg_260_structured (structured) | vector | 100.0% | 0.949 | 100.0% | 100.0% | 0.220 | 0.412 |
| gutenberg_260_structured (structured) | bm25 | 96.4% | 0.911 | 100.0% | 0.0% | n/a | n/a |
| gutenberg_260_structured (structured) | hybrid | 100.0% | 0.964 | 100.0% | 100.0% | 0.220 | 0.412 |
| gutenberg_260_naive (naive) | vector | 96.4% | 0.964 | 100.0% | 100.0% | 0.224 | 0.425 |
| gutenberg_260_naive (naive) | bm25 | 96.4% | 0.929 | 100.0% | 0.0% | n/a | n/a |
| gutenberg_260_naive (naive) | hybrid | 100.0% | 0.931 | 100.0% | 100.0% | 0.224 | 0.425 |
