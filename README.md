# CorpusVault

[![PyPI](https://img.shields.io/pypi/v/corpusvault.svg)](https://pypi.org/project/corpusvault/)
[![Python](https://img.shields.io/pypi/pyversions/corpusvault.svg)](https://pypi.org/project/corpusvault/)
[![License: MIT](https://img.shields.io/pypi/l/corpusvault.svg)](https://github.com/krisleighmiller/corpusvault/blob/main/LICENSE)

**Local, zero-leakage hybrid semantic search and retrieval-evaluation toolkit backed by a single SQLite file (`FTS5` + `sqlite-vec` + `fastembed`).**

`corpusvault` turns any directory of plain-text or Markdown documents into an offline, auditable hybrid search engine—with zero cloud API calls, zero external database servers, exact character-span provenance, calibrated out-of-domain rejection, and a built-in retrieval evaluation harness.

## Key Capabilities

- **3-dependency offline core (`fastembed`, `sqlite-vec`, `numpy`):** Runs locally on CPU via ONNX (`BAAI/bge-small-en-v1.5` by default), caching models under `$XDG_CACHE_HOME/corpusvault/fastembed` (`~/.cache/corpusvault/fastembed`, overridable via `--cache-dir` or `CORPUSVAULT_CACHE_DIR`) and supporting strict air-gapped operation (`--offline`).
- **Single-file portability & exact character provenance:** Documents, chunks, `FTS5` (BM25) lexical indexes, and `sqlite-vec` (cosine KNN) embeddings live in one SQLite `.db` file (WAL-mode while a writer is open; see [Backups and copies](#backups-and-copies) before copying it). Every chunk records `[char_start, char_end)` character offsets mapped back to `raw_bytes.decode(doc_metadata["encoding"])` across UTF-8 BOMs, `\r\n` line endings, stripped Markdown YAML frontmatter, and Project Gutenberg boilerplate.
- **Markdown, short-note & technical-corpus aware:** Preserves fenced code blocks, pipe tables, lists, hierarchical `#`–`######` section breadcrumbs, short atomic notes (<25 words), and multi-sentence ALL-CAPS contract clauses. Supports `--fts-tokenizer {porter,unicode61,trigram}` for English prose, multilingual text, or code/identifier substrings.
- **Calibrated "no match" handling:** `corpusvault calibrate` measures positive vs. out-of-domain cosine-distance percentiles on your actual indexed database and persists `recommended_max_distance` so `corpusvault search --auto-threshold` rejects unsupported queries instead of returning confident-looking noise.
- **Corpus-agnostic evaluation & CI gates:** `corpusvault eval --init` bootstraps an evaluation template directly from any SQLite vault; `corpusvault eval` compares chunking and retrieval strategies (`vector`, `bm25`, `hybrid` Reciprocal Rank Fusion) and enforces `--min-hit-rate` / `--min-neg-reject-rate` exit gates in CI.
- **Hardened untrusted-DB & read-only safety:** Enforces `trusted_schema=OFF`, schema-level view/trigger refusal across Python 3.11+ (plus C-level `SQLITE_DBCONFIG_DEFENSIVE` and disabled view/trigger execution on Python 3.12+), `PRAGMA query_only=ON` on read-only opens (including immutable read-only mounts), `O_NOFOLLOW` file containment, `0600` database creation permissions, and terminal escape-sequence sanitization.
- **Optional read-only MCP stdio server (`corpusvault[mcp]`):** Exposes `corpusvault_search`, `corpusvault_show`, and `corpusvault_stats` over stdio so local coding and research agents can query any `.db` without write access.

## Scope & Explicit Non-Goals (v0.1)

- **In scope:** Plain-text corpora (`.txt`, `.rst`, `.log`, custom `--extensions`), Markdown vaults/docs (`.md` with YAML frontmatter, headings, code blocks, and tables), and Project Gutenberg plain-text archives (`--cleaner auto`).
- **Out of scope:** Binary file parsers (PDF, DOCX, EPUB—convert to text or Markdown first), OCR repair heuristics, and networked servers or hosted embedding APIs.

## Installation

### From PyPI

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install corpusvault
corpusvault --version
```

The first indexing or search command downloads the embedding model (about 130 MB) unless it is already cached; `--offline` refuses to fetch it and fails instead.

### From a release wheel (offline or pinned installs)

Download the wheel from the [latest release](https://github.com/krisleighmiller/corpusvault/releases/latest) and install it:

```bash
pip install ./corpusvault-*.whl
```

### From a source checkout

```bash
python3 -m venv .venv
source .venv/bin/activate

# Core CLI & library (fastembed, sqlite-vec, numpy)
pip install .

# Optional: include the read-only MCP stdio server
pip install ".[mcp]"

# Development & test suite
pip install -e ".[dev,mcp]"
```

### Building distributions

```bash
python -m build          # sdist + wheel in dist/
```

`dist/` is git-ignored on purpose: a wheel sitting next to the source is a stale artifact
waiting to be installed by mistake. Rebuild it from the tagged commit before uploading
anything, and expect `python -m build --no-isolation` to fail unless `setuptools` is
installed in the active environment (the default isolated build does not need it).

## Backups and copies

Vaults run in SQLite WAL mode while a writer is open. `vault.db` on its own is a complete
vault only when no `vault.db-wal` sidecar exists, which a clean `corpusvault` exit
guarantees (it checkpoints and switches back to `journal_mode=DELETE`). A copy taken
during `corpusvault index`, or after a crash or `kill -9`, can refuse to open
(`not a valid CorpusVault database`) or silently omit recent documents.

Take a SQLite backup instead of a file copy:

```bash
sqlite3 vault.db ".backup 'vault-copy.db'"
# or, equivalently and available from Python:
# conn.execute("VACUUM INTO ?", ("vault-copy.db",))
```

`VACUUM INTO` works from another process while the vault is open and yields one
self-contained, openable file. If a closing checkpoint cannot finish (for example, a
backup job is holding a read transaction), `corpusvault` prints a warning to stderr naming
the leftover `-wal` file; library callers get the same messages from
`store.close_warnings` after `close()`.

## Custom Corpus Workflow

### 1. Index a directory of Markdown or text files

```bash
corpusvault index \
  --corpus /path/to/notes_or_docs \
  --db vault.db \
  --cleaner auto \
  --chunker structured \
  --extensions .md .txt \
  --fts-tokenizer porter
```

- `--cleaner auto` parses leading YAML frontmatter (`title`, `author`, `category`, `language`, `doc_id`, `tags`) on Markdown files, strips Project Gutenberg headers/footers when detected, and falls back to generic text cleaning otherwise.
- Re-running `corpusvault index` hashes files with SHA-256 to skip unchanged documents. `--prune` removes documents recorded under that same corpus root whose source files are gone; it refuses a single-file corpus or a scan that finds no files, and never touches documents from other corpus roots in the same vault. Vaults indexed before corpus-root tracking was added have no recorded root: re-index each corpus once (without `--prune`) to adopt it, since unrooted documents are never pruned.
- Use `--fts-tokenizer unicode61` for non-English corpora or `--fts-tokenizer trigram` for exact identifier/substring matching.

### 2. Calibrate an out-of-domain distance threshold

```bash
corpusvault calibrate --db vault.db --samples 50 --write-meta
```

Samples substantive passages from `vault.db` against out-of-domain negative probes (customizable via `--negatives`), reports positive/negative cosine-distance percentiles, and stores `recommended_max_distance` in the database `meta` table.

### 3. Search & inspect surrounding context

```bash
# Hybrid search (BM25 + cosine KNN via Reciprocal Rank Fusion) using calibrated threshold
corpusvault search --db vault.db "quorum leader election timeout" --mode hybrid --auto-threshold

# Read a matched passage alongside ±1 neighboring chunks in document order
corpusvault show --db vault.db --chunk-id 42 --window 1

# Inspect corpus counts, categories, tokenizer, and calibrated metadata
corpusvault stats --db vault.db
```

Pass `--json` to `search`, `show`, `calibrate`, or `eval` for machine-readable output.

### 4. Bootstrap & run retrieval evaluation

```bash
# Sample diverse passages from your vault into a starter eval template
corpusvault eval --init --db vault.db --out eval_queries.json --count 15

# After replacing placeholder prompts with conceptual questions (see examples/custom_eval_queries.json):
corpusvault eval \
  --db vault.db \
  --queries eval_queries.json \
  --modes vector bm25 hybrid \
  --min-hit-rate 0.90 \
  --min-neg-reject-rate 0.90
```

### 5. Expose a vault to local agents via MCP (`corpusvault[mcp]`)

```bash
corpusvault mcp --db /absolute/path/to/vault.db --offline
```

Example `mcpServers` client configuration:

```json
{
  "mcpServers": {
    "corpusvault": {
      "command": "corpusvault",
      "args": ["mcp", "--db", "/absolute/path/to/vault.db", "--offline"]
    }
  }
}
```

The server opens the SQLite database strictly `read_only=True` and exposes three read-only tools: `corpusvault_search`, `corpusvault_show`, and `corpusvault_stats`.

## Reproducible 260-Book Scale Benchmark (`benchmarks/gutenberg/`)

`benchmarks/gutenberg/` provides a reproducible multi-domain benchmark over **260 public-domain English Project Gutenberg works** (`19.79 MB`, sampled in ascending eBook ID order `pg1`–`pg76645` across history, philosophy, law, natural history, folklore, craft manuals, and literature) with SHA-256 manifest verification and 38 queries (28 conceptual positive queries with zero verbatim 5-gram quotes + 10 modern technical negative queries).

Measured Top-5 ablation (`BAAI/bge-small-en-v1.5`, thresholds calibrated per index via `corpusvault calibrate --samples 60 --write-meta`; `structured` = `13,167` chunks vs. `naive` = `16,837` chunks):

| Config | Mode | Hit@5 | MRR | Substantive% | Neg Reject% | Pos Dist | Neg Dist |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gutenberg_260_structured` (`structured`) | `vector` | 100.0% | 0.949 | 100.0% | 100.0% | 0.220 | 0.412 |
| `gutenberg_260_structured` (`structured`) | `bm25` | 96.4% | 0.911 | 100.0% | 0.0% | n/a | n/a |
| `gutenberg_260_structured` (`structured`) | `hybrid` | **100.0%** | **0.964** | **100.0%** | **100.0%** | 0.220 | 0.412 |
| `gutenberg_260_naive` (`naive`) | `vector` | 96.4% | 0.964 | 100.0% | 100.0% | 0.224 | 0.425 |
| `gutenberg_260_naive` (`naive`) | `bm25` | 96.4% | 0.929 | 100.0% | 0.0% | n/a | n/a |
| `gutenberg_260_naive` (`naive`) | `hybrid` | 100.0% | 0.931 | 100.0% | 100.0% | 0.224 | 0.425 |

See [`benchmarks/gutenberg/README.md`](benchmarks/gutenberg/README.md) for full reproduction commands (`fetch_corpus.py`, `index`, `calibrate`, and `eval`).

## Development & Verification

```bash
pytest -q
```

The test suite runs offline in ~3–4 seconds once `BAAI/bge-small-en-v1.5` is cached locally, covering character-span provenance (BOM, CRLF, YAML frontmatter, Gutenberg headers), FTS5 tokenizers, calibration, evaluation gates, SQLite security hardening, read-only MCP tool handlers & stdio JSON-RPC framing, benchmark manifest integrity, and a zero-lexical-overlap `FastEmbedder` paraphrase test.

## License

[MIT](LICENSE)
