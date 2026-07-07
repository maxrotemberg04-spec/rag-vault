# rag-vault — design

*2026-07-06 · v1 design. This doc is the blueprint; it gets updated if reality disagrees with it.*

## What this is

A retrieval-augmented generation (RAG) system over my Obsidian vault — my real second brain (learning notes, project logs, career planning). Ask it a question in the terminal, get a grounded answer with citations that deep-link back into Obsidian. The same engine is exposed as an MCP server so AI coding agents on my machine can search my notes as a tool.

**Local-first by design:** my vault contains journal entries and career notes. Embeddings and default answer generation run on my Mac via Ollama. Nothing leaves the machine unless I explicitly opt into the Claude provider — and even then, only the question plus the few retrieved chunks are sent, never the vault.

**Hand-rolled by design:** at vault scale (dozens–hundreds of notes, a few thousand chunks), a vector database is overkill — brute-force cosine over a numpy matrix answers in well under a millisecond. So the vector store, BM25, and rank fusion are implemented here, in plain Python I can defend line by line. Frameworks (LangChain, LlamaIndex) are a deliberate *no*: they'd hide exactly the parts this project exists to understand.

## Goals / non-goals

**Goals (v1)**
1. `vault ask "…"` → cited, grounded answer in the terminal. Useful daily.
2. MCP server exposing `search_vault` / `ask_vault` to Claude Code sessions.
3. Measured retrieval quality: a gold-question eval comparing vector vs BM25 vs hybrid, with honest numbers in the README.
4. A README that demos the tool in ten seconds (GIF, architecture diagram, eval table, design decisions).

**Non-goals (v1)**
- No web UI (v1.5: single-file `vault ui`), no quiz mode, no cloud/hosted mode, no file-watcher daemon (v1.5: `--watch`), no link-graph ranking boost (v1.5).
- Not a general document platform: Obsidian-flavored markdown only.

## Architecture

```
                    ┌─────────────────────────────────────────┐
                    │                ragvault/                │
  Obsidian vault ──▶  chunker ──▶ embeddings ──▶ store        │
   (*.md files)     │   (md-aware)   (Ollama)     (SQLite)    │
                    │                                         │
  question ────────▶  search (cosine + BM25 → RRF fusion)     │
                    │      │                                  │
                    │      ▼                                  │
                    │  answer (qwen local | claude opt-in)    │
                    └──────┬──────────────────────┬───────────┘
                           ▼                      ▼
                     cli.py (rich)          mcp_server.py
                     index·ask·search·      search_vault
                     eval·stats             ask_vault
```

One core library, two faces — the CLI and the MCP server — plus an eval harness built into the CLI (`vault eval`). The faces contain no logic of their own; they call the same core functions, so behavior can't drift between them.

## Components

### chunker.py — markdown-aware splitting
- Walks the vault for `*.md`, skipping a code-level exclude tuple (`DEFAULT_EXCLUDES`: `.obsidian`, `.trash`, `.ragvault`, `.git`, plus dot-prefixed dirs).
- Parses YAML frontmatter: `title` used for breadcrumbs (falls back to the filename stem — emoji filenames are first-class); other frontmatter keys are parsed but unused in v1.
- Splits on headings (`#`–`######`). Each chunk carries a **breadcrumb**: `🏠 HOME > 🏁 JULY SPRINT`. Sections longer than ~1,600 chars split further on paragraph boundaries with one-paragraph overlap; target chunk size ~200–400 tokens.
- Extracts `[[wikilinks]]` per chunk (stored now; used by the v1.5 graph boost).
- Produces two texts per chunk: `display_text` (verbatim, for humans) and `embed_text` (Obsidian syntax normalized: callout markers stripped, `[[Note|alias]]` → `alias`, checkboxes/formatting noise removed) — retrieval quality without lying to the reader.

### embeddings.py — Ollama client
- `nomic-embed-text` (768-dim) via `POST /api/embed`, batched (32 chunks/request), httpx with timeout + 3 retries.
- Uses the model's task prefixes: `search_document: ` when indexing, `search_query: ` when querying (measurably better retrieval; documented in code).
- Vectors unit-normalized at write time so cosine similarity = dot product.
- The embedder is injected (a callable), so tests run with a deterministic fake — no Ollama in CI.

### store.py — SQLite + incremental sync
```sql
notes  (path TEXT PRIMARY KEY, title TEXT, mtime REAL, content_hash TEXT)
chunks (id INTEGER PK, note_path TEXT REFERENCES notes ON DELETE CASCADE,
        breadcrumb TEXT, display_text TEXT, embed_text TEXT,
        links TEXT,             -- JSON array of wikilink targets
        embedding BLOB)         -- float32[768], unit-normalized
meta   (key TEXT PRIMARY KEY, value TEXT)  -- embed_model, last_index (no schema_version in v1)
```
- DB lives at `<vault>/.ragvault/index.db` (inside the vault but hidden; `.gitignore`'d if the vault is ever a repo). Override with `--db`.
- **Sync algorithm:** walk vault → sha256 each file → new/changed hashes are re-chunked + re-embedded, deleted paths are removed, unchanged files untouched. Re-index after editing one note = one file's work.
- **Sync is all-or-nothing**: the whole sync runs in one transaction and rolls back cleanly on failure — no per-file skip-and-continue for store writes. (Per-file *read* errors during chunking are handled separately — see Error handling.)
- At query time the store loads all embeddings into one numpy `float32` matrix (N×768) — at vault scale this is a few MB, rebuilt lazily per process.

### search.py — hybrid retrieval
- **Vector:** query → embed → `scores = matrix @ q` (both normalized) → ranked list.
- **BM25 (hand-rolled):** k1=1.5, b=0.75, over `embed_text`. Tokenizer: lowercase + Unicode word regex (emoji-safe); no stemming or stopword lists — kept simple on purpose, documented trade-off.
- **Fusion — Reciprocal Rank Fusion:** `score(chunk) = Σ_lists 1/(60 + rank)`. No weights to tune, robust to score-scale mismatch between the two lists.
- API: `search(query, k=6, mode="hybrid"|"vector"|"bm25")` → `[{chunk, note, breadcrumb, score, obsidian_uri}]`. `mode` exists so the eval can compare all three honestly.

### answer.py — grounded generation
- Providers behind one interface (same pattern as my eval-harness): **`qwen`** (Ollama chat, default `qwen2.5:3b`), **`claude`** (Anthropic SDK, default `claude-sonnet-5`, only offered when `ANTHROPIC_API_KEY` is set), **`none`** (skip the LLM, show sources only).
- Grounding contract in the system prompt: answer **only** from the provided numbered excerpts; cite as `[1]`, `[2]`; if the excerpts don't contain the answer, say *"That's not in the vault."* No outside knowledge.
- Returns `{answer, sources}`; the CLI renders the answer plus a numbered source panel: note title, breadcrumb, score, and an `obsidian://open?vault=<name>&file=<path>` link (clickable in iTerm/modern terminals).
- If `claude` is requested without a key: warn and fall back to `qwen`.
- Both providers' failures (Ollama unreachable, Claude API error, empty response) are mapped to a single `AnswerError`, so the CLI has one exception type to catch and report regardless of provider (post-review hardening).

### cli.py — the daily tool
```
python -m ragvault index  [--vault PATH] [--rebuild]
python -m ragvault ask    "question" [--k 6] [--provider qwen|claude|none] [--show-chunks]
python -m ragvault search "query"    [--k 6] [--mode hybrid|vector|bm25]
python -m ragvault eval   [--gold evals/gold.yaml] [--report results/eval.md]
python -m ragvault stats
```
- Vault path resolution: `--vault` flag → `RAGVAULT_VAULT` env → error with a helpful message. Nothing hardcoded; my shell gets `alias vault="python -m ragvault"` with the env var set.
- `rich` output: spinner during retrieval/generation, answer in a panel, sources as a table. `stats` prints note/chunk counts, embed model, DB size, last index time.

### mcp_server.py — the agent face
- Python MCP SDK, stdio transport. Two tools:
  - `search_vault(query: str, k: int = 6)` → list of `{text, note, breadcrumb, score, obsidian_uri}`
  - `ask_vault(question: str)` → `{answer, sources}` (uses the local qwen provider — an MCP client's own model can synthesize from `search_vault` instead, and that's the documented recommendation)
- Registered once: `claude mcp add ragvault -e RAGVAULT_VAULT=~/Documents/FOCUS -- python /path/to/mcp_server.py`. After that, any Claude Code session on this Mac can search my second brain. README shows a real session doing it.

### evals/gold.yaml — retrieval quality, measured
```yaml
- question: "What is my north star goal?"
  expect_note: "🏠 HOME.md"          # substring match on note path
- question: "Which pattern does a Redis rate limiter use?"
  expect_note: "Session Log"
```
- ~12 real questions I actually ask, curated so nothing private ships (questions reference facts already public on my resume/GitHub).
- Metrics: **hit@1, hit@3, hit@6** (did the expected note appear in the top k results?) and **MRR** (mean reciprocal rank — average of 1/rank of the first correct hit).
- `vault eval` prints a table with one row per mode (vector / bm25 / hybrid); it writes a markdown report only when `--report PATH` is passed (not by default). The README embeds the real numbers, whatever they are. If hybrid doesn't win, that finding gets written up honestly.

## Error handling

| Failure | Behavior |
|---|---|
| Ollama not running | `Can't reach Ollama at localhost:11434 — start it with: ollama serve` |
| Embed model missing | `Model not found — run: ollama pull nomic-embed-text` |
| No index yet | `No index found — run: python -m ragvault index` |
| Vault path missing/invalid | Clear error naming the flag and env var |
| `claude` without API key | Warn → fall back to `qwen` |
| Embed request timeout | 3 retries with backoff, then fail the file, keep indexing others, exit non-zero with a summary |
| Unreadable vault file (permissions, encoding) | `index` raises a named `VaultReadError` for that file and stops with a clear message naming the file (post-review hardening) |
| Empty retrieval (no chunks pass) | Say so; never send the LLM an empty context |

## Testing & CI

- **Unit tests** (pytest, fixtures under `tests/fixtures/mini-vault/`): chunker (frontmatter, heading splits, breadcrumbs, emoji filenames, oversized sections, wikilink extraction), BM25 (scores verified against hand-computed values), RRF fusion, store sync (add / modify / delete → correct diff re-embeds), answer-prompt assembly (citations numbered correctly).
- **Fake embedder** (deterministic hash-based vectors) makes the whole pipeline testable offline.
- **CI** (GitHub Actions, Python 3.12): ruff + pytest on every push/PR. Local dev on 3.14 is fine; CI pins the version the ecosystem guarantees.

## README plan (the recruiter's ten seconds)

1. Hero: one-line pitch + **demo GIF** (scripted with `vhs`, reproducible: `vault ask "what did I decide about Coach's safety layer?"` → cited answer).
2. Badges: CI, Python, license.
3. "How it works" — the architecture diagram (mermaid).
4. **Real eval table** — vector vs BM25 vs hybrid on my vault.
5. MCP section — screenshot of a Claude Code session calling `search_vault`.
6. **Design decisions** — why hand-rolled beats a framework here; why local-first; why no vector DB at this scale; what I'd change at 100k documents (honest scaling discussion).
7. Quickstart (any Obsidian vault, not just mine) + limitations + v1.5 roadmap.

## Repo hygiene

- Rename directory `rag-vault.py` → `rag-vault`; GitHub repo `maxrotemberg04-spec/rag-vault`, public, description: *"Local-first RAG over my Obsidian vault — hand-rolled hybrid retrieval (BM25 + embeddings + RRF), cited answers, MCP server for AI agents."* Topics: `rag`, `obsidian`, `local-first`, `ollama`, `mcp`, `embeddings`, `bm25`, `python`.
- Commits: short imperative subjects, meaningful increments, no co-author trailers.
- MIT license, `.gitignore` (venv, `__pycache__`, `.ragvault/`, `results/`).

## Done when (v1 acceptance)

- [ ] `vault index` on FOCUS completes; re-run touches only changed notes
- [ ] `vault ask` returns a grounded, cited answer with working `obsidian://` links
- [ ] `vault eval` prints the 3-mode comparison table from ≥12 gold questions
- [ ] MCP server registered and demonstrably used by a Claude Code session
- [ ] Tests green locally and in CI; README complete with GIF, diagram, eval table, design decisions
- [ ] Pushed public with description + topics

## v1.5 roadmap (documented in README, not built now)

`vault ui` (single-file local web page) · link-graph ranking boost via `[[wikilinks]]` · `--watch` auto-reindex · semantic query cache.
