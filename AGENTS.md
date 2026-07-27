# rag-vault — agent instructions

Local-first RAG over Max's Obsidian vault — ask the second brain questions in the terminal, get grounded answers with citations that deep-link back into Obsidian. Retrieval is hand-rolled (BM25 + embeddings + reciprocal rank fusion), and the engine doubles as an MCP server so local agents can search the notes as a tool.

**Public portfolio repo — this code is part of Max's pitch; keep it interview-clean.** Python 3.12. Tests: `pytest -q` (same as CI).

## Hard rules

1. **Commits are 100% Max.** Never add AI co-author trailers or AI attribution to commits, code comments, or docs.
2. **Evidence before "done"** — run the tests and show the output.
3. **No secrets in git**; `.env` stays local — and never commit real vault content; fixtures/demo notes only.
4. **Teach while doing** — Max is learning; explain the why in plain terms as you work.
5. **Cross-model review before merge** on non-trivial changes — whichever model wrote it, the other reviews.

Keep diffs small and readable — every line in this repo should be explainable in an interview.
