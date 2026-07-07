"""MCP server exposing the vault to AI agents (Claude Code, etc.) over stdio.

Register once:
    claude mcp add ragvault -e RAGVAULT_VAULT=$HOME/Documents/FOCUS -- \
        <repo>/.venv/bin/python <repo>/mcp_server.py

Agents should prefer search_vault and synthesize with their own model;
ask_vault runs the local Qwen model end-to-end instead.
"""

from mcp.server.fastmcp import FastMCP

from ragvault.answer import QwenProvider, answer
from ragvault.config import Config, resolve_config
from ragvault.embeddings import OllamaEmbedder
from ragvault.search import Searcher
from ragvault.store import Store

mcp = FastMCP("ragvault")

_engine: tuple[Config, Searcher] | None = None


def get_engine() -> tuple[Config, Searcher]:
    global _engine
    if _engine is None:
        cfg = resolve_config(None)
        embedder = OllamaEmbedder(url=cfg.ollama_url, model=cfg.embed_model)
        _engine = (cfg, Searcher(Store(cfg.db_path), embedder, cfg.vault_name))
    return _engine


def make_provider(cfg: Config) -> QwenProvider:
    return QwenProvider(cfg.ollama_url, cfg.chat_model)


def format_results(results) -> list[dict]:
    return [
        {
            "text": r.chunk.display_text,
            "note": r.chunk.note_path,
            "breadcrumb": r.chunk.breadcrumb,
            "score": round(r.score, 4),
            "obsidian_uri": r.obsidian_uri,
        }
        for r in results
    ]


@mcp.tool()
def search_vault(query: str, k: int = 6) -> list[dict]:
    """Hybrid (semantic + keyword) search over the Obsidian vault. Returns excerpts with sources."""
    _, searcher = get_engine()
    return format_results(searcher.search(query, k=k))


@mcp.tool()
def ask_vault(question: str) -> dict:
    """Answer a question from the vault using the local model, with cited source notes.

    Prefer search_vault and synthesize the answer yourself — this tool runs a small
    local model (qwen2.5:3b) end-to-end and is slower and less capable.
    """
    cfg, searcher = get_engine()
    result = answer(question, searcher, make_provider(cfg))
    return {"answer": result.text, "sources": [s.chunk.note_path for s in result.sources]}


if __name__ == "__main__":
    mcp.run()
