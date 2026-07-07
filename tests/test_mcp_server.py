import mcp_server
from ragvault.chunker import VaultFile
from ragvault.search import Searcher
from ragvault.store import Store


def make_searcher(tmp_path, fake_embedder):
    store = Store(tmp_path / "i.db")
    store.sync([VaultFile("Coach.md", "# Safety\nthe safety layer has 109 tests", 1.0)], fake_embedder)
    return Searcher(store, fake_embedder, "V")


def test_tools_are_registered():
    names = {tool.name for tool in mcp_server.mcp._tool_manager.list_tools()}
    assert names == {"search_vault", "ask_vault"}


def test_search_vault_formats_results(tmp_path, fake_embedder, monkeypatch):
    searcher = make_searcher(tmp_path, fake_embedder)
    monkeypatch.setattr(mcp_server, "get_engine", lambda: (None, searcher))
    out = mcp_server.search_vault("safety tests", k=2)
    assert out and set(out[0]) == {"text", "note", "breadcrumb", "score", "obsidian_uri"}
    assert out[0]["note"] == "Coach.md"


def test_ask_vault_uses_provider(tmp_path, fake_embedder, monkeypatch):
    searcher = make_searcher(tmp_path, fake_embedder)
    monkeypatch.setattr(mcp_server, "get_engine", lambda: (None, searcher))

    class StubProvider:
        def complete(self, system, user):
            return "109 tests [1]"

    monkeypatch.setattr(mcp_server, "make_provider", lambda cfg: StubProvider())
    out = mcp_server.ask_vault("how many safety tests?")
    assert out["answer"] == "109 tests [1]" and out["sources"] == ["Coach.md"]


def test_ask_vault_docstring_steers_agents_to_search():
    assert "search_vault" in mcp_server.ask_vault.__doc__
