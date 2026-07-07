import pytest

from ragvault import cli
from tests.conftest import FakeEmbedder


@pytest.fixture
def wired(mini_vault, monkeypatch):
    monkeypatch.setenv("RAGVAULT_VAULT", str(mini_vault))
    monkeypatch.setattr(cli, "make_embedder", lambda cfg: FakeEmbedder())
    return mini_vault


def test_index_then_reindex(wired, capsys):
    assert cli.main(["index"]) == 0
    out = capsys.readouterr().out
    assert "3" in out  # 3 notes added
    assert cli.main(["index"]) == 0
    assert "unchanged" in capsys.readouterr().out.lower()


def test_search_prints_sources_and_links(wired, capsys):
    cli.main(["index"])
    capsys.readouterr()
    assert cli.main(["search", "safety layer tests", "--k", "2"]) == 0
    out = capsys.readouterr().out
    assert "Coach" in out and "obsidian://" in out


def test_search_modes(wired, capsys):
    cli.main(["index"])
    capsys.readouterr()
    assert cli.main(["search", "eval harness", "--mode", "bm25"]) == 0
    assert "Log" in capsys.readouterr().out


def test_ask_with_provider_none(wired, capsys):
    cli.main(["index"])
    capsys.readouterr()
    assert cli.main(["ask", "what is the safety layer", "--provider", "none"]) == 0
    out = capsys.readouterr().out
    assert "Sources" in out and "Coach" in out


def test_stats(wired, capsys):
    cli.main(["index"])
    capsys.readouterr()
    assert cli.main(["stats"]) == 0
    out = capsys.readouterr().out
    assert "notes" in out.lower() and "3" in out


def test_no_vault_is_friendly_error(monkeypatch, capsys):
    monkeypatch.delenv("RAGVAULT_VAULT", raising=False)
    assert cli.main(["stats"]) == 1
    assert "RAGVAULT_VAULT" in capsys.readouterr().out


def test_search_before_index_is_friendly(wired, capsys):
    assert cli.main(["search", "anything"]) == 1
    assert "ragvault index" in capsys.readouterr().out


def test_rebuild_flag(wired, capsys):
    cli.main(["index"])
    capsys.readouterr()
    assert cli.main(["index", "--rebuild"]) == 0
    assert "3" in capsys.readouterr().out  # re-added from scratch


def test_search_output_preserves_checkbox_markup(wired, capsys):
    (wired / "Todo.md").write_text(
        "# Tasks\n- [x] shipped eval harness checkbox", encoding="utf-8"
    )
    cli.main(["index"])
    capsys.readouterr()
    assert cli.main(["search", "shipped eval harness checkbox", "--k", "2"]) == 0
    assert "[x]" in capsys.readouterr().out


def test_provider_claude_without_key_falls_back(wired, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from ragvault.answer import QwenProvider
    from ragvault.config import resolve_config

    provider = cli.make_provider("claude", resolve_config(str(wired)))
    assert isinstance(provider, QwenProvider)
    assert "falling back" in capsys.readouterr().out


def test_index_unreadable_file_friendly(wired, capsys):
    (wired / "Bad.md").write_bytes(b"\xff\xfe\xff")
    assert cli.main(["index"]) == 1
    assert "Bad.md" in capsys.readouterr().out


def test_eval_missing_gold_friendly(wired, capsys):
    assert cli.main(["eval", "--gold", "nope/missing.yaml"]) == 1
    assert "missing.yaml" in capsys.readouterr().out
