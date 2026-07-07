import sys
import types

import httpx
import pytest

from ragvault.answer import (
    SYSTEM_PROMPT,
    Answer,
    AnswerError,
    ClaudeProvider,
    QwenProvider,
    answer,
    build_user_prompt,
)
from ragvault.store import ChunkRow
from ragvault.search import SearchResult


def result(text: str, crumb: str) -> SearchResult:
    row = ChunkRow(1, "n.md", "N", crumb, text, text, [])
    return SearchResult(chunk=row, score=1.0, obsidian_uri="obsidian://x")


def test_system_prompt_enforces_grounding():
    assert "ONLY" in SYSTEM_PROMPT
    assert "reply exactly: That's not in the vault." in SYSTEM_PROMPT


def test_build_user_prompt_numbers_excerpts():
    prompt = build_user_prompt("q?", [result("alpha", "A > One"), result("beta", "B > Two")])
    assert "[1] A > One" in prompt and "alpha" in prompt
    assert "[2] B > Two" in prompt and "beta" in prompt
    assert prompt.rstrip().endswith("Question: q?")


def test_qwen_provider_calls_ollama_chat():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "grounded answer [1]"}})

    provider = QwenProvider(transport=httpx.MockTransport(handler))
    out = provider.complete("sys", "user")
    assert out == "grounded answer [1]"
    assert captured["model"] == "qwen2.5:3b" and captured["stream"] is False
    assert captured["messages"][0] == {"role": "system", "content": "sys"}


def test_qwen_connect_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    provider = QwenProvider(transport=httpx.MockTransport(handler))
    with pytest.raises(AnswerError, match="ollama serve"):
        provider.complete("s", "u")


def test_claude_provider_uses_sdk(monkeypatch):
    calls = {}

    class FakeMessages:
        def create(self, **kwargs):
            calls.update(kwargs)
            return types.SimpleNamespace(content=[types.SimpleNamespace(text="claude says")])

    class FakeClient:
        def __init__(self):
            self.messages = FakeMessages()

    fake_module = types.SimpleNamespace(Anthropic=FakeClient)
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)
    provider = ClaudeProvider(model="claude-sonnet-5")
    assert provider.complete("sys", "user") == "claude says"
    assert calls["model"] == "claude-sonnet-5" and calls["system"] == "sys"


class StubSearcher:
    def __init__(self, results):
        self.results = results

    def search(self, query, k=6, mode="hybrid"):
        return self.results[:k]


class StubProvider:
    def complete(self, system, user):
        return "stub answer [1]"


def test_answer_wires_search_and_provider():
    out = answer("q?", StubSearcher([result("alpha", "A")]), StubProvider())
    assert isinstance(out, Answer)
    assert out.text == "stub answer [1]" and len(out.sources) == 1


def test_answer_without_provider_returns_sources_only():
    out = answer("q?", StubSearcher([result("alpha", "A")]), provider=None)
    assert out.text == "" and out.sources


def test_answer_empty_retrieval_skips_llm():
    class ExplodingProvider:
        def complete(self, system, user):
            raise AssertionError("must not be called")

    out = answer("q?", StubSearcher([]), ExplodingProvider())
    assert out.text == "" and out.sources == []


def test_qwen_timeout_error():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    provider = QwenProvider(transport=httpx.MockTransport(handler))
    with pytest.raises(AnswerError, match="timed out"):
        provider.complete("s", "u")


def test_qwen_http_status_error():
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    provider = QwenProvider(transport=httpx.MockTransport(handler))
    with pytest.raises(AnswerError, match="Ollama chat failed"):
        provider.complete("s", "u")


def test_answer_forwards_k():
    seen = {}

    class KSearcher:
        def search(self, query, k=6, mode="hybrid"):
            seen["k"] = k
            return [result("alpha", "A"), result("beta", "B")][:k]

    out = answer("q?", KSearcher(), provider=None, k=1)
    assert seen["k"] == 1 and len(out.sources) == 1


def test_claude_api_error_maps_to_answer_error(monkeypatch):
    class FakeAPIError(Exception):
        pass

    class FailingMessages:
        def create(self, **kwargs):
            raise FakeAPIError("invalid api key")

    class FakeClient:
        def __init__(self):
            self.messages = FailingMessages()

    fake_module = types.SimpleNamespace(Anthropic=FakeClient, APIError=FakeAPIError)
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)
    provider = ClaudeProvider()
    with pytest.raises(AnswerError, match="Claude request failed"):
        provider.complete("s", "u")


def test_claude_empty_content_raises(monkeypatch):
    class FakeMessages:
        def create(self, **kwargs):
            return types.SimpleNamespace(content=[])

    class FakeClient:
        def __init__(self):
            self.messages = FakeMessages()

    fake_module = types.SimpleNamespace(Anthropic=FakeClient, APIError=Exception)
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)
    provider = ClaudeProvider()
    with pytest.raises(AnswerError, match="empty response"):
        provider.complete("s", "u")
