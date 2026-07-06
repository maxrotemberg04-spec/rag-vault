import json

import httpx
import numpy as np
import pytest

from ragvault.embeddings import EmbeddingError, OllamaEmbedder


def make_transport(handler):
    return httpx.MockTransport(handler)


def echo_handler(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    vecs = [[float(len(t)), 1.0, 0.0] for t in payload["input"]]
    return httpx.Response(200, json={"embeddings": vecs})


def test_document_prefix_and_normalization():
    captured = {}

    def handler(request):
        captured["payload"] = json.loads(request.content)
        return echo_handler(request)

    emb = OllamaEmbedder(transport=make_transport(handler))
    out = emb.embed_documents(["hello"])
    assert captured["payload"]["input"] == ["search_document: hello"]
    assert captured["payload"]["model"] == "nomic-embed-text"
    assert out.dtype == np.float32 and out.shape == (1, 3)
    assert np.isclose(np.linalg.norm(out[0]), 1.0)


def test_query_prefix_returns_1d():
    emb = OllamaEmbedder(transport=make_transport(echo_handler))
    vec = emb.embed_query("north star")
    assert vec.ndim == 1 and np.isclose(np.linalg.norm(vec), 1.0)


def test_batching_splits_requests():
    calls = []

    def handler(request):
        calls.append(len(json.loads(request.content)["input"]))
        return echo_handler(request)

    emb = OllamaEmbedder(transport=make_transport(handler))
    emb.embed_documents([f"t{i}" for i in range(70)])
    assert calls == [32, 32, 6]


def test_connect_error_message():
    def handler(request):
        raise httpx.ConnectError("refused")

    emb = OllamaEmbedder(transport=make_transport(handler))
    with pytest.raises(EmbeddingError, match="ollama serve"):
        emb.embed_documents(["x"])


def test_missing_model_message():
    def handler(request):
        return httpx.Response(404, json={"error": "model not found"})

    emb = OllamaEmbedder(transport=make_transport(handler))
    with pytest.raises(EmbeddingError, match="ollama pull nomic-embed-text"):
        emb.embed_documents(["x"])


def test_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    attempts = {"n": 0}

    def handler(request):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(500)
        return echo_handler(request)

    emb = OllamaEmbedder(transport=make_transport(handler))
    assert emb.embed_documents(["x"]).shape == (1, 3)
    assert attempts["n"] == 3


def test_retries_exhausted_raises(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)

    def handler(request):
        return httpx.Response(500)

    emb = OllamaEmbedder(transport=make_transport(handler))
    with pytest.raises(EmbeddingError, match="after 3 attempts"):
        emb.embed_documents(["x"])


def test_empty_documents_no_request():
    calls = []

    def handler(request):
        calls.append(1)
        return echo_handler(request)

    emb = OllamaEmbedder(transport=make_transport(handler))
    out = emb.embed_documents([])
    assert out.shape[0] == 0 and out.dtype == np.float32
    assert calls == []


def test_fake_embedder_empty(fake_embedder):
    assert fake_embedder.embed_documents([]).shape == (0, 64)
