import time

import httpx
import numpy as np


class EmbeddingError(Exception):
    pass


class OllamaEmbedder:
    BATCH = 32
    RETRIES = 3

    def __init__(
        self,
        url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.url = url.rstrip("/")
        self.model = model
        self.client = httpx.Client(timeout=timeout, transport=transport)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([f"search_query: {text}"])[0]

    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            data = self._post({"model": self.model, "input": texts[start : start + self.BATCH]})
            vectors.extend(data["embeddings"])
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def _post(self, payload: dict) -> dict:
        last_error: Exception | None = None
        for attempt in range(self.RETRIES):
            try:
                response = self.client.post(f"{self.url}/api/embed", json=payload)
                if response.status_code == 404:
                    raise EmbeddingError(
                        "Model not found — run: ollama pull nomic-embed-text"
                    )
                response.raise_for_status()
                return response.json()
            except httpx.ConnectError as exc:
                raise EmbeddingError(
                    f"Can't reach Ollama at {self.url} — start it with: ollama serve"
                ) from exc
            except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                last_error = exc
                if attempt < self.RETRIES - 1:
                    time.sleep(0.5 * 2**attempt)
        raise EmbeddingError(f"Embedding request failed after {self.RETRIES} attempts: {last_error}")
