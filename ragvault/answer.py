from dataclasses import dataclass

import httpx

from ragvault.search import SearchResult


class AnswerError(Exception):
    pass


SYSTEM_PROMPT = (
    "You are a retrieval assistant for a personal Obsidian vault. "
    "Answer the question using ONLY the numbered excerpts provided. "
    "Cite excerpts inline as [1], [2] after the claims they support. Be concise. "
    "If the excerpts do not contain the answer, reply exactly: That's not in the vault."
)


def build_user_prompt(question: str, results: list[SearchResult]) -> str:
    parts = ["Excerpts from my notes:", ""]
    for i, result in enumerate(results, start=1):
        parts += [f"[{i}] {result.chunk.breadcrumb}", result.chunk.display_text, ""]
    parts.append(f"Question: {question}")
    return "\n".join(parts)


class QwenProvider:
    def __init__(
        self,
        url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.client = httpx.Client(timeout=timeout, transport=transport)

    def complete(self, system: str, user: str) -> str:
        try:
            response = self.client.post(
                f"{self.url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise AnswerError(
                f"Can't reach Ollama at {self.url} — start it with: ollama serve"
            ) from exc
        except httpx.TimeoutException as exc:
            raise AnswerError(
                f"Ollama chat timed out after {self.timeout:.0f}s — the model may still be loading"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise AnswerError(f"Ollama chat failed: {exc}") from exc
        return response.json()["message"]["content"]


class ClaudeProvider:
    def __init__(self, model: str = "claude-sonnet-5"):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def complete(self, system: str, user: str) -> str:
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except self._anthropic.APIError as exc:
            raise AnswerError(f"Claude request failed: {exc}") from exc
        if not response.content:
            raise AnswerError("Claude returned an empty response")
        return response.content[0].text


@dataclass
class Answer:
    text: str
    sources: list[SearchResult]


def answer(question: str, searcher, provider, k: int = 6) -> Answer:
    results = searcher.search(question, k=k)
    if not results or provider is None:
        return Answer(text="", sources=results)
    return Answer(text=provider.complete(SYSTEM_PROMPT, build_user_prompt(question, results)), sources=results)
