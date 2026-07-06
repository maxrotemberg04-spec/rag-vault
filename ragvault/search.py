import math
import re
from collections import Counter
from dataclasses import dataclass
from urllib.parse import quote

import numpy as np

from ragvault.store import ChunkRow, Store

TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / self.n if self.n else 0.0
        self.tfs = [Counter(doc) for doc in corpus_tokens]
        self.df: Counter = Counter()
        for doc in corpus_tokens:
            for term in set(doc):
                self.df[term] += 1

    def rank(self, query_tokens: list[str]) -> list[tuple[int, float]]:
        scores = [0.0] * self.n
        for term in query_tokens:
            df = self.df.get(term)
            if not df:
                continue
            idf = math.log((self.n - df + 0.5) / (df + 0.5) + 1)
            for i, tf_counter in enumerate(self.tfs):
                tf = tf_counter.get(term)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        ranked = [(i, score) for i, score in enumerate(scores) if score > 0]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


@dataclass
class SearchResult:
    chunk: ChunkRow
    score: float
    obsidian_uri: str


class Searcher:
    def __init__(self, store: Store, embedder, vault_name: str):
        self.embedder = embedder
        self.vault_name = vault_name
        self.matrix, self.rows = store.load()
        self.bm25 = BM25([tokenize(row.embed_text) for row in self.rows])

    def search(self, query: str, k: int = 6, mode: str = "hybrid") -> list[SearchResult]:
        pool = min(len(self.rows), max(k * 4, 20))

        if mode in ("vector", "hybrid"):
            sims = self.matrix @ self.embedder.embed_query(query)
            vector_rank = [int(i) for i in np.argsort(-sims)[:pool]]
            if mode == "vector":
                return [self._result(i, float(sims[i])) for i in vector_rank[:k]]

        bm25_ranked = self.bm25.rank(tokenize(query))[:pool]
        if mode == "bm25":
            return [self._result(i, score) for i, score in bm25_ranked[:k]]

        fused = rrf_fuse([vector_rank, [i for i, _ in bm25_ranked]])
        return [self._result(i, score) for i, score in fused[:k]]

    def _result(self, index: int, score: float) -> SearchResult:
        row = self.rows[index]
        uri = (
            f"obsidian://open?vault={quote(self.vault_name)}"
            f"&file={quote(row.note_path.removesuffix('.md'))}"
        )
        return SearchResult(chunk=row, score=score, obsidian_uri=uri)
