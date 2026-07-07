import re
import zlib
from pathlib import Path

import numpy as np
import pytest


class FakeEmbedder:
    """Deterministic bag-of-words embedder: similar wording → similar vectors."""

    dim = 64

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"\w+", text.lower()):
            v[zlib.crc32(token.encode()) % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def mini_vault(tmp_path: Path) -> Path:
    (tmp_path / "🏠 Home.md").write_text(
        "# North Star\nBecome a technical generalist who ships and land "
        "a Summer 2027 internship.\n\n# Pipeline\nLearn, build, show, apply.\n",
        encoding="utf-8",
    )
    projects = tmp_path / "Projects"
    projects.mkdir()
    (projects / "🐻 Coach.md").write_text(
        "---\ntitle: Trail Coach\n---\n# Safety\nThe deterministic safety layer "
        "has 109 tests and blocks reckless mileage jumps.\nSee [[🏠 Home]].\n",
        encoding="utf-8",
    )
    (tmp_path / "Log.md").write_text(
        "# July 5\nShipped the eval harness repo to GitHub.\n", encoding="utf-8"
    )
    return tmp_path
