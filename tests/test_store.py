import numpy as np
import pytest

from ragvault.chunker import VaultFile
from ragvault.store import EmptyIndexError, Store


def vf(path: str, content: str) -> VaultFile:
    return VaultFile(path, content, 1.0)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "index.db")
    yield s
    s.close()


def test_initial_sync_adds_all(store, fake_embedder):
    stats = store.sync([vf("a.md", "# One\nalpha"), vf("b.md", "# Two\nbeta")], fake_embedder)
    assert (stats.added, stats.changed, stats.deleted, stats.unchanged) == (2, 0, 0, 0)
    assert stats.embedded >= 2
    matrix, rows = store.load()
    assert matrix.shape[0] == len(rows) and matrix.dtype == np.float32
    assert {r.note_path for r in rows} == {"a.md", "b.md"}
    assert rows[0].title and rows[0].breadcrumb


def test_unchanged_files_skipped(store, fake_embedder):
    files = [vf("a.md", "# One\nalpha")]
    store.sync(files, fake_embedder)
    stats = store.sync(files, fake_embedder)
    assert (stats.added, stats.unchanged, stats.embedded) == (0, 1, 0)


def test_modified_file_reembedded(store, fake_embedder):
    store.sync([vf("a.md", "# One\nalpha"), vf("b.md", "# Two\nbeta")], fake_embedder)
    stats = store.sync([vf("a.md", "# One\nCHANGED"), vf("b.md", "# Two\nbeta")], fake_embedder)
    assert (stats.added, stats.changed, stats.unchanged) == (0, 1, 1)
    _, rows = store.load()
    texts = " ".join(r.display_text for r in rows if r.note_path == "a.md")
    assert "CHANGED" in texts and "alpha" not in texts


def test_deleted_file_removed(store, fake_embedder):
    store.sync([vf("a.md", "x"), vf("b.md", "y")], fake_embedder)
    stats = store.sync([vf("a.md", "x")], fake_embedder)
    assert stats.deleted == 1
    _, rows = store.load()
    assert {r.note_path for r in rows} == {"a.md"}


def test_links_roundtrip(store, fake_embedder):
    store.sync([vf("a.md", "see [[Other Note]]")], fake_embedder)
    _, rows = store.load()
    assert rows[0].links == ["Other Note"]


def test_empty_index_raises(store):
    with pytest.raises(EmptyIndexError, match="ragvault index"):
        store.load()


def test_stats(store, fake_embedder):
    store.sync([vf("a.md", "# H\nhello")], fake_embedder)
    store.set_meta("embed_model", "fake")
    info = store.stats()
    assert info["notes"] == 1 and info["chunks"] >= 1
    assert info["embed_model"] == "fake" and info["db_bytes"] > 0


def test_failed_sync_rolls_back(store, fake_embedder):
    class ExplodingEmbedder:
        def embed_documents(self, texts):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        store.sync([vf("a.md", "# One\nalpha")], ExplodingEmbedder())
    stats = store.sync([vf("a.md", "# One\nalpha")], fake_embedder)
    assert stats.added == 1 and stats.unchanged == 0


def test_mixed_dimension_index_raises(store, fake_embedder):
    from ragvault.store import StoreError

    store.sync([vf("a.md", "alpha"), vf("b.md", "beta")], fake_embedder)
    store.db.execute(
        "UPDATE chunks SET embedding = ? WHERE note_path = 'a.md'",
        (np.zeros(8, dtype=np.float32).tobytes(),),
    )
    with pytest.raises(StoreError, match="rebuild"):
        store.load()


def test_empty_note_title_fallback(store, fake_embedder):
    store.sync([vf("Empty Note.md", "")], fake_embedder)
    title = store.db.execute(
        "SELECT title FROM notes WHERE path = 'Empty Note.md'"
    ).fetchone()[0]
    assert title == "Empty Note"
