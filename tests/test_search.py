import math

import pytest

from ragvault.chunker import VaultFile
from ragvault.search import BM25, Searcher, rrf_fuse, tokenize
from ragvault.store import Store


def test_tokenize_lowercases_and_handles_unicode():
    assert tokenize("Coach's Safety-Layer 109") == ["coach", "s", "safety", "layer", "109"]


def test_bm25_scores_match_hand_computed():
    corpus = [tokenize(d) for d in ["the cat sat", "the dog sat", "cat cat cat"]]
    ranked = BM25(corpus).rank(["cat"])
    # idf = ln((3-2+0.5)/(2+0.5)+1) = ln(1.6); doc0 tf-part = 1.0; doc2 tf-part = 5/3
    idf = math.log(1.6)
    assert [i for i, _ in ranked] == [2, 0]
    assert ranked[0][1] == pytest.approx(idf * (3 * 2.5 / 4.5), rel=1e-6)
    assert ranked[1][1] == pytest.approx(idf * 1.0, rel=1e-6)


def test_bm25_unknown_term_empty():
    assert BM25([tokenize("hello world")]).rank(["zebra"]) == []


def test_rrf_rewards_agreement():
    fused = rrf_fuse([[0, 1], [0, 2]])
    assert fused[0][0] == 0
    assert fused[0][1] == pytest.approx(2 / 61)


@pytest.fixture
def searcher(tmp_path, fake_embedder):
    store = Store(tmp_path / "i.db")
    store.sync(
        [
            VaultFile("🏠 Home.md", "# North Star\nland a Summer 2027 internship", 1.0),
            VaultFile("Projects/Coach.md", "# Safety\nthe safety layer has 109 tests", 1.0),
            VaultFile("Log.md", "# July\nshipped the eval harness repo", 1.0),
        ],
        fake_embedder,
    )
    return Searcher(store, fake_embedder, vault_name="FOCUS")


@pytest.mark.parametrize("mode", ["hybrid", "vector", "bm25"])
def test_modes_find_the_right_note(searcher, mode):
    results = searcher.search("safety layer tests", k=2, mode=mode)
    assert results and results[0].chunk.note_path == "Projects/Coach.md"


def test_obsidian_uri_quoted_no_md_suffix(searcher):
    top = searcher.search("north star internship", k=1)[0]
    assert top.chunk.note_path == "🏠 Home.md"
    assert top.obsidian_uri.startswith("obsidian://open?vault=FOCUS&file=")
    assert ".md" not in top.obsidian_uri
    assert " " not in top.obsidian_uri  # emoji + spaces must be percent-encoded


def test_k_limits_results(searcher):
    assert len(searcher.search("the", k=1)) <= 1
