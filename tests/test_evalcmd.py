from pathlib import Path

from ragvault.chunker import VaultFile
from ragvault.evalcmd import GoldQuestion, format_report, load_gold, run_eval
from ragvault.search import Searcher
from ragvault.store import Store


def test_load_gold(tmp_path: Path):
    gold_file = tmp_path / "gold.yaml"
    gold_file.write_text(
        '- question: "What is my goal?"\n  expect_note: "Home"\n'
        '- question: "How many tests?"\n  expect_note: "Coach"\n',
        encoding="utf-8",
    )
    gold = load_gold(gold_file)
    assert gold == [
        GoldQuestion("What is my goal?", "Home"),
        GoldQuestion("How many tests?", "Coach"),
    ]


def test_run_eval_scores_modes(tmp_path, fake_embedder):
    store = Store(tmp_path / "i.db")
    store.sync(
        [
            VaultFile("Home.md", "# Goal\nland a Summer 2027 internship", 1.0),
            VaultFile("Coach.md", "# Safety\nthe safety layer has 109 tests", 1.0),
        ],
        fake_embedder,
    )
    searcher = Searcher(store, fake_embedder, "V")
    gold = [
        GoldQuestion("summer 2027 internship goal", "Home"),
        GoldQuestion("how many safety tests", "Coach"),
    ]
    results = run_eval(gold, searcher)
    assert [r.mode for r in results] == ["vector", "bm25", "hybrid"]
    hybrid = results[2]
    assert hybrid.hit6 == 1.0 and 0 < hybrid.mrr <= 1.0


def test_format_report_is_markdown_table():
    from ragvault.evalcmd import ModeResult

    report = format_report([ModeResult("hybrid", 0.5, 0.75, 1.0, 0.7)], n_questions=12)
    assert "| mode" in report and "| hybrid" in report and "12 questions" in report
    assert "0.70" in report


def test_load_gold_empty_raises(tmp_path: Path):
    import pytest

    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No gold questions"):
        load_gold(empty)
