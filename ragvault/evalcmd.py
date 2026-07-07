from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class GoldQuestion:
    question: str
    expect_note: str


@dataclass
class ModeResult:
    mode: str
    hit1: float
    hit3: float
    hit6: float
    mrr: float


def load_gold(path: Path) -> list[GoldQuestion]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not raw:
        raise ValueError(f"No gold questions found in {path}")
    return [GoldQuestion(item["question"], item["expect_note"]) for item in raw]


def run_eval(gold, searcher, modes=("vector", "bm25", "hybrid"), k=6) -> list[ModeResult]:
    results = []
    for mode in modes:
        hits1 = hits3 = hits6 = 0
        reciprocal_sum = 0.0
        for item in gold:
            ranked = searcher.search(item.question, k=k, mode=mode)
            rank = next(
                (
                    i
                    for i, r in enumerate(ranked, start=1)
                    if item.expect_note.lower() in r.chunk.note_path.lower()
                ),
                None,
            )
            if rank:
                reciprocal_sum += 1 / rank
                hits6 += 1
                hits3 += rank <= 3
                hits1 += rank == 1
        n = len(gold)
        results.append(ModeResult(mode, hits1 / n, hits3 / n, hits6 / n, reciprocal_sum / n))
    return results


def format_report(results: list[ModeResult], n_questions: int) -> str:
    lines = [
        f"Retrieval eval — {n_questions} questions",
        "",
        "| mode | hit@1 | hit@3 | hit@6 | MRR |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.mode} | {r.hit1:.2f} | {r.hit3:.2f} | {r.hit6:.2f} | {r.mrr:.2f} |")
    return "\n".join(lines)
