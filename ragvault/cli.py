import argparse
import os
import yaml

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from ragvault.answer import AnswerError, ClaudeProvider, QwenProvider, answer
from ragvault.chunker import VaultReadError, walk_vault
from ragvault.config import Config, ConfigError, resolve_config
from ragvault.embeddings import EmbeddingError, OllamaEmbedder
from ragvault.search import Searcher
from ragvault.store import Store, StoreError

console = Console()


def make_embedder(cfg: Config) -> OllamaEmbedder:
    return OllamaEmbedder(url=cfg.ollama_url, model=cfg.embed_model)


def make_provider(name: str, cfg: Config):
    if name == "none":
        return None
    if name == "claude":
        if os.environ.get("ANTHROPIC_API_KEY"):
            return ClaudeProvider(cfg.claude_model)
        console.print("[yellow]No ANTHROPIC_API_KEY set — falling back to qwen.[/yellow]")
    return QwenProvider(cfg.ollama_url, cfg.chat_model)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragvault", description="Local-first RAG over an Obsidian vault")
    parser.add_argument("--vault", help="vault path (or set RAGVAULT_VAULT)")
    parser.add_argument("--db", help="index database path (default: <vault>/.ragvault/index.db)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="build or update the index")
    p_index.add_argument("--rebuild", action="store_true", help="drop the index and re-embed everything")

    p_ask = sub.add_parser("ask", help="ask a question, get a cited answer")
    p_ask.add_argument("question")
    p_ask.add_argument("--k", type=int, default=6)
    p_ask.add_argument("--provider", choices=["qwen", "claude", "none"], default="qwen")
    p_ask.add_argument("--show-chunks", action="store_true", help="print retrieved excerpts before answering")

    p_search = sub.add_parser("search", help="retrieval only, no LLM")
    p_search.add_argument("query")
    p_search.add_argument("--k", type=int, default=6)
    p_search.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")

    sub.add_parser("stats", help="index statistics")

    p_eval = sub.add_parser("eval", help="score retrieval against the gold set")
    p_eval.add_argument("--gold", default="evals/gold.yaml")
    p_eval.add_argument("--report", help="also write the markdown report to this path")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = resolve_config(args.vault, args.db)
        return _dispatch(args, cfg)
    except (ConfigError, EmbeddingError, StoreError, AnswerError, VaultReadError) as exc:
        console.print(f"[red]{exc}[/red]")
        return 1


def _dispatch(args, cfg: Config) -> int:
    if args.command == "index":
        return _cmd_index(cfg, rebuild=args.rebuild)
    if args.command == "search":
        return _cmd_search(cfg, args.query, args.k, args.mode)
    if args.command == "ask":
        return _cmd_ask(cfg, args.question, args.k, args.provider, args.show_chunks)
    if args.command == "eval":
        return _cmd_eval(cfg, args.gold, args.report)
    return _cmd_stats(cfg)


def _cmd_index(cfg: Config, rebuild: bool) -> int:
    if rebuild:
        cfg.db_path.unlink(missing_ok=True)
    store = Store(cfg.db_path)
    files = walk_vault(cfg.vault)
    with console.status(f"Indexing {len(files)} notes…"):
        stats = store.sync(files, make_embedder(cfg))
    store.set_meta("embed_model", cfg.embed_model)
    console.print(
        f"[green]Indexed[/green] {len(files)} notes — "
        f"added {stats.added}, changed {stats.changed}, deleted {stats.deleted}, "
        f"unchanged {stats.unchanged} ({stats.embedded} chunks embedded)"
    )
    return 0


def _sources_table(results) -> Table:
    table = Table(title="Sources", show_lines=False)
    table.add_column("#", justify="right")
    table.add_column("Note")
    table.add_column("Link", style="dim")
    table.add_column("Score", justify="right")
    for i, result in enumerate(results, start=1):
        table.add_row(str(i), escape(result.chunk.breadcrumb), result.obsidian_uri, f"{result.score:.3f}")
    return table


def _cmd_search(cfg: Config, query: str, k: int, mode: str) -> int:
    searcher = Searcher(Store(cfg.db_path), make_embedder(cfg), cfg.vault_name)
    results = searcher.search(query, k=k, mode=mode)
    console.print(_sources_table(results))
    for i, result in enumerate(results, start=1):
        console.print(Panel(escape(result.chunk.display_text.strip()), title=escape(f"[{i}] {result.chunk.breadcrumb}")))
    return 0


def _cmd_ask(cfg: Config, question: str, k: int, provider_name: str, show_chunks: bool) -> int:
    searcher = Searcher(Store(cfg.db_path), make_embedder(cfg), cfg.vault_name)
    provider = make_provider(provider_name, cfg)
    with console.status("Retrieving + answering…"):
        result = answer(question, searcher, provider, k=k)
    if show_chunks:
        for i, source in enumerate(result.sources, start=1):
            console.print(Panel(escape(source.chunk.display_text.strip()), title=escape(f"[{i}] {source.chunk.breadcrumb}")))
    if result.text:
        console.print(Panel(escape(result.text), title="Answer", border_style="green"))
    elif not result.sources:
        console.print("[yellow]Nothing relevant found in the vault.[/yellow]")
    console.print(_sources_table(result.sources))
    return 0


def _cmd_stats(cfg: Config) -> int:
    info = Store(cfg.db_path).stats()
    table = Table(title="ragvault index")
    table.add_column("notes", justify="right")
    table.add_column("chunks", justify="right")
    table.add_column("embed model")
    table.add_column("last index")
    table.add_column("db size")
    table.add_row(
        str(info["notes"]),
        str(info["chunks"]),
        info["embed_model"] or "—",
        info["last_index"] or "—",
        f"{info['db_bytes'] / 1024:.0f} KB",
    )
    console.print(table)
    return 0


def _cmd_eval(cfg: Config, gold_path: str, report_path: str | None) -> int:
    from pathlib import Path

    from ragvault.evalcmd import format_report, load_gold, run_eval

    try:
        gold = load_gold(Path(gold_path))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        console.print(f"[red]Can't load gold set {gold_path}: {exc}[/red]")
        return 1
    searcher = Searcher(Store(cfg.db_path), make_embedder(cfg), cfg.vault_name)
    results = run_eval(gold, searcher)
    table = Table(title=f"Retrieval eval — {len(gold)} questions")
    for column in ("mode", "hit@1", "hit@3", "hit@6", "MRR"):
        table.add_column(column, justify="right" if column != "mode" else "left")
    for r in results:
        table.add_row(r.mode, f"{r.hit1:.2f}", f"{r.hit3:.2f}", f"{r.hit6:.2f}", f"{r.mrr:.2f}")
    console.print(table)
    if report_path:
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(format_report(results, len(gold)) + "\n", encoding="utf-8")
        console.print(f"Report written to {report_file}")
    return 0
