"""Command-line entry point: build the index, ask questions, run evaluations."""

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from . import config
from .generate import Answer, answer_question

console = Console()

STATUS_LABEL = {
    "answered": "[green]Answered from the knowledge source[/green]",
    "partial": "[yellow]Partially covered by the knowledge source[/yellow]",
    "insufficient": "[red]Not enough information in the knowledge source[/red]",
}


def print_answer(answer: Answer) -> None:
    console.print()
    console.print(STATUS_LABEL[answer.status])
    console.print(Markdown(answer.text))
    if answer.cited_numbers:
        console.print("\n[bold]Sources[/bold]")
        for n in sorted(answer.cited_numbers):
            hit = answer.contexts[n - 1]
            console.print(f"  [{n}] {hit.doc_id}", markup=False)
            console.print(f"      {hit.url}", style="dim", markup=False)
    if answer.invalid_markers:
        console.print(f"[red]Warning: answer cites non-existent chunks {answer.invalid_markers}[/red]")
    console.print(
        f"[dim]{answer.retrieval_seconds:.1f}s retrieval, {answer.llm.seconds:.1f}s generation, "
        f"${answer.llm.cost_usd:.3f}, {answer.llm.model}[/dim]\n"
    )


def cmd_build(args: argparse.Namespace) -> None:
    from .index import build_index

    build_index()


def cmd_ask(args: argparse.Namespace) -> None:
    from .retrieve import Retriever

    with console.status("Loading index..."):
        retriever = Retriever()
    console.print("Ask a LangChain question. `/show N` prints source chunk N, `/quit` exits.")
    last: Answer | None = None
    while True:
        try:
            line = console.input("[bold cyan]question>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line in ("/quit", "/exit"):
            break
        if line.startswith("/show") and last:
            hit = last.contexts[int(line.split()[1]) - 1]
            console.print(f"{hit.doc_id}\n{hit.text}", markup=False)
        elif line:
            with console.status("Searching and answering..."):
                last = answer_question(retriever, line, args.model, args.k, args.mode)
            print_answer(last)


def cmd_serve(args: argparse.Namespace) -> None:
    from .server import serve

    serve(args.model, args.port)


def _print_metrics(title: str, rows: dict[str, dict[str, float]]) -> None:
    columns = list(next(iter(rows.values())))
    table = Table(title=title)  # wide table: run in a wide terminal or read the JSON
    table.add_column("mode")
    for column in columns:
        table.add_column(column, justify="right")
    for mode, scores in rows.items():
        table.add_row(mode, *(f"{scores[c]:.3f}" for c in columns))
    console.print(table)


def cmd_eval_retrieval(args: argparse.Namespace) -> None:
    from .data import get_split
    from .evaluation.retrieval import evaluate_retrieval
    from .retrieve import Retriever

    queries = get_split(args.split)
    results = evaluate_retrieval(Retriever(), queries)
    _print_metrics(f"Retrieval on {args.split} ({len(queries)} questions)", results)
    out = config.RESULTS_DIR / f"retrieval_{args.split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


def cmd_eval_answers(args: argparse.Namespace) -> None:
    from .data import get_split
    from .evaluation.answers import run_answer_eval
    from .retrieve import Retriever

    queries = get_split(args.split)[: args.limit]
    summary = run_answer_eval(Retriever(), queries, args.model, args.name, args.mask_relevant, args.k)
    console.print_json(json.dumps(summary))


def cmd_eval_abstention(args: argparse.Namespace) -> None:
    from .retrieve import Retriever

    retriever = Retriever()
    rows = [json.loads(line) for line in Path(args.file).read_text().splitlines()]
    records = []
    for row in rows:
        answer = answer_question(retriever, row["question"], args.model)
        records.append(row | {"status": answer.status, "answer": answer.text, "cited_ids": answer.cited_ids})
        console.print(f"  {answer.status:<12} {row['question'][:80]}", markup=False)
    abstained = sum(r["status"] == "insufficient" for r in records)
    console.print(f"Abstained on {abstained}/{len(records)} out-of-scope questions")
    out = config.RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="LangChain knowledge assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="embed the corpus and build both indexes").set_defaults(func=cmd_build)

    ask = commands.add_parser("ask", help="interactive question answering")
    ask.add_argument("--model", default=config.GENERATOR_MODEL, help="generator model (default: %(default)s)")
    ask.add_argument("--k", type=int, default=config.CONTEXT_CHUNKS, help="chunks sent to the model (default: %(default)s)")
    ask.add_argument(
        "--mode", default=config.RETRIEVAL_MODE, choices=("bm25", "dense", "hybrid"),
        help="search method (default: %(default)s)",
    )
    ask.set_defaults(func=cmd_ask)

    web = commands.add_parser("serve", help="local web server: presentation pages with live questions")
    web.add_argument("--model", default=config.GENERATOR_MODEL, help="generator model (default: %(default)s)")
    web.add_argument("--port", type=int, default=8000, help="port on 127.0.0.1 (default: %(default)s)")
    web.set_defaults(func=cmd_serve)

    retrieval = commands.add_parser("eval-retrieval", help="retrieval metrics for all three modes")
    retrieval.add_argument("--split", default="dev", choices=("dev", "test"), help="question split (default: %(default)s)")
    retrieval.set_defaults(func=cmd_eval_retrieval)

    answers = commands.add_parser("eval-answers", help="generate and judge answers")
    answers.add_argument("--split", default="dev", choices=("dev", "test"), help="question split (default: %(default)s)")
    answers.add_argument("--limit", type=int, default=None, help="first N questions of the split")
    answers.add_argument("--model", default=config.GENERATOR_MODEL, help="generator model (default: %(default)s)")
    answers.add_argument("--k", type=int, default=config.CONTEXT_CHUNKS, help="chunks sent to the model (default: %(default)s)")
    answers.add_argument("--name", required=True, help="results/<name>/ holds the run")
    answers.add_argument("--mask-relevant", action="store_true", help="hide judged-relevant chunks")
    answers.set_defaults(func=cmd_eval_answers)

    abstention = commands.add_parser("eval-abstention", help="out-of-scope questions should be refused")
    abstention.add_argument("--file", default=str(config.ROOT / "data" / "out_of_scope.jsonl"), help="questions, one JSON object per line")
    abstention.add_argument("--model", default=config.GENERATOR_MODEL, help="generator model (default: %(default)s)")
    abstention.add_argument("--name", default="abstention", help="results/<name>/ holds the run")
    abstention.set_defaults(func=cmd_eval_abstention)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
