"""End-to-end answer evaluation: generate, judge, store one record per question."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

from .. import config
from ..data import Query
from ..generate import Answer, answer_from_hits
from ..retrieve import Hit, Retriever
from .judge import judge_citations, judge_nuggets, nugget_recall

WORKERS = 6


def _citation_gold(answer: Answer, query: Query) -> dict[str, int]:
    """Compare cited chunks with the dataset's (incomplete) relevance labels."""
    cited = set(answer.cited_ids)
    relevant = len(cited & query.relevant_ids)
    non_relevant = len(cited & query.non_relevant_ids)
    return {
        "relevant": relevant,
        "non_relevant": non_relevant,
        "unjudged": len(cited) - relevant - non_relevant,
    }


def evaluate_one(query: Query, hits: list[Hit], model: str) -> dict:
    answer = answer_from_hits(query.question, hits, model)
    nuggets = judge_nuggets(query, answer.text, config.JUDGE_MODEL)
    claims: list[dict] = []
    judge_cost = nuggets.cost_usd
    if answer.cited_numbers:
        citations = judge_citations(answer, config.JUDGE_MODEL)
        claims = citations.data["claims"]
        judge_cost += citations.cost_usd
    return {
        "query_id": query.query_id,
        "title": query.title,
        "status": answer.status,
        "answer": answer.text,
        "context_ids": [h.doc_id for h in hits],
        "cited_ids": answer.cited_ids,
        "invalid_markers": answer.invalid_markers,
        "citation_gold": _citation_gold(answer, query),
        "nugget_verdicts": nuggets.data["verdicts"],
        "nugget_recall": nugget_recall(nuggets.data["verdicts"], len(query.nuggets)),
        "contradicts_reference": nuggets.data["contradicts_reference"],
        "judge_comment": nuggets.data["comment"],
        "claims": claims,
        "seconds": answer.llm.seconds,
        "input_tokens": answer.llm.input_tokens,
        "output_tokens": answer.llm.output_tokens,
        "cost_usd": answer.llm.cost_usd,
        "judge_cost_usd": judge_cost,
    }


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _check_run_settings(path: Path, settings: dict[str, str | int | bool]) -> None:
    """A run folder holds one configuration; refuse to mix records from two."""
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != settings:
            raise ValueError(
                f"{path.parent} was produced with {existing}, not {settings}. Use a new --name."
            )
    path.write_text(json.dumps(settings, indent=2))


def run_answer_eval(
    retriever: Retriever,
    queries: list[Query],
    model: str,
    name: str,
    mask_relevant: bool,
    k: int = config.CONTEXT_CHUNKS,
) -> dict:
    """Evaluate `queries`; finished questions in an existing run are not repeated."""
    run_dir = config.RESULTS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {"model": model, "judge_model": config.JUDGE_MODEL, "k": k, "mask_relevant": mask_relevant}
    _check_run_settings(run_dir / "settings.json", settings)
    records_path = run_dir / "records.jsonl"
    done = {r["query_id"] for r in _load_records(records_path)}
    todo = [q for q in queries if q.query_id not in done]

    # Retrieval runs serially (one embedding model), LLM calls run in parallel.
    contexts = [
        retriever.search(
            q.question,
            k,
            exclude_ids=q.relevant_ids if mask_relevant else frozenset(),
            dedupe_text=True,
        )
        for q in todo
    ]
    with ThreadPoolExecutor(WORKERS) as pool, records_path.open("a") as out:
        for record in pool.map(lambda pair: evaluate_one(*pair, model), zip(todo, contexts)):
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(f"  {record['status']:<12} nuggets={record['nugget_recall']:.2f}  {record['title'][:70]}")

    wanted = {q.query_id for q in queries}
    records = [r for r in _load_records(records_path) if r["query_id"] in wanted]
    summary = summarize(records) | {"model": model, "mask_relevant": mask_relevant, "k": k}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _claim_rates(records: list[dict]) -> dict[str, float]:
    claims = [c for r in records for c in r["claims"]]
    cited = [c for c in claims if c["verdict"] != "uncited"]
    if not cited:
        return {}
    share = lambda verdict: sum(c["verdict"] == verdict for c in cited) / len(cited)  # noqa: E731
    return {
        "cited_claims": len(cited),
        "citation_supported": share("supported"),
        "citation_partial": share("partial"),
        "citation_unsupported": share("unsupported"),
        "uncited_claim_share": (len(claims) - len(cited)) / len(claims),
    }


def _gold_rates(records: list[dict]) -> dict[str, float]:
    totals = {key: sum(r["citation_gold"][key] for r in records) for key in ("relevant", "non_relevant", "unjudged")}
    n_cited = sum(totals.values())
    if not n_cited:
        return {}
    return {f"cited_chunks_{key}": value / n_cited for key, value in totals.items()}


def summarize(records: list[dict]) -> dict:
    attempted = [r for r in records if r["status"] != "insufficient"]
    seconds = sorted(r["seconds"] for r in records)
    summary = {
        "questions": len(records),
        "status_share": {
            s: sum(r["status"] == s for r in records) / len(records)
            for s in ("answered", "partial", "insufficient")
        },
        "nugget_recall_all": mean(r["nugget_recall"] for r in records),
        "nugget_recall_attempted": mean(r["nugget_recall"] for r in attempted) if attempted else None,
        "contradicts_reference_share": mean(r["contradicts_reference"] for r in records),
        "answers_with_invalid_markers": sum(bool(r["invalid_markers"]) for r in records),
        "seconds_median": median(seconds),
        "seconds_p95": seconds[int(0.95 * (len(seconds) - 1))],
        "input_tokens_mean": mean(r["input_tokens"] for r in records),
        "output_tokens_mean": mean(r["output_tokens"] for r in records),
        "cost_usd_per_question": mean(r["cost_usd"] for r in records),
        "judge_cost_usd_total": sum(r["judge_cost_usd"] for r in records),
    }
    return summary | _claim_rates(records) | _gold_rates(records)
