"""Export real retrieval and answer data for the presentation pages.

Run after the test evaluation:  uv run python presentation/export_data.py
Writes, next to this file:
  rag_data.js      corpus sample + saved example questions (plain script, works from file://)
  projection.json  the 3D projection, reused by `rag serve` for live questions
  results.js       headline numbers for architecture.html
"""

import json
from pathlib import Path

import numpy as np

from kpn_rag import config
from kpn_rag.data import Query, get_split
from kpn_rag.explore import Projector, build_view
from kpn_rag.retrieve import Retriever

HERE = Path(__file__).parent
RUN = "test_opus"
SAMPLE = 6000  # background chunks drawn in the corpus view
N_BEST, N_MIDDLE, N_WORST = 3, 2, 3


def pick_records(records: list[dict]) -> list[dict]:
    """Best, middle and worst answers by nugget recall, so the page shows all three."""
    ordered = sorted(records, key=lambda r: r["nugget_recall"], reverse=True)
    middle = len(ordered) // 2
    return ordered[:N_BEST] + ordered[middle : middle + N_MIDDLE] + ordered[-N_WORST:]


def question_view(retriever: Retriever, projector: Projector, query: Query, record: dict) -> dict:
    view = build_view(
        retriever, projector, query.question, record["context_ids"], record["cited_ids"], query.relevant_ids
    )
    verdicts = sorted(record["nugget_verdicts"], key=lambda v: v["nugget"])
    return view | {
        "id": query.query_id,
        "title": query.title,
        "text": query.text[:1200],
        "status": record["status"],
        "answer": record["answer"],
        "nugget_recall": record["nugget_recall"],
        "nuggets": [
            {"text": query.nuggets[v["nugget"] - 1].text, "verdict": v["verdict"]} for v in verdicts
        ],
        "live": False,
    }


def write_results() -> None:
    """Headline numbers for architecture.html, read from the evaluation outputs."""
    load = lambda path: json.loads((config.RESULTS_DIR / path).read_text())  # noqa: E731
    refusal_lines = (config.RESULTS_DIR / "abstention_out_of_scope" / "records.jsonl").read_text().splitlines()
    refusals = [json.loads(line) for line in refusal_lines]
    results = {
        "retrieval": load("retrieval_test.json"),
        "answers": load(f"{RUN}/summary.json"),
        "abstention": {
            "refused": sum(r["status"] == "insufficient" for r in refusals),
            "total": len(refusals),
        },
    }
    (HERE / "results.js").write_text("window.RESULTS = " + json.dumps(results, indent=1) + ";\n")


def main() -> None:
    write_results()
    retriever = Retriever()
    projector = Projector.fit(retriever.embeddings)
    projector.save()

    queries = {q.query_id: q for q in get_split("test")}
    lines = (config.RESULTS_DIR / RUN / "records.jsonl").read_text().splitlines()
    chosen = pick_records([json.loads(line) for line in lines])
    questions = [question_view(retriever, projector, queries[r["query_id"]], r) for r in chosen]

    rows = np.sort(np.random.default_rng(0).choice(len(retriever.ids), SAMPLE, replace=False))
    repos = sorted({retriever.ids[row].split("/", 1)[0] for row in rows})
    data = {
        "explained_variance": round(projector.explained, 3),
        "total_chunks": len(retriever.ids),
        "repos": repos,
        "cloud": projector.project(retriever.embeddings[rows]),
        "cloud_repo": [repos.index(retriever.ids[row].split("/", 1)[0]) for row in rows],
        "questions": questions,
    }
    out = HERE / "rag_data.js"
    out.write_text("window.RAG_DATA = " + json.dumps(data) + ";\n")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB), projection keeps {projector.explained:.1%} of variance")


if __name__ == "__main__":
    main()
