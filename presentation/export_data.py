"""Export real retrieval and answer data for presentation/rag_explorer.html.

Run after the test evaluation:  uv run python presentation/export_data.py
Writes presentation/rag_data.js (a plain script, so the page opens from file://).
"""

import json
from pathlib import Path

import numpy as np

from kpn_rag import config
from kpn_rag.data import Query, get_split
from kpn_rag.retrieve import Retriever

RUN = "test_opus"
SAMPLE = 6000  # background chunks drawn in the scatter
DEPTH = 20  # per-retriever results shown per question
N_BEST, N_MIDDLE, N_WORST = 3, 2, 3


def fit_pca(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Top 3 principal axes, the mean, and the share of variance they keep."""
    mean = embeddings.mean(axis=0)
    _, singular, axes = np.linalg.svd(embeddings - mean, full_matrices=False)
    explained = float((singular[:3] ** 2).sum() / (singular**2).sum())
    return axes[:3], mean, explained


def pick_records(records: list[dict]) -> list[dict]:
    """Best, middle and worst answers by nugget recall, so the page shows all three."""
    ordered = sorted(records, key=lambda r: r["nugget_recall"], reverse=True)
    middle = len(ordered) // 2
    return ordered[:N_BEST] + ordered[middle : middle + N_MIDDLE] + ordered[-N_WORST:]


def question_view(retriever: Retriever, query: Query, record: dict, row_of: dict[str, int]) -> dict:
    ranks = {
        mode: [row_of[h.doc_id] for h in retriever.search(query.question, DEPTH, mode)]
        for mode in ("bm25", "dense")
    }
    vector = retriever.model.encode(config.QUERY_PREFIX + query.question, normalize_embeddings=True)
    return {
        "id": query.query_id,
        "title": query.title,
        "text": query.text[:1500],
        "vector": vector,
        "bm25": ranks["bm25"],
        "dense": ranks["dense"],
        "context": [row_of[d] for d in record["context_ids"]],
        "cited": [row_of[d] for d in record["cited_ids"]],
        "gold": [row_of[d] for d in query.relevant_ids],
        "status": record["status"],
        "answer": record["answer"],
        "nugget_recall": record["nugget_recall"],
        "nuggets": [
            {"text": n.text, "verdict": v["verdict"]}
            for v in sorted(record["nugget_verdicts"], key=lambda v: v["nugget"])
            for n in [query.nuggets[v["nugget"] - 1]]
        ],
    }


def write_results() -> None:
    """Headline numbers for architecture.html, read from the evaluation outputs."""
    load = lambda path: json.loads((config.RESULTS_DIR / path).read_text())  # noqa: E731
    refusals = [
        json.loads(line)
        for line in (config.RESULTS_DIR / "abstention_out_of_scope" / "records.jsonl").read_text().splitlines()
    ]
    results = {
        "retrieval": load("retrieval_test.json"),
        "answers": load(f"{RUN}/summary.json"),
        "abstention": {
            "refused": sum(r["status"] == "insufficient" for r in refusals),
            "total": len(refusals),
        },
    }
    out = Path(__file__).parent / "results.js"
    out.write_text("window.RESULTS = " + json.dumps(results, indent=1) + ";\n")
    print(f"Wrote {out}")


def repo_of(doc_id: str) -> str:
    return doc_id.split("/", 1)[0]


def main() -> None:
    write_results()
    retriever = Retriever()
    row_of = {doc_id: row for row, doc_id in enumerate(retriever.ids)}
    queries = {q.query_id: q for q in get_split("test")}
    lines = (config.RESULTS_DIR / RUN / "records.jsonl").read_text().splitlines()
    chosen = pick_records([json.loads(line) for line in lines])
    views = [question_view(retriever, queries[r["query_id"]], r, row_of) for r in chosen]

    axes, mean, explained = fit_pca(retriever.embeddings)
    project = lambda vectors: ((vectors - mean) @ axes.T).round(4).tolist()  # noqa: E731

    rng = np.random.default_rng(0)
    rows = set(rng.choice(len(retriever.ids), SAMPLE, replace=False).tolist())
    for view in views:
        for key in ("bm25", "dense", "context", "cited", "gold"):
            rows.update(view[key])
    ordered_rows = sorted(rows)
    point_of = {row: i for i, row in enumerate(ordered_rows)}

    repos = sorted({repo_of(retriever.ids[row]) for row in ordered_rows})
    for view in views:
        view["vector"] = project(view["vector"][None, :])[0]
        for key in ("bm25", "dense", "context", "cited", "gold"):
            view[key] = [point_of[row] for row in view[key]]
    data = {
        "explained_variance": round(explained, 3),
        "total_chunks": len(retriever.ids),
        "repos": repos,
        "points": project(retriever.embeddings[ordered_rows]),
        "point_repo": [repos.index(repo_of(retriever.ids[row])) for row in ordered_rows],
        "point_id": [retriever.ids[row] for row in ordered_rows],
        "questions": views,
    }
    out = Path(__file__).parent / "rag_data.js"
    out.write_text("window.RAG_DATA = " + json.dumps(data) + ";\n")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB), PCA keeps {explained:.1%} of variance")


if __name__ == "__main__":
    main()
