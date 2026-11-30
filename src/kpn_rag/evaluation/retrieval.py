"""Retrieval metrics computed from the dataset's relevance judgments (no LLM)."""

import math
from statistics import mean

from ..data import Query
from ..retrieve import MODES, Retriever

KS = (5, 8, 10, 20, 50)


def recall_at_k(ranked: list[str], query: Query, k: int) -> float:
    """Share of all judged-relevant chunks that appear in the top k."""
    return len(set(ranked[:k]) & query.relevant_ids) / len(query.relevant_ids)


def coverage_at_k(ranked: list[str], query: Query, k: int) -> float:
    """Share of nuggets with at least one supporting chunk in the top k."""
    top = set(ranked[:k])
    return mean(1.0 if top & n.relevant_ids else 0.0 for n in query.nuggets)


def ndcg_at_k(ranked: list[str], query: Query, k: int) -> float:
    gains = [1.0 if doc in query.relevant_ids else 0.0 for doc in ranked[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(query.relevant_ids))))
    return dcg / ideal


def reciprocal_rank(ranked: list[str], query: Query) -> float:
    for rank, doc in enumerate(ranked, start=1):
        if doc in query.relevant_ids:
            return 1.0 / rank
    return 0.0


def score_ranking(ranked: list[str], query: Query) -> dict[str, float]:
    scores = {"mrr": reciprocal_rank(ranked, query), "ndcg@10": ndcg_at_k(ranked, query, 10)}
    for k in KS:
        scores[f"recall@{k}"] = recall_at_k(ranked, query, k)
        scores[f"coverage@{k}"] = coverage_at_k(ranked, query, k)
    return scores


def evaluate_retrieval(retriever: Retriever, queries: list[Query]) -> dict[str, dict[str, float]]:
    """Mean of each metric per retrieval mode."""
    results: dict[str, dict[str, float]] = {}
    for mode in MODES:
        per_query = [
            score_ranking([h.doc_id for h in retriever.search(q.question, max(KS), mode)], q)
            for q in queries
        ]
        results[mode] = {name: mean(s[name] for s in per_query) for name in per_query[0]}
    return results
