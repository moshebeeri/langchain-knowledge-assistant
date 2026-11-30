"""Unit tests for the pure logic: split, fusion, citation parsing, metrics."""

import pytest

from kpn_rag.data import Nugget, Query, split_queries
from kpn_rag.evaluation.judge import nugget_recall
from kpn_rag.evaluation.retrieval import coverage_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from kpn_rag.generate import parse_markers
from kpn_rag.retrieve import rrf_fuse


def make_query(query_id: str = "q") -> Query:
    nuggets = (
        Nugget("first fact", frozenset({"a", "b"}), frozenset({"x"})),
        Nugget("second fact", frozenset({"c"}), frozenset({"a"})),
    )
    return Query(query_id, "title", "body", "reference", nuggets)


def test_split_is_deterministic_disjoint_and_sized():
    queries = [make_query(str(i)) for i in range(100)]
    dev, test = split_queries(queries)
    dev_again, _ = split_queries(list(reversed(queries)))
    assert [q.query_id for q in dev] == [q.query_id for q in dev_again]
    assert len(dev) == 30 and len(test) == 70
    assert not {q.query_id for q in dev} & {q.query_id for q in test}


def test_relevant_wins_over_non_relevant_across_nuggets():
    query = make_query()
    assert query.relevant_ids == {"a", "b", "c"}
    assert query.non_relevant_ids == {"x"}


def test_rrf_rewards_agreement_between_lists():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]])
    order = [row for row, _ in fused]
    assert order[0] == 1  # ranks 1 and 2 beat ranks 3 and 1
    assert set(order) == {1, 2, 3, 4}


def test_parse_markers_separates_valid_from_invalid():
    valid, invalid = parse_markers("Do this [2][1]. Then that [2], see [9] and [0].", n_chunks=3)
    assert valid == [2, 1]
    assert invalid == [9, 0]


def test_retrieval_metrics():
    query = make_query()
    ranked = ["z", "a", "y", "c"]
    assert recall_at_k(ranked, query, 2) == 1 / 3
    assert coverage_at_k(ranked, query, 2) == 0.5
    assert coverage_at_k(ranked, query, 4) == 1.0
    assert reciprocal_rank(ranked, query) == 0.5
    assert ndcg_at_k(["a", "b", "c"], query, 10) == 1.0


def test_nugget_recall_gives_half_credit_for_partial():
    verdicts = [{"nugget": 1, "verdict": "supported"}, {"nugget": 2, "verdict": "partial"}]
    assert nugget_recall(verdicts, 2) == 0.75


def test_parse_markers_ignores_indexing_inside_code():
    text = "Index it with `response[0]` [2].\n```python\nx = items[7]\n```\nDone [1]."
    assert parse_markers(text, n_chunks=3) == ([2, 1], [])


def test_nugget_recall_rejects_missing_or_repeated_verdicts():
    with pytest.raises(ValueError):
        nugget_recall([{"nugget": 1, "verdict": "supported"}], 2)
    with pytest.raises(ValueError):
        nugget_recall([{"nugget": 1, "verdict": "supported"}] * 2, 2)
