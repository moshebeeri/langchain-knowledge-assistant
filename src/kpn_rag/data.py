"""Dataset loading and the deterministic dev/test split."""

import hashlib
from dataclasses import dataclass

from datasets import Dataset, load_dataset

from . import config


@dataclass(frozen=True)
class Nugget:
    text: str
    relevant_ids: frozenset[str]
    non_relevant_ids: frozenset[str]


@dataclass(frozen=True)
class Query:
    query_id: str
    title: str
    text: str
    reference_answer: str
    nuggets: tuple[Nugget, ...]

    @property
    def question(self) -> str:
        return f"{self.title}\n\n{self.text}"

    @property
    def relevant_ids(self) -> frozenset[str]:
        return frozenset().union(*(n.relevant_ids for n in self.nuggets))

    @property
    def non_relevant_ids(self) -> frozenset[str]:
        judged_bad = frozenset().union(*(n.non_relevant_ids for n in self.nuggets))
        return judged_bad - self.relevant_ids


def load_corpus() -> Dataset:
    """Corpus rows: `_id`, `text`, `metadata.url`. Row order defines index positions."""
    return load_dataset(config.CORPUS_DATASET, config.SUBSET, split="train")


def load_queries() -> list[Query]:
    rows = load_dataset(config.QUERIES_DATASET, config.SUBSET, split="test")
    return [_to_query(row) for row in rows]


def _to_query(row: dict) -> Query:
    nuggets = tuple(
        Nugget(
            text=n["text"],
            relevant_ids=frozenset(n["relevant_corpus_ids"]),
            non_relevant_ids=frozenset(n["non_relevant_corpus_ids"]),
        )
        for n in row["nuggets"]
    )
    return Query(
        query_id=str(row["query_id"]),
        title=row["query_title"],
        text=row["query_text"],
        reference_answer=row["answer_text"],
        nuggets=nuggets,
    )


def _split_key(query_id: str) -> str:
    return hashlib.sha256(f"{config.SPLIT_SALT}:{query_id}".encode()).hexdigest()


def split_queries(queries: list[Query]) -> tuple[list[Query], list[Query]]:
    """Deterministic split: order by a salted hash of the id, first 30% is dev.

    Hash-based so the split does not depend on dataset row order or a RNG version.
    """
    ordered = sorted(queries, key=lambda q: _split_key(q.query_id))
    n_dev = round(len(ordered) * config.DEV_FRACTION)
    return ordered[:n_dev], ordered[n_dev:]


def get_split(name: str) -> list[Query]:
    dev, test = split_queries(load_queries())
    return {"dev": dev, "test": test}[name]
