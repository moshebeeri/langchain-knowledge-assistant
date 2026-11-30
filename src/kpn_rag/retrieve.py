"""Retrieval: BM25, dense, or both fused with reciprocal rank fusion."""

import json
from dataclasses import dataclass

import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer

from . import config
from .data import load_corpus
from .index import BM25_DIR, EMBEDDINGS_FILE, IDS_FILE, tokenize

MODES = ("bm25", "dense", "hybrid")


@dataclass(frozen=True)
class Hit:
    doc_id: str
    text: str
    url: str
    score: float


def rrf_fuse(rankings: list[list[int]], k: int = config.RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            scores[row] = scores.get(row, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class Retriever:
    def __init__(self) -> None:
        if not (config.INDEX_DIR / EMBEDDINGS_FILE).exists():
            raise FileNotFoundError(f"No index in {config.INDEX_DIR}. Run `rag build` first.")
        self.corpus = load_corpus()
        self.ids: list[str] = json.loads((config.INDEX_DIR / IDS_FILE).read_text())
        self.embeddings = np.load(config.INDEX_DIR / EMBEDDINGS_FILE)
        self.bm25 = bm25s.BM25.load(config.INDEX_DIR / BM25_DIR)
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)

    def _bm25(self, query: str, depth: int) -> list[tuple[int, float]]:
        rows, scores = self.bm25.retrieve(tokenize(query), k=depth, show_progress=False)
        return [(int(r), float(s)) for r, s in zip(rows[0], scores[0])]

    def _dense(self, query: str, depth: int) -> list[tuple[int, float]]:
        vector = self.model.encode(config.QUERY_PREFIX + query, normalize_embeddings=True)
        scores = self.embeddings @ vector
        top = np.argpartition(-scores, depth)[:depth]
        top = top[np.argsort(-scores[top])]
        return [(int(r), float(scores[r])) for r in top]

    def _ranked(self, query: str, mode: str, depth: int) -> list[tuple[int, float]]:
        if mode == "bm25":
            return self._bm25(query, depth)
        if mode == "dense":
            return self._dense(query, depth)
        if mode == "hybrid":
            lists = [self._bm25(query, depth), self._dense(query, depth)]
            return rrf_fuse([[row for row, _ in ranked] for ranked in lists])
        raise ValueError(f"Unknown retrieval mode {mode!r}; expected one of {MODES}")

    def search(
        self,
        query: str,
        k: int,
        mode: str = config.RETRIEVAL_MODE,
        exclude_ids: frozenset[str] = frozenset(),
        dedupe_text: bool = False,
    ) -> list[Hit]:
        """Top-k chunks. `exclude_ids` hides chunks (used by the abstention test).

        `dedupe_text` skips chunks whose text is identical to a higher-ranked one;
        the corpus contains the same file under several repository paths.
        """
        depth = max(config.CANDIDATES_PER_RETRIEVER, k) + len(exclude_ids)
        hits: list[Hit] = []
        seen_texts: set[str] = set()
        for row, score in self._ranked(query, mode, depth):
            doc_id = self.ids[row]
            if doc_id in exclude_ids:
                continue
            record = self.corpus[row]
            if dedupe_text:
                if record["text"] in seen_texts:
                    continue
                seen_texts.add(record["text"])
            hits.append(Hit(doc_id, record["text"], record["metadata"]["url"], score))
            if len(hits) == k:
                break
        return hits
