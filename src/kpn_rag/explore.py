"""Turn one answered question into the data the RAG explorer page draws.

Used both by presentation/export_data.py (saved examples) and by `rag serve`
(live questions), so the two always have the same shape.
"""

import json
from pathlib import Path

import numpy as np

from . import config
from .retrieve import Retriever

DEPTH = 20  # per-search results shown for a question
PREVIEW_CHARS = 700
PRESENTATION_DIR = config.ROOT / "presentation"
PROJECTION_FILE = PRESENTATION_DIR / "projection.json"


class Projector:
    """Fixed 3D projection of the embedding space (PCA fitted on the whole corpus)."""

    def __init__(self, axes: np.ndarray, mean: np.ndarray, explained: float) -> None:
        self.axes, self.mean, self.explained = axes, mean, explained

    @classmethod
    def fit(cls, embeddings: np.ndarray) -> "Projector":
        mean = embeddings.mean(axis=0)
        _, singular, axes = np.linalg.svd(embeddings - mean, full_matrices=False)
        explained = float((singular[:3] ** 2).sum() / (singular**2).sum())
        return cls(axes[:3], mean, explained)

    def save(self, path: Path = PROJECTION_FILE) -> None:
        payload = {"axes": self.axes.tolist(), "mean": self.mean.tolist(), "explained": self.explained}
        path.write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: Path = PROJECTION_FILE) -> "Projector":
        payload = json.loads(path.read_text())
        return cls(np.array(payload["axes"]), np.array(payload["mean"]), payload["explained"])

    def project(self, vectors: np.ndarray) -> list[list[float]]:
        return ((vectors - self.mean) @ self.axes.T).round(4).tolist()


def local_coordinates(vectors: np.ndarray) -> list[list[float]]:
    """3D layout of just these vectors, scaled to fit a unit cube.

    The corpus-wide projection squeezes one question's results into a small blob;
    fitting the axes to the results themselves spreads them out.
    """
    centred = vectors - vectors.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    coordinates = centred @ axes[:3].T
    return (coordinates / np.abs(coordinates).max()).round(4).tolist()


def _rows_by_id(retriever: Retriever) -> dict[str, int]:
    if not hasattr(retriever, "row_of"):
        retriever.row_of = {doc_id: row for row, doc_id in enumerate(retriever.ids)}
    return retriever.row_of


def build_view(
    retriever: Retriever,
    projector: Projector,
    question: str,
    context_ids: list[str],
    cited_ids: list[str],
    gold_ids: frozenset[str] = frozenset(),
) -> dict:
    """Chunks touched by a question, with ranks, flags and two sets of coordinates."""
    row_of = _rows_by_id(retriever)
    ranks = {
        mode: {h.doc_id: rank for rank, h in enumerate(retriever.search(question, DEPTH, mode), 1)}
        for mode in ("bm25", "dense")
    }
    ids = list(dict.fromkeys([*context_ids, *ranks["bm25"], *ranks["dense"], *sorted(gold_ids)]))
    rows = [row_of[doc_id] for doc_id in ids]
    query_vector = retriever.model.encode(config.QUERY_PREFIX + question, normalize_embeddings=True)
    vectors = np.vstack([query_vector, retriever.embeddings[rows]])
    corpus_xyz = projector.project(vectors)
    local_xyz = local_coordinates(vectors)

    chunks = []
    for i, (doc_id, row) in enumerate(zip(ids, rows), start=1):
        record = retriever.corpus[row]
        chunks.append({
            "id": doc_id,
            "url": record["metadata"]["url"],
            "preview": record["text"][:PREVIEW_CHARS],
            "bm25": ranks["bm25"].get(doc_id, 0),
            "dense": ranks["dense"].get(doc_id, 0),
            "n": context_ids.index(doc_id) + 1 if doc_id in context_ids else 0,
            "cited": doc_id in cited_ids,
            "gold": doc_id in gold_ids,
            "corpus": corpus_xyz[i],
            "local": local_xyz[i],
        })
    return {"query": {"corpus": corpus_xyz[0], "local": local_xyz[0]}, "chunks": chunks}
