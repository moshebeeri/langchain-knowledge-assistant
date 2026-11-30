"""Build the two search indexes: dense embeddings and BM25."""

import json
import time

import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer

from . import config
from .data import load_corpus

EMBEDDINGS_FILE = "embeddings.npy"
IDS_FILE = "ids.json"
BM25_DIR = "bm25"
META_FILE = "meta.json"


def tokenize(texts: list[str] | str):
    """Shared by indexing and querying so both sides see the same tokens."""
    return bm25s.tokenize(texts, stopwords="en", show_progress=False)


def build_index(batch_size: int = 32) -> None:
    corpus = load_corpus()
    texts: list[str] = list(corpus["text"])
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (config.INDEX_DIR / IDS_FILE).write_text(json.dumps(list(corpus["_id"])))

    started = time.time()
    bm25 = bm25s.BM25()
    bm25.index(tokenize(texts), show_progress=False)
    bm25.save(config.INDEX_DIR / BM25_DIR)
    bm25_seconds = time.time() - started
    print(f"BM25 index built in {bm25_seconds:.0f}s")

    started = time.time()
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    embeddings = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
    )
    np.save(config.INDEX_DIR / EMBEDDINGS_FILE, embeddings.astype(np.float32))
    embed_seconds = time.time() - started

    meta = {
        "chunks": len(texts),
        "embedding_model": config.EMBEDDING_MODEL,
        "max_seq_length": model.max_seq_length,
        "bm25_seconds": round(bm25_seconds),
        "embed_seconds": round(embed_seconds),
    }
    (config.INDEX_DIR / META_FILE).write_text(json.dumps(meta, indent=2))
    print(f"Indexed {len(texts)} chunks into {config.INDEX_DIR} ({meta})")
