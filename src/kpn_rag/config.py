"""Central settings. Every knob that affects results lives here."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = Path(os.environ.get("RAG_INDEX_DIR", ROOT / "index"))
RESULTS_DIR = ROOT / "results"

CORPUS_DATASET = "freshstack/corpus-oct-2024"
QUERIES_DATASET = "freshstack/queries-oct-2024"
SUBSET = "langchain"

# Retrieval
EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES_PER_RETRIEVER = 100  # depth of each ranked list before fusion
RRF_K = 60  # standard reciprocal-rank-fusion constant
RETRIEVAL_MODE = "hybrid"  # chosen on the dev split, see README
CONTEXT_CHUNKS = 8  # chunks handed to the generator

# Generation / judging
GENERATOR_MODEL = os.environ.get("RAG_GENERATOR_MODEL", "claude-opus-5-5")
JUDGE_MODEL = os.environ.get("RAG_JUDGE_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("RAG_EFFORT", "medium")
MAX_TOKENS = 16000

# Evaluation split
DEV_FRACTION = 0.3
SPLIT_SALT = "kpn-rag-v1"

# USD per million tokens (input, output), used only for cost reporting.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
