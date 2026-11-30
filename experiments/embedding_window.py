"""Ablation: one long-context embedding model at different read windows.

    uv run python experiments/embedding_window.py 512
    uv run python experiments/embedding_window.py 1024

Embeds the whole corpus with gte-modernbert-base truncated to the given number of
tokens (17 and 33 minutes on an Apple Silicon laptop), then scores vector-only and
hybrid retrieval on both splits. Needs the BM25 index from `rag build`. No API cost.
Exploratory: run after the main evaluation; the shipped system is unchanged.
"""
import sys, time, json
from pathlib import Path
from statistics import mean
import numpy as np
from sentence_transformers import SentenceTransformer
from kpn_rag import config
from kpn_rag.data import load_corpus, get_split
from kpn_rag.retrieve import Retriever
from kpn_rag.evaluation.retrieval import score_ranking

MODEL = "Alibaba-NLP/gte-modernbert-base"
window = int(sys.argv[1]); limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
out = config.ROOT / "index" / "experiments"; out.mkdir(parents=True, exist_ok=True)
model = SentenceTransformer(MODEL); model.max_seq_length = window
texts = list(load_corpus()["text"])
if limit:
    texts = texts[:limit]
t = time.time()
emb = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=not limit).astype(np.float32)
secs = time.time() - t
print(f"window={window} chunks={len(texts)} seconds={secs:.0f} -> full corpus estimate {secs/len(texts)*49514/60:.0f} min", flush=True)
if limit:
    sys.exit()
np.save(out / f"gte_{window}.npy", emb)
r = Retriever(); r.embeddings = emb; r.model = model; config.QUERY_PREFIX = ""
res = {}
for split in ("dev", "test"):
    qs = get_split(split)
    for mode in ("dense", "hybrid"):
        s = [score_ranking([h.doc_id for h in r.search(q.question, 50, mode)], q) for q in qs]
        res[f"{split}/{mode}"] = {k: round(mean(x[k] for x in s), 3) for k in ("ndcg@10", "coverage@8", "coverage@20", "recall@50")}
        print(split, mode, res[f"{split}/{mode}"], flush=True)
(out / f"gte_{window}.json").write_text(json.dumps({"model": MODEL, "window": window, "embed_seconds": round(secs), "results": res}, indent=1))
