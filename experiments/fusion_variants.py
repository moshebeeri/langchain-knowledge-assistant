"""Ablation: reciprocal rank fusion against two ways of normalising instead.

    uv run python experiments/fusion_variants.py

Compares RRF, a linear rank score, and a weighted sum of min-max normalised scores on
both splits. Free and takes a few seconds. Exploratory: run after the main evaluation.
"""
from statistics import mean
from kpn_rag.data import get_split
from kpn_rag.retrieve import Retriever, rrf_fuse
from kpn_rag.evaluation.retrieval import score_ranking
r=Retriever(); D=100
def minmax(pairs):
    s=[x for _,x in pairs]; lo,hi=min(s),max(s); return {row:(x-lo)/(hi-lo) for row,x in pairs}
def fuse(name,b,d):
    if name=="rrf": return [row for row,_ in rrf_fuse([[x for x,_ in b],[x for x,_ in d]])]
    if name=="linear rank":
        sc={}
        for lst in (b,d):
            for i,(row,_) in enumerate(lst): sc[row]=sc.get(row,0)+(D-i)/D
    else:
        w=float(name.split("=")[1]); nb,nd=minmax(b),minmax(d); sc={row:w*nb.get(row,0)+(1-w)*nd.get(row,0) for row in set(nb)|set(nd)}
    return sorted(sc,key=sc.get,reverse=True)
names=["rrf","linear rank","minmax w=0.3","minmax w=0.5","minmax w=0.7"]
for split in ("dev","test"):
    qs=get_split(split); lists=[(r._bm25(q.question,D),r._dense(q.question,D)) for q in qs]
    for n in names:
        s=[score_ranking([r.ids[x] for x in fuse(n,b,d)[:50]],q) for q,(b,d) in zip(qs,lists)]
        print(f"{split:4s} {n:13s}",*[f"{k}={mean(x[k] for x in s):.3f}" for k in ("ndcg@10","coverage@8","coverage@20","recall@50")])
