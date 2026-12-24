"""Hybrid retrieval: reciprocal rank fusion, then a feature reranker.

RRF fuses BM25 and dense rankings without needing their scores to be
comparable. The reranker then rescores the shortlist with cheap exact
features a cross-encoder would learn: phrase match, query term
coverage, title match. It is deliberately inspectable: every result
carries its feature breakdown, so a bad ranking can be debugged.
"""
from .index import BM25, Dense, tokens

def rrf(rankings, k=60):
    scores, by_id = {}, {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank + 1)
            by_id[chunk.chunk_id] = chunk
    return sorted(((by_id[c], s) for c, s in scores.items()), key=lambda x: -x[1])

def rerank(query, candidates):
    q = set(tokens(query)); phrase = query.lower().strip()
    out = []
    for chunk, fused in candidates:
        body, title = set(tokens(chunk.text)), set(tokens(chunk.title))
        feats = {
            "fused": round(fused, 5),
            "coverage": round(len(q & body) / max(len(q), 1), 3),
            "title_match": round(len(q & title) / max(len(q), 1), 3),
            "phrase": 1.0 if phrase and phrase in chunk.text.lower() else 0.0,
        }
        score = fused * 10 + feats["coverage"] + 0.5 * feats["title_match"] + 0.5 * feats["phrase"]
        out.append({"chunk": chunk, "score": round(score, 4), "features": feats})
    return sorted(out, key=lambda r: -r["score"])

class Retriever:
    def __init__(self, chunks):
        self.bm25, self.dense = BM25(chunks), Dense(chunks)
    def search(self, query, k=5, pool=20, mode="hybrid"):
        if mode == "bm25":
            cands = self.bm25.search(query, pool)
        elif mode == "dense":
            cands = self.dense.search(query, pool)
        else:
            cands = rrf([self.bm25.search(query, pool), self.dense.search(query, pool)])
        return rerank(query, cands)[:k]
