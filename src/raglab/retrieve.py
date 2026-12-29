"""Hybrid retrieval: reciprocal rank fusion, then a feature reranker.

RRF fuses BM25 and dense rankings without needing their scores to be
comparable. The reranker then rescores the shortlist with cheap exact
features a cross-encoder would learn: phrase match, query term
coverage, title match. It is deliberately inspectable: every result
carries its feature breakdown, so a bad ranking can be debugged.

The reranker is part of the hybrid pipeline only. Pure bm25 and dense
modes keep their own ranking order, with features attached for the
abstention check but not used to reorder. Applying the reranker to
every mode would confound the mode comparison in evaluate.py: hybrid
would no longer be the only mode getting the extra signal.
"""

from typing import Any

from .chunking import Chunk
from .embeddings import Embedder
from .index import BM25, Dense, _validate_k, tokens

MODES = ("bm25", "dense", "hybrid")


def rrf(
    rankings: list[list[tuple[Chunk, float]]], k: int = 60
) -> list[tuple[Chunk, float]]:
    _validate_k(k)
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (
                k + rank + 1
            )
            by_id[chunk.chunk_id] = chunk
    return sorted(((by_id[c], s) for c, s in scores.items()), key=lambda x: -x[1])


def _features(query: str, chunk: Chunk, fused: float) -> dict[str, float]:
    q = set(tokens(query))
    body, title = set(tokens(chunk.text)), set(tokens(chunk.title))
    phrase = query.lower().strip()
    return {
        "fused": round(fused, 5),
        "coverage": round(len(q & body) / max(len(q), 1), 3),
        "title_match": round(len(q & title) / max(len(q), 1), 3),
        "phrase": 1.0 if phrase and phrase in chunk.text.lower() else 0.0,
    }


def rerank(query: str, candidates: list[tuple[Chunk, float]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for chunk, fused in candidates:
        feats = _features(query, chunk, fused)
        score = (
            fused * 10
            + feats["coverage"]
            + 0.5 * feats["title_match"]
            + 0.5 * feats["phrase"]
        )
        out.append({"chunk": chunk, "score": round(score, 4), "features": feats})
    return sorted(out, key=lambda r: -r["score"])


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.bm25, self.dense = BM25(chunks), Dense(chunks, embedder)

    def search(
        self, query: str, k: int = 5, pool: int = 20, mode: str = "hybrid"
    ) -> list[dict[str, Any]]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        _validate_k(k)
        _validate_k(pool)
        pool = max(pool, k)
        if mode == "bm25":
            cands = self.bm25.search(query, pool)
        elif mode == "dense":
            cands = self.dense.search(query, pool)
        else:
            cands = rrf([self.bm25.search(query, pool), self.dense.search(query, pool)])
            return rerank(query, cands)[:k]
        # Pure modes: original order stands, features are reporting only.
        return [
            {
                "chunk": chunk,
                "score": round(score, 4),
                "features": _features(query, chunk, score),
            }
            for chunk, score in cands[:k]
        ]
