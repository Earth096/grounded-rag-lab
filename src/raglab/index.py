"""Two retrievers behind one interface: BM25 and dense embeddings.

BM25 wins on exact terms, ids and rare words. Dense retrieval wins
on paraphrase when the embedder is a real model; with the default
hashing embedder it is lexical only and wins on nothing semantic.
See embeddings.py for the models available and what each one is.

Titles are concatenated once into the indexed text for both
retrievers. There is no title weighting here; the title boost lives
in the reranker in retrieve.py.
"""

import math
from collections import Counter, defaultdict

from .chunking import Chunk
from .embeddings import Embedder, EmbeddingError, HashingEmbedder, normalise
from .text import STOP, TOK, stem, tokens

__all__ = ["BM25", "Dense", "STOP", "TOK", "embed", "stem", "tokens"]


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(tokens(c.title + " " + c.text)) for c in chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df: Counter[str] = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        _validate_k(k)
        scores: defaultdict[int, float] = defaultdict(float)
        for term in tokens(query):
            idf = self.idf.get(term, 0.0)
            if not idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if f:
                    norm = 1 - self.b + self.b * self.len[i] / self.avg
                    scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(self.chunks[i], s) for i, s in ranked]


def embed(text: str, dims: int = 512) -> list[float]:
    """Hashing embedding of one text. Kept for compatibility; new
    code should pick an embedder from embeddings.py explicitly."""
    return HashingEmbedder(dims).embed_query(text)


class Dense:
    """Cosine search over chunk embeddings from any Embedder.

    Documents are embedded in one batch at construction, queries one
    at a time. Vectors are re-normalised here even though embedders
    promise unit length, so a custom embedder returning raw vectors
    still gets cosine scores rather than dot products. A zero
    document vector (hashing embedder, no usable tokens) scores 0
    and is filtered out; a zero query vector returns nothing rather
    than ranking the corpus by noise.
    """

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self.embedder: Embedder = embedder or HashingEmbedder()
        texts = [c.title + " " + c.text for c in chunks]
        vectors = self.embedder.embed_documents(texts) if texts else []
        if len(vectors) != len(chunks):
            raise EmbeddingError(
                f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
            )
        self.vecs = [normalise(v, allow_zero=True) for v in vectors]
        dims = {len(v) for v in self.vecs}
        if len(dims) > 1:
            raise EmbeddingError(f"embedder returned mixed dimensions: {sorted(dims)}")
        self.dims = dims.pop() if dims else None

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        _validate_k(k)
        if not self.chunks:
            return []
        q = normalise(self.embedder.embed_query(query), allow_zero=True)
        if self.dims is not None and len(q) != self.dims:
            raise EmbeddingError(
                f"query embedding has {len(q)} dimensions, "
                f"documents have {self.dims}; they are not the same model"
            )
        if not any(q):
            return []
        scored = [
            (c, sum(a * b for a, b in zip(q, v, strict=True)))
            for c, v in zip(self.chunks, self.vecs, strict=True)
        ]
        # Zero or negative cosine is no evidence at all; returning
        # those chunks would poison fusion and abstention. With a
        # real model this also drops genuinely unrelated chunks,
        # whose cosine sits near or below zero.
        scored = [(c, s) for c, s in scored if s > 0]
        return sorted(scored, key=lambda x: -x[1])[:k]
