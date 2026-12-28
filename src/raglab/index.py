"""Two retrievers behind one interface: BM25 and hashing embeddings.

BM25 wins on exact terms, ids and rare words. A real dense embedding
model would also win on paraphrase, but the embedder here is signed
feature hashing over word unigrams and bigrams: lexical, not semantic.
"Money back guarantee" shares no features with a refunds document that
never uses those words, and scores accordingly. It is a stand-in with
the interface a real embedding model would use, text in and an
L2-normalised vector out, so swapping embed() for a model call changes
nothing downstream. The eval numbers in the README are reported with
that limitation in plain sight, including paraphrase queries it fails.

Titles are concatenated once into the indexed text for both retrievers.
There is no title weighting here; the title boost lives in the
reranker in retrieve.py.
"""

import hashlib
import math
import re
from collections import Counter, defaultdict

from .chunking import Chunk

TOK = re.compile(r"[a-z0-9]+")
STOP = set(
    "the a an and or of to in is are for on with how do does i my me it "
    "this that when where what will can you your".split()
)


def stem(t: str) -> str:
    for suf in ("ing", "edly", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def tokens(text: str) -> list[str]:
    return [stem(t) for t in TOK.findall(text.lower()) if t not in STOP and len(t) > 1]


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
    """Signed feature hashing over word unigrams and bigrams.

    Lexical only: shared words and word pairs are the whole signal.
    """
    if dims < 1:
        raise ValueError("dims must be at least 1")
    vec = [0.0] * dims
    toks = tokens(text)
    feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:], strict=False)]
    for f in feats:
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        vec[h % dims] += 1.0 if (h >> 8) % 2 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class Dense:
    """Cosine search over hashing embeddings. See module docstring:
    this is a lexical stand-in, not a semantic embedding model."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vecs = [embed(c.title + " " + c.text) for c in chunks]

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        _validate_k(k)
        q = embed(query)
        scored = [
            (c, sum(a * b for a, b in zip(q, v, strict=True)))
            for c, v in zip(self.chunks, self.vecs, strict=True)
        ]
        # Zero or negative cosine is no lexical evidence at all;
        # returning those chunks would poison fusion and abstention.
        scored = [(c, s) for c, s in scored if s > 0]
        return sorted(scored, key=lambda x: -x[1])[:k]
