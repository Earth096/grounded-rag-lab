"""Two retrievers behind one interface: BM25 and hashing embeddings.

BM25 wins on exact terms, ids and rare words. Dense vectors win on
paraphrase. Neither alone is enough, which is why retrieve.py fuses
both. The hashing embedder is a stand-in with the same interface a
real embedding model would use: text in, L2-normalised vector out.
Swap embed() for an API call and nothing downstream changes.
"""
import hashlib, math, re
from collections import Counter, defaultdict

TOK = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in is are for on with how do does i my me it this that when where what will can you your".split())

def stem(t):
    for suf in ("ing", "edly", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t

def tokens(text):
    return [stem(t) for t in TOK.findall(text.lower()) if t not in STOP and len(t) > 1]

class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(tokens(c.title + " " + c.text)) for c in chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter()
        for t in self.tf: df.update(t.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query, k=10):
        q = tokens(query); scores = defaultdict(float)
        for term in q:
            idf = self.idf.get(term, 0.0)
            if not idf: continue
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if f:
                    norm = 1 - self.b + self.b * self.len[i] / self.avg
                    scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(self.chunks[i], s) for i, s in ranked]

def embed(text, dims=512):
    """Signed feature hashing over word unigrams and bigrams."""
    vec = [0.0] * dims
    toks = tokens(text)
    feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
    for f in feats:
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        vec[h % dims] += 1.0 if (h >> 8) % 2 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]

class Dense:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vecs = [embed(c.title + " " + c.text) for c in chunks]
    def search(self, query, k=10):
        q = embed(query)
        scored = [(c, sum(a * b for a, b in zip(q, v))) for c, v in zip(self.chunks, self.vecs)]
        return sorted(scored, key=lambda x: -x[1])[:k]
