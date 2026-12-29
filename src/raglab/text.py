"""Tokenisation shared by BM25, the hashing embedder and the reranker.

Deliberately crude: lowercase alphanumeric tokens, a short stopword
list, and a suffix-stripping stemmer. It exists so every lexical
component agrees on what a term is. A real embedding model does its
own tokenisation and never sees this.
"""

import re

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
