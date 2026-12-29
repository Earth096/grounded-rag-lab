"""Retrieval evals: recall@k, MRR, nDCG, abstention accuracy.

Tune chunking, fusion and reranking against these numbers on a
labelled query set, not against vibes. Each mode is reported side by
side so the hybrid has to earn its complexity over BM25 alone. Pure
modes are not reranked (see retrieve.py), so the comparison is
between BM25, dense over the chosen embedder, and fusion plus
reranking. Swap the embedder and re-run to see what a real model
buys on the paraphrase queries; the CLI labels its output with the
embedder identity so runs stay comparable.

Citation coverage is averaged over non-abstained answers only. The
query set is small and self-authored; treat the numbers as a
regression signal, not a benchmark.
"""

import math
from typing import Any

from .answer import answer, citation_coverage
from .index import _validate_k
from .retrieve import MODES, Retriever


def recall_at_k(ranked_doc_ids: list[str], relevant: list[str], k: int) -> float:
    _validate_k(k)
    return len(set(ranked_doc_ids[:k]) & set(relevant)) / max(len(relevant), 1)


def mrr(ranked_doc_ids: list[str], relevant: list[str]) -> float:
    for i, d in enumerate(ranked_doc_ids, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg(ranked_doc_ids: list[str], relevant: list[str], k: int = 5) -> float:
    _validate_k(k)
    seen: set[str] = set()
    dcg = 0.0
    for i, d in enumerate(ranked_doc_ids[:k], 1):
        if d in relevant and d not in seen:
            dcg += 1.0 / math.log2(i + 1)
            seen.add(d)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(
    retriever: Retriever, queries: list[dict[str, Any]], k: int = 5
) -> dict[str, dict[str, float]]:
    _validate_k(k)
    if not queries:
        raise ValueError("queries must not be empty")
    report: dict[str, dict[str, float]] = {}
    for mode in MODES:
        rec = rr = nd = 0.0
        abstain_ok = 0
        cover = 0.0
        answered = 0
        n = 0
        for q in queries:
            results = retriever.search(q["query"], k=k, mode=mode)
            docs = [r["chunk"].doc_id for r in results]
            ans = answer(q["query"], results)
            if q.get("relevant"):
                rec += recall_at_k(docs, q["relevant"], k)
                rr += mrr(docs, q["relevant"])
                nd += ndcg(docs, q["relevant"], k)
                abstain_ok += 0 if ans["abstained"] else 1
                n += 1
            else:
                abstain_ok += 1 if ans["abstained"] else 0
            if not ans["abstained"]:
                cover += citation_coverage(ans)
                answered += 1
        total = len(queries)
        report[mode] = {
            f"recall@{k}": round(rec / max(n, 1), 3),
            "mrr": round(rr / max(n, 1), 3),
            f"ndcg@{k}": round(nd / max(n, 1), 3),
            "abstention_accuracy": round(abstain_ok / total, 3),
            "citation_coverage": round(cover / answered, 3) if answered else 0.0,
        }
    return report
