"""Retrieval evals: recall@k, MRR, nDCG, abstention accuracy.

Tune chunking, fusion and reranking against these numbers on a
labelled query set, not against vibes. Each mode is reported side by
side so the hybrid has to earn its complexity over BM25 alone.
"""
import math
from .answer import answer, citation_coverage

def recall_at_k(ranked_doc_ids, relevant, k):
    return len(set(ranked_doc_ids[:k]) & set(relevant)) / max(len(relevant), 1)

def mrr(ranked_doc_ids, relevant):
    for i, d in enumerate(ranked_doc_ids, 1):
        if d in relevant: return 1.0 / i
    return 0.0

def ndcg(ranked_doc_ids, relevant, k=5):
    seen, dcg = set(), 0.0
    for i, d in enumerate(ranked_doc_ids[:k], 1):
        if d in relevant and d not in seen:
            dcg += 1.0 / math.log2(i + 1); seen.add(d)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0

def evaluate(retriever, queries, k=5):
    report = {}
    for mode in ("bm25", "dense", "hybrid"):
        rec, rr, nd, abstain_ok, cover, n = 0, 0, 0, 0, 0, 0
        for q in queries:
            results = retriever.search(q["query"], k=k, mode=mode)
            docs = [r["chunk"].doc_id for r in results]
            ans = answer(q["query"], results)
            if q.get("relevant"):
                rec += recall_at_k(docs, q["relevant"], k)
                rr += mrr(docs, q["relevant"]); nd += ndcg(docs, q["relevant"], k)
                abstain_ok += 0 if ans["abstained"] else 1; n += 1
            else:
                abstain_ok += 1 if ans["abstained"] else 0
            cover += citation_coverage(ans)
        total = len(queries)
        report[mode] = {"recall@5": round(rec / max(n, 1), 3), "mrr": round(rr / max(n, 1), 3),
                        "ndcg@5": round(nd / max(n, 1), 3),
                        "abstention_accuracy": round(abstain_ok / total, 3),
                        "citation_coverage": round(cover / total, 3)}
    return report
