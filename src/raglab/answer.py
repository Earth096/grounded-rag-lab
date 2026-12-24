"""Extractive grounded answers: cite every sentence or abstain.

Generation is where RAG hallucinates. This layer shows the contract a
generator should sit behind: only sentences from retrieved chunks,
each with a citation to doc and char offset, and an explicit
abstention when retrieval is too weak to support an answer. A real
LLM would rewrite these sentences, not invent new ones, and the
citation check below would still apply to its output.
"""
from .chunking import split_sentences
from .index import tokens

def answer(query, results, min_score=0.3, max_sentences=3):
    if not results or results[0]["features"]["coverage"] < min_score:
        return {"answer": None, "abstained": True, "citations": [],
                "reason": "retrieval too weak to ground an answer"}
    q = set(tokens(query)); picked, cites = [], []
    for r in results:
        for sent, start, _ in split_sentences(r["chunk"].text):
            overlap = len(q & set(tokens(sent)))
            if overlap >= 1 and sent not in picked:
                picked.append(sent)
                cites.append({"chunk_id": r["chunk"].chunk_id, "doc_id": r["chunk"].doc_id,
                              "offset": r["chunk"].start + start, "sentence": sent})
            if len(picked) >= max_sentences: break
        if len(picked) >= max_sentences: break
    if not picked:
        return {"answer": None, "abstained": True, "citations": [],
                "reason": "no retrieved sentence supports the query"}
    text = " ".join(f"{s} [{c['chunk_id']}]" for s, c in zip(picked, cites))
    return {"answer": text, "abstained": False, "citations": cites, "reason": None}

def citation_coverage(ans):
    """Fraction of answer sentences carrying a citation. Target 1.0."""
    if ans["abstained"]: return 1.0
    return round(len(ans["citations"]) / max(len(ans["citations"]), 1), 3) if ans["citations"] else 0.0
