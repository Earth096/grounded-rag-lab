"""Extractive grounded answers: cite every sentence or abstain.

Generation is where RAG hallucinates. This layer shows the contract a
generator should sit behind: only sentences from retrieved chunks,
each with a citation to doc and char offset, and an explicit
abstention when retrieval is too weak to support an answer. A real
LLM would rewrite these sentences, not invent new ones, and the
citation check below would still apply to its output.

Answer sentences are ranked by query term overlap, best first, not
taken in chunk order: the first retrieved chunk often contains a
passing mention ahead of the sentence that actually answers.
"""

import re
from typing import Any

from .chunking import split_sentences
from .index import tokens

_CITATION_RE = re.compile(r"\[([^\]]+)\]")


def answer(
    query: str,
    results: list[dict[str, Any]],
    min_score: float = 0.3,
    max_sentences: int = 3,
) -> dict[str, Any]:
    if max_sentences < 1:
        raise ValueError("max_sentences must be at least 1")
    if not results or results[0]["features"]["coverage"] < min_score:
        return {
            "answer": None,
            "abstained": True,
            "citations": [],
            "reason": "retrieval too weak to ground an answer",
        }
    q = set(tokens(query))
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rank, r in enumerate(results):
        for sent, start, _ in split_sentences(r["chunk"].text):
            overlap = len(q & set(tokens(sent)))
            if overlap >= 1 and sent not in seen:
                seen.add(sent)
                candidates.append(
                    {
                        "sentence": sent,
                        "overlap": overlap,
                        "rank": rank,
                        "citation": {
                            "chunk_id": r["chunk"].chunk_id,
                            "doc_id": r["chunk"].doc_id,
                            "offset": r["chunk"].start + start,
                            "sentence": sent,
                        },
                    }
                )
    if not candidates:
        return {
            "answer": None,
            "abstained": True,
            "citations": [],
            "reason": "no retrieved sentence supports the query",
        }
    candidates.sort(key=lambda c: (-c["overlap"], c["rank"]))
    picked = candidates[:max_sentences]
    parts = []
    for c in picked:
        sent = c["sentence"]
        punct = sent[-1] if sent and sent[-1] in ".!?" else "."
        body = sent[:-1] if sent and sent[-1] in ".!?" else sent
        parts.append(f"{body} [{c['citation']['chunk_id']}]{punct}")
    return {
        "answer": " ".join(parts),
        "abstained": False,
        "citations": [c["citation"] for c in picked],
        "reason": None,
    }


def citation_coverage(ans: dict[str, Any]) -> float:
    """Fraction of answer sentences carrying a citation that matches
    a citation record for that sentence.

    Counted from the answer text itself, so an uncited sentence, or a
    citation marker with no matching record, lowers the score. An
    abstention has no answer sentences and scores 0.0 here; evaluate
    averages coverage over non-abstained answers only, so a correct
    abstention is not penalised twice.
    """
    if ans.get("abstained") or not ans.get("answer"):
        return 0.0
    sentences = [s for s, _, _ in split_sentences(ans["answer"])]
    if not sentences:
        return 0.0
    records = ans.get("citations", [])
    cited = 0
    for sent in sentences:
        markers = _CITATION_RE.findall(sent)
        if any(
            record["chunk_id"] in markers and record["sentence"].rstrip(".!?") in sent
            for record in records
        ):
            cited += 1
    return round(cited / len(sentences), 3)
