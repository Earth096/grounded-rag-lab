"""Sentence-aware chunking with overlap and stable chunk ids.

Fixed-size character windows cut sentences in half and break citations.
This chunker packs whole sentences up to a budget, carries overlap
sentences into the next chunk so context at boundaries survives, and
keeps char offsets so a citation can point back into the source.
"""
import re
from dataclasses import dataclass, asdict

SENT = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    start: int
    end: int
    def to_dict(self): return asdict(self)

def split_sentences(text):
    out, pos = [], 0
    for m in SENT.finditer(text.strip()):
        s = m.group(0).strip()
        if s:
            start = text.find(s, pos)
            out.append((s, start, start + len(s)))
            pos = start + len(s)
    return out

def chunk_document(doc, max_chars=600, overlap_sentences=1):
    sents = split_sentences(doc["text"])
    chunks, i, n = [], 0, 0
    while i < len(sents):
        j, size = i, 0
        while j < len(sents) and (size + len(sents[j][0]) <= max_chars or j == i):
            size += len(sents[j][0]) + 1
            j += 1
        part = sents[i:j]
        chunks.append(Chunk(f"{doc['id']}#{n}", doc["id"], doc.get("title", ""),
                            " ".join(s for s, _, _ in part), part[0][1], part[-1][2]))
        n += 1
        if j >= len(sents): break
        i = max(i + 1, j - overlap_sentences)
    return chunks

def chunk_corpus(docs, **kw):
    return [c for d in docs for c in chunk_document(d, **kw)]
