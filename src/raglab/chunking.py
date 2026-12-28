"""Sentence-aware chunking with overlap and stable chunk ids.

Fixed-size character windows cut sentences in half and break citations.
This chunker packs whole sentences up to a budget, carries overlap
sentences into the next chunk so context at boundaries survives, and
keeps char offsets so a citation can point back into the source.
Chunk text is the exact source slice, never a re-joined copy, so
offsets stay correct under irregular whitespace in the source.
"""

import re
from dataclasses import asdict, dataclass
from typing import Any

# Abbreviations whose full stop does not end a sentence.
_ABBREVIATIONS = {"e.g", "i.e", "etc", "mr", "mrs", "ms", "dr", "st", "vs"}
_WORD_BEFORE = re.compile(r"([A-Za-z][A-Za-z.]*)$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """Split into (sentence, start, end) with offsets into `text`.

    Decimal-aware: the dot in 4.99 is not a sentence boundary, and
    neither is the one in e.g. or an initial. A terminator only ends
    a sentence at end of text or before whitespace.
    """
    out: list[tuple[str, int, int]] = []
    start = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in ".!?":
            nxt = text[i + 1] if i + 1 < len(text) else ""
            prev = text[i - 1] if i > 0 else ""
            if ch == "." and prev.isdigit() and nxt.isdigit():
                i += 1
                continue  # decimal point, as in 4.99
            if nxt and not nxt.isspace():
                i += 1
                continue  # inside a token, as in example.com
            if ch == ".":
                word = _WORD_BEFORE.search(text[:i])
                stem = word.group(1).lower() if word else ""
                if stem in _ABBREVIATIONS or len(stem) == 1:
                    i += 1
                    continue  # abbreviation or initial
            end = i + 1
            sentence = text[start:end].strip()
            if sentence:
                s_start = text.index(sentence, start, end)
                out.append((sentence, s_start, s_start + len(sentence)))
            start = end
        i += 1
    tail = text[start:].strip()
    if tail:
        s_start = text.index(tail, start)
        out.append((tail, s_start, s_start + len(tail)))
    return out


def chunk_document(
    doc: dict[str, Any], max_chars: int = 600, overlap_sentences: int = 1
) -> list[Chunk]:
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must not be negative")
    sents = split_sentences(doc["text"])
    chunks: list[Chunk] = []
    i, n = 0, 0
    while i < len(sents):
        j, size = i, 0
        while j < len(sents) and (size + len(sents[j][0]) <= max_chars or j == i):
            size += len(sents[j][0]) + 1
            j += 1
        part = sents[i:j]
        start, end = part[0][1], part[-1][2]
        chunks.append(
            Chunk(
                f"{doc['id']}#{n}",
                doc["id"],
                doc.get("title", ""),
                doc["text"][start:end],
                start,
                end,
            )
        )
        n += 1
        if j >= len(sents):
            break
        i = max(i + 1, j - overlap_sentences)
    return chunks


def chunk_corpus(docs: list[dict[str, Any]], **kw: Any) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, **kw)]
