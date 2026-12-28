"""Command line: query the corpus or run the retrieval eval."""

import argparse
import json
import sys
from typing import Any

from .answer import answer
from .chunking import chunk_corpus
from .evaluate import evaluate
from .retrieve import MODES, Retriever


def load(path: str) -> list[dict[str, Any]]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="raglab")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("query")
    q.add_argument("query")
    q.add_argument("--corpus", default="examples/corpus.jsonl")
    q.add_argument("-k", type=int, default=5)
    q.add_argument("--mode", choices=MODES, default="hybrid")
    e = sub.add_parser("eval")
    e.add_argument("--corpus", default="examples/corpus.jsonl")
    e.add_argument("--queries", default="examples/queries.jsonl")
    e.add_argument("-k", type=int, default=5)
    a = p.parse_args(argv)
    try:
        chunks = chunk_corpus(load(a.corpus))
        retriever = Retriever(chunks)
        if a.cmd == "query":
            results = retriever.search(a.query, k=a.k, mode=a.mode)
            for res in results:
                print(res["score"], res["chunk"].chunk_id, res["features"])
            print(json.dumps(answer(a.query, results), indent=2))
        else:
            print(json.dumps(evaluate(retriever, load(a.queries), k=a.k), indent=2))
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
