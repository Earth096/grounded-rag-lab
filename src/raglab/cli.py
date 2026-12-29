"""Command line: query the corpus or run the retrieval eval.

The embedder defaults to the offline hashing baseline. Point it at
a real model with --embedder, for example:

    raglab eval --embedder sentence-transformers \
        --model intfloat/e5-small-v2 \
        --query-prefix "query: " --document-prefix "passage: " \
        --embedding-cache .cache/e5.json

    OPENAI_API_KEY=... raglab eval --embedder openai-compatible

    raglab eval --embedder openai-compatible \
        --base-url http://localhost:11434/v1 --model nomic-embed-text

RAGLAB_EMBEDDER, RAGLAB_EMBEDDING_MODEL and
RAGLAB_EMBEDDING_BASE_URL set the same things from the environment;
flags win over the environment. The eval output names the embedder
that produced it, because numbers from different embedding models
are not comparable without that label.
"""

import argparse
import json
import os
import sys
from typing import Any

from .answer import answer
from .chunking import chunk_corpus
from .embeddings import EMBEDDER_KINDS, Embedder, EmbeddingError, make_embedder
from .evaluate import evaluate
from .retrieve import MODES, Retriever


def load(path: str) -> list[dict[str, Any]]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _add_embedder_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--embedder",
        choices=EMBEDDER_KINDS,
        default=None,
        help="dense embedder (default: hashing, or $RAGLAB_EMBEDDER)",
    )
    parser.add_argument("--model", default=None, help="embedding model name")
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible endpoint base, e.g. http://localhost:11434/v1",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="environment variable holding the API key (default: OPENAI_API_KEY)",
    )
    parser.add_argument("--query-prefix", default="", help="prefix for query texts")
    parser.add_argument(
        "--document-prefix", default="", help="prefix for document texts"
    )
    parser.add_argument(
        "--embedding-cache",
        default=None,
        help="JSON file caching embedding vectors between runs",
    )


def _embedder_from_args(a: argparse.Namespace) -> Embedder:
    kind = a.embedder or os.environ.get("RAGLAB_EMBEDDER") or "hashing"
    if kind not in EMBEDDER_KINDS:
        raise ValueError(
            f"embedder must be one of {EMBEDDER_KINDS}, got {kind!r} "
            "(check RAGLAB_EMBEDDER)"
        )
    return make_embedder(
        kind,
        model=a.model or os.environ.get("RAGLAB_EMBEDDING_MODEL") or None,
        base_url=a.base_url or os.environ.get("RAGLAB_EMBEDDING_BASE_URL") or None,
        api_key_env=a.api_key_env,
        query_prefix=a.query_prefix,
        document_prefix=a.document_prefix,
        cache_path=a.embedding_cache,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="raglab")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("query")
    q.add_argument("query")
    q.add_argument("--corpus", default="examples/corpus.jsonl")
    q.add_argument("-k", type=int, default=5)
    q.add_argument("--mode", choices=MODES, default="hybrid")
    _add_embedder_args(q)
    e = sub.add_parser("eval")
    e.add_argument("--corpus", default="examples/corpus.jsonl")
    e.add_argument("--queries", default="examples/queries.jsonl")
    e.add_argument("-k", type=int, default=5)
    _add_embedder_args(e)
    a = p.parse_args(argv)
    try:
        embedder = _embedder_from_args(a)
        chunks = chunk_corpus(load(a.corpus))
        retriever = Retriever(chunks, embedder)
        if a.cmd == "query":
            results = retriever.search(a.query, k=a.k, mode=a.mode)
            for res in results:
                print(res["score"], res["chunk"].chunk_id, res["features"])
            print(json.dumps(answer(a.query, results), indent=2))
        else:
            report = {
                "embedder": embedder.identity,
                "results": evaluate(retriever, load(a.queries), k=a.k),
            }
            print(json.dumps(report, indent=2))
    except (OSError, json.JSONDecodeError, KeyError, ValueError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
