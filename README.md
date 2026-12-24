# grounded-rag-lab

Hybrid retrieval RAG built from scratch, stdlib only: sentence-aware chunking, BM25 plus dense vectors fused with reciprocal rank fusion, a feature reranker, extractive answers that cite every sentence or abstain, and retrieval evals (recall@k, MRR, nDCG, abstention accuracy) so changes are measured instead of vibes.

Synthetic support-docs corpus included. No external services, no API keys.

## Why

Most RAG demos are a vector database call and a hope. The parts that decide whether it works in production are chunking that does not cut sentences in half, hybrid search because exact terms and paraphrase fail in opposite directions, reranking you can debug, and an answer layer that abstains instead of hallucinating when retrieval is weak. This repo implements each of those plainly enough to read in one sitting.

## How it works

- `chunking.py`: packs whole sentences to a char budget, overlap sentences carry boundary context, char offsets kept for citations
- `index.py`: BM25 with title weighting, and a signed hashing embedder behind the same interface a real embedding model would use
- `retrieve.py`: reciprocal rank fusion of both rankings, then reranking on phrase match, term coverage and title match, with the feature breakdown returned per result
- `answer.py`: extractive grounded answers, every sentence cited to chunk and offset, explicit abstention below a coverage threshold
- `evaluate.py`: recall@5, MRR, nDCG@5, abstention accuracy and citation coverage, reported per mode so hybrid has to earn its complexity

## Run it

```bash
PYTHONPATH=src python -m raglab eval
PYTHONPATH=src python -m raglab query "how long does a refund take"
PYTHONPATH=src python -m pytest -q
```

## Tradeoffs

Hashing embeddings capture word overlap, not real semantics. That is the honest limit of stdlib only, and the interface is the point: swap `embed()` for a model call and fusion, reranking, grounding and evals are unchanged. Extractive answers read worse than generated ones and never invent facts. In regulated settings that trade is usually correct, and a generator can rewrite cited sentences behind the same citation check.

## Limits

In-memory index, ten synthetic documents, no persistence, no query rewriting, no metadata filtering yet. Next steps are a real embedding adapter, hard-negative mining for the reranker, and chunk-size sweeps against the eval set.

Eval numbers on the included ten-document corpus are perfect, which says more about the corpus size than the retriever. The harness is the deliverable; point it at a bigger labelled set before trusting any of it.
