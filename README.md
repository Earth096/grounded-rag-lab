# grounded-rag-lab

Hybrid retrieval and grounded answering: sentence-aware chunking, BM25 and dense retrieval, reciprocal rank fusion, reranking, cited extractive answers with abstention, retrieval evaluation.

## Components

- `chunking.py`: sentence packing, overlap, character offsets for citations
- `index.py`: BM25 with title weighting, hashing embedder behind a model interface
- `retrieve.py`: reciprocal rank fusion, feature reranking with score breakdown
- `answer.py`: cited extractive answers, abstention below coverage threshold
- `evaluate.py`: recall@5, MRR, nDCG@5, abstention accuracy, citation coverage, per retrieval mode

## Usage

```bash
PYTHONPATH=src python -m raglab eval
PYTHONPATH=src python -m raglab query "how long does a refund take"
PYTHONPATH=src python -m pytest -q
```

Standard library only. No external services.
