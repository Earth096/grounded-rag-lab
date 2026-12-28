# grounded-rag-lab

Hybrid retrieval and grounded answering: sentence-aware chunking, BM25 and dense retrieval, reciprocal rank fusion, reranking, cited extractive answers with abstention, retrieval evaluation.

Standard library only. No external services.

## Components

- `chunking.py`: sentence packing with overlap, decimal and abbreviation aware splitting, character offsets for citations. Chunk text is the exact source slice, so offsets stay correct under irregular whitespace.
- `index.py`: BM25 and a hashing embedder behind a model interface. Titles are concatenated once into the indexed text; there is no title weighting in either retriever, the title boost lives in the reranker.
- `retrieve.py`: reciprocal rank fusion, feature reranking with score breakdown. The reranker is part of the hybrid pipeline only; pure BM25 and dense modes keep their own order so the mode comparison is not confounded.
- `answer.py`: cited extractive answers, sentences ranked by query term overlap, abstention below a coverage threshold. Citation coverage is counted from the answer text, so an uncited sentence lowers it.
- `evaluate.py`: recall@k, MRR, nDCG@k, abstention accuracy and citation coverage per retrieval mode, with k validated and reflected in the metric names.

## The embedder is lexical, not semantic

The dense retriever uses signed feature hashing over word unigrams and bigrams. It has the interface of an embedding model, text in and an L2-normalised vector out, but none of the semantics: a paraphrase that shares no words with the document scores near zero. "Money back guarantee" does not find the refunds document. Swapping `embed()` for a real model call changes nothing downstream, and the paraphrase queries in the eval set are there to keep that limitation visible in the numbers rather than hidden by keyword-matched queries.

## Usage

```bash
pip install .
raglab eval
raglab query "how long does a refund take"
raglab query "how long does a refund take" --mode bm25 -k 3
PYTHONPATH=src python -m raglab eval
python -m pytest -q
ruff check .
```

Invalid modes and non-positive k are errors, not silent defaults. A missing corpus file exits nonzero.

## Evaluation

The bundled corpus is 28 help-centre style documents producing 54 chunks at the default chunk size, 24 of them multi-chunk, with hard negatives that share vocabulary: refunds against returns against chargebacks, warranty against repairs, passwords against account recovery, invoices against receipts. The query set is 43 labelled queries: 24 direct, 12 paraphrase in user wording rather than document wording, and 7 near-miss unanswerable queries where a related document exists but the answer does not.

Current numbers, `raglab eval` at k=5:

| Mode | recall@5 | MRR | nDCG@5 | Abstention accuracy | Citation coverage |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.819 | 0.856 | 0.817 | 0.814 | 1.0 |
| Dense (hashing) | 0.847 | 0.829 | 0.809 | 0.744 | 1.0 |
| Hybrid (RRF + rerank) | 0.847 | 0.834 | 0.814 | 0.837 | 1.0 |

Read honestly: hybrid ties dense on recall and has the best abstention accuracy, but BM25 alone has the best MRR and nDCG on this set. Fusion plus the untuned feature reranker does not earn its complexity here yet, and the paraphrase queries are where all three modes lose most, which is expected while the embedder is lexical. Citation coverage is 1.0 because the extractive answerer cites every sentence it emits by construction; the metric exists to catch a future generator that does not, and the tests check it can fail.

Caveats: the corpus and queries are self-authored and small, relevance labels are one person's judgement, and several queries accept two documents. These numbers are a regression signal for chunking, fusion and reranking changes, not a benchmark against other systems.

## Limitations

- No semantic retrieval until `embed()` is replaced with a real embedding model.
- Answers are extractive sentences, not generated text. That is deliberate: it shows the citation and abstention contract a generator should sit behind.
- Abstention is a coverage threshold on the top result, not a calibrated confidence. Near-miss questions with high term overlap still get answered.
- Stemming is a crude suffix stripper, and there is no synonym handling.
