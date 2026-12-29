# grounded-rag-lab

Hybrid retrieval and grounded answering: sentence-aware chunking, BM25 and dense retrieval, reciprocal rank fusion, reranking, cited extractive answers with abstention, retrieval evaluation.

The core is standard library only. A real embedding model is one flag away, local or hosted, and the eval reports which embedder produced its numbers.

## Components

- `chunking.py`: sentence packing with overlap, decimal and abbreviation aware splitting, character offsets for citations. Chunk text is the exact source slice, so offsets stay correct under irregular whitespace.
- `embeddings.py`: three embedders behind one interface, documents and queries embedded separately so models that need different prefixes for each can have them. A JSON cache wrapper sits in front of any of them.
- `index.py`: BM25 and cosine dense search over whichever embedder it is given. Titles are concatenated once into the indexed text; there is no title weighting in either retriever, the title boost lives in the reranker.
- `retrieve.py`: reciprocal rank fusion, feature reranking with score breakdown. The reranker is part of the hybrid pipeline only; pure BM25 and dense modes keep their own order so the mode comparison is not confounded.
- `answer.py`: cited extractive answers, sentences ranked by query term overlap, abstention below a coverage threshold. Citation coverage is counted from the answer text, so an uncited sentence lowers it.
- `evaluate.py`: recall@k, MRR, nDCG@k, abstention accuracy and citation coverage per retrieval mode, with k validated and reflected in the metric names.

## Embedders

| Embedder | What it is | Needs |
|---|---|---|
| `hashing` (default) | Signed feature hashing over word unigrams and bigrams. Lexical, not semantic. | Nothing |
| `sentence-transformers` | A local model, default `sentence-transformers/all-MiniLM-L6-v2`. | `pip install 'grounded-rag-lab[embeddings]'` |
| `openai-compatible` | Any `/embeddings` endpoint in the OpenAI shape: OpenAI itself, or a local Ollama, vLLM or LM Studio server. Batched, retries rate limits and server errors, API key read from the environment at request time. | An endpoint, and a key in `OPENAI_API_KEY` for hosted ones |

The hashing embedder is the offline baseline, and it is honest about what it is: a paraphrase that shares no words with the document scores near zero, and "money back guarantee" does not find the refunds document. The paraphrase queries in the eval set keep that limitation visible in the numbers rather than hidden by keyword-matched queries. A real model fixes the ranking; it does not fix the abstention gate, which is still lexical coverage (see Limitations).

Prefixes matter for some models and are explicit flags, never guessed from the model name: e5 models want `--query-prefix "query: "` and `--document-prefix "passage: "`, some bge models want a query instruction. The cache identity includes the prefixes, so changing them cannot silently reuse vectors from the old setup.

The embedding cache (`--embedding-cache file.json`) stores vectors keyed by a hash of the text, documents and queries separately, written atomically. It records which embedder built it and refuses to mix vectors from a different model, endpoint or prefix setup. Re-running the eval against a paid API then costs nothing for texts already seen.

## Usage

```bash
pip install .
raglab eval
raglab query "how long does a refund take"
raglab query "how long does a refund take" --mode bm25 -k 3

# Local model, e5 prefixes, cached vectors
pip install '.[embeddings]'
raglab eval --embedder sentence-transformers --model intfloat/e5-small-v2 \
    --query-prefix "query: " --document-prefix "passage: " \
    --embedding-cache .cache/e5-small.json

# Hosted embeddings
OPENAI_API_KEY=... raglab eval --embedder openai-compatible

# Local server speaking the same shape, no key needed
raglab eval --embedder openai-compatible \
    --base-url http://localhost:11434/v1 --model nomic-embed-text

PYTHONPATH=src python -m raglab eval
python -m pytest -q
ruff check .
```

`RAGLAB_EMBEDDER`, `RAGLAB_EMBEDDING_MODEL` and `RAGLAB_EMBEDDING_BASE_URL` set the same things from the environment; flags win. Invalid modes, non-positive k, and flags that do not apply to the chosen embedder (a `--model` for hashing) are errors, not silent defaults. A missing corpus file exits nonzero.

## Evaluation

The bundled corpus is 28 help-centre style documents producing 54 chunks at the default chunk size, 24 of them multi-chunk, with hard negatives that share vocabulary: refunds against returns against chargebacks, warranty against repairs, passwords against account recovery, invoices against receipts. The query set is 43 labelled queries: 24 direct, 12 paraphrase in user wording rather than document wording, and 7 near-miss unanswerable queries where a related document exists but the answer does not.

Current numbers, `raglab eval` at k=5 with the default hashing embedder:

| Mode | recall@5 | MRR | nDCG@5 | Abstention accuracy | Citation coverage |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.819 | 0.856 | 0.817 | 0.814 | 1.0 |
| Dense (hashing) | 0.847 | 0.829 | 0.809 | 0.744 | 1.0 |
| Hybrid (RRF + rerank) | 0.847 | 0.834 | 0.814 | 0.837 | 1.0 |

Read honestly: hybrid ties dense on recall and has the best abstention accuracy, but BM25 alone has the best MRR and nDCG on this set. Fusion plus the untuned feature reranker does not earn its complexity here yet, and the paraphrase queries are where all three modes lose most, which is expected while the embedder is lexical. Citation coverage is 1.0 because the extractive answerer cites every sentence it emits by construction; the metric exists to catch a future generator that does not, and the tests check it can fail.

These are hashing-baseline numbers. Running the same eval against a real model is the comparison that matters, and the output names the embedder so the two are never confused:

```bash
raglab eval --embedder sentence-transformers --embedding-cache .cache/minilm.json
```

No real-model numbers are quoted here because none were measured for this README. Quoting a model's published benchmark as if it were this eval's result would be exactly the kind of number this repo exists to avoid.

Caveats: the corpus and queries are self-authored and small, relevance labels are one person's judgement, and several queries accept two documents. These numbers are a regression signal for chunking, fusion, reranking and embedder changes, not a benchmark against other systems.

## Limitations

- The default embedder is lexical. Semantic retrieval needs one of the real-model options above, with the dependency or endpoint that implies.
- Answers are extractive sentences, not generated text. That is deliberate: it shows the citation and abstention contract a generator should sit behind.
- Abstention is a lexical coverage threshold on the top result, not a calibrated confidence. A paraphrase a real embedder retrieves correctly can still abstain if it shares few words with the chunk, and near-miss questions with high term overlap still get answered.
- Dense search is a linear scan over chunk vectors. Fine at this scale, wrong at a million chunks; that is what a vector index is for.
- Stemming is a crude suffix stripper, and there is no synonym handling in the lexical components.
