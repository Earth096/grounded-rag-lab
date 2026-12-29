import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raglab.answer import answer, citation_coverage  # noqa: E402
from raglab.chunking import chunk_corpus, chunk_document, split_sentences  # noqa: E402
from raglab.cli import main  # noqa: E402
from raglab.evaluate import evaluate, mrr, ndcg, recall_at_k  # noqa: E402
from raglab.index import BM25, Dense, embed, tokens  # noqa: E402
from raglab.retrieve import Retriever, rrf  # noqa: E402


def load(p):
    return [json.loads(line) for line in open(p) if line.strip()]


DOCS = load(ROOT / "examples" / "corpus.jsonl")
QUERIES = load(ROOT / "examples" / "queries.jsonl")
CHUNKS = chunk_corpus(DOCS)
R = Retriever(CHUNKS)


def test_chunking_keeps_sentences_whole():
    doc = {
        "id": "d",
        "title": "t",
        "text": "First sentence here. Second sentence follows. Third one ends it.",
    }
    chunks = chunk_document(doc, max_chars=45, overlap_sentences=1)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.text.endswith(".")
    assert chunks[0].chunk_id == "d#0" and chunks[0].start == 0


def test_corpus_documents_actually_chunk():
    # The eval corpus must exercise chunking, not one chunk per doc.
    per_doc = {}
    for c in CHUNKS:
        per_doc[c.doc_id] = per_doc.get(c.doc_id, 0) + 1
    assert len(DOCS) == 28 and len(CHUNKS) > len(DOCS)
    assert sum(1 for v in per_doc.values() if v > 1) >= 20


def test_splitter_is_decimal_and_abbreviation_aware():
    text = "Standard delivery costs 4.99. Express is e.g. next day. Done."
    sents = [s for s, _, _ in split_sentences(text)]
    assert sents == [
        "Standard delivery costs 4.99.",
        "Express is e.g. next day.",
        "Done.",
    ]


def test_sentence_offsets_exact_under_irregular_whitespace():
    text = "First  sentence here.\n\n   Second   sentence follows."
    for sent, start, end in split_sentences(text):
        assert text[start:end] == sent


def test_chunk_text_is_exact_source_slice():
    doc = {
        "id": "d",
        "title": "t",
        "text": "Alpha  beta gamma.\n\nDelta   epsilon zeta. Eta theta iota.",
    }
    for c in chunk_document(doc, max_chars=30, overlap_sentences=1):
        assert doc["text"][c.start : c.end] == c.text


def test_citation_offset_points_at_sentence_in_source():
    docs = {d["id"]: d for d in DOCS}
    ans = answer("how long does a refund take", R.search("how long does a refund take"))
    assert not ans["abstained"]
    for cite in ans["citations"]:
        source = docs[cite["doc_id"]]["text"]
        offset = cite["offset"]
        assert source[offset : offset + len(cite["sentence"])] == cite["sentence"]


def test_bm25_ranks_exact_terms_and_validates_k():
    bm25 = BM25(CHUNKS)
    top = bm25.search("prepaid label returns", k=3)
    assert top and top[0][0].doc_id == "returns"
    assert bm25.search("zzzqqq nonexistentterm", k=3) == []
    with pytest.raises(ValueError):
        bm25.search("refund", k=0)
    with pytest.raises(ValueError):
        bm25.search("refund", k=-1)


def test_dense_embedder_is_lexical_not_semantic():
    dense = Dense(CHUNKS)
    top = dense.search("refund payment method", k=3)
    assert top and top[0][0].doc_id == "refunds"
    # No shared words means no signal: the hashing embedder cannot
    # bridge paraphrase the way a real embedding model would.
    vec_a, vec_b = embed("money back guarantee"), embed("refunds are issued")
    assert abs(sum(a * b for a, b in zip(vec_a, vec_b, strict=True))) < 0.2
    with pytest.raises(ValueError):
        dense.search("refund", k=0)


def test_hybrid_finds_refund_doc():
    top = R.search("how long does a refund take", k=3)
    assert top[0]["chunk"].doc_id == "refunds"
    assert top[0]["features"]["coverage"] > 0.3


def test_rrf_rewards_agreement():
    a = R.bm25.search("refund policy", 5)
    b = R.dense.search("refund policy", 5)
    fused = rrf([a, b])
    assert fused[0][0].doc_id == "refunds"


def test_invalid_mode_and_k_raise():
    with pytest.raises(ValueError):
        R.search("refund", mode="semantic")
    with pytest.raises(ValueError):
        R.search("refund", k=-1)
    with pytest.raises(ValueError):
        R.search("refund", k=0)
    with pytest.raises(ValueError):
        evaluate(R, QUERIES, k=0)


def test_pure_modes_are_not_reranked():
    # Pure mode order must be the retriever's own order, so the mode
    # comparison is not confounded by the hybrid reranker.
    raw = [c.chunk_id for c, _ in R.bm25.search("refund policy", 5)]
    pure = [r["chunk"].chunk_id for r in R.search("refund policy", k=5, mode="bm25")]
    assert pure == raw


def test_answer_cites_every_sentence():
    ans = answer("how long does a refund take", R.search("how long does a refund take"))
    assert not ans["abstained"] and ans["citations"]
    assert citation_coverage(ans) == 1.0


def test_citation_coverage_can_fail():
    # Uncited sentence in the answer text lowers coverage; the metric
    # is counted from the text, not from citations over citations.
    ans = {
        "answer": "Refunds take five days [refunds#0]. Delivery is always free.",
        "abstained": False,
        "citations": [
            {
                "chunk_id": "refunds#0",
                "doc_id": "refunds",
                "offset": 0,
                "sentence": "Refunds take five days.",
            }
        ],
    }
    assert citation_coverage(ans) == 0.5
    ans["citations"] = []
    assert citation_coverage(ans) == 0.0
    assert (
        citation_coverage({"answer": None, "abstained": True, "citations": []}) == 0.0
    )


def test_answer_sentences_ranked_by_overlap():
    results = R.search("refund original payment method five working days", k=5)
    ans = answer("refund original payment method five working days", results)
    assert not ans["abstained"]
    q = set(tokens("refund original payment method five working days"))
    overlaps = [len(q & set(tokens(c["sentence"]))) for c in ans["citations"]]
    assert overlaps == sorted(overlaps, reverse=True)
    assert overlaps[0] >= 4


def test_abstains_on_unanswerable():
    q = "what is the weather in London tomorrow"
    assert answer(q, R.search(q))["abstained"]


def test_metrics():
    assert recall_at_k(["a", "b"], ["b"], 2) == 1.0
    assert mrr(["a", "b"], ["b"]) == 0.5
    assert ndcg(["b", "a"], ["b"]) == 1.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], 0)


def test_eval_labels_match_k_and_numbers_are_not_perfect():
    rep = evaluate(R, QUERIES, k=3)
    assert "recall@3" in rep["hybrid"] and "ndcg@3" in rep["hybrid"]
    rep5 = evaluate(R, QUERIES)
    # Harder corpus, paraphrase and near-miss queries: a saturated
    # 1.0 across modes would mean the eval proves nothing.
    assert rep5["hybrid"]["recall@5"] < 1.0
    assert rep5["hybrid"]["abstention_accuracy"] < 1.0
    assert rep5["hybrid"]["citation_coverage"] == 1.0
    print(rep5)


def test_cli_eval_and_query(capsys):
    corpus = str(ROOT / "examples" / "corpus.jsonl")
    queries = str(ROOT / "examples" / "queries.jsonl")
    assert main(["eval", "--corpus", corpus, "--queries", queries]) == 0
    out = json.loads(capsys.readouterr().out)
    # The report names its embedder: numbers from different models
    # are not comparable without that label.
    assert out["embedder"] == "hashing:dims=512"
    assert set(out["results"]) == {"bm25", "dense", "hybrid"}
    assert main(["query", "how long does a refund take", "--corpus", corpus]) == 0
    assert "refunds" in capsys.readouterr().out


def test_cli_missing_corpus_exits_nonzero(capsys):
    assert main(["eval", "--corpus", "/nonexistent/corpus.jsonl"]) == 2
    assert "error" in capsys.readouterr().err
    assert main(["query", "refund", "-k", "0"]) == 2
