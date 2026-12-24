import json, sys
sys.path.insert(0, "src")
from raglab.chunking import chunk_document, chunk_corpus
from raglab.retrieve import Retriever, rrf
from raglab.answer import answer, citation_coverage
from raglab.evaluate import evaluate, recall_at_k, mrr, ndcg

def load(p): return [json.loads(l) for l in open(p) if l.strip()]
DOCS = load("examples/corpus.jsonl"); QUERIES = load("examples/queries.jsonl")
R = Retriever(chunk_corpus(DOCS))

def test_chunking_keeps_sentences_whole():
    doc = {"id": "d", "title": "t", "text": "First sentence here. Second sentence follows. Third one ends it."}
    chunks = chunk_document(doc, max_chars=45, overlap_sentences=1)
    assert len(chunks) >= 2
    for c in chunks: assert c.text.endswith(".")
    assert chunks[0].chunk_id == "d#0" and chunks[0].start == 0

def test_hybrid_finds_refund_doc():
    top = R.search("how long does a refund take", k=3)
    assert top[0]["chunk"].doc_id == "refunds"
    assert top[0]["features"]["coverage"] > 0.3

def test_rrf_rewards_agreement():
    a = R.bm25.search("refund policy", 5); b = R.dense.search("refund policy", 5)
    fused = rrf([a, b])
    assert fused[0][0].doc_id == "refunds"

def test_answer_cites_every_sentence():
    ans = answer("how long does a refund take", R.search("how long does a refund take"))
    assert not ans["abstained"] and ans["citations"]
    assert citation_coverage(ans) == 1.0

def test_abstains_on_unanswerable():
    q = "what is the weather in London tomorrow"
    assert answer(q, R.search(q))["abstained"]

def test_metrics():
    assert recall_at_k(["a", "b"], ["b"], 2) == 1.0
    assert mrr(["a", "b"], ["b"]) == 0.5
    assert ndcg(["b", "a"], ["b"]) == 1.0

def test_eval_hybrid_beats_or_matches_bm25():
    rep = evaluate(R, QUERIES)
    assert rep["hybrid"]["recall@5"] >= rep["bm25"]["recall@5"]
    assert rep["hybrid"]["citation_coverage"] == 1.0
    print(rep)
