import io
import json
import math
import sys
import types
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raglab.chunking import Chunk  # noqa: E402
from raglab.cli import main  # noqa: E402
from raglab.embeddings import (  # noqa: E402
    CachedEmbedder,
    EmbeddingError,
    HashingEmbedder,
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
    make_embedder,
    normalise,
)
from raglab.index import Dense  # noqa: E402


def chunk(doc_id, text, title=""):
    return Chunk(f"{doc_id}#0", doc_id, title, text, 0, len(text))


# -- hashing baseline and vector validation -------------------------------


def test_hashing_embedder_is_unit_norm_and_deterministic():
    emb = HashingEmbedder(dims=64)
    vec = emb.embed_query("refund policy")
    assert vec == emb.embed_documents(["refund policy"])[0]
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0)
    assert emb.identity == "hashing:dims=64"
    assert emb.embed_query("the and of") == [0.0] * 64  # no usable tokens
    with pytest.raises(ValueError):
        HashingEmbedder(dims=0)
    with pytest.raises(ValueError):
        HashingEmbedder(dims=True)


def test_normalise_rejects_garbage():
    assert normalise([3, 4]) == [0.6, 0.8]
    for bad in ([], [0.0, 0.0], [float("nan")], [float("inf")], [True], ["1"]):
        with pytest.raises(EmbeddingError):
            normalise(bad)
    assert normalise([0.0, 0.0], allow_zero=True) == [0.0, 0.0]


# -- Dense over a supplied embedder ---------------------------------------


class KeywordEmbedder:
    """Tiny semantic stand-in: synonyms share an axis, so a paraphrase
    with no shared words still retrieves. Proves Dense really uses
    the embedder it is given, documents batched, query separate."""

    identity = "keyword-test"

    def __init__(self):
        self.doc_calls = []
        self.query_calls = []

    def _vec(self, text):
        text = text.lower()
        return [
            1.0 if any(w in text for w in ("refund", "money back")) else 0.0,
            1.0 if any(w in text for w in ("delivery", "shipping")) else 0.0,
        ]

    def embed_documents(self, texts):
        self.doc_calls.append(list(texts))
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        return self._vec(text)


def test_dense_uses_supplied_embedder_and_bridges_paraphrase():
    emb = KeywordEmbedder()
    dense = Dense(
        [chunk("refunds", "Refunds are issued to the original card."),
         chunk("shipping", "Delivery takes three days.")],
        emb,
    )
    assert len(emb.doc_calls) == 1 and len(emb.doc_calls[0]) == 2
    top = dense.search("money back guarantee", k=2)
    assert top[0][0].doc_id == "refunds"
    assert emb.query_calls == ["money back guarantee"]


def test_dense_validates_embedder_output():
    chunks = [chunk("a", "alpha"), chunk("b", "beta")]

    class WrongCount(KeywordEmbedder):
        def embed_documents(self, texts):
            return [[1.0, 0.0]]

    class MixedDims(KeywordEmbedder):
        def embed_documents(self, texts):
            return [[1.0, 0.0], [1.0]]

    class QueryDimsDrift(KeywordEmbedder):
        def embed_query(self, text):
            return [1.0, 0.0, 0.0]

    with pytest.raises(EmbeddingError):
        Dense(chunks, WrongCount())
    with pytest.raises(EmbeddingError):
        Dense(chunks, MixedDims())
    with pytest.raises(EmbeddingError):
        Dense(chunks, QueryDimsDrift()).search("refund")


def test_dense_empty_corpus_never_calls_embedder():
    emb = KeywordEmbedder()
    assert Dense([], emb).search("anything") == []
    assert emb.doc_calls == [] and emb.query_calls == []


def test_dense_zero_query_returns_nothing():
    dense = Dense([chunk("a", "alpha")], KeywordEmbedder())
    assert dense.search("unrelated words here") == []


# -- sentence-transformers adapter ----------------------------------------


def fake_sentence_transformers(monkeypatch, seen):
    class FakeModel:
        def __init__(self, name, **kwargs):
            seen["name"] = name
            seen["kwargs"] = kwargs

        def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
            seen["texts"] = texts
            seen["batch_size"] = batch_size
            seen["normalize"] = normalize_embeddings
            return [[3.0, 4.0] for _ in texts]

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_sentence_transformer_prefixes_and_normalisation(monkeypatch):
    seen = {}
    fake_sentence_transformers(monkeypatch, seen)
    emb = SentenceTransformerEmbedder(
        "intfloat/e5-small-v2",
        query_prefix="query: ",
        document_prefix="passage: ",
        batch_size=8,
    )
    assert emb.embed_documents(["hello"]) == [[0.6, 0.8]]
    assert seen["texts"] == ["passage: hello"]
    assert seen["batch_size"] == 8 and seen["normalize"] is True
    emb.embed_query("hello")
    assert seen["texts"] == ["query: hello"]
    assert "e5-small-v2" in emb.identity and "query: " in emb.identity


def test_sentence_transformer_missing_dependency_is_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    emb = SentenceTransformerEmbedder("some/model")
    with pytest.raises(EmbeddingError, match=r"grounded-rag-lab\[embeddings\]"):
        emb.embed_query("hello")


def test_sentence_transformer_load_failure_is_wrapped(monkeypatch):
    module = types.ModuleType("sentence_transformers")

    def boom(name, **kwargs):
        raise OSError("no such model")

    module.SentenceTransformer = boom
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    with pytest.raises(EmbeddingError, match="could not load"):
        SentenceTransformerEmbedder("nope/nope").embed_query("hello")


# -- OpenAI-compatible adapter --------------------------------------------


class FakeResponse:
    def __init__(self, body):
        self._body = body if isinstance(body, bytes) else json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def http_error(code, body=b"error detail", retry_after=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError(
        "https://example.test/v1/embeddings", code, "err", headers, io.BytesIO(body)
    )


def test_openai_adapter_batches_prefixes_and_sorts_by_index(monkeypatch):
    monkeypatch.setenv("TEST_EMBED_KEY", "sk-test-not-real")
    requests = []

    def opener(request, timeout):
        payload = json.loads(request.data)
        requests.append((request, payload, timeout))
        rows = [
            {"index": i, "embedding": [float(i + 1), 0.0]}
            for i in range(len(payload["input"]))
        ]
        return FakeResponse({"data": list(reversed(rows))})

    emb = OpenAICompatibleEmbedder(
        "some-model",
        base_url="https://example.test/v1/",
        api_key_env="TEST_EMBED_KEY",
        query_prefix="query: ",
        document_prefix="passage: ",
        dimensions=2,
        batch_size=2,
        opener=opener,
    )
    vectors = emb.embed_documents(["a", "b", "c"])
    assert vectors == [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    assert len(requests) == 2  # batch of 2, then 1
    first_request, first_payload, _ = requests[0]
    assert first_request.full_url == "https://example.test/v1/embeddings"
    assert first_request.headers["Authorization"] == "Bearer sk-test-not-real"
    assert first_payload["input"] == ["passage: a", "passage: b"]
    assert first_payload["dimensions"] == 2
    emb.embed_query("hello")
    assert requests[-1][1]["input"] == ["query: hello"]


def test_openai_adapter_without_key_sends_no_auth_header(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = {}

    def opener(request, timeout):
        seen["headers"] = request.headers
        return FakeResponse({"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    emb = OpenAICompatibleEmbedder(
        "nomic-embed-text", base_url="http://localhost:11434/v1", opener=opener
    )
    assert emb.embed_query("hello") == [1.0, 0.0]
    assert "Authorization" not in seen["headers"]


def test_openai_adapter_retries_rate_limit_then_succeeds():
    attempts = []
    sleeps = []

    def opener(request, timeout):
        attempts.append(1)
        if len(attempts) == 1:
            raise http_error(429, retry_after=3)
        return FakeResponse({"data": [{"index": 0, "embedding": [0.0, 2.0]}]})

    emb = OpenAICompatibleEmbedder(opener=opener, sleep=sleeps.append)
    assert emb.embed_query("hello") == [0.0, 1.0]
    assert len(attempts) == 2 and sleeps == [3.0]


def test_openai_adapter_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    attempts = []

    def opener(request, timeout):
        attempts.append(1)
        raise http_error(401, b"invalid api key")

    emb = OpenAICompatibleEmbedder(opener=opener, sleep=lambda s: None)
    with pytest.raises(EmbeddingError) as excinfo:
        emb.embed_query("hello")
    assert len(attempts) == 1
    assert "401" in str(excinfo.value) and "invalid api key" in str(excinfo.value)
    assert "sk-secret-value" not in str(excinfo.value)


def test_openai_adapter_gives_up_after_retries_on_connection_error():
    attempts = []

    def opener(request, timeout):
        attempts.append(1)
        raise urllib.error.URLError("connection refused")

    emb = OpenAICompatibleEmbedder(
        opener=opener, max_retries=2, sleep=lambda s: None
    )
    with pytest.raises(EmbeddingError, match="could not reach"):
        emb.embed_query("hello")
    assert len(attempts) == 3


@pytest.mark.parametrize(
    "body",
    [
        {"data": []},  # wrong count
        {"data": [{"index": 1, "embedding": [1.0]}]},  # index out of range
        {"data": [{"index": 0, "embedding": "nope"}]},
        {"data": [{"index": 0, "embedding": [True, 0.0]}]},
        {"data": [{"index": 0, "embedding": [0.0, 0.0]}]},
        {"nope": True},
    ],
)
def test_openai_adapter_rejects_malformed_responses(body):
    emb = OpenAICompatibleEmbedder(
        opener=lambda request, timeout: FakeResponse(body)
    )
    with pytest.raises(EmbeddingError):
        emb.embed_query("hello")


def test_openai_adapter_rejects_invalid_json_and_bad_config():
    emb = OpenAICompatibleEmbedder(
        opener=lambda request, timeout: FakeResponse(b"not json")
    )
    with pytest.raises(EmbeddingError, match="invalid JSON"):
        emb.embed_query("hello")
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(base_url="ftp://example.test")
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(model="  ")


# -- cache -----------------------------------------------------------------


class CountingEmbedder:
    def __init__(self, identity="counting-v1"):
        self.identity = identity
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(("document", list(texts)))
        return [[1.0, float(len(t))] for t in texts]

    def embed_query(self, text):
        self.calls.append(("query", text))
        return [0.0, 1.0]


def test_cache_hits_across_instances_and_separates_query_from_document(tmp_path):
    path = tmp_path / "cache.json"
    inner = CountingEmbedder()
    cached = CachedEmbedder(inner, path)
    first = cached.embed_documents(["alpha", "alpha", "beta"])
    assert inner.calls == [("document", ["alpha", "beta"])]  # deduped
    assert first[0] == first[1]
    cached.embed_query("alpha")
    assert inner.calls[-1] == ("query", "alpha")  # not served from document entry

    inner2 = CountingEmbedder()
    again = CachedEmbedder(inner2, path)
    assert again.embed_documents(["alpha", "beta"]) == [first[0], first[2]]
    assert again.embed_query("alpha") == [0.0, 1.0]
    assert inner2.calls == []
    assert "alpha" not in path.read_text()  # hashes only, no stored text
    assert not list(tmp_path.glob("*.tmp"))


def test_cache_refuses_a_different_embedder(tmp_path):
    path = tmp_path / "cache.json"
    CachedEmbedder(CountingEmbedder("model-a"), path).embed_query("hello")
    with pytest.raises(EmbeddingError, match="mixing embedding spaces"):
        CachedEmbedder(CountingEmbedder("model-b"), path)


def test_cache_rejects_corrupt_file(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text("{not json")
    with pytest.raises(EmbeddingError, match="could not read"):
        CachedEmbedder(CountingEmbedder(), path)


# -- factory and CLI -------------------------------------------------------


def test_make_embedder_validates_combinations(tmp_path):
    assert isinstance(make_embedder("hashing"), HashingEmbedder)
    assert isinstance(
        make_embedder("sentence-transformers", model="m"), SentenceTransformerEmbedder
    )
    cached = make_embedder("hashing", cache_path=tmp_path / "c.json")
    assert isinstance(cached, CachedEmbedder)
    with pytest.raises(ValueError):
        make_embedder("hashing", model="some-model")
    with pytest.raises(ValueError):
        make_embedder("hashing", query_prefix="query: ")
    with pytest.raises(ValueError):
        make_embedder("sentence-transformers", base_url="http://localhost:11434/v1")
    with pytest.raises(ValueError):
        make_embedder("voyage")


def test_cli_rejects_model_for_hashing_and_bad_env_embedder(monkeypatch, capsys):
    corpus = str(ROOT / "examples" / "corpus.jsonl")
    assert main(["eval", "--corpus", corpus, "--model", "some-model"]) == 2
    assert "error" in capsys.readouterr().err
    monkeypatch.setenv("RAGLAB_EMBEDDER", "voyage")
    assert main(["eval", "--corpus", corpus]) == 2
    assert "RAGLAB_EMBEDDER" in capsys.readouterr().err


def test_cli_embedding_cache_round_trip(tmp_path, capsys):
    corpus = str(ROOT / "examples" / "corpus.jsonl")
    queries = str(ROOT / "examples" / "queries.jsonl")
    cache = str(tmp_path / "embeddings.json")
    args = ["eval", "--corpus", corpus, "--queries", queries,
            "--embedding-cache", cache]
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["embedder"] == "hashing:dims=512"
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == first


def test_cli_against_a_real_local_embeddings_server(capsys):
    """End to end over HTTP, not a fake opener: a local server speaking
    the OpenAI shape, driven through the CLI exactly as a user would
    point it at Ollama or vLLM. The server is a keyword stub, so this
    proves wiring, batching and parsing, not model quality."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen_models = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen_models.append(payload["model"])
            data = []
            for i, text in enumerate(payload["input"]):
                lowered = text.lower()
                data.append(
                    {
                        "index": i,
                        "embedding": [
                            1.0
                            if "refund" in lowered or "money back" in lowered
                            else 0.0,
                            1.0 if "delivery" in lowered else 0.0,
                            0.1,
                        ],
                    }
                )
            body = json.dumps({"data": data}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        corpus = str(ROOT / "examples" / "corpus.jsonl")
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        code = main(
            [
                "query", "money back guarantee",
                "--corpus", corpus, "--mode", "dense", "-k", "1",
                "--embedder", "openai-compatible",
                "--base-url", base_url, "--model", "stub-embed",
            ]
        )
        assert code == 0
        assert "refunds#" in capsys.readouterr().out
        assert seen_models and set(seen_models) == {"stub-embed"}
    finally:
        server.shutdown()
        thread.join(timeout=5)
