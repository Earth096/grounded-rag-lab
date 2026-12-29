"""Embedding models behind one interface.

Three embedders, same contract: texts in, L2-normalised vectors out,
documents and queries embedded separately so models that need
different prefixes for each (e5 wants "query: " and "passage: ",
some bge models want a query instruction) can have them.

- HashingEmbedder: signed feature hashing over word unigrams and
  bigrams. Lexical, not semantic. It is the offline baseline the
  bundled eval numbers were measured with, and it keeps the test
  suite free of model downloads and API keys.
- SentenceTransformerEmbedder: a local model via the optional
  sentence-transformers dependency, imported lazily so the core
  package stays standard library only.
- OpenAICompatibleEmbedder: any /embeddings endpoint speaking the
  OpenAI shape, which covers OpenAI itself and local servers such
  as Ollama, vLLM and LM Studio. Standard library HTTP, batched,
  with retries on rate limits and server errors.

CachedEmbedder wraps any of them with a JSON file cache keyed by a
hash of the text, so re-running the eval does not re-embed the
corpus or re-bill an API. The cache records which embedder produced
it and refuses to mix vectors from a different model, endpoint or
prefix setup: silently mixing embedding spaces is worse than an
error.
"""

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .text import tokens


class EmbeddingError(RuntimeError):
    """An embedder could not produce usable vectors."""


@runtime_checkable
class Embedder(Protocol):
    """What Dense needs from an embedding model.

    `identity` must change whenever the vectors would: model,
    endpoint, prefixes, dimensions. The cache keys on it.
    """

    @property
    def identity(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def normalise(vec: Iterable[float], *, allow_zero: bool = False) -> list[float]:
    """Validate a vector and scale it to unit length.

    Booleans, non-numbers, NaN and infinity are rejected: a provider
    returning those has a bug, and cosine over them is meaningless.
    A zero vector is rejected unless allow_zero, which the hashing
    embedder needs for text with no usable tokens.
    """
    out: list[float] = []
    for value in vec:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingError(f"embedding value is not a number: {value!r}")
        number = float(value)
        if not math.isfinite(number):
            raise EmbeddingError(f"embedding value is not finite: {value!r}")
        out.append(number)
    if not out:
        raise EmbeddingError("embedding vector is empty")
    norm = math.sqrt(sum(v * v for v in out))
    if norm == 0.0:
        if allow_zero:
            return out
        raise EmbeddingError("embedding vector is all zeros")
    return [v / norm for v in out]


def _check_batch(
    vectors: list[list[float]], expected: int, *, allow_zero: bool = False
) -> list[list[float]]:
    if len(vectors) != expected:
        raise EmbeddingError(
            f"embedder returned {len(vectors)} vectors for {expected} texts"
        )
    checked = [normalise(v, allow_zero=allow_zero) for v in vectors]
    dims = {len(v) for v in checked}
    if len(dims) > 1:
        raise EmbeddingError(f"embedder returned mixed dimensions: {sorted(dims)}")
    return checked


def _batches(texts: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for i in range(0, len(texts), size):
        yield texts[i : i + size]


class HashingEmbedder:
    """Signed feature hashing. Lexical only, see module docstring."""

    def __init__(self, dims: int = 512):
        if isinstance(dims, bool) or not isinstance(dims, int) or dims < 1:
            raise ValueError(f"dims must be a positive integer, got {dims!r}")
        self.dims = dims

    @property
    def identity(self) -> str:
        return f"hashing:dims={self.dims}"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        toks = tokens(text)
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:], strict=False)]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            vec[h % self.dims] += 1.0 if (h >> 8) % 2 else -1.0
        return normalise(vec, allow_zero=True)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class SentenceTransformerEmbedder:
    """Local embedding model through sentence-transformers.

    The import and the model load happen on first use, not at
    construction, so building a Retriever stays cheap and the error
    for a missing dependency names the install command.
    """

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        batch_size: int = 32,
        device: str | None = None,
    ):
        if not model.strip():
            raise ValueError("model must not be empty")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model = model
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size
        self.device = device
        self._loaded: Any = None

    @property
    def identity(self) -> str:
        return (
            f"sentence-transformers:{self.model}"
            f":query_prefix={self.query_prefix!r}"
            f":document_prefix={self.document_prefix!r}"
        )

    def _load(self) -> Any:
        if self._loaded is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError(
                    "sentence-transformers is not installed; "
                    "install it with: pip install 'grounded-rag-lab[embeddings]'"
                ) from exc
            kwargs: dict[str, Any] = {}
            if self.device:
                kwargs["device"] = self.device
            try:
                self._loaded = SentenceTransformer(self.model, **kwargs)
            except Exception as exc:  # model download or load failure
                raise EmbeddingError(
                    f"could not load embedding model {self.model!r}: {exc}"
                ) from exc
        return self._loaded

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        try:
            encoded = model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"embedding model failed: {exc}") from exc
        # numpy arrays and plain lists both iterate row by row.
        return _check_batch([list(row) for row in encoded], len(texts))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]


_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class OpenAICompatibleEmbedder:
    """Embeddings from an OpenAI-shaped /embeddings endpoint.

    Works against OpenAI and local servers (Ollama, vLLM, LM Studio)
    that expose the same shape. The API key comes from the
    environment variable named by api_key_env, read at request time
    and never stored on the object or written anywhere. Local
    servers that need no key simply get no Authorization header.

    Retries cover rate limits, server errors and connection
    failures, with exponential backoff and Retry-After honoured up
    to a cap. Other 4xx responses fail immediately: retrying a bad
    model name or a bad key only wastes time.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        query_prefix: str = "",
        document_prefix: str = "",
        dimensions: int | None = None,
        batch_size: int = 64,
        timeout: float = 30.0,
        max_retries: int = 2,
        opener: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not model.strip():
            raise ValueError("model must not be empty")
        if not base_url.startswith(("https://", "http://")):
            raise ValueError(
                f"base_url must start with http:// or https://: {base_url!r}"
            )
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")
        if dimensions is not None and dimensions < 1:
            raise ValueError("dimensions must be at least 1")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.timeout = timeout
        self.max_retries = max_retries
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep

    @property
    def identity(self) -> str:
        return (
            f"openai-compatible:{self.model}@{self.base_url}"
            f":dimensions={self.dimensions}"
            f":query_prefix={self.query_prefix!r}"
            f":document_prefix={self.document_prefix!r}"
        )

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/embeddings"):
            return self.base_url
        return self.base_url + "/embeddings"

    def _request_once(self, texts: Sequence[str]) -> Any:
        payload: dict[str, Any] = {
            "model": self.model,
            "input": list(texts),
            "encoding_format": "float",
        }
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        with self._opener(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode())

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        attempt = 0
        while True:
            try:
                body = self._request_once(texts)
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:500].strip()
                if exc.code not in _RETRYABLE_STATUS or attempt >= self.max_retries:
                    raise EmbeddingError(
                        f"embedding endpoint returned HTTP {exc.code}: {detail}"
                    ) from exc
                wait = _retry_after(exc) or 0.5 * 2**attempt
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt >= self.max_retries:
                    raise EmbeddingError(
                        f"could not reach embedding endpoint {self.endpoint}: {exc}"
                    ) from exc
                wait = 0.5 * 2**attempt
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise EmbeddingError(
                    f"embedding endpoint returned invalid JSON: {exc}"
                ) from exc
            self._sleep(min(wait, 30.0))
            attempt += 1
        return _parse_openai_response(body, len(texts))

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in _batches(texts, self.batch_size):
            out.extend(self._embed_batch(batch))
        return _check_batch(out, len(texts)) if texts else []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    raw = exc.headers.get("Retry-After") if exc.headers else None
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None  # HTTP-date form; fall back to backoff


def _parse_openai_response(body: Any, expected: int) -> list[list[float]]:
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        raise EmbeddingError("embedding response has no data list")
    rows = body["data"]
    if len(rows) != expected:
        raise EmbeddingError(
            f"embedding endpoint returned {len(rows)} vectors for {expected} texts"
        )
    by_index: dict[int, Any] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("index"), int):
            raise EmbeddingError("embedding response row has no integer index")
        if row["index"] in by_index:
            raise EmbeddingError(f"duplicate embedding index {row['index']}")
        by_index[row["index"]] = row.get("embedding")
    if sorted(by_index) != list(range(expected)):
        raise EmbeddingError(
            f"embedding indices {sorted(by_index)} do not cover 0..{expected - 1}"
        )
    vectors = []
    for i in range(expected):
        embedding = by_index[i]
        if not isinstance(embedding, list):
            raise EmbeddingError(f"embedding {i} is not a list of numbers")
        vectors.append(embedding)
    return _check_batch(vectors, expected)


class CachedEmbedder:
    """JSON file cache in front of another embedder.

    Keys are SHA-256 hashes of the text plus whether it was embedded
    as a document or a query, because prefixes make those different
    vectors. The text itself is not stored. Writes are atomic
    (temporary file, then replace) so an interrupted run cannot
    leave a truncated cache behind.
    """

    _VERSION = 1

    def __init__(self, inner: Embedder, path: str | Path):
        self.inner = inner
        self.path = Path(path)
        self._entries: dict[str, list[float]] = {}
        self._dims: int | None = None
        if self.path.exists():
            self._load()

    @property
    def identity(self) -> str:
        return self.inner.identity

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise EmbeddingError(
                f"could not read embedding cache {self.path}: {exc}"
            ) from exc
        if not isinstance(data, dict) or data.get("version") != self._VERSION:
            raise EmbeddingError(f"embedding cache {self.path} has an unknown format")
        if data.get("embedder") != self.identity:
            raise EmbeddingError(
                f"embedding cache {self.path} was built by "
                f"{data.get('embedder')!r}, not {self.identity!r}; "
                "use a different cache file rather than mixing embedding spaces"
            )
        entries = data.get("entries")
        if not isinstance(entries, dict):
            raise EmbeddingError(f"embedding cache {self.path} has no entries object")
        for key, vector in entries.items():
            if not isinstance(vector, list):
                raise EmbeddingError(f"embedding cache entry {key} is not a vector")
            checked = normalise(vector, allow_zero=True)
            if self._dims is None:
                self._dims = len(checked)
            elif len(checked) != self._dims:
                raise EmbeddingError("embedding cache mixes vector dimensions")
            self._entries[key] = checked

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "version": self._VERSION,
                    "embedder": self.identity,
                    "entries": self._entries,
                }
            )
        )
        os.replace(tmp, self.path)

    @staticmethod
    def _key(kind: str, text: str) -> str:
        return kind + ":" + hashlib.sha256(text.encode()).hexdigest()

    def _embed(self, kind: str, texts: Sequence[str]) -> list[list[float]]:
        keys = [self._key(kind, t) for t in texts]
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in self._entries:
                missing.setdefault(key, text)
        if missing:
            if kind == "document":
                fresh = self.inner.embed_documents(list(missing.values()))
            else:
                fresh = [self.inner.embed_query(t) for t in missing.values()]
            checked = _check_batch(list(fresh), len(missing), allow_zero=True)
            for key, vector in zip(missing, checked, strict=True):
                if self._dims is None:
                    self._dims = len(vector)
                elif len(vector) != self._dims:
                    raise EmbeddingError(
                        "embedder returned a different dimension than the cache holds"
                    )
                self._entries[key] = vector
            self._save()
        return [self._entries[key] for key in keys]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed("document", texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed("query", [text])[0]


EMBEDDER_KINDS = ("hashing", "sentence-transformers", "openai-compatible")


def make_embedder(
    kind: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    query_prefix: str = "",
    document_prefix: str = "",
    cache_path: str | Path | None = None,
) -> Embedder:
    """Build an embedder by name, as the CLI does."""
    embedder: Embedder
    if kind == "hashing":
        if model or base_url:
            raise ValueError(
                "--model and --base-url do not apply to the hashing embedder"
            )
        if query_prefix or document_prefix:
            raise ValueError("prefixes do not apply to the hashing embedder")
        embedder = HashingEmbedder()
    elif kind == "sentence-transformers":
        if base_url:
            raise ValueError("--base-url does not apply to sentence-transformers")
        embedder = SentenceTransformerEmbedder(
            model or "sentence-transformers/all-MiniLM-L6-v2",
            query_prefix=query_prefix,
            document_prefix=document_prefix,
        )
    elif kind == "openai-compatible":
        embedder = OpenAICompatibleEmbedder(
            model or "text-embedding-3-small",
            base_url=base_url or "https://api.openai.com/v1",
            api_key_env=api_key_env,
            query_prefix=query_prefix,
            document_prefix=document_prefix,
        )
    else:
        raise ValueError(f"embedder must be one of {EMBEDDER_KINDS}, got {kind!r}")
    if cache_path:
        embedder = CachedEmbedder(embedder, cache_path)
    return embedder
