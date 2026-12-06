"""
Text embeddings through Ollama's /api/embed, for retrieval and duplicate checks.

Every vector comes back as float32 and L2-normalized row by row, so a dot product is the cosine
similarity (see cosine_matrix). Texts are sent in batches of batch_size, and a bounded in-memory
cache keyed by (model, kind, text) makes sure a repeated text is embedded only once.

Asymmetric models embed queries differently from documents. Qwen3-Embedding expects an
instruction in front of each query and none in front of documents; BGE-M3 uses neither.
embed_queries() adds the instruction when the model has one, embed_documents() never does.

Empty input: an empty list returns an empty (0, dim) float32 array without contacting the
server. A blank text (empty or whitespace only) raises ValueError, because it has no meaning to
embed and a zero vector would break the "every row has length 1" promise.

Where to tune (docs/architecture.md, stage 4):
- wrong neighbours: the model (EMBED_ALIASES) and, for Qwen3-Embedding, QUERY_TASK;
- slow: DEFAULT_BATCH_SIZE (fewer HTTP round trips), CACHE_MAX_ENTRIES (fewer repeats),
  DEFAULT_KEEP_ALIVE (no reload between jobs), and base_url (see Embedder). Embedder.stats
  shows where the time went: wall_s minus server_s is connection and HTTP overhead.

Ollama loads these models with a 4096-token context and "truncate": true, so a longer text is
embedded from its first 4096 tokens only; chunks stay well under that.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np

from qgen import remote
from qgen.llm import LLMError

EMBED_ALIASES = {"bge-m3": "bge-m3", "qwen3-embedding": "qwen3-embedding:0.6b"}
"""Short names used by scripts and the app; pull each model with `ollama pull <name>` first."""

EMBED_DIMENSIONS = {"bge-m3": 1024, "qwen3-embedding:0.6b": 1024}
"""Known output sizes, so an empty input can still return a (0, dim) array before any call."""

DEFAULT_BATCH_SIZE = 32
"""Texts per /api/embed request. Larger batches mean fewer round trips but more VRAM per call."""

DEFAULT_KEEP_ALIVE = "30m"
"""How long Ollama keeps the embedder loaded after the last request; reloading costs seconds."""

CACHE_MAX_ENTRIES = 10_000
"""Vectors kept per cache, least recently used dropped first; 1024-dim float32 is 4 KB each."""

QUERY_TASK = "Given a question or topic, retrieve lesson passages that answer or cover the query"
"""Task description put in front of queries for models that take an instruction."""

QUERY_TEMPLATE = "Instruct: {task}\nQuery: {text}"
"""How the instruction and the query are joined, for models that take an instruction."""

INSTRUCTED_MODEL_PREFIXES = ("qwen3-embedding",)
"""Model names that start with one of these get QUERY_TASK on queries; others get raw text."""

DOCUMENT = "document"
QUERY = "query"


def resolve_model(model: str) -> str:
    """
    Turns a short alias into the full Ollama model name.

    @param model a model name, or a short alias from EMBED_ALIASES
    @return the Ollama model name
    """
    return EMBED_ALIASES.get(model, model)


def query_instruction(model: str) -> str | None:
    """
    Looks up the instruction a model expects in front of queries.

    @param model a model name or alias
    @return the task description, or None if the model embeds queries as plain text
    """
    name = resolve_model(model)
    if name.startswith(INSTRUCTED_MODEL_PREFIXES):
        return QUERY_TASK
    return None


def format_query(model: str, text: str) -> str:
    """
    Builds the exact string sent to the server for one query.

    @param model a model name or alias
    @param text the query as the user wrote it
    @return the query with the model's instruction in front, or the text unchanged
    """
    task = query_instruction(model)
    if task is None:
        return text
    return QUERY_TEMPLATE.format(task=task, text=text)


def _post_json(http: httpx.Client, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """
    POSTs JSON to Ollama and returns the decoded reply with the elapsed time.

    The same error mapping as qgen.llm's client, kept here so embeddings depend only on
    qgen.llm's public LLMError.

    @param http the client to send with
    @param path path relative to the client's base URL
    @param payload the JSON body
    @return the decoded JSON reply and the wall-clock seconds it took
    @throws LLMError if the server can't be reached or answers with a non-2xx status
    @throws httpx.HTTPError for other transport failures (a timeout), ValueError for a reply that
            is not JSON; Embedder turns both into LLMError
    """
    start = time.perf_counter()
    try:
        resp = http.post(path, json=payload)
    except httpx.ConnectError as e:
        raise LLMError(f"can't reach {http.base_url}: is the server running? ({e})") from e
    wall_s = time.perf_counter() - start
    if not resp.is_success:
        try:
            detail = resp.json().get("error", resp.text)
        except ValueError:
            detail = resp.text
        raise LLMError(f"POST {resp.request.url} -> {resp.status_code}: {detail}")
    return resp.json(), wall_s


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Computes the cosine similarity of every row of a with every row of b.

    Rows must already be L2-normalized, as Embedder returns them, so this is one matrix product.
    If either side has no rows the result is an empty (len(a), len(b)) array.

    @param a an (n, dim) array of unit vectors
    @param b an (m, dim) array of unit vectors
    @return an (n, m) float32 array; entry [i, j] is the similarity of a[i] and b[j]
    @throws ValueError if either array isn't 2-D, or both have rows but different widths
    """
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"expected 2-D arrays, got shapes {a.shape} and {b.shape}")
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"vector sizes differ: {a.shape[1]} vs {b.shape[1]}")
    return (a.astype(np.float32, copy=False) @ b.astype(np.float32, copy=False).T).astype(
        np.float32, copy=False
    )


class EmbeddingCache:
    """
    A bounded least-recently-used map from (model, kind, text) to a normalized vector.

    Safe to share between Embedder instances and threads; the model name in the key keeps
    vectors from different models apart.

    @param max_entries how many vectors to keep before dropping the least recently used
    @throws ValueError if max_entries is negative
    """

    def __init__(self, max_entries: int = CACHE_MAX_ENTRIES):
        if max_entries < 0:
            raise ValueError("max_entries must be >= 0")
        self.max_entries = max_entries
        self._vectors: OrderedDict[tuple[str, str, str], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str, str]) -> np.ndarray | None:
        """
        Looks up a vector and marks it as recently used.

        @param key (model, kind, text)
        @return the cached vector, or None if it isn't cached
        """
        with self._lock:
            vector = self._vectors.get(key)
            if vector is not None:
                self._vectors.move_to_end(key)
            return vector

    def put(self, key: tuple[str, str, str], vector: np.ndarray) -> None:
        """
        Stores a vector, dropping the least recently used ones beyond max_entries.

        @param key (model, kind, text)
        @param vector the normalized vector; stored read-only so callers can't change it
        """
        if self.max_entries == 0:
            return
        vector.setflags(write=False)
        with self._lock:
            self._vectors[key] = vector
            self._vectors.move_to_end(key)
            while len(self._vectors) > self.max_entries:
                self._vectors.popitem(last=False)

    def clear(self) -> None:
        """Drops every cached vector."""
        with self._lock:
            self._vectors.clear()

    def __len__(self) -> int:
        """
        @return how many vectors are cached
        """
        with self._lock:
            return len(self._vectors)


@dataclass
class EmbedStats:
    """
    Running totals for one Embedder, for the per-stage trace and the speed table.

    @param requests /api/embed calls sent
    @param texts_embedded texts the server embedded (cache misses)
    @param cache_hits texts answered from the cache, including repeats inside one call
    @param prompt_tokens tokens the server read, as it reports them
    @param wall_s seconds spent waiting for the server, connection setup included
    @param server_s of wall_s, seconds the server reports for its own work (total_duration)
    @param load_s of server_s, seconds the server spent loading the model
    """

    requests: int = 0
    texts_embedded: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    wall_s: float = 0.0
    server_s: float = 0.0
    load_s: float = 0.0


class Embedder:
    """
    Embeds documents and queries with an Ollama embedding model.

    @param model a model name, or a short alias from EMBED_ALIASES
    @param base_url where the Ollama server listens; on Windows, where Ollama listens on IPv4
        only, "localhost" first tries IPv6 and every new connection waits about 2 s, so
        "http://127.0.0.1:11434" is faster (measured in evaluation/check_embed.py)
    @param batch_size texts per request
    @param timeout seconds to wait for one request
    @param transport replacement HTTP transport, used by tests
    @param keep_alive how long Ollama keeps the model loaded after the last request
    @param cache where vectors are kept; None gives this embedder its own EmbeddingCache
    @throws ValueError if batch_size is less than 1
    """

    def __init__(
        self,
        model: str = "bge-m3",
        base_url: str = "http://localhost:11434",
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        timeout: float = 600.0,
        transport: httpx.BaseTransport | None = None,
        keep_alive: str = DEFAULT_KEEP_ALIVE,
        cache: EmbeddingCache | None = None,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model = resolve_model(model)
        self.batch_size = batch_size
        self.keep_alive = keep_alive
        self.cache = cache if cache is not None else EmbeddingCache()
        self.stats = EmbedStats()
        self._dimension: int | None = EMBED_DIMENSIONS.get(self.model)
        self._binding = remote.bind(base_url)
        self._http = self._binding.client(timeout=timeout, transport=transport)

    @property
    def dimension(self) -> int | None:
        """
        @return the vector size, known from EMBED_DIMENSIONS or the first reply; else None
        """
        return self._dimension

    @property
    def query_instruction(self) -> str | None:
        """
        @return the task description put in front of queries, or None for this model
        """
        return query_instruction(self.model)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """
        Embeds passages (chunks, sentences, items) exactly as given.

        @param texts the passages; an empty list returns a (0, dim) array without a request
        @return an (n, dim) float32 array, one unit-length row per text, in input order
        @throws TypeError if texts is a single string instead of a list
        @throws ValueError if a text is empty or whitespace only
        @throws LLMError if the server can't be reached, errors, or replies with bad vectors
        """
        return self._embed(texts, DOCUMENT)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        """
        Embeds search queries, adding the model's query instruction if it has one.

        For a model without an instruction a query is embedded exactly like a document, so it
        shares the document's cache entry.

        @param texts the queries as users wrote them; an empty list returns a (0, dim) array
        @return an (n, dim) float32 array, one unit-length row per text, in input order
        @throws TypeError if texts is a single string instead of a list
        @throws ValueError if a text is empty or whitespace only
        @throws LLMError if the server can't be reached, errors, or replies with bad vectors
        """
        return self._embed(texts, QUERY if self.query_instruction else DOCUMENT)

    def close(self) -> None:
        """Closes the HTTP connection pool."""
        self._http.close()

    def _embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        """
        Answers from the cache where it can and embeds the rest in batches.

        @param texts the caller's texts; they are also the cache keys
        @param kind QUERY to send each text through format_query(), DOCUMENT to send it as is
        @return an (n, dim) float32 array in input order
        @throws TypeError if texts is a single string or holds a non-string
        @throws ValueError if a text is blank
        @throws LLMError if a request fails or the reply is malformed
        """
        texts = _checked_texts(texts)
        if not texts:
            return np.zeros((0, self._dimension or 0), dtype=np.float32)

        rows: list[np.ndarray | None] = [None] * len(texts)
        # Each distinct missing text is sent once, even if it repeats within this call.
        waiting: dict[tuple[str, str, str], list[int]] = {}
        for i, text in enumerate(texts):
            key = (self.model, kind, text)
            cached = self.cache.get(key)
            if cached is not None or key in waiting:
                self.stats.cache_hits += 1
            if cached is not None:
                rows[i] = cached
            else:
                waiting.setdefault(key, []).append(i)

        keys = list(waiting)
        for start in range(0, len(keys), self.batch_size):
            batch = keys[start : start + self.batch_size]
            inputs = [format_query(self.model, t) if kind == QUERY else t for _, _, t in batch]
            for key, vector in zip(batch, self._request(inputs)):
                self.cache.put(key, vector)
                for i in waiting[key]:
                    rows[i] = vector
        return np.stack(rows)

    def _request(self, inputs: list[str]) -> list[np.ndarray]:
        """
        Sends one /api/embed request and checks and normalizes the reply.

        @param inputs the strings to embed, at most batch_size of them
        @return one unit-length float32 vector per input, in order
        @throws LLMError if the request fails or the reply has the wrong count, size or values
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "input": inputs,
            "truncate": True,
            "keep_alive": self.keep_alive,
        }
        try:
            if self._binding.remote:
                data, wall_s = remote.post_json(self._http, "/api/embed", payload,
                                                binding=self._binding)
            else:
                data, wall_s = _post_json(self._http, "/api/embed", payload)
        except remote.RemoteError as e:
            raise LLMError(f"embedding {len(inputs)} texts with {self.model!r} failed: {e}") from e
        except LLMError as e:
            raise LLMError(f"embedding {len(inputs)} texts with {self.model!r} failed: {e}") from e
        except (httpx.HTTPError, ValueError) as e:
            raise LLMError(
                f"embedding {len(inputs)} texts with {self.model!r} failed: "
                f"{type(e).__name__}: {e}"
            ) from e

        self.stats.requests += 1
        self.stats.texts_embedded += len(inputs)
        self.stats.wall_s += wall_s
        self.stats.server_s += data.get("total_duration", 0) / 1e9
        self.stats.load_s += data.get("load_duration", 0) / 1e9
        self.stats.prompt_tokens += data.get("prompt_eval_count", 0)

        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(inputs):
            got = len(embeddings) if isinstance(embeddings, list) else "no"
            raise LLMError(f"{self.model!r} returned {got} embeddings for {len(inputs)} texts")
        try:
            matrix = np.asarray(embeddings, dtype=np.float32)
        except ValueError as e:
            raise LLMError(f"{self.model!r} returned vectors of different sizes ({e})") from e
        if matrix.ndim != 2 or matrix.shape[1] == 0:
            raise LLMError(f"{self.model!r} returned embeddings of shape {matrix.shape}")
        if self._dimension is not None and matrix.shape[1] != self._dimension:
            raise LLMError(
                f"{self.model!r} returned {matrix.shape[1]}-dim vectors, expected {self._dimension}"
            )
        if not np.isfinite(matrix).all():
            raise LLMError(f"{self.model!r} returned NaN or infinite values")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if (norms == 0).any():
            raise LLMError(f"{self.model!r} returned an all-zero vector")
        self._dimension = matrix.shape[1]
        return list(matrix / norms)


def _checked_texts(texts: Sequence[str]) -> list[str]:
    """
    Validates a batch of texts before anything is sent.

    @param texts what the caller passed
    @return the texts as a list
    @throws TypeError if texts is a single string or holds a non-string
    @throws ValueError if a text is empty or whitespace only
    """
    if isinstance(texts, str):
        raise TypeError("expected a list of texts, got a single string; wrap it in [...]")
    texts = list(texts)
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(f"text {i} is {type(text).__name__}, not str")
        if not text.strip():
            raise ValueError(f"text {i} is blank; there is nothing to embed")
    return texts
