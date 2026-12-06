"""
Tests for qgen.embed: batching, caching, normalization, query instructions and error mapping,
against a fake Ollama (httpx.MockTransport). No network, no GPU.

    uv run pytest backend/tests/test_embed.py -q -p no:cacheprovider
"""

import json

import httpx
import numpy as np
import pytest

from qgen.embed import (
    EMBED_ALIASES,
    EMBED_DIMENSIONS,
    QUERY_TASK,
    EmbeddingCache,
    Embedder,
    cosine_matrix,
    format_query,
    query_instruction,
)
from qgen.llm import LLMError


def fake_vector(text: str, dim: int = 4) -> list[float]:
    """A deterministic, deliberately unnormalized vector per input string."""
    seed = sum(ord(c) for c in text)
    return [float((seed * (k + 3)) % 17 + 1) for k in range(dim)]


class FakeOllama:
    """Records every /api/embed request and answers with fake_vector() per input.

    Known models get vectors of their real size; any other model gets `dim`.
    """

    def __init__(self, dim: int = 4):
        self.dim = dim
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append({"path": request.url.path, **body})
        dim = EMBED_DIMENSIONS.get(body["model"], self.dim)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "embeddings": [fake_vector(t, dim) for t in body["input"]],
                "load_duration": 2_000_000_000,
                "total_duration": 2_500_000_000,
                "prompt_eval_count": 3 * len(body["input"]),
            },
        )

    def embedder(self, model: str = "custom-embed", **kwargs) -> Embedder:
        return Embedder(model, transport=httpx.MockTransport(self.handler), **kwargs)

    @property
    def inputs(self) -> list[list[str]]:
        return [r["input"] for r in self.requests]


def failing_embedder(response: httpx.Response | Exception, model: str = "bge-m3") -> Embedder:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(response, Exception):
            raise response
        return response

    return Embedder(model, transport=httpx.MockTransport(handler))


def test_sends_the_documented_request_body():
    server = FakeOllama()
    server.embedder("bge-m3").embed_documents(["a cat"])
    request = server.requests[0]
    assert request["path"] == "/api/embed"
    assert request == {
        "path": "/api/embed",
        "model": "bge-m3",
        "input": ["a cat"],
        "truncate": True,
        "keep_alive": "30m",
    }


def test_aliases_resolve_to_ollama_names():
    server = FakeOllama()
    embedder = server.embedder("qwen3-embedding")
    assert embedder.model == EMBED_ALIASES["qwen3-embedding"] == "qwen3-embedding:0.6b"
    embedder.embed_documents(["x"])
    assert server.requests[0]["model"] == "qwen3-embedding:0.6b"
    assert server.embedder("some/other:tag").model == "some/other:tag"


def test_batches_by_batch_size_and_keeps_input_order():
    server = FakeOllama()
    texts = [f"text {i}" for i in range(7)]
    vectors = server.embedder(batch_size=3).embed_documents(texts)

    assert server.inputs == [texts[0:3], texts[3:6], texts[6:7]]
    expected = np.array([fake_vector(t) for t in texts], dtype=np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(vectors, expected, rtol=1e-6)


def test_rows_are_float32_unit_vectors():
    server = FakeOllama(dim=8)
    vectors = server.embedder().embed_documents(["alpha", "beta", "แมวนอนหลับ"])
    assert vectors.dtype == np.float32
    assert vectors.shape == (3, 8)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)


def test_cosine_matrix_of_normalized_rows():
    server = FakeOllama()
    a = server.embedder().embed_documents(["one", "two"])
    b = server.embedder().embed_documents(["two", "three", "one"])
    sims = cosine_matrix(a, b)
    assert sims.shape == (2, 3) and sims.dtype == np.float32
    assert sims[0, 2] == pytest.approx(1.0) and sims[1, 0] == pytest.approx(1.0)
    assert np.all(sims <= 1.0 + 1e-6)


def test_cosine_matrix_shapes_and_errors():
    empty = np.zeros((0, 4), dtype=np.float32)
    unknown_width = np.zeros((0, 0), dtype=np.float32)
    rows = np.eye(3, 4, dtype=np.float32)
    assert cosine_matrix(empty, rows).shape == (0, 3)
    assert cosine_matrix(rows, unknown_width).shape == (3, 0)
    with pytest.raises(ValueError, match="vector sizes differ"):
        cosine_matrix(rows, np.eye(2, 5, dtype=np.float32))
    with pytest.raises(ValueError, match="2-D"):
        cosine_matrix(rows[0], rows)


def test_query_instruction_only_for_qwen3_embedding():
    assert query_instruction("bge-m3") is None
    assert query_instruction("qwen3-embedding") == QUERY_TASK
    assert query_instruction("qwen3-embedding:4b") == QUERY_TASK
    assert format_query("qwen3-embedding", "ภาษีคืออะไร") == (
        f"Instruct: {QUERY_TASK}\nQuery: ภาษีคืออะไร"
    )
    assert format_query("bge-m3", "ภาษีคืออะไร") == "ภาษีคืออะไร"


def test_qwen3_queries_get_the_instruction_and_documents_do_not():
    server = FakeOllama()
    embedder = server.embedder("qwen3-embedding")
    embedder.embed_queries(["What is osmosis?"])
    embedder.embed_documents(["What is osmosis?"])

    assert server.inputs == [
        [f"Instruct: {QUERY_TASK}\nQuery: What is osmosis?"],
        ["What is osmosis?"],
    ]


def test_bge_m3_queries_are_sent_as_plain_text_and_share_the_document_cache():
    server = FakeOllama()
    embedder = server.embedder("bge-m3")
    query = embedder.embed_queries(["What is osmosis?"])
    document = embedder.embed_documents(["What is osmosis?"])

    assert server.inputs == [["What is osmosis?"]]
    np.testing.assert_array_equal(query, document)


def test_cache_hits_skip_the_server():
    server = FakeOllama()
    embedder = server.embedder(batch_size=2)
    first = embedder.embed_documents(["a", "b"])
    second = embedder.embed_documents(["b", "c", "a"])

    assert server.inputs == [["a", "b"], ["c"]]
    np.testing.assert_array_equal(second[0], first[1])
    np.testing.assert_array_equal(second[2], first[0])
    assert embedder.stats.requests == 2
    assert embedder.stats.texts_embedded == 3
    assert embedder.stats.cache_hits == 2


def test_repeats_within_one_call_are_sent_once():
    server = FakeOllama()
    embedder = server.embedder()
    vectors = embedder.embed_documents(["x", "y", "x", "x"])
    assert server.inputs == [["x", "y"]]
    np.testing.assert_array_equal(vectors[0], vectors[2])
    assert embedder.stats.cache_hits == 2


def test_cache_key_separates_kind_and_model():
    server = FakeOllama()
    shared = EmbeddingCache()
    qwen = server.embedder("qwen3-embedding", cache=shared)
    other = server.embedder("other-model", cache=shared)
    qwen.embed_documents(["topic"])
    qwen.embed_queries(["topic"])
    other.embed_documents(["topic"])
    qwen.embed_queries(["topic"])  # now cached
    other.embed_documents(["topic"])  # now cached

    assert len(server.requests) == 3
    assert len(shared) == 3


def test_cache_is_bounded_least_recently_used_first():
    server = FakeOllama()
    embedder = server.embedder(cache=EmbeddingCache(max_entries=2))
    embedder.embed_documents(["a", "b"])
    embedder.embed_documents(["a"])  # touch "a", so "b" is now the oldest
    embedder.embed_documents(["c"])  # evicts "b"
    embedder.embed_documents(["a", "b"])

    assert server.inputs == [["a", "b"], ["c"], ["b"]]
    assert len(embedder.cache) == 2


def test_cached_vectors_cannot_be_changed_through_results():
    server = FakeOllama()
    embedder = server.embedder()
    first = embedder.embed_documents(["a"])
    first[0, :] = 0.0
    again = embedder.embed_documents(["a"])
    assert np.linalg.norm(again[0]) == pytest.approx(1.0)


def test_empty_list_returns_zero_rows_without_a_request():
    server = FakeOllama()
    known = server.embedder("bge-m3").embed_documents([])
    unknown = server.embedder("custom-embed")
    assert known.shape == (0, 1024) and known.dtype == np.float32
    assert unknown.embed_queries([]).shape == (0, 0)
    unknown.embed_documents(["learn the width"])
    assert unknown.embed_documents([]).shape == (0, 4)
    assert len(server.requests) == 1


def test_blank_text_and_bare_string_are_rejected_before_any_request():
    server = FakeOllama()
    embedder = server.embedder()
    with pytest.raises(ValueError, match="text 1 is blank"):
        embedder.embed_documents(["ok", "  \n"])
    with pytest.raises(TypeError, match="single string"):
        embedder.embed_queries("not a list")
    with pytest.raises(TypeError, match="text 0 is NoneType"):
        embedder.embed_documents([None])
    with pytest.raises(ValueError, match="batch_size"):
        server.embedder(batch_size=0)
    assert server.requests == []


def test_server_error_names_the_model_and_the_detail():
    embedder = failing_embedder(
        httpx.Response(404, json={"error": 'model "bge-m3" not found, try pulling it first'})
    )
    with pytest.raises(LLMError, match=r"embedding 1 texts with 'bge-m3' failed.*404.*not found"):
        embedder.embed_documents(["x"])


def test_unreachable_server_and_timeout_become_llm_errors():
    with pytest.raises(LLMError, match="is the server running"):
        failing_embedder(httpx.ConnectError("refused")).embed_documents(["x"])
    with pytest.raises(LLMError, match="ReadTimeout"):
        failing_embedder(httpx.ReadTimeout("slow")).embed_documents(["x"])


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"embeddings": [[1.0, 0.0]]}, "returned 1 embeddings for 2 texts"),
        ({"error": "nothing"}, "returned no embeddings for 2 texts"),
        ({"embeddings": [[1.0, 0.0], [1.0]]}, "different sizes"),
        ({"embeddings": [[1.0, 0.0], [0.0, 0.0]]}, "all-zero vector"),
        ({"embeddings": [[1.0, float("nan")], [0.0, 1.0]]}, "NaN or infinite"),
    ],
)
def test_malformed_replies_raise_llm_error(body, message):
    # json.dumps writes NaN as a bare token, as a misbehaving server might.
    reply = httpx.Response(200, content=json.dumps(body).encode())
    embedder = failing_embedder(reply, model="custom-embed")
    with pytest.raises(LLMError, match=message):
        embedder.embed_documents(["a", "b"])


def test_wrong_dimension_for_a_known_model_is_an_error():
    embedder = failing_embedder(httpx.Response(200, json={"embeddings": [[1.0, 0.0]]}))
    with pytest.raises(LLMError, match="2-dim vectors, expected 1024"):
        embedder.embed_documents(["x"])


def test_failed_batch_is_not_cached():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={"error": "out of memory"})
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json={"embeddings": [fake_vector(t) for t in texts]})

    embedder = Embedder("custom-embed", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError, match="out of memory"):
        embedder.embed_documents(["a"])
    assert len(embedder.cache) == 0
    assert embedder.embed_documents(["a"]).shape == (1, 4)


def test_stats_record_server_timings():
    server = FakeOllama()
    embedder = server.embedder(batch_size=2)
    embedder.embed_documents(["a", "b", "c"])
    assert embedder.stats.requests == 2
    assert embedder.stats.load_s == pytest.approx(4.0)
    assert embedder.stats.server_s == pytest.approx(5.0)
    assert embedder.stats.prompt_tokens == 9
    assert embedder.stats.wall_s >= 0.0
    assert embedder.dimension == 4
