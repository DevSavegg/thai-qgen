import json

import httpx
import pytest

from qgen.llm import LLMError, OllamaClient, OpenAICompatClient, make_client

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
MESSAGES = [{"role": "user", "content": "hi"}]


def recording_transport(response: httpx.Response, seen: dict) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return response

    return httpx.MockTransport(handler)


def test_ollama_sends_schema_and_reads_timings():
    seen: dict = {}
    response = httpx.Response(
        200,
        json={
            "model": "m",
            "message": {"role": "assistant", "content": '{"x": 1}'},
            "prompt_eval_count": 12,
            "eval_count": 5,
            "load_duration": 1_000_000_000,
            "prompt_eval_duration": 500_000_000,
            "eval_duration": 250_000_000,
            "total_duration": 2_000_000_000,
        },
    )
    client = OllamaClient("m", transport=recording_transport(response, seen))
    result = client.chat(MESSAGES, schema=SCHEMA, temperature=0.2, seed=7, max_tokens=64)

    assert seen["path"] == "/api/chat"
    body = seen["body"]
    assert body["format"] == SCHEMA
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0.2, "num_ctx": 8192, "seed": 7, "num_predict": 64}
    assert "think" not in body
    assert result.json() == {"x": 1}
    assert (result.prompt_tokens, result.completion_tokens) == (12, 5)
    assert result.timings["load_s"] == pytest.approx(1.0)
    assert result.timings["generate_s"] == pytest.approx(0.25)
    assert result.tokens_per_s == pytest.approx(20.0)


def test_ollama_resolves_aliases_and_sends_think_only_when_set():
    seen: dict = {}
    response = httpx.Response(200, json={"message": {"content": "{}"}})
    client = OllamaClient("qwen", think=False, transport=recording_transport(response, seen))
    client.chat(MESSAGES)
    assert seen["body"]["model"] == "qwen3:4b-instruct-2507-q4_K_M"
    assert seen["body"]["think"] is False
    assert "format" not in seen["body"]


def test_openai_compat_uses_response_format():
    seen: dict = {}
    response = httpx.Response(
        200,
        json={
            "model": "m",
            "choices": [{"message": {"role": "assistant", "content": '{"x": 2}'}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 4},
        },
    )
    client = OpenAICompatClient("m", transport=recording_transport(response, seen))
    result = client.chat(MESSAGES, schema=SCHEMA)

    assert seen["path"] == "/v1/chat/completions"
    fmt = seen["body"]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["schema"] == SCHEMA
    assert result.json() == {"x": 2}
    assert (result.prompt_tokens, result.completion_tokens) == (30, 4)
    assert result.tokens_per_s is None  # no backend timings from this API


def test_server_error_is_readable():
    response = httpx.Response(404, json={"error": "model 'm' not found, try pulling it first"})
    client = OllamaClient("m", transport=recording_transport(response, {}))
    with pytest.raises(LLMError, match="not found"):
        client.chat(MESSAGES)


def test_make_client_rejects_unknown_backend():
    with pytest.raises(ValueError, match="unknown backend"):
        make_client("m", backend="nope")
