"""
Direct tests of qgen_api.health.inference_status, the `inference` field of GET /api/health.

Every API test replaces inference_status with a fake (conftest.fake_inference), so these tests
keep a reference to the real function taken at import time and drive it with an
httpx.MockTransport: no model server and no GPU are needed.
"""

from __future__ import annotations

import json

import httpx
import pytest

from qgen import remote
from qgen_api.health import inference_status as real_inference_status

TOKEN = "tok-" + "h" * 40
REMOTE_URL = "https://pod456-8080.proxy.runpod.net"
LOCAL_URL = "http://127.0.0.1:11434"
EMBEDDER = "bge-m3:latest"
GENERATOR = "qwen3:8b"


@pytest.fixture(autouse=True)
def _clean_settings(monkeypatch, tmp_path):
    """No inherited model-server settings, no token from the repository's .env, fresh caches."""
    for name in (remote.URL_ENV, remote.TOKEN_ENV, remote.FALLBACK_ENV, remote.LOCK_ENV):
        monkeypatch.delenv(name, raising=False)
    from_env = remote.RemoteConfig.from_env.__func__
    monkeypatch.setattr(remote.RemoteConfig, "from_env",
                        classmethod(lambda cls, env=None, dotenv=None: from_env(cls, env, None)))
    remote.clear_health_cache()
    yield
    remote.clear_health_cache()


@pytest.fixture
def lock_file(tmp_path, monkeypatch):
    """
    Writes a lock that pins the embedder and points QGEN_MODELS_LOCK at it.

    @return a models.lock.json that pins the embedder's digest, selected via QGEN_MODELS_LOCK
    """
    lock = {"schema": 1, "models": [
        {"name": EMBEDDER, "roles": ["embedder"], "required": True, "digest": "sha256:aaa"},
    ]}
    path = tmp_path / "models.lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setenv(remote.LOCK_ENV, str(path))
    return path


def tags_reply(embedder_digest: str = "aaa") -> dict:
    """
    Builds a model-list reply.

    @param embedder_digest the digest the server reports for the embedder
    @return an /api/tags reply listing the embedder and one unlocked model
    """
    return {"models": [{"name": EMBEDDER, "digest": embedder_digest},
                       {"model": GENERATOR, "digest": "bbb"}]}


def gateway(seen: list[httpx.Request], *, embedder_digest: str = "aaa") -> httpx.MockTransport:
    """
    Fakes the remote gateway.

    @param seen list that gets every request
    @param embedder_digest the digest the server reports for the embedder
    @return a transport that acts like the remote gateway: 401 unless the bearer token is sent
    """
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": "unauthorized"})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        return httpx.Response(200, json=tags_reply(embedder_digest))

    return httpx.MockTransport(handler)


def test_local_server_is_asked_without_a_token_and_pins_no_digest(monkeypatch):
    monkeypatch.setenv(remote.URL_ENV, LOCAL_URL)
    monkeypatch.setenv(remote.TOKEN_ENV, TOKEN)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=tags_reply())

    status = real_inference_status(transport=httpx.MockTransport(handler))
    assert status["backend"] == "local" and status["reachable"] is True
    assert isinstance(status["round_trip_ms"], float)
    assert status["models"] == [{"name": EMBEDDER, "digest_match": None},
                                {"name": GENERATOR, "digest_match": None}]
    assert [r.url.path for r in seen] == ["/api/tags"]
    assert "Authorization" not in seen[0].headers


def test_default_url_is_local():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"models": []})

    status = real_inference_status(transport=httpx.MockTransport(handler))
    assert status == {"backend": "local", "reachable": True,
                      "round_trip_ms": status["round_trip_ms"], "models": []}
    assert str(seen[0].url) == f"{remote.DEFAULT_URL}/api/tags"


def test_remote_without_the_token_is_rejected_and_reported_unreachable(monkeypatch):
    monkeypatch.setenv(remote.URL_ENV, REMOTE_URL)
    seen: list[httpx.Request] = []
    status = real_inference_status(transport=gateway(seen))
    assert status == {"backend": "remote", "reachable": False, "round_trip_ms": None,
                      "models": []}
    assert seen and "Authorization" not in seen[0].headers


def test_remote_with_the_token_is_reachable_and_compares_digests(monkeypatch, lock_file):
    monkeypatch.setenv(remote.URL_ENV, REMOTE_URL)
    monkeypatch.setenv(remote.TOKEN_ENV, TOKEN)
    seen: list[httpx.Request] = []
    status = real_inference_status(transport=gateway(seen))
    assert status["backend"] == "remote" and status["reachable"] is True
    assert status["models"] == [{"name": EMBEDDER, "digest_match": True},
                                {"name": GENERATOR, "digest_match": None}]
    assert all(r.headers["Authorization"] == f"Bearer {TOKEN}" for r in seen)
    assert TOKEN not in json.dumps(status)


def test_remote_digest_mismatch_is_reported(monkeypatch, lock_file):
    monkeypatch.setenv(remote.URL_ENV, REMOTE_URL)
    monkeypatch.setenv(remote.TOKEN_ENV, TOKEN)
    status = real_inference_status(transport=gateway([], embedder_digest="ccc"))
    assert status["models"][0] == {"name": EMBEDDER, "digest_match": False}


def test_remote_without_a_readable_lock_pins_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv(remote.URL_ENV, REMOTE_URL)
    monkeypatch.setenv(remote.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(remote.LOCK_ENV, str(tmp_path / "absent.json"))
    status = real_inference_status(transport=gateway([]))
    assert status["reachable"] is True
    assert {m["digest_match"] for m in status["models"]} == {None}


def test_unreachable_server_is_reported_without_raising(monkeypatch):
    monkeypatch.setenv(remote.URL_ENV, REMOTE_URL)
    monkeypatch.setenv(remote.TOKEN_ENV, TOKEN)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url.host} with {TOKEN}")

    status = real_inference_status(transport=httpx.MockTransport(handler))
    assert status == {"backend": "remote", "reachable": False, "round_trip_ms": None,
                      "models": []}


def test_timeout_is_reported_unreachable_and_uses_the_given_limit(monkeypatch):
    monkeypatch.setenv(remote.URL_ENV, LOCAL_URL)
    limits: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        limits.append(request.extensions.get("timeout") or {})
        raise httpx.ReadTimeout("timed out", request=request)

    status = real_inference_status(0.5, transport=httpx.MockTransport(handler))
    assert status == {"backend": "local", "reachable": False, "round_trip_ms": None,
                      "models": []}
    assert limits and limits[0].get("read") == 0.5


def test_a_reply_that_is_not_json_counts_as_unreachable(monkeypatch):
    monkeypatch.setenv(remote.URL_ENV, LOCAL_URL)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))
    status = real_inference_status(transport=transport)
    assert status["reachable"] is False and status["models"] == []


def test_down_remote_with_a_fallback_reports_the_local_server(monkeypatch, lock_file):
    monkeypatch.setenv(remote.URL_ENV, REMOTE_URL)
    monkeypatch.setenv(remote.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(remote.FALLBACK_ENV, LOCAL_URL)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "pod456-8080.proxy.runpod.net":
            raise httpx.ConnectError("unreachable")
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        return httpx.Response(200, json=tags_reply(embedder_digest="ccc"))

    status = real_inference_status(transport=httpx.MockTransport(handler))
    assert status["backend"] == "local" and status["reachable"] is True
    assert {m["digest_match"] for m in status["models"]} == {None}
    tags_request = [r for r in seen if r.url.path == "/api/tags"][-1]
    assert tags_request.url.host == "127.0.0.1" and "Authorization" not in tags_request.headers


def test_reply_matches_the_openapi_inference_schema(monkeypatch, lock_file):
    jsonschema = pytest.importorskip("jsonschema")
    yaml = pytest.importorskip("yaml")
    from pathlib import Path

    spec_path = Path(__file__).resolve().parents[2] / "docs" / "api" / "openapi.yaml"
    schema = yaml.safe_load(spec_path.read_text(encoding="utf-8"))["components"]["schemas"]
    monkeypatch.setenv(remote.URL_ENV, REMOTE_URL)
    monkeypatch.setenv(remote.TOKEN_ENV, TOKEN)
    for transport in (gateway([]), gateway([], embedder_digest="ccc")):
        jsonschema.validate(real_inference_status(transport=transport), schema["Inference"])
    monkeypatch.delenv(remote.TOKEN_ENV)
    jsonschema.validate(real_inference_status(transport=gateway([])), schema["Inference"])
