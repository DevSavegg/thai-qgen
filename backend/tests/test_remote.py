"""
Tests for qgen.remote (remote inference client) and deploy/runpod/gateway.py.

Unit tests use httpx.MockTransport fakes: bearer header, token redaction, stream assembly, retry and
give-up, fallback selection and digest mismatch handling. The integration tests at the end run the
real gateway in front of a fake Ollama HTTP server on loopback ports (no GPU, no model): 401 without
the token, and a streamed reply with it.
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from qgen import remote

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "tok-" + "x" * 40
OTHER = "tok-" + "y" * 40
REMOTE_URL = "https://pod123-8080.proxy.runpod.net"
LOCAL_URL = "http://127.0.0.1:11434"


@pytest.fixture(autouse=True)
def _fresh_health_cache():
    remote.clear_health_cache()
    yield
    remote.clear_health_cache()


def config(**kw) -> remote.RemoteConfig:
    """
    @param kw RemoteConfig fields to override
    @return a remote config with the test token
    """
    return remote.RemoteConfig(**{"url": REMOTE_URL, "token": TOKEN, **kw})


def chat_lines(pieces: list[str], *, thinking: list[str] | None = None) -> str:
    """
    @param pieces content pieces of a streamed chat reply
    @param thinking optional thinking pieces, one per content piece
    @return the reply as Ollama streams it: one JSON object per line, the last one done
    """
    lines = []
    for i, piece in enumerate(pieces):
        message = {"role": "assistant", "content": piece}
        if thinking:
            message["thinking"] = thinking[i]
        lines.append({"model": "m", "message": message, "done": False})
    lines.append({"model": "m", "message": {"role": "assistant", "content": ""}, "done": True,
                  "done_reason": "stop", "prompt_eval_count": 11, "eval_count": len(pieces),
                  "total_duration": 5, "load_duration": 1, "prompt_eval_duration": 2,
                  "eval_duration": 2})
    return "\n".join(json.dumps(line) for line in lines) + "\n"


# --- settings, bearer header, redaction -------------------------------------------------------

def test_config_reads_token_from_dotenv_and_hides_it(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"OTHER=1\nQGEN_OLLAMA_TOKEN={TOKEN}\n", encoding="utf-8")
    cfg = remote.RemoteConfig.from_env({"QGEN_OLLAMA_URL": REMOTE_URL}, dotenv)
    assert cfg.token == TOKEN and cfg.remote
    assert TOKEN not in repr(cfg)
    assert TOKEN not in repr(remote.Binding(REMOTE_URL, token=TOKEN, remote=True))


def test_config_defaults_to_local_without_settings(tmp_path):
    cfg = remote.RemoteConfig.from_env({}, tmp_path / "missing.env")
    assert cfg.url == remote.DEFAULT_URL and cfg.token is None and not cfg.remote


def test_bearer_header_on_every_request_to_the_configured_server():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.headers.get("authorization")))
        if request.url.path == "/api/chat":
            return httpx.Response(200, text=chat_lines(["ok"]))
        return httpx.Response(200, json={"embeddings": [[1.0]]})

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    remote.post_json(http, "/api/chat", {"model": "m", "messages": []}, binding=binding)
    remote.post_json(http, "/api/embed", {"model": "e", "input": ["a"]}, binding=binding)
    assert seen == [("/api/chat", f"Bearer {TOKEN}"), ("/api/embed", f"Bearer {TOKEN}")]


def test_any_other_url_gets_a_plain_binding():
    for url in ("http://other-host:11434", "http://ollama.test", "http://localhost:11434"):
        binding = remote.bind(url, config(fallback_url=LOCAL_URL))
        assert binding.token is None and binding.headers() == {} and not binding.remote
        assert not binding.fallback


def test_a_local_configured_url_is_not_remote_even_with_a_token():
    binding = remote.bind(None, remote.RemoteConfig(url=LOCAL_URL, token=TOKEN))
    assert not binding.remote and binding.token is None


@pytest.mark.parametrize("url, local", [
    ("http://127.0.0.1:11434", True), ("http://localhost:11434", True),
    ("http://[::1]:11434", True), ("http://0.0.0.0:11434", True), ("http:///", True),
    (REMOTE_URL, False), ("http://192.168.1.20:11434", False), ("http://ollama.test", False),
])
def test_loopback_hosts(url, local):
    # The one set of local hosts; qgen_api.health decides local or remote through remote.bind().
    assert remote.LOOPBACK_HOSTS == {"127.0.0.1", "localhost", "::1", "0.0.0.0", ""}
    assert remote.is_loopback(url) is local
    assert remote.RemoteConfig(url=url, token=TOKEN).remote is not local


def test_local_binding_builds_the_plain_client():
    binding = remote.bind(LOCAL_URL, remote.RemoteConfig(url=LOCAL_URL))
    http = binding.client(timeout=600.0)
    assert not binding.remote and "authorization" not in http.headers
    assert http.timeout.read == 600.0


def test_remote_binding_caps_connect_and_read_timeouts():
    timeout = remote.Binding(REMOTE_URL, token=TOKEN, remote=True).timeout(600.0)
    assert timeout.read == remote.REMOTE_READ_TIMEOUT_S < remote.PROXY_TIMEOUT_S
    assert timeout.connect == remote.REMOTE_CONNECT_TIMEOUT_S


def test_redact_hides_token_bearer_values_and_url_credentials():
    text = f"failed: {TOKEN} / Authorization: Bearer {OTHER} / https://user:pw@host/x"
    out = remote.redact(text, TOKEN)
    assert TOKEN not in out and OTHER not in out and "user:pw" not in out
    assert out.count(remote.REDACTED) == 3


def test_server_error_that_echoes_the_token_is_redacted():
    def handler(request):
        return httpx.Response(400, json={"error": f"bad header {request.headers['authorization']}"})

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    with pytest.raises(remote.RemoteError) as caught:
        remote.post_json(http, "/api/embed", {"model": "e"}, binding=binding, sleep=lambda s: None)
    assert TOKEN not in str(caught.value) and TOKEN not in caught.value.detail
    assert caught.value.status == 400 and caught.value.attempts == 1


def test_transport_error_mentioning_the_token_is_redacted():
    def handler(request):
        raise httpx.ConnectError(f"refused while sending {TOKEN}")

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    with pytest.raises(remote.RemoteError) as caught:
        remote.post_json(http, "/api/embed", {}, binding=binding, sleep=lambda s: None)
    assert TOKEN not in str(caught.value)


# --- streaming -------------------------------------------------------------------------------

def test_remote_chat_is_streamed_and_assembled_like_a_plain_reply():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text=chat_lines(["Hel", "lo ", "world"],
                                                   thinking=["a", "", "b"]))

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    payload = {"model": "m", "messages": [], "stream": False, "options": {"seed": 7}}
    data, wall_s = remote.post_json(http, "/api/chat", payload, binding=binding)
    assert bodies[0]["stream"] is True and bodies[0]["options"] == {"seed": 7}
    assert payload["stream"] is False  # the caller's payload is not modified
    assert data["message"] == {"role": "assistant", "content": "Hello world", "thinking": "ab"}
    assert data["prompt_eval_count"] == 11 and data["eval_count"] == 3 and data["done"] is True
    assert wall_s >= 0


def test_generate_stream_assembles_response_text():
    lines = [{"response": "a", "done": False}, {"response": "b", "done": True, "eval_count": 2}]
    data = remote.assemble_stream((json.dumps(x) for x in lines), "/api/generate")
    assert data["response"] == "ab" and data["eval_count"] == 2


def test_embed_is_not_streamed():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": [[0.1]]})

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    data, _ = remote.post_json(http, "/api/embed", {"model": "e", "input": ["a"]}, binding=binding)
    assert "stream" not in bodies[0] and data == {"embeddings": [[0.1]]}


def test_error_line_in_stream_is_not_retried_and_keeps_detail():
    calls = []

    def handler(request):
        calls.append(1)
        body = json.dumps({"message": {"content": "x"}, "done": False}) + "\n" + \
            json.dumps({"error": "prediction aborted, token repeat limit reached"}) + "\n"
        return httpx.Response(200, text=body)

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    with pytest.raises(remote.RemoteError) as caught:
        remote.post_json(http, "/api/chat", {"model": "ocr"}, binding=binding, sleep=lambda s: None)
    assert "token repeat limit" in caught.value.detail and not caught.value.retryable
    assert len(calls) == 1


# --- retries ---------------------------------------------------------------------------------

def test_retries_on_gateway_errors_with_backoff_then_succeeds():
    statuses = iter([503, 524, 200])
    waits = []

    def handler(request):
        status = next(statuses)
        if status != 200:
            return httpx.Response(status, text="busy")
        return httpx.Response(200, text=chat_lines(["ok"]))

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    data, _ = remote.post_json(http, "/api/chat", {"model": "m"}, binding=binding,
                               sleep=waits.append)
    assert data["message"]["content"] == "ok"
    assert waits == [1.0, 2.0]


def test_gives_up_after_three_tries():
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ConnectError("connection refused")

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    waits = []
    with pytest.raises(remote.RemoteError) as caught:
        remote.post_json(http, "/api/chat", {"model": "m"}, binding=binding, sleep=waits.append)
    assert len(calls) == remote.RETRY_ATTEMPTS == caught.value.attempts == 3
    assert "after 3 tries" in str(caught.value) and waits == [1.0, 2.0]


def test_broken_stream_is_retried():
    replies = iter([json.dumps({"message": {"content": "par"}, "done": False}) + "\n",
                    chat_lines(["full"])])

    def handler(request):
        return httpx.Response(200, text=next(replies))

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    data, _ = remote.post_json(http, "/api/chat", {"model": "m"}, binding=binding,
                               sleep=lambda s: None)
    assert data["message"]["content"] == "full"


@pytest.mark.parametrize("status", [400, 401, 404, 500])
def test_client_and_server_errors_are_not_retried(status):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, json={"error": "nope"})

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    with pytest.raises(remote.RemoteError) as caught:
        remote.post_json(http, "/api/chat", {"model": "m"}, binding=binding, sleep=lambda s: None)
    assert len(calls) == 1 and caught.value.status == status
    if status == 401:
        assert remote.TOKEN_ENV in str(caught.value) and TOKEN not in str(caught.value)


def test_read_timeout_is_retried():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json={"embeddings": []})

    binding = remote.bind(None, config())
    http = binding.client(timeout=30, transport=httpx.MockTransport(handler))
    remote.post_json(http, "/api/embed", {}, binding=binding, sleep=lambda s: None)
    assert len(calls) == 2


# --- fallback --------------------------------------------------------------------------------

def health_transport(remote_up: bool, counter: list | None = None) -> httpx.MockTransport:
    """
    @param remote_up whether the remote host answers
    @param counter list that gets one entry per remote probe
    @return a transport where the local server always answers /api/version
    """
    def handler(request):
        if request.url.host == "pod123-8080.proxy.runpod.net":
            if counter is not None:
                counter.append(1)
            if not remote_up:
                raise httpx.ConnectError("unreachable")
        return httpx.Response(200, json={"version": "0.40.19"})

    return httpx.MockTransport(handler)


def test_fallback_is_chosen_while_the_remote_is_down():
    cfg = config(fallback_url=LOCAL_URL)
    chosen, result = remote.select_backend(cfg, transport=health_transport(False))
    assert chosen.fallback and chosen.base_url == LOCAL_URL and chosen.token is None
    assert not chosen.remote and not result.reachable
    assert "QGEN_OLLAMA_FALLBACK_URL" in chosen.reason


def test_remote_is_kept_when_it_answers():
    chosen, result = remote.select_backend(config(fallback_url=LOCAL_URL),
                                           transport=health_transport(True))
    assert not chosen.fallback and chosen.remote and chosen.token == TOKEN and result.reachable


def test_without_fallback_the_remote_is_kept_even_when_down():
    chosen, result = remote.select_backend(config(), transport=health_transport(False))
    assert chosen.base_url == REMOTE_URL and not result.reachable


def test_one_probe_decides_for_every_client_built_within_the_ttl():
    probes, now = [], [100.0]
    cfg = config(fallback_url=LOCAL_URL)
    transport = health_transport(False, probes)
    for _ in range(3):
        chosen, _ = remote.select_backend(cfg, transport=transport, clock=lambda: now[0])
        assert chosen.fallback
    assert len(probes) == 1
    now[0] += remote.HEALTH_TTL_S + 1
    remote.select_backend(cfg, transport=transport, clock=lambda: now[0])
    assert len(probes) == 2


def test_bind_moves_a_client_to_the_fallback_and_keeps_it_there():
    cfg = config(fallback_url=LOCAL_URL)
    binding = remote.bind(None, cfg, transport=health_transport(False))
    assert binding.fallback and binding.base_url == LOCAL_URL
    remote.clear_health_cache()
    later = remote.bind(None, cfg, transport=health_transport(True))
    assert not later.fallback and later.base_url == REMOTE_URL
    assert binding.base_url == LOCAL_URL  # a built client never switches


def test_probe_reports_a_rejected_token():
    def handler(request):
        return httpx.Response(401, json={"error": "missing or invalid bearer token"})

    result = remote.probe(remote.Binding(REMOTE_URL, token=TOKEN, remote=True),
                          transport=httpx.MockTransport(handler))
    assert not result.reachable and "401" in result.error and TOKEN not in result.error


# --- model identity --------------------------------------------------------------------------

LOCK = {"models": [
    {"name": "hf.co/org/gen-gguf:Q4_K_M", "roles": ["generator", "checker"], "required": True,
     "digest": "a" * 64},
    {"name": "bge-m3:latest", "roles": ["embedder"], "required": True, "digest": "b" * 64},
    {"name": "gemma3:4b", "roles": ["generator"], "required": False, "digest": "c" * 64},
]}


def test_matching_digests_give_no_warning():
    checks = remote.check_models({"models": [
        {"name": "hf.co/org/gen-gguf:Q4_K_M", "digest": "a" * 64},
        {"name": "bge-m3:latest", "digest": "b" * 64}]}, LOCK)
    assert [c.state for c in checks] == ["match", "match", "missing"]
    assert remote.warnings_for(checks) == []
    assert not any(c.blocks_dense_search for c in checks)


def test_embedder_mismatch_blocks_dense_search():
    checks = remote.check_models({"models": [
        {"name": "hf.co/org/gen-gguf:Q4_K_M", "digest": "a" * 64},
        {"name": "bge-m3", "digest": "sha256:" + "f" * 64}]}, LOCK)
    embedder = checks[1]
    assert embedder.state == "mismatch" and embedder.blocks_dense_search
    warnings = remote.warnings_for(checks)
    assert len(warnings) == 1 and warnings[0].startswith("Embedder bge-m3:latest")


def test_generator_mismatch_is_only_a_warning():
    checks = remote.check_models({"models": [
        {"name": "hf.co/org/gen-gguf:Q4_K_M", "digest": "0" * 64},
        {"name": "bge-m3:latest", "digest": "b" * 64}]}, LOCK)
    assert checks[0].state == "mismatch" and not checks[0].blocks_dense_search
    assert "results may differ" in remote.warnings_for(checks)[0]


def test_status_reports_backend_round_trip_and_digest_state():
    def handler(request):
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        return httpx.Response(200, json={"models": [
            {"name": "hf.co/org/gen-gguf:Q4_K_M", "digest": "a" * 64},
            {"name": "bge-m3:latest", "digest": "9" * 64}]})

    state = remote.status(config(), transport=httpx.MockTransport(handler), lock=LOCK)
    assert state["backend"] == "remote" and state["reachable"] and state["url"] == REMOTE_URL
    assert state["round_trip_ms"] is not None and state["version"] == "0.40.19"
    assert state["dense_search_blocked"] is True
    assert [m["state"] for m in state["models"]] == ["match", "mismatch", "missing"]
    assert TOKEN not in json.dumps(state)


def test_status_with_fallback_active_says_local():
    def handler(request):
        if request.url.host.startswith("pod123"):
            raise httpx.ConnectError("down")
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        return httpx.Response(200, json={"models": [{"name": "bge-m3:latest", "digest": "b" * 64}]})

    state = remote.status(config(fallback_url=LOCAL_URL), transport=httpx.MockTransport(handler),
                          lock=LOCK)
    assert state["backend"] == "local" and state["fallback"]["active"] and state["reachable"]
    assert state["url"] == "http://127.0.0.1:11434"


def test_status_when_unreachable_and_no_fallback():
    def handler(request):
        raise httpx.ConnectError("down")

    state = remote.status(config(), transport=httpx.MockTransport(handler), lock=LOCK)
    assert state["backend"] == "remote" and not state["reachable"] and state["models"] == []


def test_dense_search_block_reason_is_cached_and_explains_the_mismatch(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        return httpx.Response(200, json={"models": [{"name": "bge-m3:latest", "digest": "9" * 64}]})

    monkeypatch.setattr(remote, "load_lock", lambda path=None: LOCK)
    transport = httpx.MockTransport(handler)
    first = remote.dense_search_block_reason(config(), transport=transport, clock=lambda: 0.0)
    again = remote.dense_search_block_reason(config(), transport=transport, clock=lambda: 1.0)
    assert first == again and first.startswith("Embedder bge-m3:latest")
    assert calls.count("/api/tags") == 1


def local_tags_transport(calls: list | None = None) -> httpx.MockTransport:
    """
    @param calls list that gets each requested path
    @return a transport where every server answers and lists a bge-m3 whose digest is not the lock's
    """
    def handler(request):
        if calls is not None:
            calls.append(request.url.path)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        return httpx.Response(200, json={"models": [{"name": "bge-m3:latest", "digest": "9" * 64}]})

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("url", [LOCAL_URL, "http://localhost:11434"])
def test_local_mode_never_blocks_dense_search(url, monkeypatch):
    monkeypatch.setattr(remote, "load_lock", lambda path=None: LOCK)
    calls = []
    cfg = remote.RemoteConfig(url=url, token=TOKEN)
    assert not cfg.remote
    assert remote.dense_search_block_reason(cfg, transport=local_tags_transport(calls)) is None
    assert calls == []  # no probe and no model list in local mode


def test_local_status_lists_models_without_blocking_or_warnings():
    cfg = remote.RemoteConfig(url=LOCAL_URL)
    state = remote.status(cfg, transport=local_tags_transport(), lock=LOCK)
    assert state["backend"] == "local" and state["reachable"]
    assert state["dense_search_blocked"] is False and state["warnings"] == []
    assert state["lock_checked"] is False
    assert [m["state"] for m in state["models"]] == ["missing", "mismatch", "missing"]


def test_local_status_without_a_lock_has_no_warning(monkeypatch):
    def broken(path=None):
        raise OSError("no lock")

    monkeypatch.setattr(remote, "load_lock", broken)
    state = remote.status(remote.RemoteConfig(url=LOCAL_URL), transport=local_tags_transport())
    assert state["warnings"] == [] and state["dense_search_blocked"] is False


def test_active_fallback_never_blocks_dense_search(monkeypatch):
    def handler(request):
        if request.url.host.startswith("pod123"):
            raise httpx.ConnectError("down")
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        return httpx.Response(200, json={"models": [{"name": "bge-m3:latest", "digest": "9" * 64}]})

    monkeypatch.setattr(remote, "load_lock", lambda path=None: LOCK)
    cfg = config(fallback_url=LOCAL_URL)
    transport = httpx.MockTransport(handler)
    state = remote.status(cfg, transport=transport, lock=LOCK)
    assert state["fallback"]["active"] and state["backend"] == "local"
    assert state["dense_search_blocked"] is False and state["warnings"] == []
    assert remote.dense_search_block_reason(cfg, transport=transport) is None


def test_remote_status_marks_the_lock_as_checked():
    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        return httpx.Response(200, json={"models": [
            {"name": "hf.co/org/gen-gguf:Q4_K_M", "digest": "a" * 64},
            {"name": "bge-m3:latest", "digest": "b" * 64}]})

    state = remote.status(config(), transport=httpx.MockTransport(handler), lock=LOCK)
    assert state["lock_checked"] is True and state["dense_search_blocked"] is False
    assert state["warnings"] == []


def test_committed_lock_parses_and_names_every_role():
    lock = remote.load_lock()
    roles = {role for m in lock["models"] if m["required"] for role in m["roles"]}
    assert {"generator", "checker", "embedder", "ocr"} <= roles
    assert all(len(m["digest"]) == 64 for m in lock["models"])


# --- integration: the real gateway in front of a fake Ollama ---------------------------------

def load_gateway():
    """
    @return deploy/runpod/gateway.py as a module
    """
    path = ROOT / "deploy" / "runpod" / "gateway.py"
    spec = importlib.util.spec_from_file_location("qgen_gateway_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeOllama(BaseHTTPRequestHandler):
    """Streams a chat reply in timed pieces, like Ollama; records what reached it."""

    protocol_version = "HTTP/1.1"
    seen: list[dict] = []
    PIECES = ["Sa", "wat", "dee"]
    GAP_S = 0.3

    def log_message(self, *args):
        pass

    def do_GET(self):
        FakeOllama.seen.append({"path": self.path, "auth": self.headers.get("Authorization")})
        body = json.dumps({"version": "0.40.19"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        FakeOllama.seen.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                "payload": payload})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        lines = chat_lines(self.PIECES).splitlines(keepends=True)
        for i, line in enumerate(lines):
            data = line.encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()
            if i < len(lines) - 1:
                time.sleep(self.GAP_S)
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


@pytest.fixture
def gateway_url():
    gateway = load_gateway()
    FakeOllama.seen = []
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    upstream.daemon_threads = True
    server = gateway.make_server(TOKEN, "127.0.0.1", 0,
                                 f"http://127.0.0.1:{upstream.server_address[1]}", quiet=True)
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (upstream, server)]
    for t in threads:
        t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    for s in (server, upstream):
        s.shutdown()
        s.server_close()


def test_gateway_rejects_requests_without_or_with_a_wrong_token(gateway_url):
    with httpx.Client(base_url=gateway_url, timeout=10) as http:
        missing = http.post("/api/chat", json={"model": "m"})
        wrong = http.post("/api/chat", json={"model": "m"},
                          headers={"Authorization": f"Bearer {OTHER}"})
        basic = http.get("/api/version", headers={"Authorization": f"Basic {TOKEN}"})
    assert missing.status_code == wrong.status_code == basic.status_code == 401
    assert missing.headers["www-authenticate"].startswith("Bearer")
    assert missing.json() == {"error": "missing or invalid bearer token"}
    assert FakeOllama.seen == []  # nothing reached Ollama


def test_gateway_streams_a_reply_with_the_token(gateway_url):
    binding = remote.Binding(gateway_url, token=TOKEN, remote=True)
    arrivals = []
    with binding.client(timeout=30) as http:
        started = time.monotonic()
        body = {"model": "m", "messages": [], "stream": True}
        with http.stream("POST", "/api/chat", json=body) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                if line.strip():
                    arrivals.append(time.monotonic() - started)
    # Unbuffered: the first piece arrives well before the last one is written (3 gaps of 0.3 s).
    assert len(arrivals) == 4 and arrivals[0] < arrivals[-1] - 0.5

    with binding.client(timeout=30) as http:
        data, _ = remote.post_json(http, "/api/chat", {"model": "m", "messages": []},
                                   binding=binding)
    assert data["message"]["content"] == "Sawatdee" and data["eval_count"] == 3
    assert all(s["auth"] is None for s in FakeOllama.seen)  # the token never reaches Ollama
    assert FakeOllama.seen[-1]["payload"]["stream"] is True


def test_gateway_refuses_model_management_routes(gateway_url):
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with httpx.Client(base_url=gateway_url, timeout=10, headers=headers) as http:
        pull = http.post("/api/pull", json={"model": "x"})
        delete = http.request("DELETE", "/api/delete", json={"model": "x"})
        version = http.get("/api/version")
    assert pull.status_code == delete.status_code == 403
    assert version.status_code == 200 and version.json() == {"version": "0.40.19"}


def test_gateway_refusals_with_a_body_always_reach_the_client(gateway_url):
    # A refused request's body is drained before the close; unread input would make the socket
    # reset, and the client would sometimes see a connection error instead of 401/403.
    body = {"model": "m", "prompt": "x" * 4000}
    for _ in range(40):
        with httpx.Client(base_url=gateway_url, timeout=10) as http:
            refused = http.post("/api/pull", json=body,
                                headers={"Authorization": f"Bearer {TOKEN}"})
            missing = http.post("/api/chat", json=body)
        assert refused.status_code == 403 and missing.status_code == 401
    assert FakeOllama.seen == []


def test_gateway_answers_502_when_ollama_is_down():
    gateway = load_gateway()
    probe_server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    dead_port = probe_server.server_address[1]
    probe_server.server_close()
    server = gateway.make_server(TOKEN, "127.0.0.1", 0, f"http://127.0.0.1:{dead_port}", quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        binding = remote.Binding(f"http://127.0.0.1:{server.server_address[1]}", token=TOKEN,
                                 remote=True)
        with binding.client(timeout=10) as http:
            with pytest.raises(remote.RemoteError) as caught:
                remote.post_json(http, "/api/chat", {"model": "m"}, binding=binding,
                                 sleep=lambda s: None)
        assert caught.value.status == 502 and caught.value.attempts == 3
    finally:
        server.shutdown()
        server.server_close()


def test_gateway_needs_a_long_token():
    gateway = load_gateway()
    with pytest.raises(ValueError):
        gateway.make_server("short", "127.0.0.1", 0)
    assert gateway.token_matches(f"bearer {TOKEN}", TOKEN)
    assert not gateway.token_matches(None, TOKEN)
    assert not gateway.token_matches(f"Bearer {TOKEN}x", TOKEN)


# --- client wiring: qgen.llm, qgen.embed and qgen.ocr on a remote QGEN_OLLAMA_URL -------------

@pytest.fixture
def remote_env(monkeypatch):
    monkeypatch.setenv("QGEN_OLLAMA_URL", REMOTE_URL)
    monkeypatch.setenv("QGEN_OLLAMA_TOKEN", TOKEN)
    monkeypatch.delenv("QGEN_OLLAMA_FALLBACK_URL", raising=False)


def test_ollama_client_streams_with_the_token_on_the_remote(remote_env):
    from qgen.llm import OllamaClient

    seen = []

    def handler(request):
        seen.append((request.headers.get("authorization"), json.loads(request.content)))
        return httpx.Response(200, text=chat_lines(["{\"a\":", " 1}"]))

    client = OllamaClient("m", REMOTE_URL, transport=httpx.MockTransport(handler))
    result = client.chat([{"role": "user", "content": "hi"}], seed=3)
    assert result.text == '{"a": 1}' and result.json() == {"a": 1}
    assert result.prompt_tokens == 11 and result.completion_tokens == 2
    assert seen[0][0] == f"Bearer {TOKEN}" and seen[0][1]["stream"] is True
    assert seen[0][1]["options"]["seed"] == 3


def test_ollama_client_on_the_local_default_is_unchanged(remote_env):
    from qgen.llm import OllamaClient

    seen = []

    def handler(request):
        seen.append((request.headers.get("authorization"), json.loads(request.content)))
        return httpx.Response(200, json={"model": "m", "message": {"content": "x"}})

    OllamaClient("m", transport=httpx.MockTransport(handler)).chat([])
    assert seen == [(None, seen[0][1])] and seen[0][1]["stream"] is False


def test_remote_failure_becomes_llm_error_without_the_token(remote_env, monkeypatch):
    from qgen.llm import LLMError, OllamaClient

    monkeypatch.setattr(remote, "BACKOFF_S", 0.0)

    def handler(request):
        raise httpx.ConnectError(f"refused {TOKEN}")

    client = OllamaClient("m", REMOTE_URL, transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as caught:
        client.chat([])
    assert "after 3 tries" in str(caught.value) and TOKEN not in str(caught.value)


def test_embedder_sends_the_token_and_retries_on_the_remote(remote_env, monkeypatch):
    from qgen.embed import Embedder

    monkeypatch.setattr(remote, "BACKOFF_S", 0.0)
    statuses = iter([503, 200])
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        status = next(statuses)
        if status != 200:
            return httpx.Response(status)
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0] for _ in texts]})

    embedder = Embedder("custom-embed", REMOTE_URL, transport=httpx.MockTransport(handler))
    vectors = embedder.embed_documents(["a", "b"])
    assert vectors.shape == (2, 2) and seen == [f"Bearer {TOKEN}"] * 2


def test_ocr_on_the_remote_maps_a_repeat_cut_off_to_an_aborted_page(remote_env):
    from qgen.ocr import OllamaOcr

    def handler(request):
        body = json.dumps({"error": "prediction aborted, token repeat limit reached"}) + "\n"
        return httpx.Response(200, text=body)

    page = OllamaOcr(None, REMOTE_URL, transport=httpx.MockTransport(handler)).read(b"png")
    assert page.aborted and page.text == ""


def test_ocr_on_the_remote_reads_a_streamed_page(remote_env):
    from qgen.ocr import OllamaOcr

    def handler(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, text=chat_lines(["Line one", "\nLine two"]))

    page = OllamaOcr(None, REMOTE_URL, transport=httpx.MockTransport(handler)).read(b"png")
    assert page.text.startswith("Line one") and not page.aborted
