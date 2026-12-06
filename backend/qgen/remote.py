"""
Remote inference: the Ollama HTTP API on a GPU pod, behind the authenticating gateway in
deploy/runpod/gateway.py (runbook: docs/deploy-runpod.md).

All four model roles (generator, checker, embedder, OCR) reach Ollama through one setting,
QGEN_OLLAMA_URL. This module adds what a server across the internet needs and a local one does not:

- Authentication. QGEN_OLLAMA_TOKEN is sent as `Authorization: Bearer <token>` on every request to
  the QGEN_OLLAMA_URL origin and to no other host. The token is never logged; every error message
  built here passes through redact().
- Streaming. Remote /api/chat and /api/generate calls use `stream: true` and the reply is assembled
  here (assemble_stream), so no single HTTP response waits longer than the HTTPS proxy's idle limit
  (PROXY_TIMEOUT_S). Every other URL (the local Ollama, the fallback, test servers) keeps the
  non-streaming request without retries, so local results stay byte-identical to before.
- Retries. RETRY_ATTEMPTS tries with exponential backoff (BACKOFF_S, doubled each time) on connect
  errors, read timeouts, broken streams and RETRY_STATUSES. Callers send a fixed seed where they
  already do, so a retry asks the same question.
- Fallback. With QGEN_OLLAMA_FALLBACK_URL set (normally the local Ollama), select_backend() checks
  the remote server and returns the fallback while the remote is down. Clients take their URL once,
  when they are built (bind()), so a job never switches backends mid-run.
- Model identity. deploy/runpod/models.lock.json records each model's Ollama digest. While jobs use
  the remote server, check_models() compares its /api/tags with the lock: an embedder mismatch
  blocks dense search (the stored vectors were made with the locked weights, and vectors from
  different weights cannot be compared), any other mismatch is a warning. A local server (no remote
  configured, or the fallback while the remote is down) is never compared: its stored vectors came
  from its own weights, so local behaviour is unchanged.

status() combines the above into one report (fallback state, digest checks, warnings);
dense_search_block_reason() is the cached answer retrieval needs before it runs dense search.
GET /api/health builds its inference field from bind() and fetch_tags() (qgen_api.health), so
it asks the same server with the same token as the jobs.

Settings: QGEN_OLLAMA_URL and QGEN_OLLAMA_FALLBACK_URL come from the process environment (as
qgen.pipeline.DEFAULT_OLLAMA_URL does); QGEN_OLLAMA_TOKEN comes from the environment, then from the
repository's .env file; QGEN_MODELS_LOCK overrides the lock file's path.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[2]
"""Repository root (backend/qgen/remote.py sits two levels below it)."""

ENV_FILE = ROOT / ".env"
"""Git-ignored file that may hold QGEN_OLLAMA_TOKEN."""

LOCK_PATH = ROOT / "deploy" / "runpod" / "models.lock.json"
"""Model identities the pod was provisioned from (deploy/runpod/make_lock.py writes it)."""

URL_ENV = "QGEN_OLLAMA_URL"
TOKEN_ENV = "QGEN_OLLAMA_TOKEN"
FALLBACK_ENV = "QGEN_OLLAMA_FALLBACK_URL"
LOCK_ENV = "QGEN_MODELS_LOCK"

DEFAULT_URL = "http://127.0.0.1:11434"
"""Where Ollama listens when QGEN_OLLAMA_URL is not set (same default as qgen.pipeline)."""

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0", ""})
"""Hosts treated as this machine: a QGEN_OLLAMA_URL on one of them is not remote. 0.0.0.0 (a
client connecting to it reaches the local host) and an empty host are included. This is the only
such set: qgen_api.health decides local or remote through bind() as well."""

STREAMED_PATHS = frozenset({"/api/chat", "/api/generate"})
"""Endpoints that are switched to `stream: true` for a remote server."""

RETRY_STATUSES = frozenset({502, 503, 504, 524})
"""
Statuses retried for a remote server: bad gateway and service unavailable while the pod or its
proxy restarts, gateway timeout, and 524 (the HTTPS proxy closed a request that ran too long).
"""

RETRY_ATTEMPTS = 3
"""Tries per request, the first one included."""

BACKOFF_S = 1.0
"""Wait before the second try; doubled before each further try (1 s, then 2 s)."""

PROXY_TIMEOUT_S = 100.0
"""The pod's HTTPS proxy closes a request after this many seconds without a response."""

REMOTE_READ_TIMEOUT_S = 90.0
"""Longest wait for the next bytes from a remote server; below PROXY_TIMEOUT_S, so a stalled
stream is retried by this client before the proxy answers 524."""

REMOTE_CONNECT_TIMEOUT_S = 10.0
"""Longest wait for a TCP and TLS connection to a remote server."""

HEALTH_TIMEOUT_S = 5.0
"""Timeout of the health probe (GET /api/version)."""

HEALTH_TTL_S = 30.0
"""How long one health probe decides the backend; clients built within this window agree."""

REDACTED = "<redacted>"
"""What a secret is replaced with in messages."""

_BEARER_RE = re.compile(r"(?i)(bearer\s+)[^\s\"',;]+")
_USERINFO_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@]+@")


class RemoteError(RuntimeError):
    """
    A request to the inference server failed. qgen.llm, qgen.embed and qgen.ocr turn it into
    their LLMError, so callers see one error type.

    @param message what went wrong, already redacted
    @param status the HTTP status, or None for a transport failure
    @param detail the server's error text (Ollama's "error" field), already redacted
    @param attempts how many tries were made
    @param retryable whether another try could succeed
    """

    def __init__(self, message: str, *, status: int | None = None, detail: str = "",
                 attempts: int = 1, retryable: bool = False):
        """
        @param message the redacted message
        @param status HTTP status, or None for a network error
        @param detail redacted reply text
        @param attempts how many tries were made
        @param retryable whether another try could succeed
        """
        super().__init__(message)
        self.status = status
        self.detail = detail
        self.attempts = attempts
        self.retryable = retryable


def redact(text: str, *secrets: str | None) -> str:
    """
    Removes secrets from a message: each given secret, any `Bearer <value>`, and user:password
    parts of URLs.

    @param text the message
    @param secrets values to hide wherever they occur (None and values under 4 characters are
           skipped, so redaction never mangles ordinary words)
    @return the message with every secret replaced by REDACTED
    """
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, REDACTED)
    text = _BEARER_RE.sub(lambda m: m.group(1) + REDACTED, text)
    return _USERINFO_RE.sub(lambda m: m.group(1) + REDACTED + "@", text)


def read_setting(name: str, env: Mapping[str, str] | None = None,
                 dotenv: Path | None = ENV_FILE) -> str | None:
    """
    Reads one setting from the environment, then from a .env file, without printing it.

    @param name the variable name
    @param env environment to read (default os.environ)
    @param dotenv .env file to fall back to, or None to skip it
    @return the stripped value, or None if neither place sets it to something non-empty
    """
    env = os.environ if env is None else env
    value = (env.get(name) or "").strip()
    if value:
        return value
    if dotenv is not None and dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            key, sep, raw = line.strip().partition("=")
            if sep and key.strip().removeprefix("export ").strip() == name:
                return raw.strip().strip('"').strip("'") or None
    return None


def origin(url: str) -> str:
    """
    @param url an absolute http(s) URL
    @return its scheme, host and port ("https://abc-8080.proxy.runpod.net"), lower-case, without
            user info, path or query; safe to show in a status
    """
    parts = urlsplit(url.strip())
    scheme = (parts.scheme or "http").lower()
    host = (parts.hostname or "").lower()
    port = parts.port or (443 if scheme == "https" else 80)
    shown_host = f"[{host}]" if ":" in host else host
    default_port = (scheme == "https" and port == 443) or (scheme == "http" and port == 80)
    return f"{scheme}://{shown_host}" + ("" if default_port else f":{port}")


def is_loopback(url: str) -> bool:
    """
    @param url an absolute http(s) URL
    @return true when the host is this machine (LOOPBACK_HOSTS)
    """
    return (urlsplit(url.strip()).hostname or "").lower() in LOOPBACK_HOSTS


@dataclass(frozen=True)
class RemoteConfig:
    """
    The remote-inference settings.

    @param url the configured Ollama URL (QGEN_OLLAMA_URL)
    @param token the gateway token for that URL (QGEN_OLLAMA_TOKEN), or None
    @param fallback_url the server to use while url is down (QGEN_OLLAMA_FALLBACK_URL), or None
    @param lock_path the models.lock.json to compare digests with
    """

    url: str = DEFAULT_URL
    token: str | None = field(default=None, repr=False)
    fallback_url: str | None = None
    lock_path: Path = LOCK_PATH

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None,
                 dotenv: Path | None = ENV_FILE) -> RemoteConfig:
        """
        @param env environment to read (default os.environ)
        @param dotenv .env file the token may come from, or None
        @return the settings
        """
        env = os.environ if env is None else env
        url = (env.get(URL_ENV) or "").strip() or DEFAULT_URL
        fallback = (env.get(FALLBACK_ENV) or "").strip() or None
        lock = (env.get(LOCK_ENV) or "").strip()
        return cls(url=url, token=read_setting(TOKEN_ENV, env, dotenv), fallback_url=fallback,
                   lock_path=Path(lock) if lock else LOCK_PATH)

    @property
    def remote(self) -> bool:
        """True when the configured URL is not this machine."""
        return not is_loopback(self.url)


@dataclass(frozen=True)
class Binding:
    """
    The server one client talks to for its whole life, fixed when the client is built.

    @param base_url the server's URL
    @param token the bearer token for it, or None
    @param remote whether requests are streamed, retried and given remote timeouts
    @param fallback true when this is the fallback server because the remote one was down
    @param reason why the fallback was chosen, or None
    """

    base_url: str
    token: str | None = field(default=None, repr=False)
    remote: bool = False
    fallback: bool = False
    reason: str | None = None

    def headers(self) -> dict[str, str]:
        """
        @return the Authorization header when there is a token, else no headers
        """
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def timeout(self, seconds: float) -> httpx.Timeout | float:
        """
        @param seconds the caller's timeout for one reply
        @return that timeout unchanged for a local server; for a remote one, the same overall
                figure with the connect and per-read waits capped (REMOTE_CONNECT_TIMEOUT_S,
                REMOTE_READ_TIMEOUT_S)
        """
        if not self.remote:
            return seconds
        return httpx.Timeout(seconds, connect=min(seconds, REMOTE_CONNECT_TIMEOUT_S),
                             read=min(seconds, REMOTE_READ_TIMEOUT_S))

    def client(self, *, timeout: float,
               transport: httpx.BaseTransport | None = None) -> httpx.Client:
        """
        Builds the HTTP client. For a local binding this is exactly
        httpx.Client(base_url=..., timeout=..., transport=...), as before remote support.

        @param timeout seconds to wait for one reply
        @param transport replacement transport (tests)
        @return the client
        """
        if not self.remote and not self.token:
            return httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)
        return httpx.Client(base_url=self.base_url, headers=self.headers(),
                            timeout=self.timeout(timeout), transport=transport)

    def redact(self, text: str) -> str:
        """
        @param text a message that may contain the token
        @return the message with secrets removed (see the module function redact)
        """
        return redact(text, self.token)


@dataclass(frozen=True)
class Probe:
    """
    One health check.

    @param reachable whether GET /api/version answered 200
    @param round_trip_ms its round trip, or None when it failed
    @param version the Ollama version reported, or None
    @param error why it failed (redacted), or None
    """

    reachable: bool
    round_trip_ms: float | None = None
    version: str | None = None
    error: str | None = None


def probe(binding: Binding, *, transport: httpx.BaseTransport | None = None,
          timeout: float = HEALTH_TIMEOUT_S) -> Probe:
    """
    Checks that a server answers, with its token.

    @param binding the server
    @param transport replacement transport (tests)
    @param timeout seconds to wait
    @return the result; never raises
    """
    started = time.perf_counter()
    try:
        with httpx.Client(base_url=binding.base_url, headers=binding.headers(), timeout=timeout,
                          transport=transport) as http:
            resp = http.get("/api/version")
    except httpx.HTTPError as e:
        return Probe(False, error=binding.redact(f"{type(e).__name__}: {e}"))
    rtt_ms = round((time.perf_counter() - started) * 1000, 1)
    if resp.status_code == 401:
        return Probe(False, rtt_ms,
                     error=f"the gateway rejected the token (401): check {TOKEN_ENV}")
    if not resp.is_success:
        return Probe(False, rtt_ms, error=binding.redact(f"GET /api/version -> {resp.status_code}"))
    try:
        version = resp.json().get("version")
    except ValueError:
        version = None
    return Probe(True, rtt_ms, version=version)


class _HealthCache:
    """Remembers the last probe per server for HEALTH_TTL_S, so one job's clients agree."""

    def __init__(self) -> None:
        """Starts empty."""
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[float, Probe]] = {}

    def get(self, key: str, now: float) -> Probe | None:
        """
        @param key the server's origin
        @param now the current monotonic time
        @return the remembered probe if it is younger than HEALTH_TTL_S, else None
        """
        with self._lock:
            entry = self._entries.get(key)
        if entry and now - entry[0] < HEALTH_TTL_S:
            return entry[1]
        return None

    def put(self, key: str, now: float, result: Probe) -> None:
        """
        @param key the server's origin
        @param now the monotonic time of the probe
        @param result the probe to remember
        """
        with self._lock:
            self._entries[key] = (now, result)

    def clear(self) -> None:
        """Forgets every probe."""
        with self._lock:
            self._entries.clear()


_HEALTH = _HealthCache()


def clear_health_cache() -> None:
    """Forgets every remembered probe and model check (tests, or after the server was restarted)."""
    _HEALTH.clear()
    with _BLOCK_LOCK:
        _BLOCK_CACHE.clear()


def _primary(config: RemoteConfig) -> Binding:
    """
    @param config the settings
    @return the binding for the configured URL, with its token
    """
    return Binding(config.url, token=config.token, remote=config.remote)


def select_backend(config: RemoteConfig | None = None, *,
                   transport: httpx.BaseTransport | None = None,
                   clock: Callable[[], float] = time.monotonic) -> tuple[Binding, Probe]:
    """
    Chooses the server new clients use: the configured one, or the fallback while the configured
    one is down. Without a fallback the configured server is returned even when it is down, and
    the probe says so.

    @param config the settings (default RemoteConfig.from_env())
    @param transport replacement transport for the probes (tests)
    @param clock monotonic clock (tests)
    @return the chosen binding and the probe of the configured server
    """
    config = config or RemoteConfig.from_env()
    primary = _primary(config)
    now = clock()
    key = origin(primary.base_url)
    result = _HEALTH.get(key, now)
    if result is None:
        result = probe(primary, transport=transport)
        _HEALTH.put(key, now, result)
    if result.reachable or not config.fallback_url or origin(config.fallback_url) == key:
        return primary, result
    reason = f"remote server unreachable ({result.error}); using {FALLBACK_ENV}"
    return Binding(config.fallback_url, fallback=True, reason=reason), result


def bind(base_url: str | None = None, config: RemoteConfig | None = None, *,
         transport: httpx.BaseTransport | None = None) -> Binding:
    """
    Fixes the server a client will use. Only a client aimed at the configured QGEN_OLLAMA_URL, when
    that URL is not this machine, gets the remote treatment (token, streaming, retries, remote
    timeouts) and can be moved to the fallback. Any other URL (the local default, a test server, an
    explicit --base-url) gets a plain binding, so those requests are exactly what they were before
    remote support.

    @param base_url the URL the caller was given, or None for the configured one
    @param config the settings (default RemoteConfig.from_env())
    @param transport replacement transport for the health probe (tests)
    @return the binding
    """
    config = config or RemoteConfig.from_env()
    url = base_url or config.url
    if not config.remote or origin(url) != origin(config.url):
        return Binding(url)
    if config.fallback_url:
        chosen, _ = select_backend(config, transport=transport)
        if chosen.fallback:
            return chosen
    return Binding(url, token=config.token, remote=True)


def assemble_stream(lines: Iterable[str], path: str) -> dict[str, Any]:
    """
    Joins a streamed Ollama reply (one JSON object per line) into the object the same request
    returns with `stream: false`: the text pieces are concatenated into message.content (chat)
    or response (generate), thinking pieces likewise, and the counts and durations come from the
    final `done` line.

    @param lines the reply's lines
    @param path "/api/chat" or "/api/generate"
    @return the assembled reply
    @throws RemoteError if a line carries an error (not retryable: Ollama refused the request),
            is not JSON, or the stream ends without a final line (retryable)
    """
    content: list[str] = []
    thinking: list[str] = []
    tool_calls: list[Any] = []
    final: dict[str, Any] | None = None
    for line in lines:
        if not line.strip():
            continue
        try:
            part = json.loads(line)
        except ValueError as e:
            raise RemoteError(f"{path}: the stream carried a line that is not JSON",
                              retryable=True) from e
        if part.get("error"):
            detail = str(part["error"])
            raise RemoteError(f"{path}: {detail}", status=500, detail=detail)
        if path == "/api/chat":
            message = part.get("message") or {}
            content.append(message.get("content") or "")
            thinking.append(message.get("thinking") or "")
            tool_calls.extend(message.get("tool_calls") or [])
        else:
            content.append(part.get("response") or "")
            thinking.append(part.get("thinking") or "")
        if part.get("done"):
            final = part
    if final is None:
        raise RemoteError(f"{path}: the stream ended before the final message", retryable=True)
    reply = dict(final)
    if path == "/api/chat":
        message: dict[str, Any] = {"role": (final.get("message") or {}).get("role", "assistant"),
                                   "content": "".join(content)}
        if any(thinking):
            message["thinking"] = "".join(thinking)
        if tool_calls:
            message["tool_calls"] = tool_calls
        reply["message"] = message
    else:
        reply["response"] = "".join(content)
        if any(thinking):
            reply["thinking"] = "".join(thinking)
    return reply


def _error_detail(resp: httpx.Response) -> str:
    """
    @param resp an error response, already read
    @return Ollama's "error" field, or the body's first 300 characters
    """
    try:
        data = resp.json()
    except ValueError:
        return resp.text[:300]
    if isinstance(data, dict) and data.get("error"):
        return str(data["error"])
    return resp.text[:300]


def _send_once(http: httpx.Client, path: str, payload: dict[str, Any], stream: bool,
               binding: Binding) -> dict[str, Any]:
    """
    Sends one request.

    @param http the client
    @param path the endpoint
    @param payload the JSON body
    @param stream whether to read the reply as a stream
    @param binding the server, for redaction
    @return the decoded (or assembled) reply
    @throws RemoteError for a non-2xx status or a bad stream
    @throws httpx.HTTPError for transport failures (the caller decides whether to retry)
    """
    if stream:
        with http.stream("POST", path, json=payload) as resp:
            if not resp.is_success:
                resp.read()
                raise _status_error(resp, path, binding)
            return assemble_stream(resp.iter_lines(), path)
    resp = http.post(path, json=payload)
    if not resp.is_success:
        raise _status_error(resp, path, binding)
    try:
        return resp.json()
    except ValueError as e:
        raise RemoteError(f"POST {path}: the reply is not JSON", retryable=True) from e


def _status_error(resp: httpx.Response, path: str, binding: Binding) -> RemoteError:
    """
    @param resp an error response, already read
    @param path the endpoint
    @param binding the server, for redaction
    @return the matching RemoteError (retryable for RETRY_STATUSES)
    """
    detail = binding.redact(_error_detail(resp))
    if resp.status_code == 401:
        return RemoteError(f"POST {path} -> 401: the gateway rejected the token; check {TOKEN_ENV}",
                           status=401, detail=detail)
    return RemoteError(f"POST {path} -> {resp.status_code}: {detail}", status=resp.status_code,
                       detail=detail, retryable=resp.status_code in RETRY_STATUSES)


_RETRYABLE_TRANSPORT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout,
                        httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError,
                        httpx.PoolTimeout)
"""Transport failures worth another try: the server or its proxy may be back a second later."""


def post_json(http: httpx.Client, path: str, payload: dict[str, Any], *, binding: Binding,
              stream: bool | None = None, attempts: int | None = None,
              backoff_s: float | None = None,
              sleep: Callable[[float], None] = time.sleep) -> tuple[dict[str, Any], float]:
    """
    POSTs JSON to a remote server with streaming and retries, and returns the decoded reply in
    the shape a non-streaming request returns.

    @param http a client built by binding.client()
    @param path the endpoint, e.g. "/api/chat"
    @param payload the JSON body; it is not modified (a copy gets `stream: true` when streamed)
    @param binding the server the client is bound to
    @param stream force streaming on or off; None streams STREAMED_PATHS on a remote binding
    @param attempts tries in all, the first one included (None for RETRY_ATTEMPTS)
    @param backoff_s wait before the second try, doubled before each further one (None for
           BACKOFF_S)
    @param sleep waits between tries (tests pass a recorder)
    @return the reply and the wall-clock seconds of the successful try
    @throws RemoteError when the server refuses the request, or still fails after every try
            (the message counts the tries and never contains the token)
    """
    if stream is None:
        stream = binding.remote and path in STREAMED_PATHS
    attempts = RETRY_ATTEMPTS if attempts is None else attempts
    backoff_s = BACKOFF_S if backoff_s is None else backoff_s
    body = {**payload, "stream": True} if stream else payload
    last: RemoteError | None = None
    for attempt in range(1, attempts + 1):
        started = time.perf_counter()
        try:
            data = _send_once(http, path, body, stream, binding)
            return data, time.perf_counter() - started
        except RemoteError as e:
            if not e.retryable:
                e.attempts = attempt
                raise
            last = e
        except _RETRYABLE_TRANSPORT as e:
            last = RemoteError(binding.redact(f"POST {path}: {type(e).__name__}: {e}"),
                               retryable=True)
        except httpx.HTTPError as e:
            raise RemoteError(binding.redact(f"POST {path}: {type(e).__name__}: {e}"),
                              attempts=attempt) from e
        if attempt < attempts:
            sleep(backoff_s * 2 ** (attempt - 1))
    assert last is not None
    raise RemoteError(f"{origin(binding.base_url)} kept failing after {attempts} tries: {last}",
                      status=last.status, detail=last.detail, attempts=attempts, retryable=True)


def normalize_name(name: str) -> str:
    """
    @param name an Ollama model name
    @return the name with ":latest" added when it has no tag, as /api/tags lists it
    """
    last = name.rsplit("/", 1)[-1]
    return name if ":" in last else f"{name}:latest"


def load_lock(path: Path | None = None) -> dict[str, Any]:
    """
    @param path the lock file (default LOCK_PATH)
    @return the parsed lock
    @throws OSError if it cannot be read, ValueError if it is not valid JSON
    """
    return json.loads(Path(path or LOCK_PATH).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ModelCheck:
    """
    One locked model compared with what the server has.

    @param name the model's full Ollama name
    @param roles what qgen uses it for ("generator", "checker", "embedder", "ocr")
    @param required whether the app needs it (optional models only inform)
    @param expected the locked digest
    @param actual the server's digest, or None when the server does not have the model
    """

    name: str
    roles: tuple[str, ...]
    required: bool
    expected: str
    actual: str | None

    @property
    def state(self) -> str:
        """"match", "mismatch" or "missing"."""
        if self.actual is None:
            return "missing"
        return "match" if _same_digest(self.actual, self.expected) else "mismatch"

    @property
    def blocks_dense_search(self) -> bool:
        """True for an embedder whose weights are not the locked ones (or are absent)."""
        return "embedder" in self.roles and self.state != "match"

    def to_dict(self) -> dict[str, Any]:
        """
        @return the check as JSON-ready data for the health endpoint
        """
        return {"name": self.name, "roles": list(self.roles), "required": self.required,
                "expected": self.expected, "actual": self.actual, "state": self.state,
                "match": self.state == "match"}


def _same_digest(a: str, b: str) -> bool:
    """
    @param a a digest, with or without the "sha256:" prefix
    @param b another
    @return whether they name the same content
    """
    return a.lower().removeprefix("sha256:") == b.lower().removeprefix("sha256:")


def check_models(tags: Mapping[str, Any], lock: Mapping[str, Any]) -> list[ModelCheck]:
    """
    Compares a server's /api/tags reply with the lock.

    @param tags the /api/tags JSON ({"models": [{"name", "digest", ...}]})
    @param lock the parsed models.lock.json
    @return one check per locked model, in lock order
    """
    present = {normalize_name(m.get("name") or m.get("model") or ""): m.get("digest")
               for m in tags.get("models") or []}
    checks = []
    for entry in lock.get("models") or []:
        name = normalize_name(entry["name"])
        checks.append(ModelCheck(name=name, roles=tuple(entry.get("roles") or ()),
                                 required=bool(entry.get("required", True)),
                                 expected=entry["digest"], actual=present.get(name)))
    return checks


def warnings_for(checks: Iterable[ModelCheck]) -> list[str]:
    """
    @param checks results of check_models
    @return one plain sentence per problem, blocking problems first
    """
    blocking, other = [], []
    for check in checks:
        if check.state == "match" or (check.state == "missing" and not check.required):
            continue
        what = "is missing" if check.state == "missing" else "has different weights than the lock"
        if check.blocks_dense_search:
            blocking.append(f"Embedder {check.name} {what}: dense search over existing lessons is "
                            "off, because vectors from different weights cannot be compared.")
        else:
            roles = ", ".join(check.roles) or "model"
            other.append(f"{roles.capitalize()} {check.name} {what}: results may differ from the "
                         "measured ones.")
    return blocking + other


def fetch_tags(binding: Binding, *, transport: httpx.BaseTransport | None = None,
               timeout: float = HEALTH_TIMEOUT_S) -> dict[str, Any]:
    """
    @param binding the server
    @param transport replacement transport (tests)
    @param timeout seconds to wait
    @return the server's /api/tags reply
    @throws RemoteError if it cannot be read
    """
    try:
        with httpx.Client(base_url=binding.base_url, headers=binding.headers(), timeout=timeout,
                          transport=transport) as http:
            resp = http.get("/api/tags")
    except httpx.HTTPError as e:
        raise RemoteError(binding.redact(f"GET /api/tags: {type(e).__name__}: {e}")) from e
    if not resp.is_success:
        raise RemoteError(binding.redact(f"GET /api/tags -> {resp.status_code}"),
                          status=resp.status_code)
    return resp.json()


def status(config: RemoteConfig | None = None, *, transport: httpx.BaseTransport | None = None,
           lock: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """
    The full model-server status (backend, fallback state, digest checks, warnings). The digest
    comparison only runs while jobs use the remote server; on a local server (no remote configured,
    or the fallback while the remote is down) the installed models are listed with their lock state
    for information, but nothing is blocked and no warning is raised, so local behaviour is the
    same as without remote support.

    @param config the settings (default RemoteConfig.from_env())
    @param transport replacement transport (tests)
    @param lock the parsed lock (default: read config.lock_path; a missing lock skips the
           digest comparison)
    @return {"backend": "remote" | "local", "url": origin only, "reachable", "round_trip_ms",
            "version", "fallback": {"configured", "active", "reason"}, "models": [...],
            "lock_checked", "dense_search_blocked", "warnings": [...], "error"}; never contains
            the token. lock_checked is True only when the remote server's models were compared.
    """
    config = config or RemoteConfig.from_env()
    chosen, primary_probe = select_backend(config, transport=transport)
    used_probe = primary_probe if not chosen.fallback else probe(chosen, transport=transport)
    result: dict[str, Any] = {
        "backend": "remote" if chosen.remote else "local",
        "url": origin(chosen.base_url),
        "reachable": used_probe.reachable,
        "round_trip_ms": used_probe.round_trip_ms,
        "version": used_probe.version,
        "fallback": {"configured": bool(config.fallback_url), "active": chosen.fallback,
                     "reason": chosen.reason},
        "models": [],
        "lock_checked": False,
        "dense_search_blocked": False,
        "warnings": [],
        "error": used_probe.error,
    }
    if not used_probe.reachable:
        return result
    enforce = chosen.remote
    if lock is None:
        try:
            lock = load_lock(config.lock_path)
        except (OSError, ValueError):
            if enforce:
                result["warnings"].append(
                    "No readable models.lock.json: model digests are not checked.")
            return result
    try:
        tags = fetch_tags(chosen, transport=transport)
    except RemoteError as e:
        if enforce:
            result["warnings"].append(f"Model list unavailable: {e}")
        return result
    checks = check_models(tags, lock)
    result["models"] = [c.to_dict() for c in checks]
    if enforce:
        result["lock_checked"] = True
        result["dense_search_blocked"] = any(c.blocks_dense_search for c in checks)
        result["warnings"] = warnings_for(checks)
    return result


_BLOCK_CACHE: dict[str, tuple[float, str | None]] = {}
_BLOCK_LOCK = threading.Lock()


def dense_search_block_reason(config: RemoteConfig | None = None, *,
                              transport: httpx.BaseTransport | None = None,
                              clock: Callable[[], float] = time.monotonic) -> str | None:
    """
    Tells retrieval whether dense search over existing lessons is safe on the server jobs use now:
    it is not when that server is the remote one and its embedder differs from the locked one,
    because the stored vectors were made with the locked weights. A local server never blocks
    (no remote configured, or the fallback active): its vectors came from its own weights. One
    answer is kept for HEALTH_TTL_S.

    @param config the settings (default RemoteConfig.from_env())
    @param transport replacement transport (tests)
    @param clock monotonic clock (tests)
    @return a sentence explaining why dense search is off, or None when it may run (also when the
            server or the lock cannot be read: the embedder's own errors then decide, as before)
    """
    config = config or RemoteConfig.from_env()
    if not config.remote:
        return None
    key = origin(config.url) + "|" + (origin(config.fallback_url) if config.fallback_url else "")
    now = clock()
    with _BLOCK_LOCK:
        cached = _BLOCK_CACHE.get(key)
    if cached and now - cached[0] < HEALTH_TTL_S:
        return cached[1]
    state = status(config, transport=transport)
    reason = None
    if state["backend"] == "remote" and state["dense_search_blocked"]:
        reason = next((w for w in state["warnings"] if w.startswith("Embedder")),
                      "The embedder differs from models.lock.json.")
    with _BLOCK_LOCK:
        _BLOCK_CACHE[key] = (now, reason)
    return reason
