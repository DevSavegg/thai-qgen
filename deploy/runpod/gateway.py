"""
Authenticating reverse proxy in front of Ollama on the inference pod.

Ollama has no authentication, and a pod's HTTPS proxy URL (https://<pod-id>-<port>.proxy.runpod.net)
is reachable by anyone who knows it. So Ollama listens on 127.0.0.1 only, and this gateway is the
only process on the exposed port:

- Every request must carry `Authorization: Bearer <QGEN_GATEWAY_TOKEN>`; anything else gets 401.
  The comparison is constant-time, and the token is never logged.
- Only the routes qgen uses are forwarded (ALLOWED_ROUTES). Model management (pull, push, create,
  copy, delete, blobs) gets 403, so a leaked token can run the models but cannot replace them.
- Replies are streamed: each chunk Ollama writes is passed on and flushed at once, so a streamed
  /api/chat keeps the HTTPS proxy's idle timer reset and the client sees tokens as they come.
  When the client goes away mid-reply, the upstream connection is closed, which makes Ollama stop
  generating.
- Request bodies are capped at MAX_BODY_BYTES (a rendered page for OCR is a few megabytes).

Standard library only: the pod image already has Python 3, so the gateway needs no install step
and no binary download, and the same file runs in the local integration test
(backend/tests/test_remote.py).

    QGEN_GATEWAY_TOKEN=<token> python3 gateway.py --port 8080 --upstream http://127.0.0.1:11434
"""

from __future__ import annotations

import argparse
import hmac
import http.client
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

TOKEN_ENV = "QGEN_GATEWAY_TOKEN"
"""Environment variable holding the bearer token clients must send."""

MIN_TOKEN_CHARS = 24
"""Shortest token the gateway accepts at start-up (launch_inference.py token makes 43)."""

DEFAULT_PORT = 8080
"""Port the gateway listens on; the pod exposes it as `<port>/http`."""

DEFAULT_UPSTREAM = "http://127.0.0.1:11434"
"""Where Ollama listens inside the pod."""

ALLOWED_ROUTES = frozenset({
    ("GET", "/"), ("HEAD", "/"),
    ("GET", "/api/version"), ("GET", "/api/tags"), ("GET", "/api/ps"),
    ("POST", "/api/show"), ("POST", "/api/chat"), ("POST", "/api/generate"),
    ("POST", "/api/embed"), ("POST", "/api/embeddings"),
})
"""(method, path) pairs forwarded to Ollama: inference, model listing and metadata."""

MAX_BODY_BYTES = 64 * 1024 * 1024
"""Largest request body forwarded."""

UPSTREAM_TIMEOUT_S = 600.0
"""Longest wait for the next bytes from Ollama (a cold model load plus a long prompt)."""

DRAIN_MAX_BYTES = 64 * 1024
"""A refused request's body up to this size is read and dropped before the error is sent, so the
client receives the error instead of a connection reset (closing a socket with unread input resets
it). Larger or chunked bodies are not read; the connection is just closed."""

CHUNK_BYTES = 64 * 1024
"""Most bytes read from Ollama before they are passed on."""

HOP_BY_HOP = frozenset({"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
                        "te", "trailer", "trailers", "transfer-encoding", "upgrade"})
"""Headers that belong to one connection and are never forwarded."""

NOT_FORWARDED = HOP_BY_HOP | {"authorization", "host", "content-length"}
"""Request headers the gateway drops or sets itself; the token never reaches Ollama."""


def token_matches(header: str | None, token: str) -> bool:
    """
    @param header the request's Authorization header, or None
    @param token the expected token
    @return whether the header is `Bearer <token>` (scheme case-insensitive, constant-time compare)
    """
    if not header:
        return False
    scheme, _, given = header.strip().partition(" ")
    if scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(given.strip().encode("utf-8"), token.encode("utf-8"))


class GatewayServer(ThreadingHTTPServer):
    """
    The listening server; holds the token and the upstream address for the handlers.

    @param address (host, port) to listen on; port 0 picks a free port
    @param token the bearer token clients must send
    @param upstream Ollama's base URL
    @param quiet do not write access lines to stderr
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], token: str, upstream: str = DEFAULT_UPSTREAM,
                 *, quiet: bool = False):
        """
        @param address (host, port) to listen on
        @param token the bearer token clients must send
        @param upstream Ollama's base URL (plain http)
        @param quiet suppress the per-request log lines
        @throws ValueError when upstream is not an http URL with a host
        """
        parts = urlsplit(upstream)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("upstream must be an http:// URL")
        self.token = token
        self.upstream_host = parts.hostname
        self.upstream_port = parts.port or 80
        self.quiet = quiet
        super().__init__(address, GatewayHandler)


class GatewayHandler(BaseHTTPRequestHandler):
    """Handles one request: authenticate, check the route, forward, stream the reply back."""

    protocol_version = "HTTP/1.1"
    server: GatewayServer
    server_version = "qgen-gateway"
    sys_version = ""

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        """Forwards a GET."""
        self._handle()

    def do_HEAD(self) -> None:  # noqa: N802
        """Forwards a HEAD."""
        self._handle()

    def do_POST(self) -> None:  # noqa: N802
        """Forwards a POST."""
        self._handle()

    def do_PUT(self) -> None:  # noqa: N802
        """Refuses a PUT (no allowed route uses it) after authentication."""
        self._handle()

    def do_DELETE(self) -> None:  # noqa: N802
        """Refuses a DELETE (model deletion is not exposed) after authentication."""
        self._handle()

    def log_message(self, format: str, *args) -> None:  # noqa: A002 (http.server signature)
        """
        Writes one access line to stderr (method, path, status); headers and bodies are never
        logged.

        @param format the format string from http.server
        @param args its arguments
        """
        if not self.server.quiet:
            sys.stderr.write(f"gateway: {self.address_string()} {format % args}\n")

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """
        @param code the status sent
        @param size unused (http.server signature)
        """
        path = urlsplit(self.path).path
        self.log_message("%s %s %s", self.command, path, str(code))

    def _reply(self, status: int, message: str, extra: dict[str, str] | None = None, *,
               body_read: bool = False) -> None:
        """
        Sends a small JSON error in Ollama's shape ({"error": ...}) and closes the connection.

        @param status the HTTP status
        @param message the error text
        @param extra more headers
        @param body_read true when the request body was already read (else a small one is drained
               first, see DRAIN_MAX_BYTES)
        """
        body = json.dumps({"error": message}).encode("utf-8")
        if not body_read:
            self._discard_body()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _discard_body(self) -> None:
        """
        Reads and drops the current request's body when it is small (DRAIN_MAX_BYTES) and sent with
        a Content-Length, so that closing the connection afterwards does not reset it before the
        client has read the reply.
        """
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return
        if 0 < length <= DRAIN_MAX_BYTES:
            try:
                self.rfile.read(length)
            except OSError:
                pass

    def _handle(self) -> None:
        """Authenticates, filters and forwards the current request."""
        if not token_matches(self.headers.get("Authorization"), self.server.token):
            self._reply(401, "missing or invalid bearer token",
                        {"WWW-Authenticate": 'Bearer realm="qgen-gateway"'})
            return
        path = urlsplit(self.path).path
        if (self.command, path) not in ALLOWED_ROUTES:
            self._reply(403, f"{self.command} {path} is not available through the gateway")
            return
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self._reply(411, "send the request body with a Content-Length")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._reply(400, "bad Content-Length")
            return
        if length < 0 or length > MAX_BODY_BYTES:
            self._reply(413, f"request body over {MAX_BODY_BYTES} bytes")
            return
        body = self.rfile.read(length) if length else None
        self._forward(body)

    def _forward(self, body: bytes | None) -> None:
        """
        Sends the request to Ollama and streams the reply back.

        @param body the request body, or None
        """
        headers = {k: v for k, v in self.headers.items() if k.lower() not in NOT_FORWARDED}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        upstream = http.client.HTTPConnection(self.server.upstream_host, self.server.upstream_port,
                                              timeout=UPSTREAM_TIMEOUT_S)
        try:
            try:
                upstream.request(self.command, self.path, body=body, headers=headers)
                resp = upstream.getresponse()
            except OSError:
                self._reply(502, "the model server is not answering (still starting?)",
                            body_read=True)
                return
            self._relay(resp)
        finally:
            upstream.close()

    def _relay(self, resp: http.client.HTTPResponse) -> None:
        """
        Copies Ollama's reply to the client, flushing after every chunk.

        @param resp Ollama's response
        """
        self.send_response(resp.status, resp.reason)
        length = resp.getheader("Content-Length")
        chunked_upstream = "chunked" in (resp.getheader("Transfer-Encoding") or "").lower()
        for key, value in resp.getheaders():
            if key.lower() not in HOP_BY_HOP and key.lower() != "content-length":
                self.send_header(key, value)
        no_body = self.command == "HEAD" or resp.status in (204, 304) or 100 <= resp.status < 200
        if no_body:
            self.send_header("Content-Length", length or "0")
            self.end_headers()
            return
        use_chunked = chunked_upstream or length is None
        if use_chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", length)
        self.end_headers()
        try:
            while True:
                piece = resp.read1(CHUNK_BYTES)
                if not piece:
                    break
                if use_chunked:
                    self.wfile.write(f"{len(piece):x}\r\n".encode("ascii") + piece + b"\r\n")
                else:
                    self.wfile.write(piece)
                self.wfile.flush()
            if use_chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except (OSError, http.client.HTTPException):
            # Ollama broke off mid-reply: end the client connection so it sees an incomplete reply
            # (and retries) instead of waiting.
            self.close_connection = True


def make_server(token: str, host: str = "0.0.0.0", port: int = DEFAULT_PORT,
                upstream: str = DEFAULT_UPSTREAM, *, quiet: bool = False) -> GatewayServer:
    """
    @param token the bearer token clients must send
    @param host address to listen on
    @param port port to listen on; 0 picks a free port
    @param upstream Ollama's base URL
    @param quiet do not write access lines
    @return the server, bound and ready for serve_forever()
    @throws ValueError if the token is shorter than MIN_TOKEN_CHARS or upstream is not http://
    """
    if len(token or "") < MIN_TOKEN_CHARS:
        raise ValueError(f"{TOKEN_ENV} must be at least {MIN_TOKEN_CHARS} characters")
    return GatewayServer((host, port), token, upstream, quiet=quiet)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    p = argparse.ArgumentParser(description="Bearer-token gateway in front of Ollama.")
    p.add_argument("--host", default="0.0.0.0", help="address to listen on (default 0.0.0.0)")
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("QGEN_GATEWAY_PORT", DEFAULT_PORT)))
    p.add_argument("--upstream", default=os.environ.get("QGEN_GATEWAY_UPSTREAM", DEFAULT_UPSTREAM),
                   help="Ollama's URL inside the pod")
    p.add_argument("--quiet", action="store_true", help="no access lines")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Runs the gateway until interrupted.

    @param argv command-line arguments, or None for sys.argv
    @return 0 after an interrupt, 2 when the token is missing or too short
    """
    args = parse_args(argv)
    token = (os.environ.get(TOKEN_ENV) or "").strip()
    try:
        server = make_server(token, args.host, args.port, args.upstream, quiet=args.quiet)
    except ValueError as e:
        print(f"gateway: {e}", file=sys.stderr)
        return 2
    print(f"gateway: listening on {args.host}:{server.server_address[1]}, forwarding to "
          f"{args.upstream}", file=sys.stderr, flush=True)
    started = time.monotonic()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print(f"gateway: stopped after {time.monotonic() - started:.0f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
