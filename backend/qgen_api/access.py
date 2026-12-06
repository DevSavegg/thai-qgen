"""
Who is asking and what they may reach: the state the app's routes share, the Workspace one
signed-in request gets (its user, that user's space, the worker's view of it, the user's limits),
and the helpers around the session cookie.

- Every path under /api needs a signed-in user except PUBLIC_API_PATHS and PUBLIC_API_PREFIXES
  (the server's require_user middleware); paths outside /api are the web app's files and page,
  which are public. The practice API (/api/practice/<token>, qgen_api.routes.practice) is public:
  such a request has no user, so it gets no Workspace; AppState.shared_set finds the one set its
  token opens, and the answer holds only that set's questions.
- The cookie (SESSION_COOKIE) is HttpOnly, SameSite=Lax, Path=/, and Secure when the request came
  over https: X-Forwarded-Proto: https from a tunnel or proxy, or the request's own scheme.
- The client a failed sign-in is counted against is the first X-Forwarded-For hop when there is
  one (what a tunnel or proxy adds), else the peer address (client_of).
- Where to go after signing in (`next`) is the web app's business: the API never redirects.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Request
from fastapi.responses import Response

from qgen.library import Library
from qgen.retrieve import VectorIndex

from qgen_api.accounts import SESSION_DAYS, Accounts, User
from qgen_api.limits import Limits
from qgen_api.problems import SIGN_IN_FIRST, Problem
from qgen_api.spaces import Spaces
from qgen_api.worker import SpaceWorker, Worker

SESSION_COOKIE = "qgen_session"
"""The session cookie's name."""

PUBLIC_API_PATHS = frozenset({"/api/health"})
"""API paths that work without signing in."""

PUBLIC_API_PREFIXES = ("/api/auth/", "/api/practice/")
"""API path prefixes that work without signing in: sign-in, setup, sign-up and reset (each
checks its own code where it takes one), and the practice links (each checks its own token)."""


class OwnerOnly(Exception):
    """A tester asked for an owner-only route (the server answers 403 owner_only)."""


@dataclass
class AppState:
    """
    What the routes share.

    @param library the owner's library (the root space)
    @param index its vector index, or None (then topic jobs need bm25 mode and nothing is
           indexed)
    @param worker the background worker, serving every open space
    @param accounts the accounts file
    @param spaces the owner's space and the testers' spaces
    @param limits the tester limits
    @param library_dir the folder the library lives in (accounts.sqlite and users/ too)
    @param public_url where testers open the app (QGEN_PUBLIC_URL), or None for the address a
           request came to; invite and reset links start with it
    @param max_upload_mb the owner's own limit per uploaded file, in MB
    @param worker_stopped true once shutdown found the worker stopped (the libraries may close)
    """

    library: Library
    index: VectorIndex | None
    worker: Worker
    accounts: Accounts
    spaces: Spaces
    limits: Limits
    library_dir: Path
    public_url: str | None = None
    max_upload_mb: float = 50
    worker_stopped: bool = False
    _quota_locks: dict[int, threading.Lock] = field(default_factory=dict)
    _locks_lock: threading.Lock = field(default_factory=threading.Lock)

    def quota_lock(self, user_id: int) -> threading.Lock:
        """
        @param user_id a user
        @return the lock their limit checks and the work they count hold together, so two
                requests at once can't both slip under a limit
        """
        with self._locks_lock:
            return self._quota_locks.setdefault(user_id, threading.Lock())

    def shared_set(self, token: str | None) -> SharedSet | None:
        """
        @param token a practice link's token
        @return the one set it opens, read-only, or None if the link doesn't work
        """
        found = self.accounts.shared_set(token)
        if found is None:
            return None
        user, job_id = found
        return SharedSet(library=self.spaces.of(user).library, job_id=job_id)

    def workspace(self, user: User, session_id: int) -> Workspace:
        """
        @param user a signed-in user
        @param session_id their session
        @return what their request works on (their space opens now if it is not open yet)
        """
        space = self.spaces.of(user)
        return Workspace(user=user, session_id=session_id, library=space.library,
                         index=space.index, worker=self.worker.view(space.key),
                         limits=None if user.is_owner else self.limits,
                         accounts=self.accounts, quota_lock=self.quota_lock(user.id),
                         owner_upload_mb=self.max_upload_mb)


@dataclass(frozen=True)
class SharedSet:
    """
    What a practice link opens: one set in its owner's space, to read its questions. The answer
    built from it holds the questions and answers only (qgen_api.practice).

    @param library the owner's space's library (read only through load_job_view of job_id)
    @param job_id the shared set
    """

    library: Library
    job_id: int


@dataclass
class Workspace:
    """
    What one signed-in request works on, and nothing else: its user, that user's library and
    vector index, the worker as that space sees it, and the user's limits.

    @param user who is signed in
    @param session_id their session row
    @param library their space's library
    @param index their space's vector index, or None
    @param worker the worker's view of their space
    @param limits their limits, or None for the owner (exempt)
    @param accounts the accounts file (to count their work)
    @param quota_lock held while a limit is checked and the work it allows is counted
    @param owner_upload_mb the owner's limit per uploaded file, in MB
    """

    user: User
    session_id: int
    library: Library
    index: VectorIndex | None
    worker: SpaceWorker
    limits: Limits | None
    accounts: Accounts
    quota_lock: threading.Lock
    owner_upload_mb: float = 50

    @property
    def max_upload_mb(self) -> float:
        """
        @return the largest file this user may upload, in MB
        """
        return self.owner_upload_mb if self.limits is None else self.limits.upload_mb

    @property
    def max_upload_bytes(self) -> int:
        """
        @return max_upload_mb in bytes
        """
        return int(self.max_upload_mb * 1024 * 1024)


def is_api(path: str) -> bool:
    """
    @param path a request path
    @return true if it is under /api
    """
    return path == "/api" or path.startswith("/api/")


def is_public(path: str) -> bool:
    """
    @param path a request path
    @return true if it works without signing in: everything outside /api, and the public API
            paths
    """
    return (not is_api(path) or path in PUBLIC_API_PATHS
            or path.startswith(PUBLIC_API_PREFIXES))


def is_https(request: Request) -> bool:
    """
    @param request a request
    @return true if the browser used https: a tunnel or proxy says so in X-Forwarded-Proto, or
            the request came straight over https
    """
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return forwarded == "https" or request.url.scheme == "https"


def client_of(request: Request) -> str:
    """
    @param request a request
    @return who sent it, for counting failed sign-ins: the first X-Forwarded-For hop when there
            is one, else the peer address
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    first = forwarded.split(",")[0].strip()
    if first:
        return first[:64]
    return request.client.host if request.client else "unknown"


def public_base(request: Request, configured: str | None) -> str:
    """
    @param request the owner's request
    @param configured QGEN_PUBLIC_URL, or None
    @return where testers open the app, e.g. "https://qgen.example.org": the configured URL,
            else the scheme and host this request came to (open Admin through the tunnel and the
            links point there)
    """
    if configured:
        return configured.rstrip("/")
    scheme = "https" if is_https(request) else request.url.scheme
    host = request.headers.get("host") or request.url.netloc
    return f"{scheme}://{host}"


def set_session_cookie(response: Response, request: Request, token: str) -> None:
    """
    @param response the response that signs the browser in (or keeps it signed in)
    @param request the request it answers
    @param token the session token
    """
    response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_DAYS * 24 * 3600, path="/",
                        httponly=True, samesite="lax", secure=is_https(request))


def clear_session_cookie(response: Response, request: Request) -> None:
    """
    @param response the response that signs the browser out
    @param request the request it answers
    """
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="lax",
                           secure=is_https(request))


def workspace_of(request: Request) -> Workspace:
    """
    The routes' dependency for the signed-in request's workspace.

    @param request a request the require_user middleware let through
    @return its workspace
    @throws Problem not_signed_in if there is none (a route missing from the middleware's care)
    """
    workspace = getattr(request.state, "workspace", None)
    if workspace is None:
        raise Problem("not_signed_in", SIGN_IN_FIRST)
    return workspace


def owner_of(request: Request) -> Workspace:
    """
    The dependency of owner-only routes.

    @param request a signed-in request
    @return its workspace, if its user is the owner
    @throws OwnerOnly for a tester (403 owner_only)
    """
    workspace = workspace_of(request)
    if not workspace.user.is_owner:
        raise OwnerOnly()
    return workspace
