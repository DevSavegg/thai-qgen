"""
The web app's server: the JSON API (docs/api/openapi.yaml) over the lesson libraries, accounts with
invite codes, one background worker, the built web app on the same origin, and serve(), which
`qgen serve` runs.

Everyone signs in (qgen_api.accounts). The owner's space is the library in --library-dir (what was
there before accounts stays the owner's); each tester has a space of their own in
<library-dir>/users/<user_id>/ (qgen_api.spaces). The require_user middleware turns a request's
session into its Workspace (qgen_api.access): its user, that user's library and vector index, the
worker as that space sees it, and the user's limits (qgen_api.limits). Routes reach a library only
through it, so another person's lessons, sets, items, tasks and exports are 404 everywhere.

The routes live in qgen_api.routes, one router per tag of the contract; they call
qgen_api.services and shape their answers with qgen_api.views. Paths outside /api serve the built
web app (qgen_api.spa), which routes itself.

A request meets the middleware in this order:

1. security_headers: X-Content-Type-Options, Referrer-Policy, X-Frame-Options and a
   Content-Security-Policy on every response (the app page carries the full one), and
   Cache-Control: no-store unless the response set its own (one person's answers are never kept
   for another, and links with codes stay out of caches);
2. same_site_only: a state-changing request (any method but GET, HEAD and OPTIONS) that another
   site sent is refused, 403 cross_site (the Sec-Fetch-Site and Origin headers);
3. json_only: an API request with a body that is neither JSON nor a multipart upload is refused,
   415 unsupported_media_type, which forces a CORS preflight on any cross-site script;
4. require_user: every /api path but /api/auth/*, /api/practice/* and /api/health needs a session,
   401 not_signed_in.

Every error is a problem body (qgen_api.problems), a 500 included. FastAPI's /docs and /redoc stay
off (they load scripts from a CDN); /api/openapi.json is served to signed-in users.

Request threads only read and write the libraries; everything that calls a model (jobs, OCR,
indexing, regeneration, re-checks) goes through the one worker thread (qgen_api.worker), which takes
the spaces in turn.

Environment: QGEN_PUBLIC_URL (where invite, reset and practice links point), QGEN_WEB_DIST (the
built web app's folder), QGEN_OLLAMA_URL (the model server, qgen_api.health), and the tester
limits (qgen_api.limits).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from qgen.library import Library
from qgen.loading import LIBRARY_FILE, QDRANT_FOLDER
from qgen.retrieve import VectorIndex

from qgen_api.access import (
    SESSION_COOKIE,
    AppState,
    OwnerOnly,
    Workspace,
    is_api,
    is_public,
    set_session_cookie,
)
from qgen_api.accounts import Accounts
from qgen_api.limits import Limits
from qgen_api.practice import PRACTICE_REQUESTS, PRACTICE_WINDOW_S, RateLimit
from qgen_api.problems import (
    CROSS_SITE,
    JSON_ONLY,
    SERVER_ERROR,
    SIGN_IN_FIRST,
    install_handlers,
    problem_response,
)
from qgen_api.routes import (
    account,
    admin,
    auth,
    items,
    jobs,
    lessons,
    meta,
    practice,
    scenarios,
    system,
    tasks,
)
from qgen_api.services import MAX_UPLOAD_MB
from qgen_api.spa import API_CSP, add_spa_routes, dist_folder
from qgen_api.spaces import SPACES_FOLDER, Spaces
from qgen_api.worker import ClientFactory, Worker

__all__ = ["AppState", "Workspace", "create_app", "serve"]

log = logging.getLogger("qgen_api.server")

ACCOUNTS_FILE = "accounts.sqlite"
"""The accounts file, in the library's folder."""

ROUTERS = (system.router, auth.router, account.router, admin.router, meta.router,
           lessons.router, jobs.router, practice.router, items.router, scenarios.router,
           tasks.router)
"""The API's routers, in the order they are included."""

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
"""Methods that change nothing, so the same-site and content-type rules leave them alone."""

BODY_TYPES = ("application/json", "multipart/form-data")
"""The media types an API request body may have."""


def add_security_headers(response: Response) -> Response:
    """
    @param response any response
    @return it with nosniff, a same-origin referrer policy, frame blocking, a
            Content-Security-Policy and Cache-Control: no-store; headers the response set itself
            stay (the app page's full CSP, the web app files' cache rules)
    """
    headers = response.headers
    headers.setdefault("X-Content-Type-Options", "nosniff")
    headers.setdefault("Referrer-Policy", "same-origin")
    headers.setdefault("X-Frame-Options", "DENY")
    headers.setdefault("Content-Security-Policy", API_CSP)
    headers.setdefault("Cache-Control", "no-store")
    return response


def has_body(request: Request) -> bool:
    """
    @param request a request
    @return true if it carries a body (a Content-Length above 0, or a chunked one)
    """
    length = request.headers.get("content-length")
    if length is not None:
        try:
            return int(length) > 0
        except ValueError:
            return True
    return "transfer-encoding" in request.headers


def body_type_ok(request: Request) -> bool:
    """
    @param request a request with a body
    @return true if its Content-Type is JSON or a multipart upload
    """
    media = request.headers.get("content-type", "").split(";")[0].strip().lower()
    return media in BODY_TYPES


def cross_site(request: Request) -> bool:
    """
    @param request a state-changing request
    @return true if another site's page sent it: Sec-Fetch-Site says so, or Origin names a host
            other than the one the request came to
    """
    if request.headers.get("sec-fetch-site") == "cross-site":
        return True
    origin = request.headers.get("origin")
    return origin is not None and urlsplit(origin).netloc != request.headers.get("host")


def create_app(library: Library | None = None, *, index: VectorIndex | None = None,
               clients: ClientFactory | None = None, start_worker: bool = True,
               library_dir: Path | None = None, limits: Limits | None = None,
               public_url: str | None = None, local_url: str | None = None,
               dist: Path | str | None = None) -> FastAPI:
    """
    Builds the app. The caller owns the library and the index and closes them after; the app
    opens (and at shutdown closes) the accounts file and the testers' spaces next to them.

    @param library the owner's lesson library, or None for an empty one in a temporary folder
           (the app removes it at shutdown; enough to list the routes)
    @param index its vector index, or None (testers then get none either)
    @param clients builds model clients for a job or task (tests pass fakes); None builds them
           from each request's model names
    @param start_worker whether startup starts the worker thread; without it, call
           app.state.qgen.worker.run_pending() to run queued work (tests)
    @param library_dir the library's folder (accounts.sqlite and users/ go there), or None for
           the folder of the library's file
    @param limits the tester limits, or None to read them from the environment
    @param public_url where testers open the app (invite, reset and practice links start with
           it), or None for the address each request came to
    @param local_url the address the server listens on, for the setup link it logs, or None
    @param dist the built web app's folder, or None for QGEN_WEB_DIST, else frontend/dist
    @return the FastAPI app; its startup marks jobs left running by a stopped app as failed,
            reopens the testers' spaces that have queued jobs, and logs the one-time setup link
            while there is no owner
    @throws ValueError if a tester limit variable is not a number above 0
    """
    scratch = None
    if library is None:
        scratch = Path(tempfile.mkdtemp(prefix="qgen-app-"))
        library = Library(scratch / LIBRARY_FILE)
    library_dir = Path(library_dir) if library_dir is not None else library.path.parent
    worker = Worker(library, index=index, clients=clients)
    accounts = Accounts(library_dir / ACCOUNTS_FILE)
    spaces = Spaces(library, index, library_dir / SPACES_FOLDER, worker)
    state = AppState(library=library, index=index, worker=worker, accounts=accounts,
                     spaces=spaces, limits=limits or Limits.from_env(), library_dir=library_dir,
                     public_url=public_url, max_upload_mb=MAX_UPLOAD_MB)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """
        @param app the app
        @return (as a context manager) the running app; the worker starts before and stops after
        """
        interrupted = worker.recover_interrupted()
        if interrupted:
            log.warning("marked %d interrupted jobs failed: %s", len(interrupted), interrupted)
        resumed = spaces.resume(accounts.users())
        if resumed:
            log.info("opened the spaces of testers %s, which have queued question sets", resumed)
        code = accounts.setup_code()
        if code is not None:
            log.warning("No owner account yet. Open this link once to make it (it works until "
                        "the owner exists; a restart makes a new one): %s/setup?code=%s",
                        local_url or "", code)
        if start_worker:
            worker.start()
        try:
            yield
        finally:
            state.worker_stopped = worker.stop()
            if state.worker_stopped:
                spaces.close()
            else:
                log.warning("the worker is still busy with %s; leaving it (the job is marked "
                            "failed at the next start)", worker.busy_with())
            accounts.close()
            if scratch is not None and state.worker_stopped:
                library.close()
                shutil.rmtree(scratch, ignore_errors=True)

    # No telemetry, and no API docs UI: FastAPI's loads its scripts from a CDN.
    app = FastAPI(title="Thai-QGen", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url="/api/openapi.json",
                  telemetry={"tracing": False, "metrics": False, "logs": False})
    app.state.qgen = state
    app.state.practice_limit = RateLimit(PRACTICE_REQUESTS, PRACTICE_WINDOW_S)
    install_handlers(app, owner_only=OwnerOnly)

    @app.exception_handler(Exception)
    async def server_error(request: Request, exc: Exception) -> Response:
        """
        An error no route handled: the server logs it, and the 500 (made outside every
        middleware) still gets the security headers.

        @param request the request
        @param exc the error
        @return 500 server_error
        """
        return add_security_headers(problem_response("server_error", SERVER_ERROR,
                                                     request.url.path))

    for router in ROUTERS:
        for route in router.routes:
            # Added one by one (not include_router), so app.routes lists every API path.
            app.router.routes.append(route)
    add_spa_routes(app, dist_folder(dist))

    # Middleware: the last one added runs first (the module docstring gives the order).

    @app.middleware("http")
    async def require_user(request: Request, call_next):
        """
        Lets an API request through only with a valid session (or to a public path), and gives
        it its user's workspace (request.state.workspace). A session whose expiry just moved
        gets its cookie again, unless the route set the cookie itself (signing out clears it).

        @param request the request
        @param call_next the rest of the app
        @return the app's response, or 401 not_signed_in
        """
        path = request.url.path
        if is_public(path):
            return await call_next(request)
        token = request.cookies.get(SESSION_COOKIE)
        signed = await run_in_threadpool(accounts.session, token)
        if signed is None:
            return problem_response("not_signed_in", SIGN_IN_FIRST, path)
        request.state.workspace = await run_in_threadpool(state.workspace, signed.user,
                                                          signed.session_id)
        response = await call_next(request)
        cookies = response.headers.getlist("set-cookie")
        if signed.refreshed and not any(c.startswith(f"{SESSION_COOKIE}=") for c in cookies):
            set_session_cookie(response, request, token)
        return response

    @app.middleware("http")
    async def json_only(request: Request, call_next):
        """
        @param request the request
        @param call_next the rest of the app
        @return the app's response, or 415 unsupported_media_type for an API request whose body
                is neither JSON nor a multipart upload
        """
        if (request.method not in SAFE_METHODS and is_api(request.url.path)
                and has_body(request) and not body_type_ok(request)):
            return problem_response("unsupported_media_type", JSON_ONLY, request.url.path)
        return await call_next(request)

    @app.middleware("http")
    async def same_site_only(request: Request, call_next):
        """
        Refuses a state-changing request that another site's page sent (cross-site request
        forgery): the browser names the sending page in Origin and Sec-Fetch-Site. The session
        cookie is SameSite=Lax as well; this also covers signing in.

        @param request the request
        @param call_next the rest of the app
        @return the app's response, or 403 cross_site
        """
        if request.method not in SAFE_METHODS and cross_site(request):
            return problem_response("cross_site", CROSS_SITE, request.url.path)
        return await call_next(request)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        """
        @param request the request
        @param call_next the rest of the app
        @return its response with the security headers (add_security_headers)
        """
        return add_security_headers(await call_next(request))

    return app


def serve(library_dir: Path, *, host: str = "127.0.0.1", port: int = 8000) -> None:
    """
    Opens the library and its vector index in library_dir and runs the app until Ctrl+C. The
    tester limits come from the environment (qgen_api.limits), QGEN_PUBLIC_URL, if set, is where
    invite links point, and the built web app comes from QGEN_WEB_DIST or frontend/dist.

    @param library_dir holds library.sqlite and qdrant/ (made if missing), accounts.sqlite and
           the testers' users/ folder
    @param host the address to listen on
    @param port the port
    @throws IndexLockedError if another process has the vector index open
    @throws ValueError if a tester limit variable is not a number above 0
    """
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    library_dir = Path(library_dir)
    limits = Limits.from_env()
    library = Library(library_dir / LIBRARY_FILE)
    try:
        index = VectorIndex(library_dir / QDRANT_FOLDER)
    except BaseException:
        library.close()
        raise
    shown = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    local_url = f"http://{shown}:{port}"
    app = create_app(library, index=index, library_dir=library_dir, limits=limits,
                     public_url=os.environ.get("QGEN_PUBLIC_URL") or None, local_url=local_url)
    if not (dist_folder() / "index.html").is_file():
        print("The web app is not built: run npm run build in frontend/ (the API works "
              "without it).", flush=True)
    print(f"Thai-QGen on {local_url}/ (library {library_dir}); Ctrl+C stops it. While it runs, "
          "CLI commands that need this library's vector index fail.", flush=True)
    try:
        uvicorn.run(app, host=host, port=port, access_log=False, log_level="info",
                    timeout_graceful_shutdown=5)  # open progress streams end with Ctrl+C
    finally:
        if app.state.qgen.worker_stopped:
            index.close()
            library.close()
