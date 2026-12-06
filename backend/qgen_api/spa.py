"""
Serving the built web app (frontend/dist) on the API's origin.

| path                               | answer                                | Cache-Control  |
|------------------------------------|---------------------------------------|----------------|
| /assets/**, /fonts/**              | the file (hashed or never-renamed     | IMMUTABLE      |
|                                    | names)                                |                |
| any other file at the root of dist | the file (mark.svg, theme-init.js)    | no-cache       |
| any other GET or HEAD outside /api | index.html (the app routes itself)    | no-store       |

index.html carries the full Content-Security-Policy (APP_CSP); /p/* adds X-Robots-Tag, so
practice links stay out of search engines. Without a built dist, every such path answers a
plain notice saying how to build it. Paths under /api never reach this module.

The dist folder is DEFAULT_DIST, or QGEN_WEB_DIST when set (create_app also takes one).

Tuning knobs: ASSET_MAX_AGE_S.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response

DEFAULT_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
"""Where `npm run build` in frontend/ writes the app."""

ASSET_MAX_AGE_S = 365 * 24 * 3600
"""How long browsers keep a hashed asset or a font."""

IMMUTABLE = f"public, max-age={ASSET_MAX_AGE_S}, immutable"
"""Cache-Control of the files whose names change when their content does."""

IMMUTABLE_FOLDERS = ("assets", "fonts")
"""Folders of dist whose files are cached for ASSET_MAX_AGE_S."""

APP_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
           "img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; "
           "frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'")
"""
The page's Content-Security-Policy. Inline styles are allowed because the component library
injects <style> tags; scripts, fonts and requests stay on this origin.
"""

API_CSP = "frame-ancestors 'none'"
"""The Content-Security-Policy of every response that is not the page."""

NOT_BUILT = "The web app is not built. Run npm run build in frontend/"
"""What every app path answers when dist has no index.html."""

ROBOTS = "noindex, nofollow"
"""X-Robots-Tag of the practice pages (/p/*)."""


def dist_folder(configured: Path | str | None = None) -> Path:
    """
    @param configured a folder given to create_app, or None
    @return it, else QGEN_WEB_DIST, else DEFAULT_DIST
    """
    if configured is not None:
        return Path(configured)
    variable = os.environ.get("QGEN_WEB_DIST")
    return Path(variable) if variable else DEFAULT_DIST


def _file_in(dist: Path, path: str) -> Path | None:
    """
    @param dist the dist folder
    @param path a request path
    @return the file of dist it names, or None when it names none (or tries to leave dist)
    """
    parts = PurePosixPath(path.lstrip("/")).parts
    if not parts or any(part in ("..", ".") or "\\" in part or ":" in part for part in parts):
        return None
    candidate = dist.joinpath(*parts)
    try:
        resolved = candidate.resolve()
        resolved.relative_to(dist.resolve())
    except (OSError, ValueError):
        return None
    return resolved if resolved.is_file() else None


def app_page(dist: Path, path: str) -> Response:
    """
    @param dist the dist folder
    @param path the request path the page answers
    @return index.html with no-store and the full CSP (plus X-Robots-Tag under /p/), or the
            plain NOT_BUILT notice when dist has no index.html
    """
    index = dist / "index.html"
    headers = {"Cache-Control": "no-store", "Content-Security-Policy": APP_CSP}
    if path == "/p" or path.startswith("/p/"):
        headers["X-Robots-Tag"] = ROBOTS
    if not index.is_file():
        return PlainTextResponse(NOT_BUILT, headers=headers)
    return FileResponse(index, media_type="text/html; charset=utf-8", headers=headers)


def add_spa_routes(app: FastAPI, dist: Path) -> None:
    """
    Adds the catch-all route that serves dist (module docstring). Add it after every API route.

    @param app the app
    @param dist the dist folder
    """

    async def serve_app(request: Request, path: str = "") -> Response:
        """
        @param request a GET or HEAD outside /api
        @param path the path after the first slash
        @return a dist file with its cache rule, or the app page
        """
        url_path = request.url.path
        if url_path == "/api" or url_path.startswith("/api/"):
            return _no_api_route(request)
        found = _file_in(dist, url_path) if url_path != "/" else None
        if found is not None and found.name != "index.html":
            top = PurePosixPath(url_path.lstrip("/")).parts[0]
            cache = IMMUTABLE if top in IMMUTABLE_FOLDERS and len(
                PurePosixPath(url_path.lstrip("/")).parts) > 1 else "no-cache"
            return FileResponse(found, headers={"Cache-Control": cache})
        return app_page(dist, url_path)

    app.add_api_route("/{path:path}", serve_app, methods=["GET", "HEAD"],
                      include_in_schema=False)


def _no_api_route(request: Request) -> Response:
    """
    @param request a GET or HEAD under /api that no API route took
    @return 404 not_found as a problem
    """
    from qgen_api.problems import problem_response

    return problem_response("not_found", f"There is no {request.method} {request.url.path} in "
                                         "the API.", request.url.path)
