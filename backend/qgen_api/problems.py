"""
Errors as RFC 9457 problem details (`application/problem+json`), the one error shape of the JSON
API.

A route refuses a request by raising Problem(code, detail, field=...). The handlers that
install_handlers adds turn it, and every other error that reaches FastAPI, into a problem body:

| raised                                | code                     | status |
|---------------------------------------|--------------------------|--------|
| Problem                               | its own                  | CODES  |
| RequestValidationError (schema)       | invalid_request          | 400    |
| OwnerOnly (a tester on an owner route) | owner_only               | 403    |
| LimitReached (a tester limit)         | limit_reached            | 429    |
| HTTPException 404 / 405 (no route)    | not_found                | 404    |
| any other exception                   | server_error             | 500    |

The body: `type` (`urn:thai-qgen:problem:<code with dashes>`), `title` (stable per code),
`status`, `detail` (a user-facing sentence the frontend shows verbatim), `code`, `field` (the
request field at fault, or null), `instance` (the request path) and, for schema errors, `errors`
(every field error).
"""

from __future__ import annotations

import logging
import math
from datetime import timedelta
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from qgen_api.limits import LimitReached

log = logging.getLogger("qgen_api.problems")

MEDIA_TYPE = "application/problem+json"
"""The media type of every error body."""

CODES: dict[str, tuple[int, str]] = {
    "invalid_request": (400, "Invalid request"),
    "wrong_login": (400, "Wrong username or password"),
    "not_signed_in": (401, "Not signed in"),
    "owner_only": (403, "Owner only"),
    "cross_site": (403, "Cross-site request refused"),
    "invalid_link": (404, "Link not usable"),
    "not_found": (404, "Not found"),
    "conflict": (409, "Conflict"),
    "unsupported_media_type": (415, "Unsupported media type"),
    "limit_reached": (429, "Limit reached"),
    "rate_limited": (429, "Too many requests"),
    "server_error": (500, "Server error"),
}
"""Problem code -> (HTTP status, title). The same codes as the contract's Problem.code enum."""

CODE_TITLES = {code: title for code, (_, title) in CODES.items()}
"""Problem code -> its title."""

SIGN_IN_FIRST = "Sign in first."
"""The detail of a 401 on a private path."""

OWNER_ONLY = "Only the owner can do this."
"""The detail of a 403 on an owner-only path."""

CROSS_SITE = "Refused: the request came from another site."
"""The detail of a 403 from the same-site rule."""

JSON_ONLY = "Send the request body as JSON (Content-Type: application/json)."
"""The detail of a 415."""

SERVER_ERROR = "Something went wrong on the server. Try again."
"""The detail of a 500."""


class Problem(Exception):
    """
    A refusal the API answers with a problem body.

    @param code one of CODES
    @param detail the user-facing sentence
    @param field the request field at fault, or None
    @param headers extra response headers (Retry-After), or None
    @param errors every field error ({field, detail}) when several were found, or None
    """

    def __init__(self, code: str, detail: str, *, field: str | None = None,
                 headers: dict[str, str] | None = None,
                 errors: list[dict[str, str]] | None = None):
        if code not in CODES:
            raise ValueError(f"unknown problem code {code!r}")
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.field = field
        self.headers = headers or {}
        self.errors = errors

    @property
    def status(self) -> int:
        """
        @return the HTTP status of its code
        """
        return CODES[self.code][0]


def problem_response(code: str, detail: str, path: str, *, field: str | None = None,
                     headers: dict[str, str] | None = None,
                     errors: list[dict[str, str]] | None = None) -> JSONResponse:
    """
    @param code one of CODES
    @param detail the user-facing sentence
    @param path the request path (the problem's instance)
    @param field the request field at fault, or None
    @param headers extra response headers, or None
    @param errors every field error, or None
    @return the problem response
    """
    status, title = CODES[code]
    body: dict[str, Any] = {"type": f"urn:thai-qgen:problem:{code.replace('_', '-')}",
                            "title": title, "status": status, "detail": detail, "code": code,
                            "field": field, "instance": path}
    if errors is not None:
        body["errors"] = errors
    return JSONResponse(body, status_code=status, media_type=MEDIA_TYPE, headers=headers)


def _field_name(location: tuple[Any, ...] | list[Any]) -> str:
    """
    @param location a Pydantic error location, e.g. ("body", "n_items")
    @return the field it names, dotted ("n_items", "lesson_ids.0"), or "body" for the body itself
    """
    parts = [str(part) for part in location if part not in ("body", "query", "path")]
    return ".".join(parts) or "body"


def _sentence(error: dict[str, Any], field: str) -> str:
    """
    @param error one Pydantic error
    @param field the field it names
    @return a short sentence about it
    """
    kind = error.get("type", "")
    if kind == "extra_forbidden":
        return f"Unknown field {field}."
    if kind == "missing":
        return f"{field} is required."
    if kind == "json_invalid":
        return "The request body is not valid JSON."
    message = str(error.get("msg") or "is not valid").rstrip(".")
    return f"{field}: {message[0].lower() + message[1:] if message else message}."


def validation_problem(exc: RequestValidationError, path: str) -> JSONResponse:
    """
    @param exc a request that does not fit its schema
    @param path the request path
    @return 400 invalid_request with every field error in `errors` and the first in `detail`
    """
    errors = []
    for error in exc.errors():
        field = _field_name(error.get("loc") or ())
        errors.append({"field": field, "detail": _sentence(error, field)})
    if not errors:
        errors = [{"field": "body", "detail": "The request does not fit the API."}]
    first = errors[0]
    return problem_response("invalid_request", first["detail"], path,
                            field=None if first["field"] == "body" else first["field"],
                            errors=errors)


def seconds_to_midnight(accounts: Any) -> int:
    """
    @param accounts the accounts store (its clock, qgen_api.accounts.Accounts.now)
    @return whole seconds until the next midnight on the host's clock, when the per-day tester
            limits start again (at least 1)
    """
    from qgen_api.accounts import day_start

    now = accounts.now()
    midnight = day_start(now) + timedelta(days=1)
    return max(1, math.ceil((midnight - now.astimezone()).total_seconds()))


def install_handlers(app: FastAPI, *, owner_only: type[Exception]) -> None:
    """
    Makes every error the app raises a problem body.

    @param app the app
    @param owner_only the exception owner-only dependencies raise (qgen_api.access.OwnerOnly)
    """

    @app.exception_handler(Problem)
    async def on_problem(request: Request, exc: Problem) -> Response:
        """
        @param request the request
        @param exc the refusal
        @return its problem response
        """
        return problem_response(exc.code, exc.detail, request.url.path, field=exc.field,
                                headers=exc.headers or None, errors=exc.errors)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(request: Request, exc: RequestValidationError) -> Response:
        """
        @param request the request
        @param exc what did not fit
        @return 400 invalid_request (instead of FastAPI's 422)
        """
        return validation_problem(exc, request.url.path)

    @app.exception_handler(owner_only)
    async def on_owner_only(request: Request, exc: Exception) -> Response:
        """
        @param request a tester's request for an owner-only path
        @param exc the refusal
        @return 403 owner_only
        """
        return problem_response("owner_only", OWNER_ONLY, request.url.path)

    @app.exception_handler(LimitReached)
    async def on_limit(request: Request, exc: LimitReached) -> Response:
        """
        @param request the request a tester limit stops
        @param exc the limit, whose message says which one and what to do
        @return 429 limit_reached; a per-day limit adds Retry-After, the seconds to midnight
        """
        headers = None
        if exc.daily:
            headers = {"Retry-After": str(seconds_to_midnight(request.app.state.qgen.accounts))}
        return problem_response("limit_reached", str(exc), request.url.path, headers=headers)

    @app.exception_handler(StarletteHTTPException)
    async def on_http(request: Request, exc: StarletteHTTPException) -> Response:
        """
        @param request the request
        @param exc an HTTP error from routing (no such path or method) or a route
        @return the matching problem: 404 not_found for an unknown path or method, 401, 403 or
                400 by status, else server_error
        """
        path = request.url.path
        if exc.status_code in (404, 405):
            return problem_response("not_found", f"There is no {request.method} {path} in "
                                                 "the API.", path)
        if exc.status_code == 401:
            return problem_response("not_signed_in", SIGN_IN_FIRST, path)
        if exc.status_code == 403:
            return problem_response("owner_only", OWNER_ONLY, path)
        if 400 <= exc.status_code < 500:
            return problem_response("invalid_request", str(exc.detail), path)
        return problem_response("server_error", SERVER_ERROR, path)
