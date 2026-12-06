"""
Signing in and out, the owner's one-time setup, sign-up with an invite, and a password reset.
Every path here is public (qgen_api.access.PUBLIC_API_PREFIXES).

| route                      | answer                                                          |
|----------------------------|-----------------------------------------------------------------|
| GET    /api/auth/session   | who is signed in, whether setup is pending, the account rules   |
| POST   /api/auth/session   | 201 and the session cookie; every refusal is 400 wrong_login    |
| DELETE /api/auth/session   | 204; the session ends and the cookie is cleared (idempotent)     |
| GET    /api/auth/setup     | {valid: true} for a usable setup code, else 404 invalid_link     |
| POST   /api/auth/setup     | 201: the owner account, signed in                               |
| GET    /api/auth/signup    | {valid: true} for a usable invite code, else 404 invalid_link    |
| POST   /api/auth/signup    | 201: a tester account, signed in                                |
| GET    /api/auth/reset     | {valid: true, username} for a usable reset code                 |
| POST   /api/auth/reset     | 200: the new password set, signed in, every other session ended |

Every code that can't be used (unknown, used, expired, revoked) gets the same 404, so a link tells
nothing about why it fails.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from qgen_api.access import (
    SESSION_COOKIE,
    clear_session_cookie,
    client_of,
    set_session_cookie,
)
from qgen_api.accounts import (
    FAILURE_WINDOW_S,
    LOCK_S,
    MAX_FAILURES,
    PASSWORD_RULE,
    USERNAME_RULE,
    AccountError,
    LoginRefused,
    User,
    normalize_password,
)
from qgen_api.problems import Problem
from qgen_api.routes import state_of
from qgen_api.schemas import NewAccount, PasswordReset, SignIn
from qgen_api.services import MAX_UPLOAD_MB
from qgen_api.views import PRIVACY_NOTE, user_json

router = APIRouter(tags=["auth"])

MISMATCH = "The two passwords are not the same."
"""What a form says when the password and its repeat differ."""

INVALID_LINK = ("This link doesn't work. It may have been used already, withdrawn, or it may "
                "have expired. Ask the person who sent it for a new one.")
"""The detail of every setup, invite or reset code that can't be used."""


def same_password(password: str, confirm: str) -> bool:
    """
    @param password a new password
    @param confirm its repeat
    @return true if they are the same once normalized (qgen_api.accounts.normalize_password)
    """
    return normalize_password(password) == normalize_password(confirm)


def account_field(error: AccountError) -> str:
    """
    @param error why a new account or password was refused
    @return the field it is about: "username" for the name rules and a taken name, else
            "password"
    """
    message = str(error)
    if message.startswith(("Choose a username", "That username")):
        return "username"
    return "password"


def invalid_link() -> Problem:
    """
    @return the 404 invalid_link problem to raise
    """
    return Problem("invalid_link", INVALID_LINK)


def signed_in(request: Request, user: User, status: int, token: str | None = None) -> Response:
    """
    Ends the browser's old session, if any, and starts a new one.

    @param request the request that signs the browser in
    @param user who signed in
    @param status 201 for a new session, 200 after a reset
    @param token the session already made (sign-in), or None to make one
    @return {user} with the session cookie
    """
    accounts = state_of(request).accounts
    accounts.end_session(request.cookies.get(SESSION_COOKIE))
    response = JSONResponse({"user": user_json(user)}, status_code=status)
    set_session_cookie(response, request, token or accounts.start_session(user.id))
    return response


@router.get("/api/auth/session")
def get_session(request: Request) -> dict[str, Any]:
    """
    @param request the request (its cookie, if any)
    @return the contract's SessionState: the signed-in user or null, whether the owner's setup
            is pending, the user's upload limit, the sign-in lock policy and the account rules
    """
    state = state_of(request)
    signed = state.accounts.session(request.cookies.get(SESSION_COOKIE))
    user = None if signed is None else signed.user
    max_mb = None
    if user is not None:
        max_mb = MAX_UPLOAD_MB if user.is_owner else state.limits.upload_mb
    return {"signed_in": user is not None, "user": None if user is None else user_json(user),
            "setup_pending": not state.accounts.has_owner(), "max_upload_mb": max_mb,
            "lock_policy": {"max_failures": MAX_FAILURES,
                            "window_minutes": FAILURE_WINDOW_S // 60,
                            "lock_minutes": LOCK_S // 60},
            "rules": {"username": USERNAME_RULE, "password": PASSWORD_RULE,
                      "privacy_note": PRIVACY_NOTE}}


@router.post("/api/auth/session", status_code=201)
def sign_in(body: SignIn, request: Request) -> Response:
    """
    @param body the username and password
    @param request the request (who sent it counts for the lock)
    @return 201 {user} with the session cookie
    @throws Problem wrong_login for any refusal (the same sentence every time)
    """
    accounts = state_of(request).accounts
    try:
        user, token = accounts.log_in(body.username, body.password, client_of(request))
    except LoginRefused as e:
        raise Problem("wrong_login", str(e)) from e
    return signed_in(request, user, 201, token)


@router.delete("/api/auth/session", status_code=204)
def sign_out(request: Request) -> Response:
    """
    @param request the request (its cookie, if any)
    @return 204 with the cookie cleared; the session ends (nothing happens without one)
    """
    state_of(request).accounts.end_session(request.cookies.get(SESSION_COOKIE))
    response = Response(status_code=204)
    clear_session_cookie(response, request)
    return response


@router.get("/api/auth/setup")
def check_setup_code(request: Request, code: str | None = None) -> dict[str, Any]:
    """
    @param request the request
    @param code the setup code from the link the server logged
    @return {valid: true}
    @throws Problem invalid_link if it can't be used
    """
    if not state_of(request).accounts.setup_code_ok(code):
        raise invalid_link()
    return {"valid": True}


@router.post("/api/auth/setup", status_code=201)
def create_owner(body: NewAccount, request: Request) -> Response:
    """
    @param body the code, username, password and its repeat
    @param request the request
    @return 201 {user}: the owner, signed in
    @throws Problem invalid_link for a code that can't be used; invalid_request for the name or
            password rules
    """
    accounts = state_of(request).accounts
    if not accounts.setup_code_ok(body.code):
        raise invalid_link()
    if not same_password(body.password, body.confirm):
        raise Problem("invalid_request", MISMATCH, field="confirm")
    try:
        user = accounts.create_owner(body.code, body.username, body.password)
    except LookupError as e:
        raise invalid_link() from e
    except AccountError as e:
        raise Problem("invalid_request", str(e), field=account_field(e)) from e
    return signed_in(request, user, 201)


@router.get("/api/auth/signup")
def check_invite_code(request: Request, code: str | None = None) -> dict[str, Any]:
    """
    @param request the request
    @param code the invite code from the link
    @return {valid: true}
    @throws Problem invalid_link if it can't be used
    """
    if not state_of(request).accounts.invite_ok(code):
        raise invalid_link()
    return {"valid": True}


@router.post("/api/auth/signup", status_code=201)
def sign_up(body: NewAccount, request: Request) -> Response:
    """
    @param body the invite code, username, password and its repeat
    @param request the request
    @return 201 {user}: the new tester, signed in (the invite is used up)
    @throws Problem invalid_link for a code that can't be used; invalid_request for the name or
            password rules (a refused try leaves the invite usable)
    """
    accounts = state_of(request).accounts
    if not accounts.invite_ok(body.code):
        raise invalid_link()
    if not same_password(body.password, body.confirm):
        raise Problem("invalid_request", MISMATCH, field="confirm")
    try:
        user = accounts.sign_up(body.code, body.username, body.password)
    except LookupError as e:
        raise invalid_link() from e
    except AccountError as e:
        raise Problem("invalid_request", str(e), field=account_field(e)) from e
    return signed_in(request, user, 201)


@router.get("/api/auth/reset")
def check_reset_code(request: Request, code: str | None = None) -> dict[str, Any]:
    """
    @param request the request
    @param code the reset code from the owner's link
    @return {valid: true, username}
    @throws Problem invalid_link if it can't be used
    """
    user = state_of(request).accounts.reset_user(code)
    if user is None:
        raise invalid_link()
    return {"valid": True, "username": user.username}


@router.post("/api/auth/reset")
def reset_password(body: PasswordReset, request: Request) -> Response:
    """
    @param body the reset code, the new password and its repeat
    @param request the request
    @return {user}: signed in with the new password; every other session of the account ends
    @throws Problem invalid_link for a code that can't be used; invalid_request for the password
            rules
    """
    accounts = state_of(request).accounts
    if accounts.reset_user(body.code) is None:
        raise invalid_link()
    if not same_password(body.password, body.confirm):
        raise Problem("invalid_request", MISMATCH, field="confirm")
    try:
        user = accounts.use_reset(body.code, body.password)
    except LookupError as e:
        raise invalid_link() from e
    except AccountError as e:
        raise Problem("invalid_request", str(e), field="password") from e
    return signed_in(request, user, 200)
