"""
The owner's administration (every route is owner-only: a tester gets 403 owner_only): the people
with their usage today and their sign-in locks, password resets, invites, and the tester limits.

| route                                              | what                                     |
|----------------------------------------------------|------------------------------------------|
| GET    /api/admin/users                            | every account with its usage and status  |
| PATCH  /api/admin/users/{id}                       | {disabled}: turn a tester off (signed    |
|                                                    | out, waiting work stopped) or on again   |
| POST   /api/admin/users/{id}/password-resets       | 201: a one-time reset link for a tester  |
| DELETE /api/admin/users/{id}/lock                  | lift the sign-in lock of the name and of |
|                                                    | the clients it failed from               |
| GET    /api/admin/password-resets                  | the reset links still usable             |
| GET    /api/admin/invites, POST /api/admin/invites | the invites; 201: a new invite link      |
| DELETE /api/admin/invites/{id}                     | revoke an unused invite                  |
| GET    /api/admin/limits                           | the tester limits and their variables    |

Links start with QGEN_PUBLIC_URL when it is set, else with the scheme and host the owner's
request came to (qgen_api.access.public_base).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from qgen_api.access import AppState, Workspace, owner_of, public_base
from qgen_api.accounts import INVITE_DAYS, JOB, OCR_PAGES, AccountError, Invite, Reset, User, stamp
from qgen_api.problems import Problem
from qgen_api.routes import missing, state_of
from qgen_api.schemas import InviteCreate, UserPatch
from qgen_api.views import user_json

router = APIRouter(tags=["admin"])

STOPPED = "Stopped: the owner disabled this account."
"""The error a disabled tester's waiting question sets and tasks get."""


def base_url(request: Request) -> str:
    """
    @param request the owner's request
    @return where testers open the app (no trailing slash)
    """
    return public_base(request, state_of(request).public_url)


def reset_json(reset: Reset, user: User, base: str) -> dict[str, Any]:
    """
    @param reset a usable reset code
    @param user whose password it resets
    @param base where testers open the app
    @return the contract's PendingReset
    """
    return {"user_id": user.id, "username": user.username, "created_at": reset.created_at,
            "expires_at": reset.expires_at, "link": f"{base}/reset?code={reset.code}"}


def invite_json(invite: Invite, now: str, base: str) -> dict[str, Any]:
    """
    @param invite an invite
    @param now the current time as qgen_api.accounts.stamp writes it
    @param base where testers open the app
    @return the contract's Invite (its link only while it is unused)
    """
    status = invite.status(now)
    return {"id": invite.id, "note": invite.note, "status": status,
            "created_at": invite.created_at, "expires_at": invite.expires_at,
            "used_at": invite.used_at, "used_by": invite.used_by,
            "revoked_at": invite.revoked_at,
            "link": (f"{base}/signup?code={invite.code}" if status == "unused" and invite.code
                     else None)}


def admin_user(state: AppState, user: User, base: str, *,
               usage: dict[int, dict[str, int]] | None = None,
               resets: dict[int, Reset] | None = None) -> dict[str, Any]:
    """
    @param state the app's state
    @param user an account
    @param base where testers open the app
    @param usage today's usage per user, or None to read it
    @param resets the usable reset codes per user, or None to read them
    @return the contract's AdminUser
    """
    accounts = state.accounts
    usage = accounts.usage_today_by_user() if usage is None else usage
    resets = accounts.pending_resets() if resets is None else resets
    try:
        lessons: int | None = state.spaces.lesson_count(user)
    except Exception:  # a space that can't be opened still lists its person
        lessons = None
    locked = accounts.locked_until(user.username)
    if user.is_owner:
        status = "owner"
    elif not user.active:
        status = "disabled"
    elif locked:
        status = "locked"
    else:
        status = "active"
    reset = resets.get(user.id)
    return {"user": user_json(user), "lessons": lessons,
            "jobs_today": usage.get(user.id, {}).get(JOB, 0),
            "ocr_today": usage.get(user.id, {}).get(OCR_PAGES, 0),
            "locked_until": locked, "status": status,
            "reset": reset_json(reset, user, base) if reset is not None and reset.code else None}


def tester(state: AppState, user_id: int) -> User:
    """
    @param state the app's state
    @param user_id an account
    @return it
    @throws Problem not_found if there is no such account
    """
    user = state.accounts.user(user_id)
    if user is None:
        raise missing(f"account {user_id}")
    return user


@router.get("/api/admin/users")
def list_users(request: Request, ws: Workspace = Depends(owner_of)) -> dict[str, Any]:
    """
    @param request the owner's request
    @param ws the owner's workspace
    @return {items: [AdminUser], now, base_url}
    """
    state = state_of(request)
    base = base_url(request)
    usage = state.accounts.usage_today_by_user()
    resets = state.accounts.pending_resets()
    return {"items": [admin_user(state, user, base, usage=usage, resets=resets)
                      for user in state.accounts.users()],
            "now": stamp(state.accounts.now()), "base_url": base}


@router.patch("/api/admin/users/{user_id}")
def update_user(user_id: int, body: UserPatch, request: Request,
                ws: Workspace = Depends(owner_of)) -> dict[str, Any]:
    """
    @param user_id a tester
    @param body {disabled}
    @param request the owner's request
    @param ws the owner's workspace
    @return the AdminUser now; turning a tester off signs them out everywhere and stops their
            waiting work
    @throws Problem not_found for an unknown account; invalid_request for the owner's own
    """
    state = state_of(request)
    user = tester(state, user_id)
    try:
        updated = state.accounts.set_disabled(user_id, body.disabled)
    except AccountError as e:
        raise Problem("invalid_request", str(e), field="disabled") from e
    if body.disabled:
        state.spaces.stop_work(user, STOPPED)
    return admin_user(state, updated, base_url(request))


@router.post("/api/admin/users/{user_id}/password-resets", status_code=201)
def create_password_reset(user_id: int, request: Request,
                          ws: Workspace = Depends(owner_of)) -> dict[str, Any]:
    """
    @param user_id a tester
    @param request the owner's request
    @param ws the owner's workspace
    @return the PendingReset with its one-time link (it works for a day, once)
    @throws Problem not_found for an unknown account; invalid_request for the owner's own (the
            owner changes it under Account)
    """
    state = state_of(request)
    user = tester(state, user_id)
    try:
        reset = state.accounts.issue_reset(user_id)
    except AccountError as e:
        raise Problem("invalid_request", str(e)) from e
    return reset_json(reset, user, base_url(request))


@router.delete("/api/admin/users/{user_id}/lock")
def unlock_user(user_id: int, request: Request,
                ws: Workspace = Depends(owner_of)) -> dict[str, Any]:
    """
    @param user_id an account
    @param request the owner's request
    @param ws the owner's workspace
    @return the AdminUser now, its sign-in lock lifted
    @throws Problem not_found for an unknown account
    """
    state = state_of(request)
    user = tester(state, user_id)
    state.accounts.unlock(user_id)
    return admin_user(state, user, base_url(request))


@router.get("/api/admin/password-resets")
def list_password_resets(request: Request, ws: Workspace = Depends(owner_of)) -> dict[str, Any]:
    """
    @param request the owner's request
    @param ws the owner's workspace
    @return {items: [PendingReset]}: the reset links still usable
    """
    state = state_of(request)
    base = base_url(request)
    items = []
    for user_id, reset in state.accounts.pending_resets().items():
        user = state.accounts.user(user_id)
        if user is not None and reset.code:
            items.append(reset_json(reset, user, base))
    return {"items": items}


@router.get("/api/admin/invites")
def list_invites(request: Request, ws: Workspace = Depends(owner_of)) -> dict[str, Any]:
    """
    @param request the owner's request
    @param ws the owner's workspace
    @return {items: [Invite]}
    """
    state = state_of(request)
    now = stamp(state.accounts.now())
    base = base_url(request)
    return {"items": [invite_json(invite, now, base) for invite in state.accounts.invites()]}


@router.post("/api/admin/invites", status_code=201)
def create_invite(body: InviteCreate, request: Request,
                  ws: Workspace = Depends(owner_of)) -> JSONResponse:
    """
    @param body the note on who it is for and how many days it works
    @param request the owner's request
    @param ws the owner's workspace
    @return 201 and the Invite with its link
    @throws Problem invalid_request for days out of range or a note too long
    """
    state = state_of(request)
    try:
        invite = state.accounts.create_invite(
            note=body.note, days=INVITE_DAYS if body.days is None else body.days)
    except AccountError as e:
        raise Problem("invalid_request", str(e),
                      field="days" if "days" in str(e) else "note") from e
    return JSONResponse(invite_json(invite, stamp(state.accounts.now()), base_url(request)),
                        status_code=201)


@router.delete("/api/admin/invites/{invite_id}")
def revoke_invite(invite_id: int, request: Request,
                  ws: Workspace = Depends(owner_of)) -> dict[str, Any]:
    """
    @param invite_id an invite
    @param request the owner's request
    @param ws the owner's workspace
    @return the Invite now (revoked if it was unused; a used or expired one stays as it was)
    @throws Problem not_found for an unknown invite
    """
    state = state_of(request)
    if state.accounts.invite(invite_id) is None:
        raise missing(f"invite {invite_id}")
    state.accounts.revoke_invite(invite_id)
    return invite_json(state.accounts.invite(invite_id), stamp(state.accounts.now()),
                       base_url(request))


@router.get("/api/admin/limits")
def list_limits(request: Request, ws: Workspace = Depends(owner_of)) -> dict[str, Any]:
    """
    @param request the owner's request
    @param ws the owner's workspace
    @return {items: [LimitRow]}
    """
    return {"items": state_of(request).limits.rows()}
