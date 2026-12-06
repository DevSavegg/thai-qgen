"""
The signed-in person's own account: GET /api/account (who they are, how many browsers are signed
in) and PUT /api/account/password (a new password; every other session of the account ends).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import Response

from qgen_api.access import Workspace, workspace_of
from qgen_api.accounts import AccountError
from qgen_api.problems import Problem
from qgen_api.routes.auth import MISMATCH, same_password
from qgen_api.schemas import PasswordChange
from qgen_api.views import PRIVACY_NOTE, user_json

router = APIRouter(tags=["account"])


@router.get("/api/account")
def get_account(ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param ws the request's workspace
    @return {user, sessions (browsers signed in), privacy_note (testers only, else null)}
    """
    return {"user": user_json(ws.user), "sessions": ws.accounts.session_count(ws.user.id),
            "privacy_note": None if ws.user.is_owner else PRIVACY_NOTE}


@router.put("/api/account/password", status_code=204)
def change_password(body: PasswordChange, ws: Workspace = Depends(workspace_of)) -> Response:
    """
    @param body the current password, the new one and its repeat
    @param ws the request's workspace
    @return 204; this session stays, every other one of the account ends
    @throws Problem invalid_request if the repeat differs, the current password is wrong or the
            new one breaks a rule
    """
    if not same_password(body.password, body.confirm):
        raise Problem("invalid_request", MISMATCH, field="confirm")
    try:
        ws.accounts.change_password(ws.user.id, body.current, body.password,
                                    keep_session=ws.session_id)
    except AccountError as e:
        field = "current" if "current password" in str(e) else "password"
        raise Problem("invalid_request", str(e), field=field) from e
    return Response(status_code=204)
