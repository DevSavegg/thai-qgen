"""
GET /api/health (public): the server answers, its version, and where model inference runs
(qgen_api.health.inference_status). The model server's model names are part of the answer only
for a signed-in owner; anyone else gets where inference runs and whether it answers.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from qgen_api import health
from qgen_api.access import SESSION_COOKIE
from qgen_api.routes import state_of
from qgen_api.views import app_version

router = APIRouter(tags=["system"])


def _is_owner(request: Request) -> bool:
    """
    Says whether a request to this public path carries the owner's session.

    @param request the request
    @return true when its session cookie is valid and belongs to the owner
    """
    signed = state_of(request).accounts.session(request.cookies.get(SESSION_COOKIE))
    return signed is not None and signed.user.is_owner


@router.get("/api/health")
def get_health(request: Request) -> dict[str, Any]:
    """
    @param request the request (its session decides whether model names are listed)
    @return {status: "ok", version, inference: {backend, reachable, round_trip_ms, models}};
            models only for a signed-in owner
    """
    inference = health.inference_status()
    if not _is_owner(request):
        inference = health.public_view(inference)
    return {"status": "ok", "version": app_version(), "inference": inference}
