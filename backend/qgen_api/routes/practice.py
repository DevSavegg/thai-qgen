"""
Practice links (qgen_api.practice): the owner's share of a finished set, the owner's preview,
and the public practice answer a link opens.

| route                          | who                  | answer                                  |
|--------------------------------|----------------------|-----------------------------------------|
| GET    /api/jobs/{id}/share    | the set's owner      | Share                                   |
| PUT    /api/jobs/{id}/share    | the set's owner      | Share with a working link; 409 while    |
|                                |                      | the set has nothing to practise         |
| DELETE /api/jobs/{id}/share    | the set's owner      | Share without a link                    |
| GET    /api/jobs/{id}/practice | the set's owner      | Practice (preview)                      |
| GET    /api/practice/{token}   | anyone with the link | Practice; 404 for a link that doesn't   |
|                                |                      | work; 429 rate_limited past the limit   |

The public answer carries X-Robots-Tag: noindex, nofollow, whatever its status.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from qgen.library import DONE

from qgen_api.access import Workspace, client_of, public_base, workspace_of
from qgen_api.jobview import JobView, load_job_view
from qgen_api.practice import PRACTICE_REQUESTS, PRACTICE_WINDOW_S, RateLimit
from qgen_api.problems import Problem, problem_response
from qgen_api.routes import job_view, state_of
from qgen_api.views import practice_json, share_json

router = APIRouter(tags=["practice"])

ROBOTS = {"X-Robots-Tag": "noindex, nofollow"}
"""The header every public practice answer carries."""

DEAD_LINK = "This practice link doesn't work. The teacher may have stopped it. Ask them for a new one."
"""The detail of a practice link that opens nothing."""

TOO_MANY = "Too many requests. Wait a few minutes, then open the link again."
"""The detail of a practice request past the rate limit."""

NOTHING_TO_PRACTISE = "Nothing to practise: this set isn't finished or has no questions."
"""The detail when a set has no questions to practise or share."""


def practice_limit(request: Request) -> RateLimit:
    """
    @param request any request
    @return the app's practice rate limit (app.state.practice_limit), made on first use
    """
    limit = getattr(request.app.state, "practice_limit", None)
    if limit is None:
        limit = request.app.state.practice_limit = RateLimit(PRACTICE_REQUESTS,
                                                             PRACTICE_WINDOW_S)
    return limit


def practicable(view: JobView) -> bool:
    """
    @param view a set
    @return true if it is done and has questions that are not deleted
    """
    return view.job.status == DONE and bool(view.items)


def _share(request: Request, ws: Workspace, view: JobView) -> dict[str, Any]:
    """
    @param request the owner's request (where the link points)
    @param ws the owner's workspace
    @param view the set
    @return its Share
    """
    base = public_base(request, state_of(request).public_url)
    return share_json(view, ws.accounts.share_token(ws.user.id, view.job.id), base)


@router.get("/api/jobs/{job_id}/share")
def get_share(job_id: int, request: Request,
              ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a set
    @param request the request
    @param ws the request's workspace
    @return its Share: whether it can be shared, and its link if one works
    """
    return _share(request, ws, job_view(ws, job_id))


@router.put("/api/jobs/{job_id}/share")
def create_share(job_id: int, request: Request,
                 ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a finished set with questions
    @param request the request
    @param ws the request's workspace
    @return its Share with a working link (the one that already works, if any)
    @throws Problem conflict while it has nothing to practise
    """
    view = job_view(ws, job_id)
    if not practicable(view):
        raise Problem("conflict", NOTHING_TO_PRACTISE)
    ws.accounts.create_share(ws.user.id, job_id)
    return _share(request, ws, view)


@router.delete("/api/jobs/{job_id}/share")
def revoke_share(job_id: int, request: Request,
                 ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a set
    @param request the request
    @param ws the request's workspace
    @return its Share without a link; the old link answers 404 from now on
    """
    view = job_view(ws, job_id)
    ws.accounts.revoke_share(ws.user.id, job_id)
    return _share(request, ws, view)


@router.get("/api/jobs/{job_id}/practice")
def preview_practice(job_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a set
    @param ws the request's workspace
    @return its Practice as students see it (preview: true)
    @throws Problem not_found while it has nothing to practise
    """
    view = job_view(ws, job_id)
    if not practicable(view):
        raise Problem("not_found", NOTHING_TO_PRACTISE)
    return practice_json(view, preview=True)


@router.get("/api/practice/{token}")
def get_practice(token: str, request: Request) -> JSONResponse:
    """
    @param token a practice link's token
    @param request the request (who sent it counts for the rate limit)
    @return the Practice of the one set the link opens
    """
    path = request.url.path
    if not practice_limit(request).allow(client_of(request)):
        return problem_response("rate_limited", TOO_MANY, path,
                                headers={**ROBOTS, "Retry-After": str(int(PRACTICE_WINDOW_S))})
    shared = state_of(request).shared_set(token)
    view = None if shared is None else load_job_view(shared.library, shared.job_id)
    if view is None or not practicable(view):
        return problem_response("not_found", DEAD_LINK, path, headers=ROBOTS)
    return JSONResponse(practice_json(view, preview=False), headers=ROBOTS)
