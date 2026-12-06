"""
The API's routers, one per tag of docs/api/openapi.yaml: system, auth, account, admin, meta,
lessons, jobs, items, scenarios, tasks and practice. Each route is thin: it parses the request,
calls qgen_api.services, and shapes the answer with qgen_api.views.

The helpers below find what a request names in its own space; anything else is a 404 not_found
(another person's id included).
"""

from __future__ import annotations

from fastapi import Request

from qgen_api.access import AppState, Workspace
from qgen_api.jobview import ItemView, JobView, load_job_view
from qgen_api.problems import Problem


def state_of(request: Request) -> AppState:
    """
    @param request any request
    @return the app's shared state
    """
    return request.app.state.qgen


def missing(what: str) -> Problem:
    """
    @param what the thing that is not there, e.g. "question set 4"
    @return the 404 not_found problem to raise
    """
    return Problem("not_found", f"There is no {what} here.")


def job_view(ws: Workspace, job_id: int) -> JobView:
    """
    @param ws the request's workspace
    @param job_id a question set
    @return it with its questions
    @throws Problem not_found if the space has no such set
    """
    view = load_job_view(ws.library, job_id)
    if view is None:
        raise missing(f"question set {job_id}")
    return view


def item_of(ws: Workspace, item_id: int) -> tuple[JobView, ItemView]:
    """
    @param ws the request's workspace
    @param item_id a question
    @return its set and the question
    @throws Problem not_found if the space has no such question
    """
    stored = ws.library.get_item(item_id)
    view = None if stored is None else load_job_view(ws.library, stored.job_id)
    item = None if view is None else next(
        (i for i in [*view.items, *view.deleted] if i.stored.id == item_id), None)
    if item is None:
        raise missing(f"question {item_id}")
    return view, item
