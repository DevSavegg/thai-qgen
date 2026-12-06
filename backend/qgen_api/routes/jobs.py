"""
Question sets: the list, creating one, its live status (also as Server-Sent Events), the set
page's whole view, its questions as export records, its raw result, How it works for it, its
exports, and rerolling its failing questions.

| route                                   | answer                                             |
|-----------------------------------------|----------------------------------------------------|
| GET    /api/jobs?limit&status           | {items: [JobRow]} newest first                      |
| POST   /api/jobs                        | 201 + Location: {job_id, kind, request}; 429        |
|                                         | limit_reached for a tester limit                    |
| GET    /api/jobs/{id}                   | JobStatus                                           |
| GET    /api/jobs/{id}/events            | JobStatus as text/event-stream (qgen_api.events)    |
| GET    /api/jobs/{id}/view?show         | SetView                                             |
| GET    /api/jobs/{id}/items             | {items: [ItemRecord + deleted]}                     |
| GET    /api/jobs/{id}/result            | the stored JobResult or TopicResult                 |
| GET    /api/jobs/{id}/inspector         | Inspector                                           |
| GET    /api/jobs/{id}/exports/{format}  | the file, as a download (?show filters it)          |
| GET    /api/jobs/{id}/reroll            | {reroll}                                            |
| POST   /api/jobs/{id}/reroll            | 202 {reroll}; 409 when the set is not done or       |
|                                         | nothing can be rerolled                             |
| DELETE /api/jobs/{id}/reroll            | {reroll}: waiting tries are cancelled, a running    |
|                                         | one finishes                                        |
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from qgen.library import JOB_STATUSES

from qgen_api.access import Workspace, public_base, workspace_of
from qgen_api.events import job_events
from qgen_api.exports import EXPORTERS, FORMATS, filename
from qgen_api.inspector import inspector_json
from qgen_api.jobview import SHOW_FILTERS
from qgen_api.limits import LimitReached
from qgen_api.problems import Problem
from qgen_api.routes import job_view, missing, state_of
from qgen_api.schemas import JobCreate, RerollStart
from qgen_api.services import (
    Conflict,
    create_job,
    job_json,
    job_rows,
    start_reroll,
    task_errors,
)
from qgen_api.views import item_record, job_row, set_name, set_view, share_json

router = APIRouter(tags=["jobs"])

MAX_LIST = 100
"""The most sets GET /api/jobs returns."""


@router.get("/api/jobs")
def list_jobs(limit: Annotated[int, Query(ge=1, le=MAX_LIST)] = MAX_LIST,
              status: Annotated[list[str] | None, Query()] = None,
              ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param limit at most this many sets
    @param status keep only these statuses (repeat the parameter for several), or None for all
    @param ws the request's workspace
    @return {items: [JobRow]}, newest first
    @throws Problem invalid_request for an unknown status
    """
    unknown = [value for value in status or [] if value not in JOB_STATUSES]
    if unknown:
        raise Problem("invalid_request", f"Unknown status: {', '.join(unknown)}.",
                      field="status")
    return {"items": [job_row(row) for row in job_rows(ws, limit, statuses=status)]}


@router.post("/api/jobs", status_code=201)
def create(body: JobCreate, ws: Workspace = Depends(workspace_of)) -> JSONResponse:
    """
    @param body the composer's choices
    @param ws the request's workspace
    @return 201 {job_id, kind, request} with Location /api/jobs/{id}
    @throws Problem invalid_request for fields that don't fit (the composer's sentence),
            limit_reached for a tester limit
    """
    try:
        job_id = create_job(ws, body.values())
    except LimitReached:
        raise
    except ValueError as e:
        raise Problem("invalid_request", str(e), field=getattr(e, "field", None)) from e
    job = ws.library.get_job(job_id)
    return JSONResponse({"job_id": job_id, "kind": job.kind, "request": job.request},
                        status_code=201, headers={"Location": f"/api/jobs/{job_id}"})


def _job(ws: Workspace, job_id: int):
    """
    @param ws the request's workspace
    @param job_id a set
    @return its library record
    @throws Problem not_found if the space has no such set
    """
    job = ws.library.get_job(job_id)
    if job is None:
        raise missing(f"question set {job_id}")
    return job


@router.get("/api/jobs/{job_id}")
def get_job(job_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a set
    @param ws the request's workspace
    @return its JobStatus
    """
    return job_json(ws, _job(ws, job_id))


@router.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: int, request: Request,
                            ws: Workspace = Depends(workspace_of)) -> StreamingResponse:
    """
    Live progress (qgen_api.events): one long request instead of polling GET /api/jobs/{id}.

    @param job_id a set
    @param request the request (the stream ends when the browser goes)
    @param ws the request's workspace
    @return a text/event-stream of the set's JobStatus as it changes, ending when it finishes
    @throws Problem not_found if the space has no such set
    """
    if await run_in_threadpool(ws.library.get_job, job_id) is None:
        raise missing(f"question set {job_id}")

    def snapshot() -> dict[str, Any] | None:
        """
        @return the set's JobStatus now, or None once it is gone
        """
        job = ws.library.get_job(job_id)
        return None if job is None else job_json(ws, job)

    stream = job_events(snapshot, request.is_disconnected)
    return StreamingResponse(stream, media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no"})


@router.get("/api/jobs/{job_id}/view")
def get_set_view(job_id: int, request: Request, show: str = "all",
                 ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a set
    @param request the request (where its practice link points)
    @param show the item filter: "all", "passed" or "failed"
    @param ws the request's workspace
    @return its SetView
    @throws Problem invalid_request for an unknown filter
    """
    if show not in SHOW_FILTERS:
        raise Problem("invalid_request", f"show must be one of {', '.join(SHOW_FILTERS)}.",
                      field="show")
    view = job_view(ws, job_id)
    worker = ws.worker
    base = public_base(request, state_of(request).public_url)
    share = share_json(view, ws.accounts.share_token(ws.user.id, job_id), base)
    return set_view(view, show=show, tasks=worker.tasks(job_id=job_id, active=True),
                    busy_with=worker.busy_with(), reroll=worker.reroll(job_id),
                    task_errors=task_errors(ws, view), job=job_json(ws, view.job),
                    share=share)


@router.get("/api/jobs/{job_id}/items")
def list_job_items(job_id: int, include_deleted: bool = False,
                   ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a set
    @param include_deleted also the deleted questions (after the others)
    @param ws the request's workspace
    @return {items: [ItemRecord with deleted]}
    """
    view = job_view(ws, job_id)
    items = [*view.items, *(view.deleted if include_deleted else [])]
    return {"items": [item_record(item) for item in items]}


@router.get("/api/jobs/{job_id}/result")
def get_job_result(job_id: int, ws: Workspace = Depends(workspace_of)) -> JSONResponse:
    """
    @param job_id a set
    @param ws the request's workspace
    @return its whole result (qgen.pipeline.JobResult or qgen.rag.TopicResult to_dict)
    @throws Problem not_found if the set is unknown or has no result yet
    """
    job = ws.library.get_job(job_id)
    if job is None or job.result is None:
        raise Problem("not_found", f"Question set {job_id} has no result here (yet).")
    return JSONResponse(job.result)


@router.get("/api/jobs/{job_id}/inspector")
def get_inspector(job_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a set
    @param ws the request's workspace
    @return its Inspector (How it works for this set)
    """
    view = job_view(ws, job_id)
    name, lang = set_name(view)
    return inspector_json(view, ws.library.item_history(job_id=job_id),
                          job=job_json(ws, view.job), name=name, lang=lang)


@router.get("/api/jobs/{job_id}/exports/{format}")
def export_job(job_id: int, format: str, show: str = "all",
               ws: Workspace = Depends(workspace_of)) -> Response:
    """
    @param job_id a set
    @param format docx, csv, json, moodle, gift, kahoot or wayground
    @param show the item filter ("all", "passed", "failed"; another shows all)
    @param ws the request's workspace
    @return the file, as a download of the questions that are not deleted
    @throws Problem not_found for an unknown set or format
    """
    if format not in FORMATS:
        raise missing(f"export format {format}")
    view = job_view(ws, job_id)
    items = view.shown(show if show in SHOW_FILTERS else "all")
    return Response(EXPORTERS[format](view, items), media_type=FORMATS[format], headers={
        "Content-Disposition": f'attachment; filename="{filename(job_id, format)}"'})


@router.get("/api/jobs/{job_id}/reroll")
def get_reroll(job_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a set
    @param ws the request's workspace
    @return {reroll: its state, or null}
    """
    _job(ws, job_id)
    return {"reroll": ws.worker.reroll(job_id)}


@router.post("/api/jobs/{job_id}/reroll", status_code=202)
def start(job_id: int, body: RerollStart | None = None,
          ws: Workspace = Depends(workspace_of)) -> JSONResponse:
    """
    Rerolls failing questions until they pass (qgen_api.worker.Worker.start_reroll).

    @param job_id a set
    @param body {items}: only these questions, or nothing for every failing question that is
           not deleted, kept or edited
    @param ws the request's workspace
    @return 202 {reroll}
    @throws Problem not_found for an unknown set; conflict when it is not done or nothing can be
            rerolled
    """
    _job(ws, job_id)
    try:
        state = start_reroll(ws, job_id, None if body is None else body.items)
    except Conflict as e:
        raise Problem("conflict", str(e)) from e
    return JSONResponse({"reroll": state}, status_code=202)


@router.delete("/api/jobs/{job_id}/reroll")
def stop(job_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param job_id a set
    @param ws the request's workspace
    @return {reroll: its state, or null if it had none}: waiting tries are cancelled, a running
            one finishes
    """
    _job(ws, job_id)
    return {"reroll": ws.worker.stop_reroll(job_id)}
