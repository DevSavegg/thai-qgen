"""
One question: read it with its set, edit it (the original stays, a re-check is queued), delete
and restore it, revert an edit, keep a failing one anyway (or undo that), and write a new version
of it. Every action answers {item, task}: the question as the set page shows it now, and the task
it queued (or the one still running on it), or null.

| route                                  | status | refused with                               |
|----------------------------------------|--------|--------------------------------------------|
| GET    /api/items/{id}                 | 200    |                                            |
| PATCH  /api/items/{id}                 | 200    | 400 invalid_request (the field at fault)   |
| DELETE /api/items/{id}                 | 200    |                                            |
| POST   /api/items/{id}/restore         | 200    |                                            |
| POST   /api/items/{id}/revert          | 200    | 409 conflict: not edited                   |
| PUT    /api/items/{id}/keep            | 200    | 409 conflict: deleted, passing or kept     |
| DELETE /api/items/{id}/keep            | 200    | 409 conflict: not kept                     |
| POST   /api/items/{id}/regenerations   | 202    | 409 conflict: deleted, or its lesson gone  |
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from qgen_api.access import Workspace, workspace_of
from qgen_api.problems import Problem
from qgen_api.routes import item_of
from qgen_api.schemas import ItemEdit
from qgen_api.services import Conflict, FieldError, edit_item, edit_values, item_action
from qgen_api.views import item_json, set_name
from qgen_api.worker import RECHECK, REGENERATE, Task

router = APIRouter(tags=["items"])


def _answer(ws: Workspace, item_id: int, task: Task | None) -> dict[str, Any]:
    """
    @param ws the request's workspace
    @param item_id a question
    @param task the task the action queued, or None
    @return {item, task}: the question now, and the task queued (or still running on it)
    """
    view, item = item_of(ws, item_id)
    running = task or _active_task(ws, view.job.id, item_id)
    return {"item": item_json(view, item, running),
            "task": None if running is None else running.to_dict()}


def _active_task(ws: Workspace, job_id: int, item_id: int) -> Task | None:
    """
    @param ws the request's workspace
    @param job_id the question's set
    @param item_id the question
    @return the regenerate or re-check task queued or running on it, or None
    """
    return next((task for task in ws.worker.tasks(job_id=job_id, active=True)
                 if task.kind in (REGENERATE, RECHECK) and task.target == item_id), None)


def _act(ws: Workspace, item_id: int, action: str) -> dict[str, Any]:
    """
    @param ws the request's workspace
    @param item_id a question
    @param action "delete", "restore", "revert", "keep", "unkeep" or "regenerate"
    @return {item, task}
    @throws Problem not_found for a question not in the space; conflict when the action does
            not fit its state
    """
    item_of(ws, item_id)
    try:
        task = item_action(ws, item_id, action)
    except Conflict as e:
        raise Problem("conflict", str(e)) from e
    return _answer(ws, item_id, task)


@router.get("/api/items/{item_id}")
def get_item(item_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param item_id a question
    @param ws the request's workspace
    @return {item, job_id, set_name, set_lang}
    """
    view, item = item_of(ws, item_id)
    name, lang = set_name(view)
    return {"item": item_json(view, item, _active_task(ws, view.job.id, item_id)),
            "job_id": view.job.id, "set_name": name, "set_lang": lang}


@router.patch("/api/items/{item_id}")
def edit(item_id: int, body: ItemEdit, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param item_id a question
    @param body the fields to change: stem, options, the key (answer_index, answer_indices or
           is_true) and rationale; the others keep their value
    @param ws the request's workspace
    @return {item, task}: the re-check task, or null if nothing changed or its lesson is gone
    @throws Problem invalid_request with the field at fault
    """
    _, item = item_of(ws, item_id)
    try:
        task = edit_item(ws, item_id, edit_values(item.stored, body.given()))
    except FieldError as e:
        raise Problem("invalid_request", str(e), field=e.field) from e
    except ValueError as e:
        raise Problem("invalid_request", str(e)) from e
    return _answer(ws, item_id, task)


@router.delete("/api/items/{item_id}")
def delete(item_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param item_id a question
    @param ws the request's workspace
    @return {item, task}: it is deleted (Restore brings it back)
    """
    return _act(ws, item_id, "delete")


@router.post("/api/items/{item_id}/restore")
def restore(item_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param item_id a deleted question
    @param ws the request's workspace
    @return {item, task}: it is back in the set
    """
    return _act(ws, item_id, "restore")


@router.post("/api/items/{item_id}/revert")
def revert(item_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param item_id an edited question
    @param ws the request's workspace
    @return {item, task}: the generated original again, with the checks it had
    """
    return _act(ws, item_id, "revert")


@router.put("/api/items/{item_id}/keep")
def keep(item_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param item_id a failing question
    @param ws the request's workspace
    @return {item, task}: it counts as passed
    """
    return _act(ws, item_id, "keep")


@router.delete("/api/items/{item_id}/keep")
def unkeep(item_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param item_id a kept question
    @param ws the request's workspace
    @return {item, task}: it fails again as its checks say
    """
    return _act(ws, item_id, "unkeep")


@router.post("/api/items/{item_id}/regenerations", status_code=202)
def regenerate(item_id: int, ws: Workspace = Depends(workspace_of)) -> JSONResponse:
    """
    @param item_id a question
    @param ws the request's workspace
    @return 202 {item, task}: a new version of it is queued
    """
    return JSONResponse(_act(ws, item_id, "regenerate"), status_code=202)
