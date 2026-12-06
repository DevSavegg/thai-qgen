"""
GET /api/tasks (the space's background tasks, newest last) and GET /api/tasks/{id} (one task,
polled while it runs).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from qgen_api.access import Workspace, workspace_of
from qgen_api.routes import missing
from qgen_api.worker import TASK_KINDS

router = APIRouter(tags=["tasks"])


@router.get("/api/tasks")
def list_tasks(active: bool | None = None, kind: str | None = None, job_id: int | None = None,
               ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param active only active (true) or finished (false) tasks, or None for both
    @param kind only tasks of this kind (qgen_api.worker.TASK_KINDS), or None for all
    @param job_id only the tasks on this set's questions and scenarios, or None for all
    @param ws the request's workspace
    @return {items: [Task]}
    """
    tasks = ws.worker.tasks(job_id=job_id, active=active)
    if kind is not None:
        tasks = [task for task in tasks if task.kind == kind] if kind in TASK_KINDS else []
    return {"items": [task.to_dict() for task in tasks]}


@router.get("/api/tasks/{task_id}")
def get_task(task_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param task_id a task
    @param ws the request's workspace
    @return its status, message, error and result
    @throws Problem not_found if the space has no such task
    """
    task = ws.worker.task(task_id)
    if task is None:
        raise missing(f"task {task_id}")
    return task.to_dict()
