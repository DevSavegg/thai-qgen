"""
One scenario of a scenario set: read it with its questions, edit its title and text (the
original stays; it and its questions are checked again), and write it and its questions again.

| route                                      | status | refused with                       |
|--------------------------------------------|--------|------------------------------------|
| GET   /api/scenarios/{id}                  | 200    |                                    |
| PATCH /api/scenarios/{id}                  | 200    | 400 invalid_request (title, text)  |
| POST  /api/scenarios/{id}/regenerations    | 202    | 409 conflict: its lesson is gone   |
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from qgen.library import StoredScenario
from qgen.scenario_edits import SCENARIO_RECHECK, SCENARIO_REGENERATE

from qgen_api.access import Workspace, workspace_of
from qgen_api.jobview import JobView
from qgen_api.problems import Problem
from qgen_api.routes import job_view, missing
from qgen_api.schemas import ScenarioEdit
from qgen_api.services import Conflict, FieldError, regenerate_scenario_task, save_scenario
from qgen_api.views import scenario_json, set_name
from qgen_api.worker import Task

router = APIRouter(tags=["scenarios"])


def scenario_of(ws: Workspace, scenario_id: int) -> tuple[JobView, StoredScenario]:
    """
    @param ws the request's workspace
    @param scenario_id a scenario
    @return its set and the scenario
    @throws Problem not_found if the space has no such scenario (or it is deleted)
    """
    stored = ws.library.get_scenario(scenario_id)
    if stored is None:
        raise missing(f"scenario {scenario_id}")
    view = job_view(ws, stored.job_id)
    scenario = next((s for s in view.scenarios if s.id == scenario_id), None)
    if scenario is None:
        raise missing(f"scenario {scenario_id}")
    return view, scenario


def _active_task(ws: Workspace, job_id: int, scenario_id: int) -> Task | None:
    """
    @param ws the request's workspace
    @param job_id the scenario's set
    @param scenario_id the scenario
    @return the regenerate or re-check task queued or running on it, or None
    """
    return next((task for task in ws.worker.tasks(job_id=job_id, active=True)
                 if task.kind in (SCENARIO_REGENERATE, SCENARIO_RECHECK)
                 and task.target == scenario_id), None)


def _answer(ws: Workspace, scenario_id: int, task: Task | None) -> dict[str, Any]:
    """
    @param ws the request's workspace
    @param scenario_id a scenario
    @param task the task an action queued, or None
    @return {scenario, task}
    """
    view, scenario = scenario_of(ws, scenario_id)
    running = task or _active_task(ws, view.job.id, scenario_id)
    return {"scenario": scenario_json(view, scenario, running),
            "task": None if running is None else running.to_dict()}


@router.get("/api/scenarios/{scenario_id}")
def get_scenario(scenario_id: int, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param scenario_id a scenario
    @param ws the request's workspace
    @return {scenario, items: [{item_id, number, stem, lang}], job_id, set_name, set_lang}
    """
    view, scenario = scenario_of(ws, scenario_id)
    name, lang = set_name(view)
    items = [item for item in view.items if item.stored.scenario_id == scenario_id]
    return {"scenario": scenario_json(view, scenario,
                                      _active_task(ws, view.job.id, scenario_id)),
            "items": [{"item_id": item.stored.id, "number": item.number,
                       "stem": item.stored.item.stem, "lang": item.lang} for item in items],
            "job_id": view.job.id, "set_name": name, "set_lang": lang}


@router.patch("/api/scenarios/{scenario_id}")
def edit(scenario_id: int, body: ScenarioEdit,
         ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param scenario_id a scenario
    @param body its new title and text
    @param ws the request's workspace
    @return {scenario, task}: the re-check task, or null if nothing changed or its lesson is
            gone
    @throws Problem invalid_request when the title or the text is empty
    """
    scenario_of(ws, scenario_id)
    try:
        task = save_scenario(ws, scenario_id, body.title, body.text)
    except FieldError as e:
        raise Problem("invalid_request", str(e), field=e.field) from e
    return _answer(ws, scenario_id, task)


@router.post("/api/scenarios/{scenario_id}/regenerations", status_code=202)
def regenerate(scenario_id: int, ws: Workspace = Depends(workspace_of)) -> JSONResponse:
    """
    @param scenario_id a scenario
    @param ws the request's workspace
    @return 202 {scenario, task}: writing it and its questions again is queued
    @throws Problem conflict when its lesson is gone
    """
    scenario_of(ws, scenario_id)
    try:
        task = regenerate_scenario_task(ws, scenario_id)
    except Conflict as e:
        raise Problem("conflict", str(e)) from e
    return JSONResponse(_answer(ws, scenario_id, task), status_code=202)
