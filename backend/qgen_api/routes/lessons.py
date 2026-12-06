"""
The space's lessons: the list (with the PDFs being read), upload, the sample lessons, one lesson
with its sections, and delete.

| route                          | answer                                                      |
|--------------------------------|-------------------------------------------------------------|
| GET    /api/lessons            | {items (newest first), extracting, samples, max_upload_mb}   |
| POST   /api/lessons            | multipart "files" (and "ocr"): {items: [UploadOutcome]}      |
| POST   /api/lessons/samples    | {lang}: 201 added, 200 already there                         |
| GET    /api/lessons/{id}       | the lesson, its sections, the index, its question sets       |
| DELETE /api/lessons/{id}       | 204; its vectors go too, its finished sets stay              |

A file over the size limit or a tester's OCR limit is "skipped" with the reason in its outcome;
the other files of the upload go ahead.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response

from qgen.extract import OCR_MODES
from qgen.retrieve import Retriever

from qgen_api.access import Workspace, workspace_of
from qgen_api.presets import EMBEDDER
from qgen_api.problems import Problem
from qgen_api.routes import missing
from qgen_api.schemas import SampleRequest
from qgen_api.services import (
    UPLOAD_OCR,
    add_sample,
    extract_tasks,
    indexed_chunks,
    job_rows,
    sample_languages,
    upload_lessons,
)
from qgen_api.views import (
    chunk_json,
    extraction_line,
    index_line,
    job_row,
    lesson_summary,
)
from qgen_api.worker import INDEX

router = APIRouter(tags=["lessons"])


@router.get("/api/lessons")
def list_lessons(ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param ws the request's workspace
    @return {items: [LessonSummary] newest first, extracting: [Task], samples, max_upload_mb}
    """
    lessons = list(reversed(ws.library.list_lessons()))
    return {"items": [lesson_summary(lesson, ws.library.extraction(lesson.id))
                      for lesson in lessons],
            "extracting": [task.to_dict() for task in extract_tasks(ws)],
            "samples": sample_languages(), "max_upload_mb": ws.max_upload_mb}


@router.post("/api/lessons")
def upload(files: list[UploadFile] = File(default=[]), ocr: str = Form(UPLOAD_OCR),
           ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param files the lesson files
    @param ocr how PDFs are read: "auto", "always" or "never"
    @param ws the request's workspace
    @return {items: [UploadOutcome]}, one per file in order; a PDF read with OCR in the
            background is "extracting" with its task id in extract_task (GET /api/tasks/{id})
    @throws Problem invalid_request without files or for an unknown OCR choice
    """
    if ocr not in OCR_MODES:
        raise Problem("invalid_request", f"ocr must be one of {', '.join(OCR_MODES)}.",
                      field="ocr")
    outcomes = upload_lessons(ws, files, ocr=ocr)
    if not outcomes:
        raise Problem("invalid_request", "Choose one or more lesson files to add.",
                      field="files")
    return {"items": [outcome.to_dict() for outcome in outcomes]}


@router.post("/api/lessons/samples", status_code=201)
def add_sample_lesson(body: SampleRequest,
                      ws: Workspace = Depends(workspace_of)) -> JSONResponse:
    """
    @param body {lang}: "th" or "en"
    @param ws the request's workspace
    @return {outcome, lesson_id}: 201 when it was added, 200 when it was already there
    @throws Problem not_found when that sample does not ship with the app; invalid_request when
            it could not be added
    """
    outcome = add_sample(ws, body.lang)
    if outcome is None:
        raise Problem("not_found", f"There is no {body.lang!r} sample lesson here.")
    if outcome.lesson is None:
        raise Problem("invalid_request", outcome.error or "The sample lesson could not be added.")
    return JSONResponse({"outcome": outcome.to_dict(), "lesson_id": outcome.lesson.id},
                        status_code=201 if outcome.status == "added" else 200)


@router.get("/api/lessons/{lesson_id}")
def get_lesson(lesson_id: str, ws: Workspace = Depends(workspace_of)) -> dict[str, Any]:
    """
    @param lesson_id a lesson
    @param ws the request's workspace
    @return the contract's LessonDetail: the lesson, its sections with their text, how many are
            indexed (and the index line), how its file was read, and the sets made from it
    @throws Problem not_found if the space has no such lesson
    """
    lesson = ws.library.get_lesson(lesson_id)
    if lesson is None:
        raise missing(f"lesson {lesson_id}")
    chunks = ws.library.chunks(lesson_id)
    indexed = indexed_chunks(ws, lesson_id)
    index_task = next((task for task in reversed(ws.worker.tasks())
                       if task.kind == INDEX and str(task.target) == lesson_id), None)
    extraction = ws.library.extraction(lesson_id)
    return {"lesson": lesson_summary(lesson, extraction),
            "chunks": [chunk_json(chunk) for chunk in chunks], "indexed_chunks": indexed,
            "embedder": EMBEDDER, "index_task": None if index_task is None else index_task.to_dict(),
            "index_line": index_line(indexed, len(chunks), index_task),
            "extraction": extraction, "extraction_line": extraction_line(extraction),
            "sets": [job_row(row) for row in job_rows(ws, lesson_id=lesson_id)]}


@router.delete("/api/lessons/{lesson_id}", status_code=204)
def delete_lesson(lesson_id: str, ws: Workspace = Depends(workspace_of)) -> Response:
    """
    @param lesson_id a lesson
    @param ws the request's workspace
    @return 204; the lesson and its vectors are gone (its finished question sets stay)
    @throws Problem not_found if the space has no such lesson
    """
    if not Retriever(ws.library, ws.index).delete_lesson(lesson_id):
        raise missing(f"lesson {lesson_id}")
    return Response(status_code=204)
