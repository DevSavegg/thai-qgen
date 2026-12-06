"""
What the API's routes do to a space, apart from shaping the answer: uploading lessons, queueing
question sets, editing, reverting and regenerating questions, rerolling, editing scenarios, and
the job lists. The routes (qgen_api.routes) parse the request, call these, and shape the result
with qgen_api.views.

Request threads only read and write the libraries; everything that calls a model (jobs, OCR,
indexing, regeneration, re-checks) is queued for the one worker thread (qgen_api.worker). An
uploaded PDF is read without OCR in the request; if some of its pages need OCR (qgen.extract,
"auto"), or the request asked for OCR on every page, the file goes to the worker as an "extract"
task instead.

Errors: a ValueError carries a sentence for the person (400); FieldError also names the request
field at fault; Conflict means the action does not fit the item's or the set's state (409);
qgen_api.limits.LimitReached is a tester limit (429).

Tuning knobs: MAX_UPLOAD_MB, FAILED_TASK_SHOW_S, UPLOAD_OCR, FINISHED_EXTRACT_SHOW, SAMPLE_LESSONS.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from fastapi import UploadFile

from qgen.embed import EMBED_ALIASES
from qgen.extract import NoTextLayerError, UnsupportedFileError
from qgen.library import DONE, FAILED, QUEUED, RUNNING, Job, Library, LessonInfo, StoredItem
from qgen.loading import load_lesson_bytes
from qgen.regenerate import item_context
from qgen.scenario_edits import SCENARIO_RECHECK, SCENARIO_REGENERATE, scenario_setting
from qgen.schema import MCQItem, QuestionType, normalize_option
from qgen.text import detect_language

from qgen_api.access import Workspace
from qgen_api.accounts import JOB, OCR_PAGES
from qgen_api.jobview import JobView, busy_text, stage_text
from qgen_api.limits import check_job, check_ocr, too_large
from qgen_api.presets import EMBEDDER, parse_job_spec, setup_label
from qgen_api.worker import EXTRACT, INDEX, JOB_SCAN_LIMIT, RECHECK, REGENERATE, Task

MAX_UPLOAD_MB = 50
"""
Largest lesson file the owner may upload, in MB (testers: QGEN_TESTER_UPLOAD_MB, qgen_api.limits); a
50-page text PDF is about 1 MB, a 39-slide photo-heavy deck about 11 MB.
"""

FAILED_TASK_SHOW_S = 600
"""Seconds a failed regeneration, re-check or PDF reading stays in the answers that list them."""

UPLOAD_OCR = "auto"
"""
How uploaded PDFs are read when the request does not say (qgen.extract.OCR_MODES): "auto" reads
the pages that show a picture and have almost no text layer with qgen.ocr.DEFAULT_OCR_MODEL.
"""

FINISHED_EXTRACT_SHOW = 5
"""Finished PDF readings (done or failed) the lesson list still includes, newest first."""

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "test" / "lessons"
"""Where the sample lessons are: the repo's frozen test lessons (data/test/lessons)."""

SAMPLE_LESSONS = {"th": "th-photosynthesis.json", "en": "en-photosynthesis.json"}
"""
The sample lesson an empty library offers, per language: Photosynthesis, a development lesson
(prompts were tuned on it, so the scorecard's held-out figures leave it out).
"""

NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
"""How an edit's messages count options ("Each of the four options needs text.")."""


class FieldError(ValueError):
    """
    A request field that does not fit; the message is for the person.

    @param message the sentence
    @param field the field at fault
    """

    def __init__(self, message: str, field: str):
        super().__init__(message)
        self.field = field


class Conflict(ValueError):
    """The action does not fit the state of the item or the set (409 conflict)."""


@dataclass
class UploadOutcome:
    """
    What happened to one uploaded file.

    @param filename the file's name
    @param status "added", "exists" (the same text was already in the library), "extracting" (a
           PDF read with OCR by the worker; the lesson comes when it is done) or "skipped"
    @param lesson the stored lesson, or None if skipped or still extracting
    @param warnings what extraction noticed (pages without text, Thai repairs, ...)
    @param error why it was skipped, or None
    @param task the index task queued for it, or the extract task when extracting, or None
    @param ocr_pages for "extracting": how many pages the text layer showed need OCR
    """

    filename: str
    status: str
    lesson: LessonInfo | None = None
    warnings: Sequence[str] = ()
    error: str | None = None
    task: Task | None = None
    ocr_pages: int = 0

    def to_dict(self) -> dict[str, Any]:
        """
        @return the outcome as the contract's UploadOutcome
        """
        lesson = self.lesson
        extracting = self.status == "extracting"
        return {
            "file": self.filename, "status": self.status, "error": self.error,
            "warnings": list(self.warnings),
            "lesson": None if lesson is None else {
                "id": lesson.id, "title": lesson.title, "lang": lesson.lang,
                "n_chunks": lesson.n_chunks, "chars": lesson.chars, "source": lesson.source},
            "index_task": None if self.task is None or extracting else self.task.id,
            "extract_task": self.task.id if self.task is not None and extracting else None,
            "ocr_pages": self.ocr_pages if extracting else None,
        }


@dataclass
class JobRow:
    """
    One line of the question set list.

    @param job the job (without its result)
    @param title what it asked about, e.g. "Whole lesson: DNA (th-dna)"
    @param n_items its items that are not deleted
    @param n_passed of those, the ones passing every reject check
    @param name the lesson title or the topic ("Whole lessons" for a blank topic)
    @param lang that name's language, or None
    """

    job: Job
    title: str
    n_items: int
    n_passed: int
    name: str = ""
    lang: str | None = None


# --- lessons ----------------------------------------------------------------------------------


def upload_lessons(ws: Workspace, files: list[UploadFile], *,
                   ocr: str = UPLOAD_OCR) -> list[UploadOutcome]:
    """
    Reads, stores and (through the worker) indexes uploaded lesson files.

    @param ws the request's workspace
    @param files the uploads
    @param ocr how PDFs are read (qgen.extract.OCR_MODES)
    @return what happened to each file, in order (add_lesson_file); a file over the size limit
            (the owner's MAX_UPLOAD_MB, a tester's QGEN_TESTER_UPLOAD_MB) is skipped
    """
    outcomes = []
    limit = ws.max_upload_bytes
    for upload in files:
        name = upload.filename or "upload"
        data = upload.file.read(limit + 1)
        if not name.strip() and not data:
            continue  # an empty part: no file was chosen
        if len(data) > limit:
            outcomes.append(UploadOutcome(name, "skipped",
                                          error=too_large(ws.limits, ws.owner_upload_mb)))
            continue
        outcomes.append(add_lesson_file(ws, name, data, ocr=ocr))
    return outcomes


def pdf_page_count(data: bytes) -> int | None:
    """
    @param data a PDF's bytes
    @return how many pages it has, or None if pypdf can't read it
    """
    import pypdf

    try:
        return len(pypdf.PdfReader(io.BytesIO(data)).pages)
    except Exception:  # a damaged PDF: the extract task reports what is wrong with it
        return None


def add_lesson_file(ws: Workspace, name: str, data: bytes, *,
                    ocr: str = UPLOAD_OCR) -> UploadOutcome:
    """
    Reads, stores and (through the worker) indexes one lesson file.

    A data/test lesson .json keeps its id; other files get one from their file name. A file whose
    text is already stored is reported as "exists". The vector index gets an index task for every
    lesson it doesn't fully hold yet. A PDF is first read without OCR; when some of its pages need
    OCR ("auto": pages showing a picture with almost no text layer) or ocr is "always", it goes to
    the worker as an extract task ("extracting") and the lesson is added when OCR is done, so the
    request never waits for a model. A tester's PDF that would break an OCR limit is skipped with
    the reason (qgen_api.limits.check_ocr); the pages it queues count for the day.

    @param ws the request's workspace
    @param name the file's name
    @param data its bytes
    @param ocr how PDFs are read (qgen.extract.OCR_MODES)
    @return what happened to it
    """
    try:
        try:
            loaded = load_lesson_bytes(data, name, ocr="never")
            needs_ocr = loaded.info.get("ocr_candidates") or []
        except NoTextLayerError as e:
            if ocr == "never" or (not e.ocr_pages and ocr != "always"):
                raise
            loaded, needs_ocr = None, e.ocr_pages
        is_pdf = name.lower().endswith(".pdf")
        if is_pdf and ocr != "never" and (needs_ocr or ocr == "always"):
            pages = len(needs_ocr)
            if ocr == "always":
                pages = ((loaded.info.get("pages") if loaded is not None else None)
                         or pdf_page_count(data) or pages)
            with ws.quota_lock:
                if ws.limits is not None:
                    waiting = sum(1 for task in ws.worker.tasks(active=True)
                                  if task.kind == EXTRACT)
                    check_ocr(ws.limits, name, pages,
                              ws.accounts.usage_today(ws.user.id, OCR_PAGES), waiting)
                task = ws.worker.submit_extract(data, name, ocr=ocr)
                ws.accounts.record_usage(ws.user.id, OCR_PAGES, pages,
                                         f"task {task.id} {task.created_at}")
            return UploadOutcome(name, "extracting", task=task, ocr_pages=len(needs_ocr))
        lesson_id = loaded.lesson_id if loaded.info.get("format") == "json" else None
        lesson, created = ws.library.add_lesson(
            loaded.text, title=loaded.title, lang=loaded.lang, source=loaded.source,
            lesson_id=lesson_id)
        if is_pdf and (created or ws.library.extraction(lesson.id) is None):
            # Read without OCR because no page needed it: the same as the mode asked for.
            ws.library.set_extraction(lesson.id, {**loaded.info, "ocr": ocr,
                                                  "source": loaded.source,
                                                  "seconds": round(loaded.seconds, 2)})
    except (UnsupportedFileError, ValueError) as e:  # LimitReached is a ValueError too
        return UploadOutcome(name, "skipped", error=str(e))
    task = None
    if ws.index is not None and (indexed_chunks(ws, lesson.id) or 0) < lesson.n_chunks:
        task = ws.worker.submit(INDEX, lesson.id)
    return UploadOutcome(name, "added" if created else "exists", lesson,
                         loaded.info.get("warnings") or (), None, task)


def sample_languages() -> list[str]:
    """
    @return the languages SAMPLE_LESSONS has a file for here, Thai first
    """
    return [lang for lang, name in SAMPLE_LESSONS.items() if (SAMPLE_DIR / name).is_file()]


def add_sample(ws: Workspace, lang: str) -> UploadOutcome | None:
    """
    @param ws the request's workspace
    @param lang "th" or "en"
    @return what happened to the sample lesson file (add_lesson_file), or None if there is none
            for that language
    """
    name = SAMPLE_LESSONS.get(lang)
    if name is None or not (SAMPLE_DIR / name).is_file():
        return None
    return add_lesson_file(ws, name, (SAMPLE_DIR / name).read_bytes())


def extract_tasks(ws: Workspace) -> list[Task]:
    """
    @param ws the request's workspace
    @return the PDF readings the lesson list includes: every queued or running extract task of
            the space, then the last FINISHED_EXTRACT_SHOW finished ones (failed ones only for
            FAILED_TASK_SHOW_S), oldest first
    """
    tasks = [task for task in ws.worker.tasks() if task.kind == EXTRACT]
    now = datetime.now(timezone.utc)
    finished = [task for task in tasks if not task.active and task.finished_at and (
        task.status != FAILED
        or (now - datetime.fromisoformat(task.finished_at)).total_seconds() < FAILED_TASK_SHOW_S)]
    shown = {task.id for task in finished[-FINISHED_EXTRACT_SHOW:]}
    return [task for task in tasks if task.active or task.id in shown]


def indexed_chunks(ws: Workspace, lesson_id: str) -> int | None:
    """
    @param ws the request's workspace
    @param lesson_id a lesson
    @return how many of its chunks the space's vector index holds for the app's embedder, or
            None without an index
    """
    if ws.index is None:
        return None
    return ws.index.count(EMBED_ALIASES.get(EMBEDDER, EMBEDDER), lesson_id)


# --- question sets ----------------------------------------------------------------------------


def create_job(ws: Workspace, data: dict[str, Any]) -> int:
    """
    @param ws the request's workspace
    @param data the composer fields
    @return the queued job's id (the worker is woken; it counts for the user's day)
    @throws LimitReached if a tester already has the most sets waiting or running, or made the
            most for today
    @throws ValueError with a message for the composer if the fields don't fit
    """
    spec = parse_job_spec(data, [lesson.id for lesson in ws.library.list_lessons()])
    with ws.quota_lock:
        if ws.limits is not None:
            active = sum(len(ws.library.list_jobs(status=status, limit=JOB_SCAN_LIMIT))
                         for status in (QUEUED, RUNNING))
            check_job(ws.limits, active, ws.accounts.usage_today(ws.user.id, JOB))
        job_id = ws.library.create_job(spec.kind(), spec.request())
        ws.accounts.record_usage(ws.user.id, JOB, 1, f"job {job_id}")
    ws.worker.wake()
    return job_id


def uses_lessons(request: dict[str, Any]) -> list[str]:
    """
    @param request a job's request JSON
    @return the lessons it names (a topic job over the whole library names none)
    """
    if "lesson_id" in request:
        return [request["lesson_id"]]
    return list(request.get("lesson_ids") or [])


def job_names(library: Library, jobs: list[Job]) -> dict[int, tuple[str, str, str | None]]:
    """
    @param library the lesson library
    @param jobs some jobs
    @return job id -> (title as the job list says it, e.g. "Whole lesson: DNA (th-dna)"; the short
            name: the lesson title, the topic, or "Whole lessons" for a blank topic; that name's
            language)
    """
    lessons: dict[str, LessonInfo | None] = {}
    names = {}
    for job in jobs:
        if job.kind == "topic":
            topic = str(job.request.get("topic", "") or "").strip()
            if topic:
                names[job.id] = (f"Topic: {topic}", topic, detect_language(topic))
            else:
                names[job.id] = ("Whole lessons", "Whole lessons", "en")
            continue
        lesson_id = job.request.get("lesson_id", "")
        if lesson_id not in lessons:
            lessons[lesson_id] = library.get_lesson(lesson_id)
        lesson = lessons[lesson_id]
        if lesson is not None and lesson.title:
            names[job.id] = (f"Whole lesson: {lesson.title} ({lesson_id})", lesson.title,
                             lesson.lang)
        else:
            names[job.id] = (f"Whole lesson: {lesson_id}", lesson_id,
                             lesson.lang if lesson else None)
    return names


def job_rows(ws: Workspace, limit: int = 100, statuses: Sequence[str] | None = None,
             lesson_id: str | None = None) -> list[JobRow]:
    """
    @param ws the request's workspace
    @param limit at most this many jobs
    @param statuses only jobs with one of these statuses, or None for all
    @param lesson_id only the jobs that use this lesson, or None for all
    @return the job list lines, newest first
    """
    library = ws.library
    if statuses:
        jobs = sorted((job for status in dict.fromkeys(statuses)
                       for job in library.list_jobs(status=status, limit=limit)),
                      key=lambda job: job.id, reverse=True)[:limit]
    else:
        jobs = library.list_jobs(limit=JOB_SCAN_LIMIT if lesson_id else limit)
    if lesson_id is not None:
        jobs = [job for job in jobs if lesson_id in uses_lessons(job.request)][:limit]
    names = job_names(library, jobs)
    rows = []
    for job in jobs:
        items = library.items(job.id)
        title, name, lang = names[job.id]
        rows.append(JobRow(job, title, len(items), sum(item.passed for item in items), name, lang))
    return rows


def lesson_json(lesson: LessonInfo) -> dict[str, Any]:
    """
    @param lesson a lesson
    @return its fields without the text
    """
    data = asdict(lesson)
    data.pop("text", None)
    return data


def job_json(ws: Workspace, job: Job, row: JobRow | None = None) -> dict[str, Any]:
    """
    The contract's JobStatus. Its field order is fixed: the event stream compares the serialized
    text to decide whether anything changed.

    @param ws the request's workspace
    @param job a job (with or without its result)
    @param row its job list line, if already made (for the counts)
    @return status, progress, message (and in plain words: stage_text while it runs, busy_text
            for what the worker is doing), timestamps, error, request, setup, item counts, the
            summary once done, the active tasks on its items, and its reroll's state
            (qgen_api.worker.Reroll.to_dict, or None)
    """
    if row is None:
        items: list[StoredItem] = ws.library.items(job.id)
        n_items, n_passed = len(items), sum(item.passed for item in items)
    else:
        n_items, n_passed = row.n_items, row.n_passed
    busy = ws.worker.busy_with()
    return {
        "id": job.id, "kind": job.kind, "status": job.status, "progress": job.progress,
        "message": job.message,
        "stage_text": stage_text(job.message) if job.status == RUNNING else None,
        "created_at": job.created_at, "started_at": job.started_at,
        "finished_at": job.finished_at, "updated_at": job.updated_at, "error": job.error,
        "request": job.request, "setup": setup_label(job.request),
        "items": n_items, "passed": n_passed,
        "summary": (job.result or {}).get("summary"),
        "seconds": (job.result or {}).get("seconds"),
        "tasks": [task.to_dict() for task in ws.worker.tasks(job_id=job.id, active=True)],
        "worker": busy, "busy_text": busy_text(busy),
        "reroll": ws.worker.reroll(job.id),
    }


def task_errors(ws: Workspace, view: JobView) -> list[str]:
    """
    @param ws the request's workspace
    @param view a question set
    @return its item and scenario tasks that failed in the last FAILED_TASK_SHOW_S, as sentences
            ("Writing a new version of question 3 failed: ...")
    """
    now = datetime.now(timezone.utc)
    failed = [task for task in ws.worker.tasks(job_id=view.job.id, active=False)
              if task.status == FAILED and task.finished_at and
              (now - datetime.fromisoformat(task.finished_at)).total_seconds() < FAILED_TASK_SHOW_S]
    numbers = {item.stored.id: item.number for item in [*view.items, *view.deleted]}
    errors = [f"{'Writing a new version of' if t.kind == REGENERATE else 'Checking'} question "
              f"{numbers.get(t.target, t.target)} failed: {t.error}" for t in failed
              if t.kind in (REGENERATE, RECHECK)]
    positions = {s.id: s.position + 1 for s in view.scenarios}
    errors += [f"{'Writing' if t.kind == SCENARIO_REGENERATE else 'Checking'} scenario "
               f"{positions.get(t.target, t.target)} again failed: {t.error}" for t in failed
               if t.kind in (SCENARIO_REGENERATE, SCENARIO_RECHECK)]
    return errors


# --- questions --------------------------------------------------------------------------------


def edit_item(ws: Workspace, item_id: int, values: dict[str, Any]) -> Task | None:
    """
    Stores an edited item (the original stays) and queues a re-check of it. The item keeps its
    type and its number of options; a true/false statement keeps its fixed True / False options.

    @param ws the request's workspace
    @param item_id the item
    @param values stem, options (as many as the item has; blank ones after them are ignored),
           the key: answer_index (single answer and true/false, or is_true for true/false) or
           answer_indices (select-all), and rationale
    @return the re-check task, or None if nothing changed or the item's lesson is gone (its
            checks then still describe the generated original)
    @throws FieldError with a message for the edit form if a field is empty, the options repeat
            or the keys don't fit the type
    """
    stored = ws.library.get_item(item_id)
    if stored is None:
        raise ValueError(f"There is no item {item_id}.")
    item = stored.item
    true_false = item.type is QuestionType.TRUE_FALSE
    stem = str(values.get("stem") or "").strip()
    rationale = str(values.get("rationale") or "").strip()
    if not stem:
        raise FieldError("The statement can't be empty." if true_false
                         else "The question can't be empty.", "stem")
    k = item.n_options
    if true_false:
        options = list(item.options)
        if values.get("is_true") is not None:
            keys = [0 if _flag_value(values["is_true"]) else 1]
            field = "is_true"
        else:
            keys = [_position(values.get("answer_index"))]
            field = "answer_index"
        if keys[0] not in (0, 1):
            raise FieldError("Choose whether the statement is true or false.", field)
    else:
        given = [str(option or "").strip() for option in values.get("options") or []]
        options, extra = given[:k], given[k:]
        word = NUMBER_WORDS.get(k, str(k))
        if any(extra):
            raise FieldError(f"This question has {word} options.", "options")
        if len(options) != k or not all(options):
            raise FieldError(f"Each of the {word} options needs text.", "options")
        if len({normalize_option(option) for option in options}) != k:
            raise FieldError(f"The {word} options must all be different.", "options")
        if item.type is QuestionType.MULTI:
            keys = sorted({_position(value) for value in values.get("answer_indices") or []})
            if not keys or not all(0 <= key < k for key in keys):
                raise FieldError("Tick at least one right answer.", "answer_indices")
            if len(keys) == k:
                raise FieldError("Leave at least one option wrong.", "answer_indices")
        else:
            index = values.get("answer_index")
            if index is None and values.get("answer_indices"):
                index = list(values["answer_indices"])[0]
            keys = [_position(index)]
            if not 0 <= keys[0] < k:
                raise FieldError("Choose which option is the key.", "answer_index")
    if not rationale:
        raise FieldError("The rationale can't be empty.", "rationale")
    data = item.model_dump()
    data.pop("answer_index", None)
    edited = MCQItem.model_validate({**data, "stem": stem, "options": options,
                                     "answer_indices": keys, "rationale": rationale})
    if edited == stored.item:
        return None
    ws.library.edit_item(item_id, edited)
    try:
        item_context(ws.library, item_id)
    except ValueError:
        return None
    return ws.worker.submit(RECHECK, item_id, job_id=stored.job_id)


def edit_values(stored: StoredItem, given: dict[str, Any]) -> dict[str, Any]:
    """
    @param stored an item
    @param given the fields an edit request gave
    @return the item's own values with the given ones over them (a one-key item's key may come
            as answer_indices)
    """
    item = stored.item
    keys = ({"answer_indices": list(item.answer_indices)} if item.type is QuestionType.MULTI
            else {"answer_index": item.answer_index})
    if "answer_indices" in given and "answer_index" not in given:
        keys = {}
    if "is_true" in given:
        keys = {}
    return {"stem": item.stem, "options": list(item.options), **keys,
            "rationale": item.rationale, **given}


def _position(value: Any) -> int:
    """
    @param value an option position from JSON (a number or its text)
    @return it as a whole number, or -1 if it isn't one
    """
    if isinstance(value, bool):
        return -1
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def _flag_value(value: Any) -> bool:
    """
    @param value a JSON bool or text ("1", "true", "on", ...)
    @return the flag
    """
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "on", "yes"}


def original_checks(library: Library, stored: StoredItem) -> tuple[list[dict[str, Any]], bool]:
    """
    Finds the check results the generated original had before it was edited, from the item's
    history: edits keep the checks, and only a re-check or a regeneration replaces them. So they
    are the checks the first re-check since the last regeneration found in place (its "before"),
    else the regeneration's own, else the stored ones (an edit that was never re-checked).

    @param library the lesson library
    @param stored the item
    @return the original's checks and whether it passed
    """
    history = library.item_history(item_id=stored.id)
    regenerated = [i for i, entry in enumerate(history)
                   if entry.kind == REGENERATE and entry.data.get("after")]
    since = history[regenerated[-1] + 1:] if regenerated else history
    rechecks = [entry for entry in since if entry.kind == RECHECK and entry.data.get("before")]
    if rechecks:
        before = rechecks[0].data["before"]
        return list(before["checks"]), bool(before["passed"])
    if regenerated:
        after = history[regenerated[-1]].data["after"]
        return list(after["checks"]), bool(after["passed"])
    return list(stored.checks), stored.passed


def revert_item(ws: Workspace, item_id: int) -> None:
    """
    Shows the generated original of an edited item again, with the checks it had.

    @param ws the request's workspace
    @param item_id the item
    @throws ValueError if the item is unknown
    @throws Conflict if it was not edited
    """
    stored = ws.library.get_item(item_id)
    if stored is None:
        raise ValueError(f"There is no item {item_id}.")
    if not stored.edited:
        raise Conflict("This question has no edits to undo.")
    checks, passed = original_checks(ws.library, stored)
    ws.library.edit_item(item_id, stored.original, checks=checks, passed=passed)


def item_action(ws: Workspace, item_id: int, action: str) -> Task | None:
    """
    @param ws the request's workspace
    @param item_id the item
    @param action "regenerate" (queued), "delete", "restore", "revert", "keep" or "unkeep"
    @return the regeneration task, or None
    @throws Conflict if the item can't be regenerated (deleted, or its lesson is gone),
            reverted (not edited), kept (deleted, passing or kept) or unkept (not kept)
    """
    library = ws.library
    if action in ("keep", "unkeep"):
        try:
            (library.keep_item if action == "keep" else library.unkeep_item)(item_id)
        except ValueError as e:
            raise Conflict(str(e)) from e
        return None
    if action == "delete":
        library.delete_item(item_id)
        return None
    if action == "restore":
        library.restore_item(item_id)
        return None
    if action == "revert":
        revert_item(ws, item_id)
        return None
    stored = library.get_item(item_id)
    if stored.deleted:
        raise Conflict("Restore the question before writing a new version of it.")
    try:
        item_context(library, item_id)
    except ValueError as e:
        raise Conflict(f"Item {item_id} can't be regenerated: {e}.") from e
    return ws.worker.submit(REGENERATE, item_id, job_id=stored.job_id)


def reroll_targets(ws: Workspace, job_id: int, item_ids: list[int] | None = None) -> list[int]:
    """
    @param ws the request's workspace
    @param job_id a question set
    @param item_ids the questions asked for, or None for all
    @return those of them that a reroll may rewrite: failing, not deleted, kept (a kept question
            passes) or edited (a new version would throw the edit away), with their lesson still
            in the library
    """
    wanted = None if item_ids is None else set(item_ids)
    targets = []
    for stored in ws.library.items(job_id):
        if stored.passed or stored.edited or (wanted is not None and stored.id not in wanted):
            continue
        try:
            item_context(ws.library, stored.id)
        except ValueError:
            continue
        targets.append(stored.id)
    return targets


def start_reroll(ws: Workspace, job_id: int, item_ids: list[int] | None) -> dict[str, Any]:
    """
    Starts (or joins) a reroll of a set's failing questions: each is written again until it
    passes, the teacher stops it, or it reaches qgen_api.worker.REROLL_MAX_TRIES tries.

    @param ws the request's workspace
    @param job_id a question set
    @param item_ids the questions to reroll, or None for every one reroll_targets allows
    @return the reroll's state (qgen_api.worker.Reroll.to_dict)
    @throws ValueError if the set is unknown
    @throws Conflict if it is not finished, or none of the questions can be rerolled
    """
    job = ws.library.get_job(job_id)
    if job is None:
        raise ValueError(f"There is no question set {job_id}.")
    if job.status != DONE:
        raise Conflict("Wait for the set to finish before rerolling its questions.")
    targets = reroll_targets(ws, job_id, item_ids)
    if not targets:
        raise Conflict("There is no failing question to reroll: deleted, kept and edited "
                       "questions are left as they are.")
    return ws.worker.start_reroll(job_id, targets)


# --- scenarios --------------------------------------------------------------------------------


def save_scenario(ws: Workspace, scenario_id: int, title: str, text: str) -> Task | None:
    """
    Stores an edited scenario (the original stays) and queues a re-check of it and its questions.

    @param ws the request's workspace
    @param scenario_id the scenario
    @param title its new title
    @param text its new text
    @return the re-check task, or None if nothing changed or its lesson is gone
    @throws FieldError with a message for the edit form if the title or the text is empty
    """
    stored = ws.library.get_scenario(scenario_id)
    if stored is None:
        raise ValueError(f"There is no scenario {scenario_id}.")
    title, text = title.strip(), text.replace("\r\n", "\n").strip()
    if not title:
        raise FieldError("The title can't be empty.", "title")
    if not text:
        raise FieldError("The scenario can't be empty.", "text")
    if (title, text) == (stored.scenario.title, stored.scenario.text):
        return None
    ws.library.edit_scenario(scenario_id, title=title, text=text)
    try:
        scenario_setting(ws.library, scenario_id)
    except ValueError:
        return None
    return ws.worker.submit(SCENARIO_RECHECK, scenario_id, job_id=stored.job_id)


def regenerate_scenario_task(ws: Workspace, scenario_id: int) -> Task:
    """
    @param ws the request's workspace
    @param scenario_id the scenario
    @return the queued task that writes it and its questions again
    @throws Conflict if it can't be regenerated (its lesson is gone)
    """
    try:
        setting = scenario_setting(ws.library, scenario_id)
    except ValueError as e:
        raise Conflict(f"Scenario {scenario_id} can't be written again: {e}.") from e
    return ws.worker.submit(SCENARIO_REGENERATE, scenario_id, job_id=setting.job.id)
