"""
The API's answers as JSON: the shapes docs/api/openapi.yaml names (LessonSummary, LessonDetail,
JobRow, SetView, Item, Scenario, Share, Practice, Meta), built from the library's records and
qgen_api.jobview's views, plus the sentences the server writes for them (how a lesson was read, a
set's name, the question-language note).

Static labels (check names, presets, question types, export formats, verdicts) live here once and
reach the web app through GET /api/meta.

Tuning knobs: LESSON_FILTER_MIN.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import PureWindowsPath
from typing import Any

from qgen.checks import CHECK_ORDER
from qgen.extract import SUPPORTED_EXTENSIONS
from qgen.library import DONE, FAILED, QUEUED, RUNNING, LessonInfo, StoredScenario
from qgen.ocr import DEFAULT_OCR_MODEL
from qgen import pipeline
from qgen.scenario_checks import SCENARIO_CHECK_ORDER
from qgen.scenario_edits import SCENARIO_RECHECK, SCENARIO_REGENERATE
from qgen.schema import (
    DEFAULT_OPTIONS,
    DEFAULT_QUESTIONS_PER_SCENARIO,
    DEFAULT_SCENARIOS,
    OPTION_LETTERS,
    OPTION_LIMITS,
    QUESTIONS_PER_SCENARIO_LIMITS,
    SCENARIO_LIMITS,
    QuestionType,
)
from qgen.text import detect_language

from qgen_api.jobview import (
    CHECK_LABELS,
    FORM_NAMES,
    HARD_CHECKS,
    SHOW_FILTERS,
    TYPE_WORDS,
    VERDICTS,
    ItemView,
    JobView,
    busy_text,
    item_tags,
    key_spread,
    numbers_phrase,
    stage_text,
)
from qgen_api.presets import (
    AVOID_REPEATS_ON,
    DEFAULT_MIX,
    DEFAULT_N_ITEMS,
    DEFAULT_REPAIR_ROUNDS,
    DEFAULT_TYPE,
    EMBEDDER,
    FORMS_ON,
    MAX_N_ITEMS,
    MAX_REPAIR_ROUNDS,
    PRESETS,
    QUESTION_LANGUAGES,
    QUESTION_STYLES,
    QUESTION_TYPES,
    SCENARIO_SOURCES,
    SECONDS_PER_ITEM,
    VERIFIER,
    composer_values,
    default_preset,
    setup_label,
    setup_name,
    types_label,
)
from qgen_api.services import FAILED_TASK_SHOW_S, UPLOAD_OCR, JobRow
from qgen_api.worker import REGENERATE, RECHECK, REROLL_MAX_TRIES, Task

LANGUAGE_NAMES = {"th": "Thai", "en": "English"}
"""How the answers name the lesson languages."""

OCR_CHOICES = {
    "auto": ("Read pictures when a page needs it",
             "Pages that are pictures with almost no text are read with OCR. Recommended."),
    "always": ("Read every page from its picture",
               "For PDFs whose text layer is garbled. Slower."),
    "never": ("Use the text layer only", "Pictures are skipped; a scanned PDF gives no text."),
}
"""The upload's OCR choices (qgen.extract.OCR_MODES): name and one line on each."""

FORMAT_NAMES = {".pdf": "PDF", ".docx": "Word file", ".txt": "Text file", ".md": "Markdown file",
                ".html": "Web page", ".htm": "Web page", ".json": "Lesson file (JSON)"}
"""How a lesson's file type is named when it has no PDF page record."""

JOB_STATUS = {QUEUED: ("Waiting", "busy"), RUNNING: ("Running", "busy"), DONE: ("Done", "ok"),
              FAILED: ("Failed", "bad")}
"""A job's status -> its word and tone."""

LESSON_FILTER_MIN = 8
"""With more lessons than this, the composer offers a field that filters the lesson chips."""

UPLOAD_ACCEPT = [*SUPPORTED_EXTENSIONS, ".json"]
"""The file types an upload takes: what qgen.extract reads, plus data/test lesson JSON."""

FILTER_LABELS = {"all": "All", "passed": "Passed", "failed": "Needs review"}
"""The filter tabs' words (qgen_api.jobview.SHOW_FILTERS): "failed" holds Needs review and Failed."""

EXPORT_CHOICES = (
    ("docx", "Word document", "The questions, then the answer key with each source sentence."),
    ("csv", "Spreadsheet (.csv)", "One row per question with its checks; opens in Excel."),
    ("json", "JSON", "Everything, for other tools."),
    ("moodle", "Moodle XML", "Into a Moodle question bank, one category per set."),
    ("gift", "GIFT", "Moodle's text format, for other quiz tools too."),
    ("kahoot", "Kahoot spreadsheet", "Questions with 2-4 short answers; a second sheet lists "
                                     "the ones left out."),
    ("wayground", "Wayground (Quizizz) spreadsheet", "Up to 5 options, with the explanations; "
                                                     "a second sheet lists the ones left out."),
)
"""The export formats: key, name and what is in the file."""

PRACTICE_HINTS = {QuestionType.SINGLE: "Choose one answer.",
                  QuestionType.MULTI: "Choose every answer that is right.",
                  QuestionType.TRUE_FALSE: "True or false?"}
"""The line under each practice question, by type."""


def plural(count: int, word: str, words: str | None = None) -> str:
    """
    @param count how many
    @param word the singular, e.g. "question"
    @param words the plural, or None for word + "s"
    @return e.g. "1 question", "5 questions"
    """
    return f"{count:,} {word if count == 1 else (words or word + 's')}"


def app_version() -> str:
    """
    @return the installed package's version, or "0" when it is not installed
    """
    try:
        return version("qgen")
    except PackageNotFoundError:
        return "0"


# --- lessons ----------------------------------------------------------------------------------


def how_read(lesson: LessonInfo, extraction: Mapping[str, Any] | None) -> str:
    """
    @param lesson a lesson
    @param extraction how its file was read (Library.extraction), or None
    @return in a few words how its text was read: "PDF, 3 of 12 pages by OCR", "PDF, 8 pages
            from the text layer", "Word file", ...
    """
    if extraction and extraction.get("pages"):
        pages, ocr = extraction.get("pages"), extraction.get("ocr_pages") or 0
        unit = "slides" if extraction.get("slides") else "pages"
        if ocr:
            return f"PDF, {ocr} of {pages} {unit} by OCR"
        return f"PDF, {pages} {unit} from the text layer"
    suffix = PureWindowsPath(lesson.source or "").suffix.lower()
    return FORMAT_NAMES.get(suffix, "Text")


def lesson_facts(lesson: LessonInfo, *, sections: int | None = None) -> str:
    """
    @param lesson a lesson
    @param sections its chunk count, or None for lesson.n_chunks
    @return "Thai · 4,304 characters · 5 sections"
    """
    count = lesson.n_chunks if sections is None else sections
    return (f"{LANGUAGE_NAMES.get(lesson.lang, lesson.lang)} · {plural(lesson.chars, 'character')}"
            f" · {plural(count, 'section')}")


def extraction_line(extraction: Mapping[str, Any] | None) -> str | None:
    """
    @param extraction how a lesson's file was read (Library.extraction), or None
    @return for a PDF, one line: pages by method, OCR time and model, slide deck or not, Thai
            repairs; else None
    """
    if not extraction or not extraction.get("pages"):
        return None
    line = (f"{extraction.get('pages')} pages{' of slides' if extraction.get('slides') else ''}: "
            f"{extraction.get('text_pages', 0)} from the text layer, "
            f"{extraction.get('ocr_pages', 0)} by OCR, {extraction.get('empty_pages', 0)} empty")
    if extraction.get("ocr_model") and any(
            page.get("ocr_seconds") is not None for page in extraction.get("page_info") or []):
        line += (f"; OCR with {extraction['ocr_model']} took "
                 f"{extraction.get('ocr_seconds', 0):.0f} s")
    repairs = sum((extraction.get("repairs") or {}).values())
    if repairs:
        line += f"; {repairs} Thai repairs"
    return line + f" (OCR: {extraction.get('ocr', '-')})"


def index_line(indexed: int | None, n_chunks: int, task: Task | None) -> str | None:
    """
    @param indexed how many of the lesson's sections the vector index holds, or None without an
           index
    @param n_chunks how many sections the lesson has
    @param task its latest index task, or None
    @return "Topic search: 3 of 5 sections indexed with bge-m3 (indexing now).", or None
            without an index
    """
    if indexed is None:
        return None
    status = f"{indexed} of {plural(n_chunks, 'section')} indexed with {EMBEDDER}"
    if task is not None and task.active:
        status += " (indexing now)"
    elif task is not None and task.status == FAILED:
        status += f" (indexing failed: {task.error}; a topic search indexes it)"
    elif indexed < n_chunks:
        status += " (a topic search indexes the rest first)"
    return f"Topic search: {status}."


def lesson_summary(lesson: LessonInfo, extraction: Mapping[str, Any] | None) -> dict[str, Any]:
    """
    @param lesson a lesson
    @param extraction how its file was read, or None
    @return the contract's LessonSummary
    """
    extraction = extraction or {}
    return {"id": lesson.id, "title": lesson.title, "lang": lesson.lang, "source": lesson.source,
            "sha256": lesson.sha256, "chars": lesson.chars, "n_chunks": lesson.n_chunks,
            "chunk_max_tokens": lesson.chunk_max_tokens,
            "chunk_min_tokens": lesson.chunk_min_tokens, "created_at": lesson.created_at,
            "how_read": how_read(lesson, extraction), "facts": lesson_facts(lesson),
            "extraction_summary": {"pages": int(extraction.get("pages") or 0),
                                   "slides": bool(extraction.get("slides")),
                                   "ocr_pages": int(extraction.get("ocr_pages") or 0)}}


def chunk_json(chunk: Any) -> dict[str, Any]:
    """
    @param chunk a stored chunk (qgen.text.Chunk)
    @return the contract's Chunk, with its text
    """
    return {"id": chunk.id, "index": chunk.index, "start": chunk.start, "end": chunk.end,
            "heading": chunk.heading, "n_tokens": chunk.n_tokens, "chars": len(chunk.text),
            "text": chunk.text}


# --- question sets ----------------------------------------------------------------------------


def job_row(row: JobRow) -> dict[str, Any]:
    """
    @param row a question set's list line
    @return the contract's JobRow
    """
    job = row.job
    return {"id": job.id, "kind": job.kind, "status": job.status, "progress": job.progress,
            "title": row.title, "name": row.name or row.title, "lang": row.lang,
            "n_items": row.n_items, "n_passed": row.n_passed,
            "n_asked": int(job.request.get("n_items") or 0),
            "setup_name": setup_name(job.request), "setup": setup_label(job.request),
            "created_at": job.created_at, "finished_at": job.finished_at}


def set_name(view: JobView) -> tuple[str, str | None]:
    """
    @param view a job
    @return its heading (the lesson title, the topic, or "Whole lessons" for a blank topic) and
            that text's language
    """
    job = view.job
    if job.kind == "topic":
        topic = str(job.request.get("topic", "") or "").strip()
        if not topic:
            return "Whole lessons", "en"
        return topic, detect_language(topic)
    lesson_id = job.request.get("lesson_id", "")
    lang = next((item.lang for item in [*view.items, *view.deleted]), None)
    if lang is None:
        lang = (view.result_lessons.get(lesson_id) or {}).get("lang")
    return view.titles.get(lesson_id) or lesson_id, lang


def question_language_note(request: Mapping[str, Any], lesson_lang: str | None) -> str | None:
    """
    @param request the job's request JSON
    @param lesson_lang the lesson's language, or None when unknown
    @return a one-line note when the questions are written in another language than the lesson
            (JobRequest.question_lang), else None
    """
    question_lang = request.get("question_lang")
    if question_lang not in LANGUAGE_NAMES or question_lang == lesson_lang:
        return None
    lesson = LANGUAGE_NAMES.get(lesson_lang or "")
    quoted = f" stays in {lesson}, copied from the lesson" if lesson else " stays a quote of the lesson"
    return (f"Questions written in {LANGUAGE_NAMES[question_lang]}"
            f"{f'; the lesson is in {lesson}' if lesson else ''}. Each evidence quote{quoted}.")


def key_spread_counts(items: Sequence[ItemView]) -> dict[str, int]:
    """
    @param items the questions shown
    @return how often each option letter is a key (up to the widest question's letters), plus
            "True" and "False" when there are true/false statements
    """
    letters: dict[str, int] = {}
    truth = {"True": 0, "False": 0}
    widest = 0
    for view in items:
        mcq = view.stored.item
        if mcq.type is QuestionType.TRUE_FALSE:
            truth["True" if mcq.is_true else "False"] += 1
            continue
        widest = max(widest, mcq.n_options)
        for index in mcq.answer_indices:
            letters[OPTION_LETTERS[index]] = letters.get(OPTION_LETTERS[index], 0) + 1
    counts = {letter: letters.get(letter, 0) for letter in OPTION_LETTERS[:widest]}
    if sum(truth.values()):
        counts |= truth
    return counts


def check_json(check: Mapping[str, Any]) -> dict[str, Any]:
    """
    @param check a stored check result
    @return the contract's Check
    """
    return {"name": check.get("name"), "passed": bool(check.get("passed")),
            "severity": check.get("severity") or "reject", "detail": check.get("detail"),
            "score": check.get("score")}


def item_record(item: ItemView) -> dict[str, Any]:
    """
    @param item a question
    @return the contract's ItemRecord with its deleted flag (qgen_api.exports.item_record)
    """
    from qgen_api.exports import item_record as export_record

    record = export_record(item)
    record["checks"] = [check_json(check) for check in item.stored.checks]
    return {**record, "deleted": item.stored.deleted}


def item_actions(item: ItemView, task: Task | None) -> dict[str, bool]:
    """
    @param item a question
    @param task an active regenerate or re-check task on it, or None
    @return which card actions apply now: all false while a task runs; a deleted question can
            only be restored
    """
    stored = item.stored
    actions = dict.fromkeys(("edit", "regenerate", "delete", "restore", "revert", "keep",
                             "unkeep", "reroll"), False)
    if task is not None:
        return actions
    if stored.deleted:
        return {**actions, "restore": True}
    return {**actions, "edit": True, "regenerate": True, "delete": True,
            "revert": stored.edited, "keep": not stored.passed,
            "unkeep": item.kept, "reroll": not stored.passed and not stored.edited}


def item_json(view: JobView, item: ItemView, task: Task | None) -> dict[str, Any]:
    """
    @param view the question's set
    @param item the question
    @param task an active regenerate or re-check task on it, or None
    @return the contract's Item: the export record plus what the set page shows next to it
    """
    stored, mcq = item.stored, item.stored.item
    parts = item.highlight()
    original = None
    if stored.edited:
        first = stored.original
        original = {"stem": first.stem, "options": list(first.options),
                    "answer_indices": list(first.answer_indices), "rationale": first.rationale}
    record = item_record(item)
    if item.scenario is not None:
        record["scenario_id"] = item.scenario.id
    quote = (getattr(mcq, "evidence_scenario", None) or "").strip()
    return {**record, "job_id": view.job.id, "deleted": stored.deleted,
            "verdict": item.verdict, "kept": item.kept, "lang": item.lang,
            "tags": item_tags(item), "heading": item.heading,
            "chunk_index": stored.chunk_index, "chunk_text": item.chunk_text,
            "chunk_start": item.chunk_start,
            "highlight": None if parts is None else {"before": parts[0], "evidence": parts[1],
                                                     "after": parts[2]},
            "evidence_found": item.source is not None,
            "stale_checks": stored.edited and stored.chunk_id is None,
            "original": original,
            "evidence_scenario": quote if item.scenario is not None and quote else None,
            "task": None if task is None else task.to_dict(),
            "actions": item_actions(item, task)}


def scenario_lang(view: JobView, items: Sequence[ItemView]) -> str:
    """
    @param view the job
    @param items the scenario's questions
    @return the scenario's language: its questions' lesson language, else the set's
    """
    return items[0].lang if items else set_name(view)[1] or "en"


def scenario_json(view: JobView, scenario: StoredScenario, task: Task | None) -> dict[str, Any]:
    """
    @param view the scenario's set
    @param scenario one of its scenarios
    @param task an active regenerate or re-check task on it, or None
    @return the contract's Scenario
    """
    items = [item for item in view.items if item.stored.scenario_id == scenario.id]
    shown = scenario.scenario
    numbers = [item.number for item in items]
    return {"id": scenario.id, "job_id": scenario.job_id, "position": scenario.position,
            "number": scenario.position + 1, "title": shown.title, "text": shown.text,
            "lang": scenario_lang(view, items), "source": shown.source.value,
            "status": shown.status.value, "chunk_indexes": list(shown.chunk_indexes),
            "lesson_evidence": list(shown.lesson_evidence),
            "checks": [check_json(check) for check in scenario.checks],
            "edited": scenario.edited, "deleted": scenario.deleted,
            "original": ({"title": scenario.original.title, "text": scenario.original.text}
                         if scenario.edited else None),
            "item_numbers": numbers,
            "numbers_phrase": numbers_phrase(numbers) if numbers else None,
            "n_items": len(items), "task": None if task is None else task.to_dict()}


def share_json(view: JobView, token: str | None, base: str) -> dict[str, Any]:
    """
    @param view a question set
    @param token its practice link's token, or None
    @param base where students open the app (no trailing slash)
    @return the contract's Share
    """
    available = view.job.status == DONE and bool(view.items)
    return {"available": available, "token": token if available else None,
            "url": f"{base}/p/{token}" if available and token else None,
            "n_questions": len(view.items) if available else 0,
            "n_review": sum(not item.stored.passed for item in view.items) if available else 0}


def retry_values(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """
    @param request a job's request JSON
    @return the composer values that make the same set again, as a JobCreate body (flags as
            booleans), or None when its model setup is not offered any more
    """
    values = composer_values(request)
    if values is None:
        return None
    flags = ("verifier", "forms", "avoid_repeats")
    out = {name: (value == "1" if name in flags else value) for name, value in values.items()}
    if out.get("question_lang") is None:
        out["question_lang"] = ""
    return out


def set_view(view: JobView, *, show: str, tasks: Sequence[Task], busy_with: str | None,
             reroll: Mapping[str, Any] | None, task_errors: Sequence[str],
             job: Mapping[str, Any], share: Mapping[str, Any]) -> dict[str, Any]:
    """
    @param view the set with its questions
    @param show the item filter (an unknown one shows all)
    @param tasks the active tasks on the set's questions and scenarios
    @param busy_with what the worker is doing now, or None
    @param reroll the set's reroll state, or None
    @param task_errors the set's recently failed tasks as sentences
    @param job the set's JobStatus (qgen_api.services.job_json)
    @param share the set's Share (share_json)
    @return the contract's SetView: everything the question-set page shows
    """
    record = view.job
    request = record.request
    show = show if show in SHOW_FILTERS else "all"
    name, lang = set_name(view)
    if record.kind == "topic":
        kind = "topic" if request.get("lesson_ids") else "topic_all"
        eyebrow = {"kind": kind, "n_lessons": len(view.lesson_ids)}
    else:
        eyebrow = {"kind": "lesson", "n_lessons": 1}
    result = record.result or {}
    counts = view.counts()
    has_questions = bool(counts["all"] or counts["deleted"])
    done = record.status == DONE
    pending = {task.target: task for task in tasks if task.kind in (REGENERATE, RECHECK)}
    scenario_tasks = {task.target: task for task in tasks
                      if task.kind in (SCENARIO_REGENERATE, SCENARIO_RECHECK)}
    progress = None
    if record.status in (QUEUED, RUNNING):
        if record.status == QUEUED:
            busy = (busy_text(busy_with) if busy_with and busy_with != f"job {record.id}"
                    else None)
            stage = (f"Waiting to start: the app is busy with {busy}." if busy
                     else "Waiting to start.")
        else:
            stage = stage_text(record.message)
        progress = {"status": record.status, "percent": round(record.progress * 100),
                    "stage": stage, "started_at": record.started_at,
                    "busy_text": busy_text(busy_with)}
    running = bool((reroll or {}).get("running"))
    return {
        "job": dict(job), "name": name, "lang": lang, "title": view.title,
        "eyebrow": eyebrow, "setup_name": setup_name(request),
        "types_label": types_label(request), "n_asked": int(request.get("n_items") or 0),
        "question_style": "scenario" if request.get("question_style") == "scenario"
        else "standalone",
        "counts": counts, "show": show,
        "result_line": ({"passed": counts["passed"], "all": counts["all"],
                         "seconds": result.get("seconds"), "deleted": counts["deleted"]}
                        if done and has_questions else None),
        "note": (result.get("summary") or {}).get("note") if done else None,
        "key_spread": key_spread(view.items) if done and has_questions else None,
        "key_spread_counts": key_spread_counts(view.items) if done and has_questions else {},
        "question_language_note": question_language_note(request, lang),
        "can_reroll": done and not running and any(
            not item.stored.passed and not item.stored.edited for item in view.items),
        "reroll": dict(reroll) if reroll else None,
        "job_errors": list(result.get("errors") or []),
        "task_errors": list(task_errors),
        "progress": progress,
        "retry": retry_values(request),
        "scenarios": [scenario_json(view, scenario, scenario_tasks.get(scenario.id))
                      for scenario in view.scenarios],
        "items": [item_json(view, item, pending.get(item.stored.id))
                  for item in (view.shown(show) if done else [])],
        "deleted": [item_json(view, item, None) for item in (view.deleted if done else [])],
        "practice": dict(share),
    }


# --- practice ---------------------------------------------------------------------------------


def practice_json(view: JobView, *, preview: bool) -> dict[str, Any]:
    """
    @param view a finished set with questions
    @param preview true for the owner's preview (the answer then names the set's id)
    @return the contract's Practice: the questions with their keys (the browser checks the
            answers), and each scenario once
    """
    name, lang = set_name(view)
    questions = []
    scenarios: dict[int, dict[str, Any]] = {}
    for position, item in enumerate(view.items, 1):
        mcq = item.stored.item
        scenario = item.scenario
        if scenario is not None and scenario.id not in scenarios:
            scenarios[scenario.id] = {"id": scenario.id, "number": scenario.position + 1,
                                      "title": scenario.scenario.title,
                                      "text": scenario.scenario.text, "lang": item.lang}
        questions.append({"number": position, "type": mcq.type.value, "stem": mcq.stem,
                          "options": list(mcq.options), "hint": PRACTICE_HINTS[mcq.type],
                          "answers": list(mcq.answer_indices),
                          "keys": list(mcq.correct_answers), "rationale": mcq.rationale,
                          "source": item.source or mcq.evidence, "lang": item.lang,
                          "scenario_id": None if scenario is None else scenario.id})
    return {"name": name, "lang": lang, "preview": preview,
            "job_id": view.job.id if preview else None, "questions": questions,
            "scenarios": list(scenarios.values())}


# --- meta -------------------------------------------------------------------------------------


def _choices(table: Mapping[str, tuple[str, str]]) -> list[dict[str, Any]]:
    """
    @param table key -> (label, hint)
    @return the contract's Choice list
    """
    return [{"key": key, "label": label, "hint": hint} for key, (label, hint) in table.items()]


def _tones(table: Mapping[str, tuple[str, str]]) -> list[dict[str, str]]:
    """
    @param table key -> (label, tone)
    @return the contract's ToneLabel list
    """
    return [{"key": key, "label": label, "tone": tone} for key, (label, tone) in table.items()]


def meta_json() -> dict[str, Any]:
    """
    @return the contract's Meta: the composer's choices and defaults, the labels of checks,
            verdicts, filters and statuses, and the export formats
    """
    from qgen_api.exports import FORMATS, filename

    low, high = SCENARIO_LIMITS
    per_low, per_high = QUESTIONS_PER_SCENARIO_LIMITS
    option_limits = {qtype.value: list(limits) for qtype, limits in OPTION_LIMITS.items()}
    return {
        "app": {"name": "Thai-QGen", "version": app_version()},
        "presets": [{"key": p.key, "label": p.label, "name": p.name, "hint": p.hint,
                     "generator": p.generator, "style": p.style,
                     "full_prompt": p.style == "full"} for p in PRESETS],
        "default_preset": default_preset(), "verifier": VERIFIER, "embedder": EMBEDDER,
        "modes": [{"key": "lesson", "label": "The whole lesson", "hint": None},
                  {"key": "topic", "label": "A topic", "hint": None}],
        "question_types": _choices(QUESTION_TYPES), "default_type": DEFAULT_TYPE,
        "default_mix": dict(DEFAULT_MIX),
        "type_words": {qtype.value: word for qtype, word in TYPE_WORDS.items()},
        "n_items": {"min": 1, "max": MAX_N_ITEMS, "default": DEFAULT_N_ITEMS},
        "seconds_per_item": SECONDS_PER_ITEM,
        "repair_rounds": {"min": 0, "max": MAX_REPAIR_ROUNDS, "default": DEFAULT_REPAIR_ROUNDS},
        "seed_min": 0,
        "options": {"min": min(low for low, _ in OPTION_LIMITS.values()),
                    "max": max(high for _, high in OPTION_LIMITS.values()),
                    "default": DEFAULT_OPTIONS, "limits": option_limits},
        "question_styles": _choices(QUESTION_STYLES),
        "scenario_sources": _choices(SCENARIO_SOURCES),
        "scenarios": {"min": low, "max": high, "default": DEFAULT_SCENARIOS},
        "per_scenario": {"min": per_low, "max": per_high,
                         "default": DEFAULT_QUESTIONS_PER_SCENARIO},
        "question_languages": [{"key": key, "label": label, "hint": None}
                               for key, label in QUESTION_LANGUAGES.items()],
        "toggles": {"avoid_repeats": AVOID_REPEATS_ON, "forms": FORMS_ON,
                    "verifier": bool(VERIFIER)},
        "lesson_filter_min": LESSON_FILTER_MIN,
        "upload_accept": list(UPLOAD_ACCEPT),
        "ocr_choices": _choices(OCR_CHOICES), "default_ocr": UPLOAD_OCR,
        "default_ocr_model": DEFAULT_OCR_MODEL,
        "languages": dict(LANGUAGE_NAMES),
        "check_labels": dict(CHECK_LABELS),
        "check_order": list(CHECK_ORDER),
        "scenario_check_order": list(SCENARIO_CHECK_ORDER),
        "hard_checks": sorted(HARD_CHECKS),
        "verdicts": _tones(VERDICTS),
        "form_names": dict(FORM_NAMES),
        "filter_labels": dict(FILTER_LABELS),
        "export_formats": [{"key": key, "label": label, "hint": hint,
                            "media_type": FORMATS[key],
                            "suffix": filename(0, key).removeprefix("qgen-job-0")}
                           for key, label, hint in EXPORT_CHOICES],
        "job_statuses": _tones(JOB_STATUS),
        "reroll_max_tries": REROLL_MAX_TRIES,
        "chunking": {"max_tokens": pipeline.CHUNK_MAX_TOKENS,
                     "min_tokens": pipeline.CHUNK_MIN_TOKENS},
        "failed_task_show_s": FAILED_TASK_SHOW_S,
    }


# --- accounts ---------------------------------------------------------------------------------

PRIVACY_NOTE = ("Lessons you upload are stored on the host's computer. The AI models that read "
                "them run on that computer, or on a GPU server the host has set up for this "
                "app. Don't upload private or confidential material.")
"""What sign-up and a tester's account say about where uploads go. True with local models and
with remote inference (QGEN_OLLAMA_URL on another host), so it does not depend on the setting."""


def user_json(user: Any) -> dict[str, Any]:
    """
    @param user an account (qgen_api.accounts.User)
    @return the contract's User
    """
    return {"id": user.id, "username": user.username, "role": user.role,
            "is_owner": user.is_owner, "created_at": user.created_at,
            "last_seen_at": user.last_seen_at, "disabled_at": user.disabled_at}
