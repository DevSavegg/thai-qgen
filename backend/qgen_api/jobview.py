"""
One job as the question set page, the inspector and the exports show it: its items, each with its
lesson, its source chunk and the located source sentence; and the words the web app shows for a
running job's stage and an item's checks.

The library is read first. Where it no longer has a lesson or chunk (the lesson was deleted, or
re-chunked since the job), the job's stored result fills in: it holds each lesson's normalized text
and chunks as the job used them (qgen.pipeline.JobResult.to_dict), so a finished set keeps its
sources.

An item's verdict is one of three words on its card: "passed" (every reject check passed),
"failed" (a check in HARD_CHECKS failed: the question is broken as written) or "review" (only
judgement checks failed, such as the verifier picking another option or a key that stands out by
its length). The filter "failed" (shown as Needs review) holds both of the last two.

Slide numbers: a slide deck's lesson text keeps each slide under a "## Slide N: <title>" heading
(qgen.extract), so an item from a lesson whose file was read as slides gets the number of the
slide its source sentence (else its section) starts on (ItemView.page). Other lessons get none:
a document PDF's pages are joined without a mark, and its page record keeps only each page's
character count, not where the page starts in the lesson text.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from qgen.checks import (
    ANSWERABLE,
    BANNED_OPTION,
    DUPLICATE,
    EVIDENCE,
    EVIDENCE_LENGTH,
    FORM,
    LANGUAGE,
    LENGTH_CUE,
    NEEDS_LESSON,
    REJECT,
    SCENARIO_LEAK,
    SINGLE_ANSWER,
    STANDALONE,
    STEM_ECHO,
    USES_SCENARIO,
    WARN,
)
from qgen.scenario_checks import (
    SCENARIO_COPY,
    SCENARIO_DISTINCT,
    SCENARIO_EVIDENCE,
    SCENARIO_GROUNDED,
    SCENARIO_LANGUAGE,
    SCENARIO_LENGTH,
)
from qgen.schema import OPTION_LETTERS, QuestionType
from qgen.library import KEPT, Job, Library, StoredItem, StoredScenario

SHOW_FILTERS = ("all", "passed", "failed")
"""The job page's item filters (and the exports'): every item, those passing every reject check,
those failing one."""

HARD_CHECKS = frozenset({EVIDENCE, LANGUAGE, BANNED_OPTION})
"""
Reject checks whose failure means the question is broken as written (its source sentence is not
in the lesson, it is in the wrong language, or it has a catch-all or repeated option), so its card
says Failed. The other reject checks are judgements a teacher can overrule (Needs review).
"""

CHECK_LABELS = {
    EVIDENCE: "Source sentence is in the lesson",
    EVIDENCE_LENGTH: "Source quote is short",
    LANGUAGE: "Written in the lesson's language",
    BANNED_OPTION: "No catch-all or repeated options",
    LENGTH_CUE: "The answer's length doesn't give it away",
    STEM_ECHO: "The answer doesn't echo the question",
    ANSWERABLE: "A second model finds the same answer",
    SINGLE_ANSWER: "Only one option is right",
    NEEDS_LESSON: "Needs the lesson to answer",
    DUPLICATE: "Not a repeat of another question",
    FORM: "Asked the way it was planned (What, Why, How, …)",
    STANDALONE: "Makes sense without the slides in front of you",
    USES_SCENARIO: "Needs the scenario to answer",
    SCENARIO_LEAK: "The scenario doesn't give the answer away",
    SCENARIO_EVIDENCE: "Its lesson sentences are in the lesson",
    SCENARIO_COPY: "A new case, not a copied paragraph",
    SCENARIO_LANGUAGE: "Written in the lesson's language",
    SCENARIO_LENGTH: "A readable length",
    SCENARIO_GROUNDED: "Agrees with the lesson",
    SCENARIO_DISTINCT: "Different from the set's other scenarios",
    KEPT: "Kept anyway",
}
"""Each check (qgen.checks) in the plain words of a question's card; the inspector keeps the
check names."""

FORM_NAMES = {"what": "What", "which": "Which", "why": "Why", "how": "How", "when": "When",
              "where": "Where", "who": "Who", "how_much": "How much", "what_if": "What if"}
"""A question form (qgen.schema.QuestionForm) as its tag on a card and in the exports."""

TYPE_WORDS = {QuestionType.SINGLE: "Single answer", QuestionType.MULTI: "Select all",
              QuestionType.TRUE_FALSE: "True or false"}
"""A question type as the cards and the exports name it."""

SLIDE_HEADING = re.compile(r"^## Slide (\d+)\b", re.MULTILINE)
"""The heading qgen.extract writes at the start of each slide of a deck."""

VERDICTS = {"passed": ("Passed", "ok"), "review": ("Needs review", "warn"),
            "failed": ("Failed", "bad")}
"""An item's verdict -> the word on its card and the chip kind (colour and icon)."""


@dataclass
class ItemView:
    """
    A stored item with what the web app shows next to it.

    @param stored the item as stored
    @param number its number in the set: 1-based among the items that are not deleted (deleted
           items count after them)
    @param lesson_id its lesson, from the library or the job's result
    @param lang its lesson's language ("th" or "en")
    @param chunk_id its chunk, "<lesson_id>#<index>", or None if unknown
    @param heading the chunk's heading, or None
    @param chunk_text the chunk's text, or None if neither the library nor the result has it
    @param chunk_start the chunk's offset in the lesson text, or None
    @param source the located evidence sentence(s) from the lesson text, or None if the evidence
           was not located (the item's own evidence field is then all there is)
    @param page the slide its source sentence (else its section) is on, for a lesson read as a
           slide deck; None for other lessons (module docstring)
    @param scenario the scenario it belongs to, or None for a standalone question
    """

    stored: StoredItem
    number: int
    lesson_id: str | None
    lang: str
    chunk_id: str | None
    heading: str | None
    chunk_text: str | None
    chunk_start: int | None
    source: str | None
    page: int | None = None
    scenario: StoredScenario | None = None

    @property
    def failures(self) -> list[dict[str, Any]]:
        """
        @return the failed reject checks (dicts)
        """
        return [c for c in self.stored.checks if not c["passed"] and c["severity"] == REJECT]

    @property
    def warnings(self) -> list[dict[str, Any]]:
        """
        @return the failed warning checks (dicts)
        """
        return [c for c in self.stored.checks if not c["passed"] and c["severity"] == WARN]

    @property
    def kept(self) -> bool:
        """
        @return true if the teacher kept it although it failed (qgen.library.Library.keep_item)
        """
        return any(check["name"] == KEPT for check in self.stored.checks)

    @property
    def verdict(self) -> str:
        """
        @return "passed" (every reject check passed), "failed" (a HARD_CHECKS check failed) or
                "review" (only other reject checks failed)
        """
        if self.stored.passed:
            return "passed"
        hard = any(check["name"] in HARD_CHECKS for check in self.failures)
        return "failed" if hard or not self.failures else "review"

    def highlight(self) -> tuple[str, str, str] | None:
        """
        @return the chunk text split around the located evidence (before, evidence, after), or
                None if the evidence was not located inside the chunk
        """
        start, end = self.stored.evidence_start, self.stored.evidence_end
        if self.chunk_text is None or self.chunk_start is None or start is None or end is None:
            return None
        local_start, local_end = start - self.chunk_start, end - self.chunk_start
        if not 0 <= local_start <= local_end <= len(self.chunk_text):
            return None
        text = self.chunk_text
        return text[:local_start], text[local_start:local_end], text[local_end:]


@dataclass
class JobView:
    """
    A job with its items, ready for the API's answers.

    @param job the job (with its result)
    @param items its items that are not deleted, in set order
    @param deleted its deleted items, in set order
    @param titles lesson id -> title, for every lesson the job used (None if unknown)
    @param result_lessons lesson id -> the per-lesson part of the result (a JobResult.to_dict):
           one entry for a lesson job, one per lesson job for a topic job
    @param scenarios a scenario set's scenarios that are not deleted, in set order (none for
           standalone questions)
    """

    job: Job
    items: list[ItemView]
    deleted: list[ItemView]
    titles: dict[str, str | None] = field(default_factory=dict)
    result_lessons: dict[str, dict[str, Any]] = field(default_factory=dict)
    scenarios: list[StoredScenario] = field(default_factory=list)

    @property
    def lesson_ids(self) -> list[str]:
        """
        @return the job's lessons: the lesson of a lesson job; the chosen lessons of a topic job,
                or those it used when it searched the whole library
        """
        request = self.job.request
        if self.job.kind == "lesson":
            return [request.get("lesson_id")] if request.get("lesson_id") else []
        return list(request.get("lesson_ids") or self.result_lessons)

    @property
    def title(self) -> str:
        """
        @return the job in a few words: "Topic: <topic>" or "Whole lesson: <title>"
        """
        if self.job.kind == "topic":
            topic = str(self.job.request.get("topic", "") or "").strip()
            return f"Topic: {topic}" if topic else f"Whole lessons: {', '.join(self.lesson_ids)}"
        lesson_id = self.job.request.get("lesson_id", "")
        title = self.titles.get(lesson_id)
        return f"Whole lesson: {title} ({lesson_id})" if title else f"Whole lesson: {lesson_id}"

    def groups(self, items: list[ItemView]) -> list[tuple[StoredScenario | None, list[ItemView]]]:
        """
        @param items some of the set's items, in set order
        @return them in runs: each scenario (in set order) with its items, and standalone items as
                a run of their own (None); a scenario none of whose items is given still has its
                run (with no items), so its card shows
        """
        if not self.scenarios:
            return [(None, list(items))] if items else []
        runs: list[tuple[StoredScenario | None, list[ItemView]]] = [
            (scenario, [i for i in items if i.stored.scenario_id == scenario.id])
            for scenario in self.scenarios]
        known = {scenario.id for scenario in self.scenarios}
        loose = [i for i in items if i.stored.scenario_id not in known]
        return runs + ([(None, loose)] if loose else [])

    def counts(self) -> dict[str, int]:
        """
        @return how many items each filter shows, and how many are deleted
        """
        passed = sum(view.stored.passed for view in self.items)
        return {"all": len(self.items), "passed": passed, "failed": len(self.items) - passed,
                "deleted": len(self.deleted)}

    def shown(self, show: str) -> list[ItemView]:
        """
        @param show "all", "passed" or "failed"
        @return the items that filter shows (never the deleted ones)
        @throws ValueError for another filter
        """
        if show not in SHOW_FILTERS:
            raise ValueError(f"show must be one of {SHOW_FILTERS}")
        if show == "all":
            return list(self.items)
        return [view for view in self.items if view.stored.passed == (show == "passed")]


def numbers_phrase(numbers: Sequence[int]) -> str:
    """
    @param numbers question numbers, in order
    @return them in words: "Question 4", "Questions 1–3" when they run on, else "Questions 1, 3
            and 4"
    """
    numbers = list(numbers)
    if len(numbers) == 1:
        return f"Question {numbers[0]}"
    if numbers == list(range(numbers[0], numbers[0] + len(numbers))):
        return f"Questions {numbers[0]}–{numbers[-1]}"
    return "Questions " + ", ".join(str(n) for n in numbers[:-1]) + f" and {numbers[-1]}"


def scenario_runs(items: list[ItemView]) -> list[tuple[StoredScenario | None, list[ItemView]]]:
    """
    @param items items to export, in set order
    @return them in runs of neighbours that share a scenario (None for standalone questions), so
            each scenario is written once, before its questions
    """
    runs: list[tuple[StoredScenario | None, list[ItemView]]] = []
    for item in items:
        key = item.scenario.id if item.scenario is not None else None
        if runs and (runs[-1][0].id if runs[-1][0] is not None else None) == key:
            runs[-1][1].append(item)
        else:
            runs.append((item.scenario, [item]))
    return runs


def result_lessons(job: Job) -> dict[str, dict[str, Any]]:
    """
    @param job a job
    @return lesson id -> that lesson's JobResult.to_dict() from the job's result (empty while the
            job has none)
    """
    result = job.result or {}
    if job.kind == "topic":
        return {lesson["lesson_id"]: lesson for lesson in result.get("lessons") or []}
    return {result["lesson_id"]: result} if result.get("lesson_id") else {}


def load_job_view(library: Library, job_id: int) -> JobView | None:
    """
    @param library the lesson library
    @param job_id a job
    @return the job with its items and their sources, or None if there is no such job
    """
    job = library.get_job(job_id)
    if job is None:
        return None
    every_scenario = {s.id: s for s in library.scenarios(job_id, include_deleted=True)}
    lessons_in_result = result_lessons(job)
    entries = (job.result or {}).get("items") or []
    stored_items = library.items(job_id, include_deleted=True)
    kept = [stored for stored in stored_items if not stored.deleted]
    numbers = {stored.id: n for n, stored in enumerate(kept, 1)}
    numbers |= {stored.id: len(kept) + n
                for n, stored in enumerate((s for s in stored_items if s.deleted), 1)}
    lesson_cache: dict[str, Any] = {}

    def lesson(lesson_id: str | None):
        """
        @param lesson_id a lesson id, or None
        @return the library's lesson (cached for this view), or None
        """
        if lesson_id is None:
            return None
        if lesson_id not in lesson_cache:
            lesson_cache[lesson_id] = library.get_lesson(lesson_id)
        return lesson_cache[lesson_id]

    slide_cache: dict[str, list[tuple[int, int]] | None] = {}

    def slides(lesson_id: str | None, text: str | None) -> list[tuple[int, int]] | None:
        """
        @param lesson_id a lesson id, or None
        @param text its text, or None
        @return where each slide starts in the text and its number, for a lesson whose file was
                read as a slide deck (its extraction record, else the job's extract stage); None
                for any other lesson (cached for this view)
        """
        if lesson_id is None or text is None:
            return None
        if lesson_id not in slide_cache:
            record = library.extraction(lesson_id)
            if record is None:
                stage = next((stage for stage in lessons_in_result.get(lesson_id, {}).get("trace")
                              or [] if stage.get("name") == "extract"), None)
                record = (stage or {}).get("info")
            slide_cache[lesson_id] = (slide_starts(text) if record and record.get("slides")
                                      else None)
        return slide_cache[lesson_id]

    views = []
    for stored in stored_items:
        entry = entries[stored.position] if 0 <= stored.position < len(entries) else {}
        lesson_id = stored.lesson_id or entry.get("lesson_id") or (
            next(iter(lessons_in_result)) if job.kind == "lesson" and lessons_in_result else None)
        from_result = lessons_in_result.get(lesson_id or "", {})
        stored_lesson = lesson(lesson_id)
        text = stored_lesson.text if stored_lesson is not None else from_result.get("text")
        lang = (stored_lesson.lang if stored_lesson is not None else from_result.get("lang")) or "en"
        chunk = library.get_chunk(stored.chunk_id) if stored.chunk_id is not None else None
        if chunk is not None:
            chunk_id, heading, chunk_text, chunk_start = chunk.id, chunk.heading, chunk.text, chunk.start
        else:
            chunk_id = entry.get("chunk_id")
            found = next((c for c in from_result.get("chunks") or [] if c.get("id") == chunk_id),
                         None)
            heading = found.get("heading") if found else None
            chunk_text = found.get("text") if found else None
            chunk_start = found.get("start") if found else None
        source = None
        if text is not None and stored.evidence_start is not None and stored.evidence_end is not None:
            source = text[stored.evidence_start:stored.evidence_end] or None
        starts = slides(lesson_id, text)
        offset = stored.evidence_start if stored.evidence_start is not None else chunk_start
        page_number = slide_at(starts, offset) if starts and offset is not None else None
        views.append(ItemView(stored=stored, number=numbers[stored.id], lesson_id=lesson_id,
                              lang=lang, chunk_id=chunk_id, heading=heading,
                              chunk_text=chunk_text, chunk_start=chunk_start, source=source,
                              page=page_number,
                              scenario=every_scenario.get(stored.scenario_id)))

    titles: dict[str, str | None] = {}
    lesson_ids = ([job.request.get("lesson_id")] if job.kind == "lesson"
                  else list(job.request.get("lesson_ids") or [])) + list(lessons_in_result)
    lesson_ids += [view.lesson_id for view in views if view.lesson_id]
    for lesson_id in dict.fromkeys(lesson_id for lesson_id in lesson_ids if lesson_id):
        stored_lesson = lesson(lesson_id)
        titles[lesson_id] = (stored_lesson.title if stored_lesson is not None
                             else lessons_in_result.get(lesson_id, {}).get("title"))
    return JobView(job=job, items=[v for v in views if not v.stored.deleted],
                   deleted=[v for v in views if v.stored.deleted], titles=titles,
                   result_lessons=lessons_in_result,
                   scenarios=[s for s in every_scenario.values() if not s.deleted])


def slide_starts(text: str) -> list[tuple[int, int]]:
    """
    @param text a slide deck's lesson text
    @return (offset, slide number) of each "## Slide N" heading, in text order
    """
    return [(match.start(), int(match.group(1))) for match in SLIDE_HEADING.finditer(text)]


def slide_at(starts: list[tuple[int, int]], offset: int) -> int | None:
    """
    @param starts slide_starts() of a deck's text
    @param offset a position in that text
    @return the number of the slide the position is on (the last heading at or before it), or
            None before the first slide
    """
    at = bisect.bisect_right([start for start, _ in starts], offset)
    return starts[at - 1][1] if at else None


def key_spread(items: list[ItemView]) -> str | None:
    """
    How a set's keys spread over the option positions, for one quiet line on the set page: a
    planned set uses every letter about equally (qgen.planner.balanced_positions).

    @param items the questions shown
    @return e.g. "Keys: A 3 · B 3 · C 2 · D 2" (every key of a select-all question counts), with
            "True 2 · False 3" for true/false statements; None without questions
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
    parts = [f"{letter} {letters.get(letter, 0)}" for letter in OPTION_LETTERS[:widest]]
    if sum(truth.values()):
        parts += [f"{word} {count}" for word, count in truth.items()]
    return f"Keys: {' · '.join(parts)}" if parts else None


def item_tags(view: ItemView) -> str:
    """
    @param view a question
    @return its tags for the card and the exports: the type (select-all and true/false only),
            the question form if it has one, Bloom's level and difficulty, e.g. "Why · understand
            · medium" or "Select all · apply · hard"
    """
    mcq = view.stored.item
    tags = [TYPE_WORDS[mcq.type]] if mcq.type is not QuestionType.SINGLE else []
    if mcq.form is not None:
        tags.append(FORM_NAMES.get(mcq.form.value, mcq.form.value))
    tags += [mcq.bloom.value, mcq.difficulty.value]
    text = " · ".join(tags)
    return text[:1].upper() + text[1:]


# --- a running job in words -------------------------------------------------------------------

_COUNT = re.compile(r"(\d+)/(\d+)")
_NUMBER = re.compile(r"\d+")

_CHECK_PHASES = {
    "code": "Checking question {done} of {total}",
    "verify": "Checking the answer to question {done} of {total}",
    "closed_book": "Checking that question {done} of {total} needs the lesson",
}
"""qgen.checks.run_checks phases -> what the question set page says while they run."""


def stage_text(message: str | None) -> str:
    """
    Turns a running job's progress message ("<stage>: <detail>", qgen.rag.run_library_job) into
    words for the question set page, e.g. "check: verify 4/6" -> "Checking the answer to question
    4 of 6".

    @param message the job's last progress message, or None
    @return what the job is doing, in plain words (the message itself if it is not one the
            pipeline writes)
    """
    stage, _, detail = (message or "").partition(": ")
    count = _COUNT.search(detail)
    done, total = "", ""
    if count:  # the pipeline counts finished steps; the page names the one in progress
        total = count.group(2)
        done = str(min(int(count.group(1)) + 1, int(total))) if int(total) else count.group(1)
    numbers = _NUMBER.findall(detail)
    if not message:
        return "Starting"
    if stage == "lessons":
        lesson_id, _, inner = detail.partition(" ")
        words = stage_text(inner)
        return f"{lesson_id}: {words[:1].lower()}{words[1:]}" if inner else "Making the questions"
    if stage == "normalize":
        return "Reading the lesson"
    if stage == "chunk":
        return f"Splitting the lesson into {numbers[0]} sections" if numbers else \
            "Splitting the lesson into sections"
    if stage == "retrieve":
        if detail.startswith("searching") and numbers:
            return f"Searching {numbers[0]} lessons for the topic"
        if "from" in detail and len(numbers) >= 2:
            return f"Found {numbers[0]} matching sections in {numbers[1]} lessons"
        return "Finding the sections that fit the topic"
    if stage == "plan":
        if len(numbers) >= 2:
            return f"Planning {numbers[0]} questions across {numbers[1]} sections"
        return "Planning the questions"
    if stage == "generate":
        return f"Writing the questions (part {done} of {total})" if count else \
            "Writing the questions"
    if stage == "check" or stage.startswith("repair"):
        rewrite = stage.startswith("repair")
        if detail.startswith("regenerated") and count:
            return f"Rewriting the questions that failed a check (part {done} of {total})"
        phase = detail.split(" ", 1)[0]
        if phase == "duplicate":
            return "Looking for repeated questions"
        if phase in _CHECK_PHASES and count:
            text = _CHECK_PHASES[phase].format(done=done, total=total)
            return text.replace("question ", "rewritten question ", 1) if rewrite else text
        return "Checking the rewritten questions" if rewrite else "Checking the questions"
    if stage == "merge":
        return "Looking for repeated questions across lessons"
    if stage == "done":
        return "Finishing"
    return message


def busy_text(busy_with: str | None) -> str | None:
    """
    @param busy_with what the worker is doing (Worker.busy_with), e.g. "job 3" or "extract file
           deck.pdf", "elsewhere" (another person's work, never named), or None
    @return it in plain words, e.g. "question set 3", or None
    """
    if not busy_with:
        return None
    if busy_with == "elsewhere":
        return "someone else's work"
    kind, _, rest = busy_with.partition(" ")
    target = rest.split(" ", 1)[-1]
    if kind == "job":
        return f"question set {rest}"
    return {"extract": f"reading {target}", "index": f"indexing the lesson {target}",
            "regenerate": "rewriting a question",
            "recheck": "checking an edited question"}.get(kind, busy_with)
