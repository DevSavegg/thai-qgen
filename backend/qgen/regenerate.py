"""
Regenerating or re-checking one stored item: the item actions of the web app, kept in qgen so they
can be tested and scripted without the web layer.

regenerate_item(library, item_id) runs the item's slot again with a new seed: the same chunk, the
planned Bloom's level and difficulty, and the job's generator, prompt style and temperature. The
new item goes through every check the job ran (code checks, the verifier with and without the
chunk, duplicates against the rest of the set) and replaces the stored item with
qgen.library.Library.replace_item, so it becomes both the shown item and the original.
recheck_item(library, item_id) runs the same checks on the item as it is shown now (after an
edit) and stores the verdicts with Library.edit_item, so the badges describe what a reader sees.
Both record what ran in the library's item_history (Library.add_item_history): the stored item
before the run, the generation call with its prompt and raw reply, the checks and the stage
timings. The inspector shows those entries, and a replaced item's earlier version is never lost.

A regeneration is one more repair round for one slot (qgen.pipeline), numbered after the repair
rounds:

| attempt        | round                     | sampling seed                             | option shuffle              |
|----------------|---------------------------|-------------------------------------------|-----------------------------|
| first try      | 0                         | seed + chunk                              | slot_rng(seed, slot, 0)     |
| repair round r | r                         | seed + r * REPAIR_SEED_STRIDE + chunk     | slot_rng(seed, slot, r)     |
| regeneration n | REGENERATE_ROUND_BASE + n | seed + round * REPAIR_SEED_STRIDE + chunk | slot_rng(seed, slot, round) |

seed is the seed of the item's job (for a topic job, of the item's lesson job), chunk is the
chunk's position in its lesson, and n counts the item's earlier regenerations. So the same library
replays the same regenerations in the same order, and no regeneration repeats a seed of its job.
The slot keeps its question type, option count and planned key position (qgen.planner), so the key
lands on the same letter and the set stays balanced; slot_rng then shuffles the other options. A
job stored before key positions were planned shuffles every option with slot_rng, as before.

With the full prompt the call carries the stems of every other item in the set (avoid_stems) and,
when the stored item fails a reject check, the repair feedback for it; when it passed, its own
stem goes into avoid_stems too, so the model writes a different question. With the short prompt it
is a plain re-sample, as in the pipeline's repair round, because the fine-tuned model is served
only the prompt it was trained on. The checks are the pipeline's own check round (the code repair
rounds use), with the set's other passing items as the kept items for the duplicate check.

Failures: a generator failure or an invalid reply leaves the stored item as it was (the run is
still recorded, with its error); a verifier failure keeps the code checks; an embedder failure
compares duplicates by stem only. Each is noted in ItemRun.errors. ValueError when the item can't
be run: an unknown item, a job that is not done, or a lesson or chunk that is no longer in the
library (deleted, or re-chunked since the job).

Tuning knobs: REGENERATE_ROUND_BASE.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from qgen import pipeline
from qgen.checks import CheckResult, ItemReport, repair_feedback
from qgen.generate import generate_for_chunk
from qgen.library import DONE, Job, Lesson, Library, StoredItem
from qgen.pipeline import (
    REPAIR_SEED_STRIDE,
    JobRequest,
    StageTrace,
    call_to_dict,
    generation_info,
    items_from_calls,
)
from qgen.planner import Slot
from qgen.prompts import PROMPT_VERSION
from qgen.schema import DEFAULT_OPTIONS, Bloom, Difficulty, MCQItem, QuestionForm, QuestionType
from qgen.text import Chunk

REGENERATE_ROUND_BASE = 50
"""
Round number of an item's first regeneration; its n-th later one gets REGENERATE_ROUND_BASE + n.

The round sets the sampling seed (seed + round * qgen.pipeline.REPAIR_SEED_STRIDE + chunk) and the
option shuffle (qgen.pipeline.slot_rng). Repair rounds are 1 to repair_rounds (1 by default), so
starting at 50 keeps regenerations clear of them, and rounds 50 to 99 times REPAIR_SEED_STRIDE
(1,000) stay inside one lesson job's seed range in a topic job (qgen.rag.LESSON_SEED_STRIDE,
100,000).
"""

SETTING_FIELDS = ("generator", "verifier", "embedder", "style", "temperature", "closed_book",
                  "backend", "base_url", "question_lang")
"""The fields of a library job's request that a regeneration or re-check reuses."""

REGENERATE, RECHECK = "regenerate", "recheck"
"""ItemRun kinds, as stored in qgen.library item_history."""


@dataclass(frozen=True)
class PlannedSlot:
    """
    The plan entry a stored item came from.

    @param seed the seed of the item's job (for a topic job, of its lesson job)
    @param index the slot's index in that job
    @param bloom the Bloom's level the slot asked for
    @param difficulty the difficulty the slot asked for
    @param found true if the job's result named the slot; false means the values were taken from
           the stored item (an older or incomplete result)
    @param type the slot's question type (results from before question types: "single")
    @param n_options the slot's option count (older results: 4)
    @param key_position the planned key position, so a regeneration keeps the set balanced; None
           for results from before positions were planned (the options are then shuffled freely)
    @param form the planned question form (single answer), or None
    @param form_cue the cue that allowed it, or None
    """

    seed: int
    index: int
    bloom: Bloom
    difficulty: Difficulty
    found: bool
    type: QuestionType = QuestionType.SINGLE
    n_options: int = DEFAULT_OPTIONS
    key_position: int | None = None
    form: QuestionForm | None = None
    form_cue: str | None = None


@dataclass
class ItemContext:
    """
    Everything one regeneration or re-check needs about a stored item.

    @param stored the item as stored
    @param job its job (done, with its result)
    @param lesson its lesson
    @param chunk the chunk it was asked about
    @param request the job's settings as a JobRequest on that lesson, with the lesson job's seed
    @param slot the item's slot: its index, the chunk's position, the planned level and difficulty
    @param planned where the slot came from
    @param kept the set's other items that pass, as shown, in set order (duplicates are judged
           against them)
    @param other_stems the stems of every other item in the set that is not deleted
    """

    stored: StoredItem
    job: Job
    lesson: Lesson
    chunk: Chunk
    request: JobRequest
    slot: Slot
    planned: PlannedSlot
    kept: list[MCQItem]
    other_stems: list[str]


@dataclass
class ItemRun:
    """
    One regeneration or re-check of a stored item: what ran and what it changed.

    @param kind "regenerate" or "recheck"
    @param item_id the item
    @param job_id its job
    @param lesson_id its lesson
    @param chunk_id its chunk, "<lesson_id>#<index>"
    @param slot its slot index in its (lesson) job
    @param round the regeneration's round (REGENERATE_ROUND_BASE + n), or None for a re-check
    @param seed the generator's sampling seed, or None for a re-check
    @param changed true if the stored item changed: the new item replaced it (regenerate) or its
           new verdicts were stored (recheck)
    @param passed whether the checked item passed every reject check, or None if no item came back
    @param before the stored item before the run (snapshot(): item, original, checks, passed,
           edited, evidence offsets)
    @param after the stored item after the run, or None if nothing changed
    @param call the generation call (qgen.pipeline.call_to_dict: messages, raw reply, tokens,
           timings), or None for a re-check
    @param checks the checked item's results, as dicts
    @param trace the stages as StageTrace dicts: generate (regenerate only), then check
    @param errors problems that did not stop the run
    @param seconds wall-clock seconds for the whole run
    """

    kind: str
    item_id: int
    job_id: int
    lesson_id: str
    chunk_id: str
    slot: int
    round: int | None
    seed: int | None
    changed: bool
    passed: bool | None
    before: dict[str, Any]
    after: dict[str, Any] | None
    call: dict[str, Any] | None
    checks: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    errors: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """
        @return the run as JSON-ready values (what item_history stores)
        """
        return asdict(self)


def job_settings(request: Mapping[str, Any]) -> dict[str, Any]:
    """
    @param request a library job's request JSON (a topic or a lesson job)
    @return the generation settings it names (SETTING_FIELDS); the ones it leaves out keep
            qgen.pipeline.JobRequest's defaults
    """
    return {name: request[name] for name in SETTING_FIELDS if name in request}


def planned_slot(job: Job, stored: StoredItem) -> PlannedSlot:
    """
    Finds the plan entry a stored item came from, in its job's result.

    Items are stored in the result's item order (qgen.rag.new_items): for a lesson job, entry
    `position` of result["items"] names its slot; for a topic job, the k-th item of a lesson in
    the merged list is the k-th kept item of that lesson's job (result["lessons"]).

    @param job the item's job, with its result
    @param stored the item
    @return the slot's seed, index, level and difficulty; if the result doesn't name it, the job
            seed, the item's position and the stored original's level and difficulty
            (found = False)
    """
    fallback = PlannedSlot(int(job.request.get("seed") or 0), stored.position,
                           stored.original.bloom, stored.original.difficulty, False,
                           stored.original.type, stored.original.n_options,
                           form=stored.original.form)
    result = job.result or {}
    entries = result.get("items") or []
    if not 0 <= stored.position < len(entries):
        return fallback
    entry, source = entries[stored.position], result
    if job.kind == "topic":
        lesson_id = entry.get("lesson_id")
        nth = sum(other.get("lesson_id") == lesson_id for other in entries[:stored.position])
        source = next((lesson for lesson in result.get("lessons") or []
                       if lesson.get("lesson_id") == lesson_id), None)
        if source is None or nth >= len(source.get("items") or []):
            return fallback
        entry = source["items"][nth]
    slot = next((s for s in source.get("slots") or [] if s.get("index") == entry.get("slot")),
                None)
    seed = (source.get("request") or {}).get("seed")
    if slot is None or seed is None:
        return fallback
    key_position = slot.get("key_position")
    return PlannedSlot(int(seed), int(slot["index"]), Bloom(slot["bloom"]),
                       Difficulty(slot["difficulty"]), True,
                       QuestionType(slot.get("type") or QuestionType.SINGLE),
                       int(slot.get("n_options") or DEFAULT_OPTIONS),
                       None if key_position is None else int(key_position),
                       QuestionForm(slot["form"]) if slot.get("form") else None,
                       slot.get("form_cue"))


def item_context(library: Library, item_id: int) -> ItemContext:
    """
    Gathers what a regeneration or re-check of a stored item needs.

    @param library the lesson library
    @param item_id the item
    @return the item with its job, lesson, chunk, settings, slot and the rest of its set
    @throws ValueError if the item is unknown, its job is not done, or its lesson or chunk is no
            longer in the library
    """
    stored = library.get_item(item_id)
    if stored is None:
        raise ValueError(f"unknown item id: {item_id}")
    job = library.get_job(stored.job_id)
    if job is None or job.status != DONE:
        raise ValueError(f"item {item_id} belongs to a job that is not done")
    lesson = library.get_lesson(stored.lesson_id) if stored.lesson_id else None
    chunk = library.get_chunk(stored.chunk_id) if stored.chunk_id is not None else None
    if lesson is None or chunk is None:
        raise ValueError(f"item {item_id}'s lesson or chunk is no longer in the library (the "
                         "lesson was deleted, or re-chunked since the job)")
    planned = planned_slot(job, stored)
    request = JobRequest(text=lesson.text, lesson_id=lesson.id, title=lesson.title,
                         lang=lesson.lang, seed=planned.seed, **job_settings(job.request))
    others = [other for other in library.items(job.id) if other.id != item_id]
    return ItemContext(
        stored=stored, job=job, lesson=lesson, chunk=chunk, request=request,
        slot=Slot(planned.index, chunk.index, planned.bloom, planned.difficulty, planned.type,
                  planned.n_options, planned.key_position, planned.form, planned.form_cue),
        planned=planned,
        kept=[other.item for other in others if other.passed],
        other_stems=[other.item.stem for other in others],
    )


def stored_report(stored: StoredItem) -> ItemReport:
    """
    @param stored a stored item
    @return its shown item with its stored check results, as a qgen.checks.ItemReport (for
            repair_feedback and the failure lists)
    """
    checks = [CheckResult(**check) for check in stored.checks]
    return ItemReport(stored.item, stored.chunk_index or 0, checks, None)


def snapshot(stored: StoredItem) -> dict[str, Any]:
    """
    @param stored a stored item
    @return what an ItemRun keeps of it: the shown item, the original, checks, passed, edited and
            the evidence offsets, JSON-ready
    """
    return {
        "item": stored.item.model_dump(mode="json"),
        "original": stored.original.model_dump(mode="json"),
        "checks": list(stored.checks),
        "passed": stored.passed,
        "edited": stored.edited,
        "evidence_start": stored.evidence_start,
        "evidence_end": stored.evidence_end,
    }


def regenerate_item(
    library: Library,
    item_id: int,
    *,
    seed: int | None = None,
    generator_client=None,
    verifier_client=None,
    embedder_client=None,
) -> ItemRun:
    """
    Generates a new item for a stored item's slot, checks it, and stores it in the item's place.

    @param library the lesson library
    @param item_id the item to regenerate
    @param seed the generator's sampling seed, or None for the round's seed (module docstring)
    @param generator_client a ready generator, or None to build one from the job's settings
    @param verifier_client a ready verifier, or None to build one (none if the job had none)
    @param embedder_client a ready embedder, or None to build one (none if the job had none)
    @return what ran; run.changed is false when no usable item came back (the stored item is
            then unchanged). The run is also recorded in the library's item_history
    @throws ValueError if the item can't be regenerated (item_context)
    """
    found = library.get_item(item_id)
    if found is not None and found.scenario_id is not None:
        from qgen.scenario_edits import regenerate_scenario_item

        return regenerate_scenario_item(library, item_id, seed=seed,
                                        generator_client=generator_client,
                                        verifier_client=verifier_client,
                                        embedder_client=embedder_client)
    started = time.perf_counter()
    context = item_context(library, item_id)
    request, stored, chunk = context.request, context.stored, context.chunk
    lang = context.lesson.lang
    earlier = sum(entry.kind == REGENERATE for entry in library.item_history(item_id=item_id))
    round_no = REGENERATE_ROUND_BASE + earlier
    call_seed = seed if seed is not None else request.seed + round_no * REPAIR_SEED_STRIDE + chunk.index

    steered = request.style != "short"
    feedback, avoid_stems = None, []
    if steered:
        avoid_stems = list(context.other_stems)
        report = stored_report(stored)
        if report.failures:
            feedback = repair_feedback(report, request.question_language(lang))
        else:
            avoid_stems.append(stored.item.stem)

    services = _services(request, generator_client, verifier_client, embedder_client,
                         with_generator=True)
    errors: list[str] = []
    trace: list[StageTrace] = []
    report = None
    try:
        generate_started = time.perf_counter()
        call = generate_for_chunk(
            services.generator, chunk, [context.slot], lang, style=request.style,
            temperature=request.temperature, seed=call_seed, lesson_title=request.title,
            avoid_stems=avoid_stems, feedback=feedback, question_lang=request.question_lang,
        )
        [(_, item, item_error)] = items_from_calls([call], request.seed, round_no,
                                                   request.question_language(lang))
        trace.append(StageTrace("generate", time.perf_counter() - generate_started, {
            **generation_info([call], pipeline.model_name(services.generator)),
            "style": request.style, "temperature": request.temperature,
            "prompt_version": PROMPT_VERSION, "seed": call_seed, "round": round_no,
            "steered": steered, "feedback": feedback is not None,
            "avoid_stems": len(avoid_stems),
        }))
        if item is None:
            errors.append(f"generate: no usable item ({item_error}); the stored item is unchanged")
        else:
            report, check_stage = _check(item, context, services, errors)
            trace.append(check_stage)
    finally:
        services.close()

    after = None
    before = library.get_item(item_id) or stored  # what is replaced, even if edited meanwhile
    if report is not None:
        span = report.evidence_span
        after = library.replace_item(
            item_id, report.item, report.checks, report.passed,
            evidence_start=None if span is None else span.start,
            evidence_end=None if span is None else span.end,
        )
    run = ItemRun(
        kind=REGENERATE, item_id=item_id, job_id=stored.job_id, lesson_id=context.lesson.id,
        chunk_id=chunk.id, slot=context.slot.index, round=round_no, seed=call_seed,
        changed=after is not None, passed=None if report is None else report.passed,
        before=snapshot(before), after=None if after is None else snapshot(after),
        call=call_to_dict(call, round_no),
        checks=[] if report is None else [asdict(check) for check in report.checks],
        trace=[asdict(stage) for stage in trace], errors=errors,
        seconds=time.perf_counter() - started,
    )
    library.add_item_history(item_id, REGENERATE, run.to_dict())
    return run


def recheck_item(
    library: Library,
    item_id: int,
    *,
    verifier_client=None,
    embedder_client=None,
) -> ItemRun:
    """
    Runs every check again on a stored item as it is shown now (after an edit) and stores the
    verdicts with the item (Library.edit_item keeps the original as it was).

    If the item is edited again while the checks run, the verdicts describe a version that is no
    longer shown, so they are not stored (changed = False, noted in errors); the caller checks the
    new version next.

    @param library the lesson library
    @param item_id the item
    @param verifier_client a ready verifier, or None to build one (none if the job had none)
    @param embedder_client a ready embedder, or None to build one (none if the job had none)
    @return what ran; the run is also recorded in the library's item_history
    @throws ValueError if the item can't be checked (item_context)
    """
    found = library.get_item(item_id)
    if found is not None and found.scenario_id is not None:
        return _recheck_scenario_question(library, found, verifier_client, embedder_client)
    started = time.perf_counter()
    context = item_context(library, item_id)
    stored = context.stored
    services = _services(context.request, None, verifier_client, embedder_client,
                         with_generator=False)
    errors: list[str] = []
    try:
        report, check_stage = _check(stored.item, context, services, errors)
    finally:
        services.close()
    current = library.get_item(item_id)
    if current is not None and current.item != stored.item:
        errors.append("the item was edited again while it was checked; these verdicts describe "
                      "the earlier version and were not stored")
        after = None
    else:
        after = library.edit_item(item_id, stored.item, checks=report.checks,
                                  passed=report.passed)
    run = ItemRun(
        kind=RECHECK, item_id=item_id, job_id=stored.job_id, lesson_id=context.lesson.id,
        chunk_id=context.chunk.id, slot=context.slot.index, round=None, seed=None,
        changed=after is not None, passed=report.passed, before=snapshot(stored),
        after=None if after is None else snapshot(after), call=None,
        checks=[asdict(check) for check in report.checks], trace=[asdict(check_stage)],
        errors=errors, seconds=time.perf_counter() - started,
    )
    library.add_item_history(item_id, RECHECK, run.to_dict())
    return run


def _recheck_scenario_question(library: Library, stored: StoredItem, verifier_client,
                               embedder_client) -> ItemRun:
    """
    Checks one edited scenario question again against its scenario (qgen.scenario_edits, which
    also records it in item_history).

    @param library the lesson library
    @param stored the question as stored (it has a scenario)
    @param verifier_client a ready verifier, or None to build one
    @param embedder_client a ready embedder, or None to build one
    @return the run as an ItemRun
    @throws ValueError if the scenario can't be checked
    """
    from qgen.scenario_edits import recheck_scenario

    run = recheck_scenario(library, stored.scenario_id, item_ids=[stored.id],
                           verifier_client=verifier_client, embedder_client=embedder_client)
    current = library.get_item(stored.id)
    changed = stored.id in run.stored_items and current is not None
    return ItemRun(
        kind=RECHECK, item_id=stored.id, job_id=stored.job_id, lesson_id=stored.lesson_id or "",
        chunk_id=stored.chunk_id, slot=stored.position, round=None, seed=None, changed=changed,
        passed=None if current is None else current.passed, before=snapshot(stored),
        after=snapshot(current) if changed else None, call=None,
        checks=[] if current is None else list(current.checks), trace=[], errors=run.errors,
        seconds=run.seconds,
    )


def _services(request: JobRequest, generator_client, verifier_client, embedder_client, *,
              with_generator: bool) -> pipeline.Services:
    """
    Builds the model clients of one run the way qgen.pipeline.run_job does (the same builders, so
    each role keeps its fixed num_ctx and Ollama never reloads a model for us).

    @param request the job's settings on the item's lesson
    @param generator_client a ready generator, or None to build one
    @param verifier_client a ready verifier, or None to build one from request.verifier
    @param embedder_client a ready embedder, or None to build one from request.embedder
    @param with_generator false for a re-check, which needs no generator
    @return the clients; close() closes the embedder if it was built here
    """
    generator = None
    if with_generator:
        generator = generator_client or pipeline.make_generator(request)
    return pipeline.Services(
        generator=generator,
        verifier=verifier_client if verifier_client is not None else pipeline.make_verifier(request),
        embedder=embedder_client if embedder_client is not None else pipeline.make_embedder(request),
        owns_embedder=embedder_client is None,
    )


def _check(item: MCQItem, context: ItemContext, services: pipeline.Services,
           errors: list[str]) -> tuple[ItemReport, StageTrace]:
    """
    Runs the pipeline's check round on one item: code checks, verifier calls, then duplicates
    against the set's other passing items.

    @param item the item to check
    @param context the stored item's context (chunk, settings, kept items)
    @param services the model clients; a server that fails is dropped from them
    @param errors where problems that did not stop the run are appended
    @return the item's report and the check stage's trace (the pipeline's "check" info)
    """
    started = time.perf_counter()
    entries = [(replace(context.slot, chunk_index=0), item, None)]
    # No repair follows a regeneration or a re-check: a form mismatch only warns.
    attempts, info = pipeline.check_entries(
        entries, 0, context.kept, [context.chunk], context.lesson.lang, context.request,
        services, lambda stage, fraction, message: None, "check", errors, final=True,
    )
    info["compared_with"] = len(context.kept)
    return attempts[0].report, StageTrace("check", time.perf_counter() - started, info)
