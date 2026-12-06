"""
Changes to a stored scenario set after its job (docs/design/scenario-sets.md, "App"):

- recheck_scenario: the scenario was edited, so it and its questions are checked again against the
  text now shown; with item_ids, only those questions (one question's own edit);
- regenerate_scenario_item: one question is written again on its scenario, checked, and stored in
  its place;
- regenerate_scenario: the scenario is written again (with feedback when it failed a check), then
  its questions on the new text; both replace the stored ones.

qgen.regenerate.regenerate_item and recheck_item hand scenario questions here, so a question's
own Regenerate and Edit work the same way in both question styles. Every run records each
question's outcome in the library's item_history, as qgen.regenerate does.

Checks are the job's (qgen.scenario_checks): the scenario's code checks and the grounded check;
the per-question checks, scenario_leak over the questions checked, and duplicates against the
set's other passing questions. The distinct check compares the scenarios of a whole set as it is
written, so an edit or a regeneration keeps its earlier verdict.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from qgen import pipeline
from qgen.checks import REJECT, SCENARIO_LEAK, CheckResult, CheckStats, ItemReport, repair_feedback
from qgen.library import DONE, Job, Lesson, Library, StoredItem, StoredScenario
from qgen.llm import LLMError
from qgen.pipeline import REPAIR_SEED_STRIDE, JobRequest, call_to_dict, recheck_duplicates
from qgen.scenario_checks import (
    ScenarioContext,
    check_leaks,
    run_question_checks,
    scenario_code_checks,
    scenario_feedback,
    verify_scenario_grounded,
)
from qgen.scenarios import generate_scenario, generate_scenario_questions, scenario_entries
from qgen.schema import GeneratedScenario, MCQItem, Scenario, ScenarioStatus
from qgen.text import Chunk

SCENARIO_RECHECK, SCENARIO_REGENERATE = "scenario-recheck", "scenario-regenerate"
"""ScenarioRun kinds."""

SCENARIO_SEED_OFFSET = 7919
"""Added to a regenerated scenario's call seed, so it never repeats a question call's seed."""


@dataclass
class ScenarioSetting:
    """
    A stored scenario with everything a re-check or a regeneration needs.

    @param stored the scenario as stored
    @param job its job (done)
    @param lesson its lesson
    @param chunks its lesson chunks, main chunk first
    @param request the job's settings on the lesson
    @param questions its questions, in set order (deleted ones left out)
    """

    stored: StoredScenario
    job: Job
    lesson: Lesson
    chunks: list[Chunk]
    request: JobRequest
    questions: list[StoredItem]

    def context(self, scenario: Scenario | None = None) -> ScenarioContext:
        """
        @param scenario a version of the scenario, or None for the one shown
        @return what its questions are checked against
        """
        scenario = scenario or self.stored.scenario
        return ScenarioContext(scenario.id, scenario.title, scenario.text, tuple(self.chunks),
                               self.chunks[0].index)


@dataclass
class ScenarioRun:
    """
    What one re-check or regeneration of a scenario did.

    @param kind SCENARIO_RECHECK or SCENARIO_REGENERATE
    @param scenario_id the scenario
    @param job_id its job
    @param changed false when nothing was stored (no usable scenario came back, or it was edited
           again meanwhile)
    @param scenario_passed whether the scenario passes its reject checks, or None if not checked
    @param questions how many of its questions were checked
    @param passed how many of those pass
    @param status the scenario's stored status after the run ("ok" or "needs_review")
    @param errors problems that did not stop the run
    @param seconds how long it took
    @param stored_items the questions whose new verdicts (or new text) were stored
    """

    kind: str
    scenario_id: int
    job_id: int
    changed: bool
    scenario_passed: bool | None
    questions: int
    passed: int
    status: str | None
    errors: list[str] = field(default_factory=list)
    seconds: float = 0.0
    stored_items: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """
        @return the run as JSON-ready values
        """
        return asdict(self)


def scenario_setting(library: Library, scenario_id: int) -> ScenarioSetting:
    """
    @param library the lesson library
    @param scenario_id a stored scenario
    @return the scenario with its job, lesson, chunks, settings and questions
    @throws ValueError if the scenario is unknown, its job is not done, or its lesson or chunks are
            no longer in the library
    """
    stored = library.get_scenario(scenario_id)
    if stored is None:
        raise ValueError(f"unknown scenario id: {scenario_id}")
    job = library.get_job(stored.job_id)
    if job is None or job.status != DONE:
        raise ValueError(f"scenario {scenario_id} belongs to a job that is not done")
    lesson = library.get_lesson(stored.lesson_id) if stored.lesson_id else None
    by_index = {chunk.index: chunk for chunk in library.chunks(lesson.id)} if lesson else {}
    chunks = [by_index[i] for i in stored.scenario.chunk_indexes if i in by_index]
    if lesson is None or not chunks:
        raise ValueError(f"scenario {scenario_id}'s lesson or chunks are no longer in the library")
    from qgen.regenerate import job_settings  # qgen.regenerate imports this module

    request = JobRequest(text=lesson.text, lesson_id=lesson.id, title=lesson.title,
                         lang=lesson.lang, seed=int(job.request.get("seed") or 0),
                         **job_settings(job.request))
    questions = [item for item in library.items(job.id) if item.scenario_id == scenario_id]
    return ScenarioSetting(stored, job, lesson, chunks, request, questions)


def written(scenario: Scenario) -> GeneratedScenario:
    """
    @param scenario a stored scenario
    @return it in the shape the prompts and checks take (not validated: an edited text may be
            outside the generation limits, which the length check then reports)
    """
    return GeneratedScenario.model_construct(concepts=list(scenario.concepts),
                                             lesson_evidence=list(scenario.lesson_evidence),
                                             title=scenario.title, scenario=scenario.text)


def check_scenario(scenario: Scenario, setting: ScenarioSetting, services: pipeline.Services,
                   errors: list[str]) -> list[CheckResult]:
    """
    Runs the scenario's code checks and, with a verifier, the grounded check; other checks it had
    (distinct) keep their stored verdicts.

    @param scenario the version to check
    @param setting the scenario's setting
    @param services the model clients
    @param errors where problems that did not stop the run are appended
    @return its check results
    """
    lang = setting.lesson.lang
    checks = scenario_code_checks(written(scenario), setting.chunks, lang, scenario.source,
                                  setting.request.question_lang)
    if services.verifier is not None:
        try:
            checks.append(verify_scenario_grounded(services.verifier, written(scenario),
                                                   setting.chunks, lang))
        except LLMError as e:
            errors.append(f"check: verifier failed on the scenario, its grounded check is missing ({e})")
    names = {check.name for check in checks}
    return checks + [CheckResult(**check) for check in setting.stored.checks
                     if check.get("name") not in names]


def check_questions(items: Sequence[MCQItem], context: ScenarioContext, setting: ScenarioSetting,
                    services: pipeline.Services, kept: Sequence[MCQItem],
                    errors: list[str]) -> list[ItemReport]:
    """
    Runs the job's per-question checks on scenario questions, then scenario_leak over them and
    duplicates against the set's other passing questions.

    @param items the questions
    @param context the scenario they are checked against
    @param setting the scenario's setting
    @param services the model clients; a server that fails is dropped from them
    @param kept the set's other passing questions
    @param errors where problems that did not stop the run are appended
    @return one report per question
    """
    items = list(items)
    if not items:
        return []
    lang, request = setting.lesson.lang, setting.request
    contexts = [context] * len(items)
    stats = CheckStats()
    try:
        reports = run_question_checks(items, contexts, lang, verifier=services.verifier,
                                      closed_book=request.closed_book, stats=stats,
                                      question_lang=request.question_lang)
    except LLMError as e:
        errors.append(f"check: verifier failed, its checks are missing ({e})")
        services.verifier = None
        reports = run_question_checks(items, contexts, lang, question_lang=request.question_lang)
    if services.verifier is not None:
        try:
            for report, result in zip(reports, check_leaks(services.verifier, items, context, stats),
                                      strict=True):
                report.checks = [c for c in report.checks if c.name != SCENARIO_LEAK] + [result]
        except LLMError as e:
            errors.append(f"check: verifier failed during scenario_leak ({e})")
            services.verifier = None
    try:
        recheck_duplicates(list(kept), reports, services.embedder)
    except LLMError as e:
        errors.append(f"check: embedder failed, duplicates compared by stem only ({e})")
        recheck_duplicates(list(kept), reports, None)
    return reports


def scenario_status(checks: Sequence[CheckResult], passed: int, total: int) -> ScenarioStatus:
    """
    @param checks the scenario's check results
    @param passed how many of its questions pass
    @param total how many questions it has
    @return OK when it passes every reject check and at least half of its questions pass
    """
    ok = not any(not c.passed and c.severity == REJECT for c in checks) and 2 * passed >= total
    return ScenarioStatus.OK if ok else ScenarioStatus.NEEDS_REVIEW


def _kept_elsewhere(library: Library, job_id: int, skip: set[int]) -> list[MCQItem]:
    """
    @param library the lesson library
    @param job_id a job
    @param skip item ids to leave out (the ones being checked)
    @return the job's other passing questions, in set order
    """
    return [item.item for item in library.items(job_id) if item.passed and item.id not in skip]


def _record(library: Library, kind: str, stored: StoredItem, report: ItemReport,
            after: StoredItem | None, setting: ScenarioSetting, run: dict[str, Any]) -> None:
    """
    Writes one question's outcome to the library's item_history.

    @param library the lesson library
    @param kind qgen.regenerate's RECHECK or REGENERATE
    @param stored the question before the run
    @param report its new verdicts
    @param after the question as stored after the run, or None if nothing was stored
    @param setting its scenario's setting
    @param run extra fields (call, round, seed, errors, seconds)
    """
    from qgen.regenerate import snapshot  # qgen.regenerate imports this module

    library.add_item_history(stored.id, kind, {
        "kind": kind, "item_id": stored.id, "job_id": stored.job_id,
        "lesson_id": setting.lesson.id, "chunk_id": stored.chunk_id,
        "scenario_id": setting.stored.id, "changed": after is not None, "passed": report.passed,
        "before": snapshot(stored), "after": None if after is None else snapshot(after),
        "checks": [asdict(check) for check in report.checks], **run,
    })


def recheck_scenario(
    library: Library,
    scenario_id: int,
    *,
    item_ids: Sequence[int] | None = None,
    verifier_client=None,
    embedder_client=None,
) -> ScenarioRun:
    """
    Checks a scenario again as it is shown now (after an edit), with its questions, and stores the
    verdicts and its status. With item_ids only those questions are checked (the scenario keeps
    its verdicts): one question was edited.

    A question edited again while the checks run keeps its old verdicts (noted in errors), as
    qgen.regenerate.recheck_item does; so does the scenario if its text changed meanwhile.

    @param library the lesson library
    @param scenario_id the scenario
    @param item_ids the questions to check, or None for the scenario and all of its questions
    @param verifier_client a ready verifier, or None to build one (none if the job had none)
    @param embedder_client a ready embedder, or None to build one (none if the job had none)
    @return what ran
    @throws ValueError if the scenario can't be checked (scenario_setting)
    """
    from qgen.regenerate import RECHECK, _services  # qgen.regenerate imports this module

    started = time.perf_counter()
    setting = scenario_setting(library, scenario_id)
    wanted = None if item_ids is None else set(item_ids)
    targets = [q for q in setting.questions if wanted is None or q.id in wanted]
    services = _services(setting.request, None, verifier_client, embedder_client,
                         with_generator=False)
    errors: list[str] = []
    stored_items: list[int] = []
    checks = None
    try:
        if wanted is None:
            checks = check_scenario(setting.stored.scenario, setting, services, errors)
        kept = _kept_elsewhere(library, setting.job.id, {q.id for q in targets})
        reports = check_questions([q.item for q in targets], setting.context(), setting, services,
                                  kept, errors)
    finally:
        services.close()

    for question, report in zip(targets, reports, strict=True):
        current = library.get_item(question.id)
        after = None
        if current is None or current.item != question.item:
            errors.append(f"question {question.id} was edited again while it was checked; its "
                          "new version is checked next")
        else:
            after = library.edit_item(question.id, question.item, checks=report.checks,
                                      passed=report.passed)
            stored_items.append(question.id)
        _record(library, RECHECK, question, report, after, setting,
                {"round": None, "seed": None, "call": None, "errors": errors})
    questions = [library.get_item(q.id) for q in setting.questions]
    passed = sum(bool(q and q.passed) for q in questions)
    current = library.get_scenario(scenario_id)
    changed = True
    scenario_checks = checks if checks is not None else [CheckResult(**c) for c in current.checks]
    status = scenario_status(scenario_checks, passed, len(setting.questions))
    if checks is not None and (current.scenario.text, current.scenario.title) != (
            setting.stored.scenario.text, setting.stored.scenario.title):
        errors.append("the scenario was edited again while it was checked; it is checked next")
        changed = False
    else:
        current = library.edit_scenario(scenario_id, checks=checks, status=status.value)
    return ScenarioRun(SCENARIO_RECHECK, scenario_id, setting.job.id, changed,
                       None if checks is None else not any(
                           not c.passed and c.severity == REJECT for c in checks),
                       len(targets), sum(r.passed for r in reports), current.scenario.status.value,
                       errors, time.perf_counter() - started, stored_items)


def _round(library: Library, item_id: int) -> int:
    """
    @param library the lesson library
    @param item_id a question
    @return the regeneration round its next regeneration takes (qgen.regenerate's table)
    """
    from qgen.regenerate import REGENERATE, REGENERATE_ROUND_BASE

    earlier = sum(entry.kind == REGENERATE for entry in library.item_history(item_id=item_id))
    return REGENERATE_ROUND_BASE + earlier


def regenerate_scenario_item(
    library: Library,
    item_id: int,
    *,
    seed: int | None = None,
    generator_client=None,
    verifier_client=None,
    embedder_client=None,
):
    """
    Writes one scenario question again on its scenario as shown, checks it, and stores it in the
    question's place.

    @param library the lesson library
    @param item_id the question (it has a scenario)
    @param seed the generator's sampling seed, or None for the round's seed
    @param generator_client a ready generator, or None to build one from the job's settings
    @param verifier_client a ready verifier, or None to build one (none if the job had none)
    @param embedder_client a ready embedder, or None to build one (none if the job had none)
    @return the run, a qgen.regenerate.ItemRun; changed is false when no usable question came back
    @throws ValueError if the question has no scenario or can't be regenerated
    """
    from qgen.regenerate import REGENERATE, ItemRun, _services, item_context, snapshot, stored_report

    started = time.perf_counter()
    context = item_context(library, item_id)
    stored = context.stored
    if stored.scenario_id is None:
        raise ValueError(f"item {item_id} has no scenario")
    setting = scenario_setting(library, stored.scenario_id)
    request, lang = setting.request, setting.lesson.lang
    round_no = _round(library, item_id)
    call_seed = seed if seed is not None else (request.seed + round_no * REPAIR_SEED_STRIDE
                                               + setting.chunks[0].index)
    avoid_stems = list(context.other_stems)
    report = stored_report(stored)
    feedback = repair_feedback(report, request.question_language(lang)) if report.failures else None
    if feedback is None:
        avoid_stems.append(stored.item.stem)
    services = _services(request, generator_client, verifier_client, embedder_client,
                         with_generator=True)
    errors: list[str] = []
    new_report = None
    try:
        call = generate_scenario_questions(
            services.generator, setting.chunks, written(setting.stored.scenario), [context.slot],
            lang, lesson_title=request.title, avoid_stems=avoid_stems, feedback=feedback,
            temperature=request.temperature, seed=call_seed, question_lang=request.question_lang)
        [(_, item, item_error)] = scenario_entries([call], setting.stored.scenario.id, request.seed,
                                                   round_no, request.question_language(lang))
        if item is None:
            errors.append(f"generate: no usable question ({item_error}); the stored one is unchanged")
        else:
            kept = _kept_elsewhere(library, setting.job.id, {item_id})
            [new_report] = check_questions([item], setting.context(), setting, services, kept,
                                           errors)
    finally:
        services.close()
    after = None
    before = library.get_item(item_id) or stored
    if new_report is not None:
        span = new_report.evidence_span
        after = library.replace_item(item_id, new_report.item, new_report.checks,
                                     new_report.passed,
                                     evidence_start=None if span is None else span.start,
                                     evidence_end=None if span is None else span.end)
    run = ItemRun(
        kind=REGENERATE, item_id=item_id, job_id=stored.job_id, lesson_id=setting.lesson.id,
        chunk_id=context.chunk.id, slot=context.slot.index, round=round_no, seed=call_seed,
        changed=after is not None, passed=None if new_report is None else new_report.passed,
        before=snapshot(before), after=None if after is None else snapshot(after),
        call=call_to_dict(call, round_no),
        checks=[] if new_report is None else [asdict(check) for check in new_report.checks],
        trace=[], errors=errors, seconds=time.perf_counter() - started,
    )
    library.add_item_history(item_id, REGENERATE, {**run.to_dict(),
                                                   "scenario_id": stored.scenario_id})
    _refresh_status(library, stored.scenario_id)
    return run


def _refresh_status(library: Library, scenario_id: int) -> None:
    """
    Sets a scenario's status from its stored checks and its questions as they are now.

    @param library the lesson library
    @param scenario_id the scenario
    """
    stored = library.get_scenario(scenario_id)
    if stored is None:
        return
    questions = [q for q in library.items(stored.job_id) if q.scenario_id == scenario_id]
    status = scenario_status([CheckResult(**c) for c in stored.checks],
                             sum(q.passed for q in questions), len(questions))
    library.edit_scenario(scenario_id, status=status.value)


def regenerate_scenario(
    library: Library,
    scenario_id: int,
    *,
    seed: int | None = None,
    generator_client=None,
    verifier_client=None,
    embedder_client=None,
) -> ScenarioRun:
    """
    Writes a scenario again (with feedback if it failed a check, avoiding the set's other
    scenarios), checks it, then writes its questions again on the new text (one call per question
    type and option count, the same slots), checks them, and stores both in place. A question
    that does not come back keeps its text and is checked against the new scenario.

    @param library the lesson library
    @param scenario_id the scenario
    @param seed the generator's sampling seed, or None for the round's seed
    @param generator_client a ready generator, or None to build one from the job's settings
    @param verifier_client a ready verifier, or None to build one (none if the job had none)
    @param embedder_client a ready embedder, or None to build one (none if the job had none)
    @return what ran; changed is false when no usable scenario came back (nothing is stored)
    @throws ValueError if the scenario can't be regenerated (scenario_setting, item_context)
    """
    from qgen.regenerate import RECHECK, REGENERATE, _services, item_context

    started = time.perf_counter()
    setting = scenario_setting(library, scenario_id)
    request, lang, shown = setting.request, setting.lesson.lang, setting.stored.scenario
    slots = {q.id: item_context(library, q.id).slot for q in setting.questions}
    round_no = max([_round(library, q.id) for q in setting.questions] or [_round(library, 0)])
    call_seed = seed if seed is not None else (request.seed + round_no * REPAIR_SEED_STRIDE
                                               + setting.chunks[0].index + SCENARIO_SEED_OFFSET)
    others = [(o.scenario.title, o.scenario.text) for o in library.scenarios(setting.job.id)
              if o.id != scenario_id]
    feedback = scenario_feedback([CheckResult(**c) for c in setting.stored.checks],
                                 request.question_language(lang), shown.source) or None
    services = _services(request, generator_client, verifier_client, embedder_client,
                         with_generator=True)
    errors: list[str] = []
    try:
        call = generate_scenario(services.generator, setting.chunks, lang, shown.source,
                                 lesson_title=request.title, avoid=others, feedback=feedback,
                                 temperature=request.temperature, seed=call_seed,
                                 question_lang=request.question_lang)
        if call.scenario is None:
            errors.append(f"scenario: no usable scenario ({call.error}); nothing was changed")
            return ScenarioRun(SCENARIO_REGENERATE, scenario_id, setting.job.id, False, None, 0, 0,
                               shown.status.value, errors, time.perf_counter() - started)
        new = Scenario(id=shown.id, position=shown.position, source=shown.source,
                       title=call.scenario.title, text=call.scenario.scenario,
                       concepts=list(call.scenario.concepts),
                       lesson_evidence=list(call.scenario.lesson_evidence),
                       chunk_indexes=list(shown.chunk_indexes))
        checks = check_scenario(new, setting, services, errors)
        groups: dict[Any, list[int]] = {}
        for question in setting.questions:
            groups.setdefault(slots[question.id].group, []).append(question.id)
        new_items: dict[int, MCQItem] = {}
        for k, ids in enumerate(groups.values()):
            questions_call = generate_scenario_questions(
                services.generator, setting.chunks, call.scenario, [slots[i] for i in ids], lang,
                lesson_title=request.title, temperature=request.temperature,
                seed=call_seed + k + 1, question_lang=request.question_lang)
            entries = scenario_entries([questions_call], shown.id, request.seed, round_no,
                                       request.question_language(lang))
            for item_id, (_, item, error) in zip(ids, entries, strict=True):
                if item is None:
                    errors.append(f"generate: no usable question for {item_id} ({error}); it is "
                                  "checked against the new scenario as it was")
                else:
                    new_items[item_id] = item
        items = [new_items.get(q.id, q.item) for q in setting.questions]
        kept = _kept_elsewhere(library, setting.job.id, {q.id for q in setting.questions})
        reports = check_questions(items, setting.context(new), setting, services, kept, errors)
    finally:
        services.close()
    passed = sum(r.passed for r in reports)
    status = scenario_status(checks, passed, len(reports))
    library.replace_scenario(scenario_id, replace_status(new, status), checks)
    for question, report in zip(setting.questions, reports, strict=True):
        if question.id in new_items:
            span = report.evidence_span
            after = library.replace_item(question.id, report.item, report.checks, report.passed,
                                         evidence_start=None if span is None else span.start,
                                         evidence_end=None if span is None else span.end)
            kind = REGENERATE
        else:
            after = library.edit_item(question.id, question.item, checks=report.checks,
                                      passed=report.passed)
            kind = RECHECK
        _record(library, kind, question, report, after, setting,
                {"round": round_no, "seed": call_seed, "call": None, "errors": errors})
    return ScenarioRun(SCENARIO_REGENERATE, scenario_id, setting.job.id, True,
                       not any(not c.passed and c.severity == REJECT for c in checks),
                       len(reports), passed, status.value, errors, time.perf_counter() - started,
                       [q.id for q in setting.questions])


def replace_status(scenario: Scenario, status: ScenarioStatus) -> Scenario:
    """
    @param scenario a scenario
    @param status its new status
    @return a copy with that status
    """
    return scenario.model_copy(update={"status": status})

