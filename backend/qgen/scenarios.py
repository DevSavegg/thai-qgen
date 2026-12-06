"""
Scenario sets end to end (docs/design/scenario-sets.md): plan, write and check each scenario, write and
check its questions, repair.

qgen.pipeline.run_job hands a request with question_style "scenario" to run_scenario_stages after
chunking (and topic retrieval). Stages, recorded in the trace like every other stage:

| trace name     | what runs                                                                  |
|----------------|----------------------------------------------------------------------------|
| plan           | qgen.planner.plan_scenarios: 1-2 chunks per scenario, then its question slots |
| scenario       | one scenario call per scenario, its checks (qgen.scenario_checks), and one regeneration with feedback of each scenario that failed |
| generate       | one questions call per scenario and question type (the scenario in the prompt) |
| check          | the per-question checks, scenario_leak per scenario, duplicates over the set |
| repair-N       | failed questions regenerated with feedback (repair_rounds), re-checked     |
| scenario-retry | a scenario none of whose regenerations were used yet, with fewer than half of its questions passing, is written again with its questions (once) |

Model order follows qgen.pipeline: within a stage every generator call runs before the verifier
calls and the embedding batch. A scenario that still fails its checks after its one
regeneration, or keeps fewer than half of its questions passing, is kept with status
"needs_review" (qgen.schema.ScenarioStatus); a scenario slot whose calls never gave a valid
scenario has no scenario and no questions.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import httpx
from pydantic import ValidationError

from qgen.checks import (
    DUPLICATE,
    REJECT,
    SCENARIO_LEAK,
    USES_SCENARIO,
    CheckResult,
    CheckStats,
    repair_feedback,
)
from qgen.generate import (
    DEFAULT_TEMPERATURE,
    MAX_TOKENS_BASE,
    MAX_TOKENS_PER_ITEM,
    GenerationCall,
    describe_validation_error,
    fail_call,
    parse_raw_items,
)
from qgen.llm import LLMClient, LLMError, LLMResult, Message
from qgen.pipeline import (
    REPAIR_SEED_STRIDE,
    Attempt,
    JobRequest,
    JobResult,
    Services,
    StageTrace,
    check_pass_counts,
    form_warns,
    generation_info,
    model_name,
    recheck_duplicates,
    refresh_duplicates,
    slot_rng,
)
from qgen.planner import ScenarioPlan, ScenarioSlot, Slot, plan_scenarios
from qgen.prompts import PROMPT_VERSION, WRITE_ORDERS, scenario_messages, scenario_question_messages
from qgen.scenario_checks import (
    SCENARIO_CHECK_ORDER,
    SCENARIO_GROUNDED,
    ScenarioContext,
    check_leaks,
    check_scenarios_distinct,
    run_question_checks,
    scenario_code_checks,
    scenario_feedback,
    verify_scenario_grounded,
)
from qgen.schema import (
    GeneratedScenario,
    MCQItem,
    QuestionType,
    Scenario,
    ScenarioSource,
    ScenarioStatus,
    scenario_item_model,
    scenario_questions_schema,
    scenario_schema,
    to_scenario_item,
)
from qgen.text import Chunk, has_body_text

SCENARIO_MAX_TOKENS = 1600
"""
Output cap of a scenario call. A Thai scenario at its 825-character limit is about 600 tokens
(qgen.text.CHARS_PER_TOKEN), its concepts and quotes up to 400 more; the cap only stops a loop.
"""

SCENARIO_SEED_STRIDE = 101
"""Seed offset between the scenarios of a set, so two scenario calls never sample alike."""

RETRY_ROUND = 1
"""ScenarioAttempt.round of the one regeneration of a scenario."""


@dataclass
class ScenarioCall:
    """
    One scenario-writing call.

    @param messages the exact messages sent
    @param result the raw reply, or None if the call failed
    @param scenario the validated scenario, or None
    @param error why there is no scenario (call failure, bad JSON, validation), or None
    """

    messages: list[Message]
    result: LLMResult | None = None
    scenario: GeneratedScenario | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """
        @return the call as JSON-ready values (messages, raw reply, tokens, timings, error)
        """
        result = self.result
        return {"error": self.error, "messages": list(self.messages),
                "reply": result.text if result else None, "model": result.model if result else None,
                "prompt_tokens": result.prompt_tokens if result else None,
                "completion_tokens": result.completion_tokens if result else None,
                "wall_s": result.wall_s if result else None,
                "timings": dict(result.timings) if result else {}}


@dataclass
class ScenarioAttempt:
    """
    One version of a scenario with everything written on it.

    @param round 0 for the first scenario, RETRY_ROUND for its one regeneration
    @param call the scenario call
    @param checks the scenario's check results (SCENARIO_CHECK_ORDER)
    @param best the best question attempt so far per slot index, on this scenario
    @param attempts every question attempt on this scenario
    @param calls every questions call on this scenario, with its question round
    """

    round: int
    call: ScenarioCall
    checks: list[CheckResult] = field(default_factory=list)
    best: dict[int, Attempt] = field(default_factory=dict)
    attempts: list[Attempt] = field(default_factory=list)
    calls: list[tuple[GenerationCall, int]] = field(default_factory=list)

    @property
    def scenario(self) -> GeneratedScenario | None:
        """
        @return the scenario as written, or None if the call gave none
        """
        return self.call.scenario

    @property
    def passed(self) -> bool:
        """
        @return true if there is a scenario and no reject check on it failed
        """
        return self.scenario is not None and not any(
            not c.passed and c.severity == REJECT for c in self.checks)

    @property
    def n_passed(self) -> int:
        """
        @return how many of its question slots have a passing question
        """
        return sum(attempt.passed for attempt in self.best.values())

    def good_enough(self, n_slots: int) -> bool:
        """
        @param n_slots the scenario's question slots
        @return true if the scenario passed and at least half of its questions pass
        """
        return self.passed and 2 * self.n_passed >= n_slots

    def rank(self) -> tuple[int, int, int]:
        """
        @return (has a scenario, scenario passed, questions passing); larger is better
        """
        return (int(self.scenario is not None), int(self.passed), self.n_passed)


@dataclass
class ScenarioReport:
    """
    One planned scenario of a set: every attempt at it and the one kept.

    @param slot the planned scenario
    @param chunks the lesson's chunks (for its chunk ids)
    @param attempts its attempts, in round order
    @param kept the kept attempt, or None if no call gave a valid scenario
    """

    slot: ScenarioSlot
    chunks: list[Chunk]
    attempts: list[ScenarioAttempt] = field(default_factory=list)
    kept: ScenarioAttempt | None = None

    @property
    def current(self) -> ScenarioAttempt | None:
        """
        @return the best attempt so far by rank (later attempts win ties), or None without any
        """
        best = None
        for attempt in self.attempts:
            if best is None or attempt.rank() >= best.rank():
                best = attempt
        return best

    @property
    def status(self) -> ScenarioStatus | None:
        """
        @return "ok" when the kept scenario passed with at least half of its questions passing,
                "needs_review" otherwise, None without a kept scenario
        """
        if self.kept is None or self.kept.scenario is None:
            return None
        ok = self.kept.good_enough(len(self.slot.questions))
        return ScenarioStatus.OK if ok else ScenarioStatus.NEEDS_REVIEW

    @property
    def scenario(self) -> Scenario | None:
        """
        @return the kept scenario as stored and shown, or None
        """
        if self.kept is None or self.kept.scenario is None:
            return None
        written = self.kept.scenario
        return Scenario(id=self.slot.id, position=self.slot.index, source=self.slot.source,
                        title=written.title, text=written.scenario, concepts=list(written.concepts),
                        lesson_evidence=list(written.lesson_evidence),
                        chunk_indexes=list(self.slot.chunk_indexes), status=self.status)

    def context(self, attempt: ScenarioAttempt | None = None) -> ScenarioContext | None:
        """
        @param attempt an attempt, or None for the current one
        @return what its questions are checked against, or None without a scenario
        """
        attempt = attempt or self.current
        if attempt is None or attempt.scenario is None:
            return None
        return ScenarioContext(self.slot.id, attempt.scenario.title, attempt.scenario.scenario,
                               tuple(self.chunks[i] for i in self.slot.chunk_indexes),
                               self.slot.chunk_indexes[0])

    def to_dict(self) -> dict[str, Any]:
        """
        @return the scenario as JSON-ready values: the stored scenario, its checks, the chunk ids,
                its question slots and every attempt with its call
        """
        scenario = self.scenario
        return {
            "id": self.slot.id,
            "position": self.slot.index,
            "source": self.slot.source.value,
            "example_cue": self.slot.example_cue,
            "chunk_ids": [self.chunks[i].id for i in self.slot.chunk_indexes],
            "status": None if self.status is None else self.status.value,
            "scenario": None if scenario is None else scenario.model_dump(mode="json"),
            "passed": bool(self.kept and self.kept.passed),
            "checks": [asdict(c) for c in self.kept.checks] if self.kept else [],
            "slots": [slot.index for slot in self.slot.questions],
            "questions_passed": self.kept.n_passed if self.kept else 0,
            "kept_round": self.kept.round if self.kept else None,
            "attempts": [{"round": a.round, "passed": a.passed, "questions_passed": a.n_passed,
                          "failures": [c.name for c in a.checks if not c.passed and c.severity == REJECT],
                          "call": a.call.to_dict()} for a in self.attempts],
        }


# ---------------------------------------------------------------------------------------------
# Calls


def _write_order(client: LLMClient, write_order: str | None) -> str:
    """
    @return the field order to describe: the given one, else the client's, else "sorted"
    """
    order = write_order or getattr(client, "write_order", None) or "sorted"
    return order if order in WRITE_ORDERS else "sorted"


def generate_scenario(
    client: LLMClient,
    chunks: Sequence[Chunk],
    lang: str,
    source: ScenarioSource | str = ScenarioSource.NEW,
    *,
    lesson_title: str | None = None,
    avoid: Sequence[tuple[str, str]] = (),
    feedback: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = None,
    write_order: str | None = None,
    question_lang: str | None = None,
) -> ScenarioCall:
    """
    Asks the generator for one scenario; nothing here raises because of the model or the server.

    @param client the generator
    @param chunks the scenario's excerpts, main chunk first
    @param lang "th" or "en"
    @param source "new" or "lesson"
    @param lesson_title the lesson's title
    @param avoid (title, text) of the set's other scenarios
    @param feedback what was wrong with the previous attempt
    @param temperature sampling temperature
    @param seed sampling seed, or None
    @param write_order the field order to describe, or None for the client's
    @param question_lang the language of the scenario and its questions, or None for lang
    @return the call record, with the scenario or the reason there is none
    @throws ValueError if lang, question_lang or source is unknown, chunks is empty, or a "lesson"
            scenario is asked for in another language
    """
    messages = scenario_messages(chunks, lang, ScenarioSource(source).value, lesson_title=lesson_title,
                                 avoid=avoid, feedback=feedback,
                                 write_order=_write_order(client, write_order),
                                 question_lang=question_lang)
    call = ScenarioCall(messages)
    try:
        call.result = client.chat(messages, schema=scenario_schema(), temperature=temperature,
                                  max_tokens=SCENARIO_MAX_TOKENS, seed=seed)
    except (LLMError, httpx.HTTPError) as e:
        call.error = f"call failed: {e}"
        return call
    except (KeyError, TypeError, ValueError) as e:
        call.error = f"call failed: unexpected server reply ({type(e).__name__}: {e})"
        return call
    try:
        call.scenario = GeneratedScenario.model_validate(json.loads(call.result.text))
    except (json.JSONDecodeError, TypeError) as e:
        call.error = f"unparseable JSON ({e}); reply starts {str(call.result.text)[:120]!r}"
    except ValidationError as e:
        call.error = describe_validation_error(e)
    return call


def generate_scenario_questions(
    client: LLMClient,
    chunks: Sequence[Chunk],
    scenario: GeneratedScenario,
    slots: Sequence[Slot],
    lang: str,
    *,
    lesson_title: str | None = None,
    avoid_stems: Sequence[str] = (),
    feedback: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = None,
    write_order: str | None = None,
    question_lang: str | None = None,
) -> GenerationCall:
    """
    Asks for one scenario's questions of one type and option count, validating each on its own
    (as qgen.generate.generate_for_chunk does for standalone questions).

    @param client the generator
    @param chunks the scenario's excerpts
    @param scenario the scenario
    @param slots the question slots of the call (one type and option count)
    @param lang "th" or "en"
    @param lesson_title the lesson's title
    @param avoid_stems stems already kept, for a repair
    @param feedback what was wrong with the previous attempt, for a repair
    @param temperature sampling temperature
    @param seed sampling seed, or None
    @param write_order the field order to describe, or None for the client's
    @param question_lang the language of the questions, or None for lang
    @return the call record; a model or server failure is recorded in it, never raised
    @throws ValueError if slots is empty or mixes types or option counts
    """
    slots = list(slots)
    if not slots or len({slot.group for slot in slots}) > 1:
        raise ValueError("one call needs slots of one question type and option count")
    messages = scenario_question_messages(chunks, scenario.title, scenario.scenario, slots, lang,
                                          lesson_title=lesson_title, avoid_stems=avoid_stems,
                                          feedback=feedback, write_order=_write_order(client, write_order),
                                          question_lang=question_lang)
    call = GenerationCall(chunk_index=slots[0].chunk_index, slots=slots, messages=messages)
    qtype, n_options = slots[0].group
    item_model = scenario_item_model(qtype, n_options)
    try:
        call.result = client.chat(
            messages, schema=scenario_questions_schema(len(slots), qtype, n_options,
                                                       with_form=any(s.form is not None for s in slots)),
            temperature=temperature, max_tokens=MAX_TOKENS_BASE + MAX_TOKENS_PER_ITEM * len(slots),
            seed=seed)
    except (LLMError, httpx.HTTPError) as e:
        return fail_call(call, f"call failed: {e}")
    except (KeyError, TypeError, ValueError) as e:
        return fail_call(call, f"call failed: unexpected server reply ({type(e).__name__}: {e})")
    raw_items, missing_reason = parse_raw_items(call.result.text)
    if raw_items is None:
        return fail_call(call, missing_reason)
    for position in range(len(slots)):
        if position >= len(raw_items):
            call.items.append(None)
            call.item_errors.append(missing_reason)
            continue
        try:
            call.items.append(item_model.model_validate(raw_items[position]))
            call.item_errors.append(None)
        except ValidationError as e:
            call.items.append(None)
            call.item_errors.append(describe_validation_error(e))
    return call


def scenario_entries(calls: Sequence[GenerationCall], scenario_id: str, seed: int, round_no: int,
                     lang: str) -> list[tuple[Slot, MCQItem | None, str | None]]:
    """
    Turns questions calls into stored items, one entry per slot, as qgen.pipeline.items_from_calls.

    @param calls the calls of one scenario
    @param scenario_id the scenario's id, stored in every item
    @param seed the job seed
    @param round_no the question round
    @param lang the lesson language
    @return (slot, item or None, why there is no item) per slot, in slot order
    """
    entries = []
    for call in calls:
        for slot, generated, error in zip(call.slots, call.items, call.item_errors, strict=True):
            if generated is None:
                entries.append((slot, None, error or call.error or "no item"))
                continue
            key_position = slot.key_position
            if key_position is not None and not 0 <= key_position < generated.n_options:
                key_position = None
            item = to_scenario_item(generated, slot_rng(seed, slot.index, round_no),
                                    scenario_id=scenario_id, key_position=key_position, lang=lang,
                                    form=slot.form)
            entries.append((slot, item, None))
    return sorted(entries, key=lambda entry: entry[0].index)


# ---------------------------------------------------------------------------------------------
# The job


@dataclass
class _Job:
    """
    The state of one scenario job, shared by its stages.

    @param request the job request
    @param lang the lesson language
    @param title the lesson title
    @param chunks the lesson's chunks
    @param services the model clients
    @param progress the progress callback
    @param errors job-level problems
    @param reports one ScenarioReport per planned scenario
    """

    request: JobRequest
    lang: str
    title: str | None
    chunks: list[Chunk]
    services: Services
    progress: Any
    errors: list[str]
    reports: list[ScenarioReport] = field(default_factory=list)

    @property
    def qlang(self) -> str:
        """
        @return the language the scenarios and questions are written in (the request's
                question_lang, else the lesson's)
        """
        return self.request.question_language(self.lang)

    def round_of(self, attempt: ScenarioAttempt, round_no: int) -> int:
        """
        @param attempt a scenario attempt
        @param round_no a question round on it (0 first, r for repair round r)
        @return the round its question attempts and calls are recorded with: round_no on the
                first scenario, after every round of the first one on the regenerated scenario
                (so JobResult's round-0 figures describe the first scenarios only)
        """
        return round_no + attempt.round * (self.request.repair_rounds + 1)

    def chunks_of(self, report: ScenarioReport) -> list[Chunk]:
        """
        @param report a scenario
        @return its chunks, main chunk first
        """
        return [self.chunks[i] for i in report.slot.chunk_indexes]


def run_scenario_stages(
    request: JobRequest,
    text: str,
    lang: str,
    title: str | None,
    chunks: list[Chunk],
    services: Services,
    progress,
    trace: list[StageTrace],
    errors: list[str],
    strategy: str = "spread",
    weights: Sequence[float] | None = None,
) -> JobResult:
    """
    Runs every stage of a scenario job after chunking (see the module docstring).

    @param request the job request (question_style "scenario")
    @param text the normalized lesson text
    @param lang the lesson language
    @param title the lesson title
    @param chunks the lesson's chunks
    @param services the model clients
    @param progress the progress callback
    @param trace where stage traces are appended
    @param errors where job-level problems are appended
    @param strategy "spread" or "top" (topic mode)
    @param weights the chunk weights of topic mode, or None
    @return the job result, with JobResult.scenarios set
    """
    started = time.perf_counter()
    askable = [i for i, chunk in enumerate(chunks) if has_body_text(chunk.text)] or list(range(len(chunks)))
    # A scenario copied from the lesson stays in the lesson's language, so a set in another
    # language writes new ones (the plan trace keeps the requested source).
    cross = request.question_language(lang) != lang
    source = ScenarioSource.NEW.value if cross else request.scenario_source
    plan = plan_scenarios([chunks[i] for i in askable], request.n_scenarios, request.per_scenario,
                          source=source, bloom_mix=request.bloom_mix,
                          difficulty_mix=request.difficulty_mix, strategy=strategy,
                          weights=None if weights is None else [weights[i] for i in askable],
                          seed=request.seed, types=request.types, n_options=request.n_options,
                          lang=lang, forms=request.forms)
    plan = _absolute(plan, askable)
    slots = plan.slots
    trace.append(StageTrace("plan", time.perf_counter() - started, {
        "question_style": "scenario", "strategy": strategy, "scenarios": len(plan.scenarios),
        "scenarios_requested": plan.requested, "per_scenario": plan.per_scenario,
        "source_requested": request.scenario_source if cross else plan.source_requested.value,
        "source": plan.source.value, "question_lang": request.question_language(lang),
        "capacity": plan.capacity, "note": plan.note, "slots": len(slots),
        "requested": plan.requested * plan.per_scenario,
        "scenario_chunks": {s.id: [chunks[i].id for i in s.chunk_indexes] for s in plan.scenarios},
        "example_cues": {s.id: s.example_cue for s in plan.scenarios if s.example_cue},
        "bloom": dict(Counter(slot.bloom.value for slot in slots)),
        "difficulty": dict(Counter(slot.difficulty.value for slot in slots)),
        "types": dict(Counter(slot.type.value for slot in slots)),
        "forms": dict(Counter(slot.form.value for slot in slots if slot.form is not None)),
    }))
    progress("plan", 1.0, f"{len(plan.scenarios)} scenarios, {len(slots)} questions")
    job = _Job(request, lang, title, chunks, services, progress, errors,
               [ScenarioReport(slot, chunks) for slot in plan.scenarios])

    started = time.perf_counter()
    scenario_calls, scenario_stats = [], CheckStats()
    _write_scenarios(job, job.reports, 0, scenario_calls, scenario_stats)
    first_checks = check_pass_counts_scenarios(job.reports)
    failing = [r for r in job.reports if r.current is not None and not r.current.passed
               or r.current is None]
    _write_scenarios(job, failing, RETRY_ROUND, scenario_calls, scenario_stats)
    trace.append(StageTrace("scenario", time.perf_counter() - started, {
        **_scenario_call_info(scenario_calls, services), "first_checks": first_checks,
        "checks": check_pass_counts_scenarios(job.reports), "regenerated": len(failing),
        "passed": sum(bool(r.current and r.current.passed) for r in job.reports),
        "stats": asdict(scenario_stats), "prompt_version": PROMPT_VERSION,
    }))

    started = time.perf_counter()
    targets = [(r, r.current) for r in job.reports if r.current is not None and r.current.scenario]
    calls = _write_questions(job, targets, 0)
    trace.append(StageTrace("generate", time.perf_counter() - started, {
        **generation_info(calls, model_name(services.generator)), "style": request.style,
        "temperature": request.temperature, "prompt_version": PROMPT_VERSION}))
    info = _check_round(job, targets, 0)
    trace.append(StageTrace("check", info.pop("seconds"), info))
    for round_no in range(1, request.repair_rounds + 1):
        started = time.perf_counter()
        info = _repair_round(job, targets, round_no)
        if info is None:
            break
        trace.append(StageTrace(f"repair-{round_no}", time.perf_counter() - started, info))

    started = time.perf_counter()
    retry = [r for r in job.reports if r.current is not None and r.current.scenario is not None
             and not any(a.round == RETRY_ROUND for a in r.attempts)
             and not r.current.good_enough(len(r.slot.questions))]
    if retry:
        trace.append(StageTrace("scenario-retry", 0.0, _retry(job, retry)))
        trace[-1].seconds = time.perf_counter() - started

    for report in job.reports:
        report.kept = report.current
    best = {}
    for report in job.reports:
        if report.kept is not None:
            best.update(report.kept.best)
    kept_slots = [slot for slot in slots if slot.index in best]
    if kept_slots:
        refresh_duplicates(best, kept_slots, services, errors,
                            earlier=request.avoid_items)
    for attempt in best.values():
        attempt.kept = True
        if attempt.report is not None:
            form_warns(attempt.report)
    all_attempts, all_calls, call_rounds = [], [], []
    for report in job.reports:
        for scenario_attempt in report.attempts:
            all_attempts += scenario_attempt.attempts
            for call, round_no in scenario_attempt.calls:
                all_calls.append(call)
                call_rounds.append(job.round_of(scenario_attempt, round_no))
    reports = [best[slot.index].report for slot in slots
               if slot.index in best and best[slot.index].report is not None]
    progress("done", 1.0, f"{sum(r.passed for r in reports)} of {len(slots)} questions passed in "
                          f"{sum(r.kept is not None for r in job.reports)} scenarios")
    return JobResult(lesson_id=request.lesson_id, lang=lang, chunks=chunks, slots=slots,
                     calls=all_calls, reports=reports, trace=trace, title=title, text=text,
                     attempts=all_attempts, call_rounds=call_rounds, errors=errors, request=request,
                     scenarios=job.reports)


def _absolute(plan: ScenarioPlan, askable: list[int]) -> ScenarioPlan:
    """
    @param plan a plan made on the askable chunks
    @param askable the askable chunks' positions in the lesson
    @return the same plan with every chunk index a lesson position
    """
    scenarios =[replace(s, chunk_indexes=tuple(askable[i] for i in s.chunk_indexes),
                         questions=tuple(replace(q, chunk_index=askable[q.chunk_index])
                                         for q in s.questions)) for s in plan.scenarios]
    return replace(plan, scenarios=scenarios)


def _write_scenarios(job: _Job, reports: list[ScenarioReport], round_no: int,
                     calls: list[ScenarioCall], stats: CheckStats,
                     notes: dict[int, str] | None = None) -> None:
    """
    Writes one scenario per report (generator first), then checks them all: code checks, the
    grounded verifier calls, the distinct check against the set's other current scenarios.

    @param job the job
    @param reports the scenarios to (re)write
    @param round_no 0, or RETRY_ROUND (with feedback from the previous attempt)
    @param calls where the calls are appended
    @param stats verifier stats
    @param notes per scenario index, one more feedback line (why its questions failed)
    """
    if not reports:
        return
    request = job.request
    new = []
    for done, report in enumerate(reports, 1):
        previous = report.current
        feedback = []
        if previous is not None:
            feedback.append(scenario_feedback(previous.checks, job.qlang, report.slot.source)
                            if previous.scenario is not None
                            else f"The previous attempt gave no usable scenario ({previous.call.error}).")
        if notes and report.slot.index in notes:
            feedback.append(notes[report.slot.index])
        avoid = [(r.current.scenario.title, r.current.scenario.scenario) for r in job.reports
                 if r is not report and r.current is not None and r.current.scenario is not None]
        call = generate_scenario(
            job.services.generator, job.chunks_of(report), job.lang, report.slot.source,
            lesson_title=job.title, avoid=avoid, feedback="\n".join(f for f in feedback if f) or None,
            temperature=request.temperature,
            seed=request.seed + report.slot.index * SCENARIO_SEED_STRIDE + round_no * REPAIR_SEED_STRIDE,
            question_lang=request.question_lang)
        calls.append(call)
        attempt = ScenarioAttempt(round_no, call)
        report.attempts.append(attempt)
        new.append((report, attempt))
        job.progress("scenario", 0.5 * done / len(reports), f"scenario {done}/{len(reports)}")
    for report, attempt in new:
        if attempt.scenario is not None:
            attempt.checks = scenario_code_checks(attempt.scenario, job.chunks_of(report), job.lang,
                                                  report.slot.source, job.qlang)
    if job.services.verifier is not None:
        try:
            for report, attempt in new:
                if attempt.scenario is not None:
                    attempt.checks.append(verify_scenario_grounded(
                        job.services.verifier, attempt.scenario, job.chunks_of(report), job.lang,
                        stats))
        except LLMError as e:
            job.errors.append(f"scenario: verifier failed, its checks are missing ({e})")
            job.services.verifier = None
    _distinct(job, new)
    job.progress("scenario", 1.0, f"{sum(a.passed for _, a in new)} of {len(new)} scenarios passed")


def _distinct(job: _Job, new: list[tuple[ScenarioReport, ScenarioAttempt]]) -> None:
    """
    Runs scenario_distinct for the new attempts against the set's other scenarios (the earlier
    reports' current scenarios count as earlier, so the first written keeps its place).

    @param job the job
    @param new the reports and their new attempts
    """
    fresh = {id(attempt) for _, attempt in new}
    texts, titles, owners = [], [], []
    for report in job.reports:
        attempt = next((a for r, a in new if r is report), None) or report.current
        if attempt is not None and attempt.scenario is not None:
            texts.append(attempt.scenario.scenario)
            titles.append(attempt.scenario.title)
            owners.append(attempt)
    if not texts:
        return
    try:
        results = check_scenarios_distinct(texts, job.services.embedder, titles=titles)
    except LLMError as e:
        job.errors.append(f"scenario: embedder failed, scenarios compared by text only ({e})")
        job.services.embedder, job.services.embedder_failed = None, True
        results = check_scenarios_distinct(texts, None, titles=titles)
    for attempt, result in zip(owners, results, strict=True):
        if id(attempt) in fresh:
            attempt.checks = [c for c in attempt.checks if c.name != result.name] + [result]


def _write_questions(job: _Job, targets: list[tuple[ScenarioReport, ScenarioAttempt]],
                     round_no: int, slots_of: dict[int, list[Slot]] | None = None,
                     feedback_of: dict[int, str] | None = None) -> list[GenerationCall]:
    """
    Writes questions on each target scenario: one call per question type and option count.

    @param job the job
    @param targets (report, scenario attempt) pairs to write on
    @param round_no the question round (0 first, r for repair round r)
    @param slots_of per scenario index, the slots to write (None: all of its slots)
    @param feedback_of per slot index, its repair feedback
    @return the calls, in target order (also recorded in each ScenarioAttempt)
    """
    request = job.request
    steered = round_no > 0
    calls = []
    total = len(targets)
    for done, (report, attempt) in enumerate(targets, 1):
        wanted = report.slot.questions if slots_of is None else slots_of.get(report.slot.index, [])
        groups: dict[tuple[int, int], list[Slot]] = {}
        types = list(QuestionType)
        for slot in wanted:
            groups.setdefault((types.index(slot.type), slot.n_options), []).append(slot)
        kept = [a.report.item.stem for a in attempt.best.values()
                if a.passed and a.slot_index not in {s.index for s in wanted}] if steered else []
        for key in sorted(groups):
            call_slots = groups[key]
            feedback = [feedback_of.get(s.index, "") for s in call_slots] if feedback_of else []
            if len(feedback) > 1:
                feedback = [f"Question {k}: {text}" for k, text in enumerate(feedback, 1)]
            call = generate_scenario_questions(
                job.services.generator, job.chunks_of(report), attempt.scenario, call_slots,
                job.lang, lesson_title=job.title, avoid_stems=kept,
                feedback="\n\n".join(f for f in feedback if f) or None,
                temperature=request.temperature,
                seed=(request.seed + job.round_of(attempt, round_no) * REPAIR_SEED_STRIDE
                      + report.slot.index * SCENARIO_SEED_STRIDE + key[0] * 13 + key[1]),
                question_lang=request.question_lang)
            attempt.calls.append((call, round_no))
            calls.append(call)
        job.progress("generate" if round_no == 0 else f"repair-{round_no}",
                     0.5 * done / max(total, 1), f"questions on scenario {done}/{total}")
    return calls


def _check_round(job: _Job, targets: list[tuple[ScenarioReport, ScenarioAttempt]],
                 round_no: int) -> dict[str, Any]:
    """
    Checks the questions written in round_no on the targets: per-question checks, scenario_leak
    per scenario (over its current questions), then duplicates against the set's kept passing
    questions; keeps the better attempt per slot.

    @param job the job
    @param targets the scenarios whose questions were just written
    @param round_no the question round
    @return the round's info: items, passes, check counts, verifier stats and seconds
    """
    started = time.perf_counter()
    request, services = job.request, job.services
    final = round_no >= request.repair_rounds
    batch: list[tuple[ScenarioReport, ScenarioAttempt, Slot, MCQItem | None, str | None]] = []
    for report, attempt in targets:
        calls = [call for call, r in attempt.calls if r == round_no]
        for slot, item, error in scenario_entries(calls, report.slot.id, request.seed,
                                                  job.round_of(attempt, round_no), job.qlang):
            batch.append((report, attempt, slot, item, error))
    with_items = [(r, a, s, i) for r, a, s, i, _ in batch if i is not None]
    items = [i for _, _, _, i in with_items]
    contexts = [r.context(a) for r, a, _, _ in with_items]
    stats = CheckStats()
    try:
        reports = run_question_checks(items, contexts, job.lang, verifier=services.verifier,
                                      closed_book=request.closed_book, stats=stats,
                                      final_attempt=final, question_lang=request.question_lang)
    except LLMError as e:
        job.errors.append(f"check: verifier failed, its checks are missing ({e})")
        services.verifier = None
        stats = CheckStats()
        reports = run_question_checks(items, contexts, job.lang, stats=stats, final_attempt=final,
                                      question_lang=request.question_lang)
    report_of = {id(item): report for item, report in zip(items, reports, strict=True)}
    new_attempts: list[tuple[ScenarioAttempt, Attempt]] = []
    for _, attempt, slot, item, error in batch:
        report = report_of.get(id(item)) if item is not None else None
        new_attempts.append((attempt, Attempt(slot.index, job.round_of(attempt, round_no), report, error)))
    if services.verifier is not None:
        try:
            for report, attempt in targets:
                candidates = dict(attempt.best)
                for owner, new in new_attempts:
                    if owner is attempt:
                        candidates[new.slot_index] = new
                judged = [candidates[s.index].report for s in report.slot.questions
                          if s.index in candidates and candidates[s.index].report is not None]
                for item_report, result in zip(judged, check_leaks(
                        services.verifier, [r.item for r in judged], report.context(attempt), stats),
                        strict=True):
                    item_report.checks = [c for c in item_report.checks if c.name != SCENARIO_LEAK] + [result]
        except LLMError as e:
            job.errors.append(f"check: verifier failed during scenario_leak ({e})")
            services.verifier = None
    # Kept: the passing questions of every scenario as it stands, where a scenario being written
    # counts as its target attempt (a regenerated scenario's old questions are another version).
    kept_items = []
    for report in job.reports:
        source = next((a for r, a in targets if r is report), None) or report.current
        if source is not None:
            kept_items += [a.report.item for _, a in sorted(source.best.items()) if a.passed]
    new_reports = [n.report for _, n in new_attempts if n.report is not None]
    try:
        recheck_duplicates(kept_items, new_reports, services.embedder,
                           earlier=job.request.avoid_items)
    except LLMError as e:
        job.errors.append(f"check: embedder failed, duplicates compared by stem only ({e})")
        services.embedder, services.embedder_failed = None, True
        recheck_duplicates(kept_items, new_reports, None, earlier=job.request.avoid_items)
    for attempt, new in new_attempts:
        attempt.attempts.append(new)
        old = attempt.best.get(new.slot_index)
        if old is None or new.replaces(old):
            attempt.best[new.slot_index] = new
    info = {
        "verifier": model_name(services.verifier), "embedder": model_name(services.embedder),
        "closed_book": request.closed_book and services.verifier is not None,
        "items_in": len(items), "items_passed": sum(r.passed for r in new_reports),
        "checks": check_pass_counts(new_reports), "stats": asdict(stats),
        "seconds": time.perf_counter() - started,
    }
    job.progress("check" if round_no == 0 else f"repair-{round_no}", 1.0,
                 f"{info['items_passed']} of {len(items)} questions passed")
    return info


def _repair_round(job: _Job, targets: list[tuple[ScenarioReport, ScenarioAttempt]],
                  round_no: int) -> dict[str, Any] | None:
    """
    Regenerates every failing question slot of the targets once, with feedback, and checks them.

    @param job the job
    @param targets the scenarios and attempts being written
    @param round_no the repair round, from 1
    @return the round's info, or None when nothing failed
    """
    slots_of: dict[int, list[Slot]] = {}
    feedback_of: dict[int, str] = {}
    for report, attempt in targets:
        failing = [s for s in report.slot.questions
                   if s.index not in attempt.best or not attempt.best[s.index].passed]
        if failing:
            slots_of[report.slot.index] = failing
        for slot in failing:
            best = attempt.best.get(slot.index)
            feedback_of[slot.index] = (
                repair_feedback(best.report, job.qlang) if best is not None and best.report is not None
                else f"The previous attempt gave no usable question "
                     f"({best.error if best else 'no item'}). Write one complete question with every "
                     "field filled in.")
    if not slots_of:
        return None
    started = time.perf_counter()
    active = [(r, a) for r, a in targets if r.slot.index in slots_of]
    calls = _write_questions(job, active, round_no, slots_of, feedback_of)
    generate_s = time.perf_counter() - started
    before = {id(a): a.n_passed for _, a in active}
    check = _check_round(job, active, round_no)
    return {"slots": sorted(s.index for slots in slots_of.values() for s in slots),
            "steered": True, "generate": generation_info(calls, model_name(job.services.generator)),
            "generate_s": generate_s, "check": {k: v for k, v in check.items() if k != "seconds"},
            "check_s": check["seconds"],
            "improved": sum(a.n_passed - before[id(a)] for _, a in active),
            "passing_after": sum(a.n_passed for _, a in targets)}


def _retry(job: _Job, reports: list[ScenarioReport]) -> dict[str, Any]:
    """
    Writes each weak scenario again with feedback, then its questions with their repair rounds;
    the better version (ScenarioAttempt.rank) is kept.

    @param job the job
    @param reports the scenarios to write again
    @return the stage info
    """
    calls: list[ScenarioCall] = []
    stats = CheckStats()
    notes = {r.slot.index: f"- Only {r.current.n_passed} of {len(r.slot.questions)} questions "
                           "written on the previous scenario passed their checks. Write a scenario "
                           "that gives each question something to work out with the lesson."
             for r in reports}
    _write_scenarios(job, reports, RETRY_ROUND, calls, stats, notes)
    targets = [(r, r.attempts[-1]) for r in reports if r.attempts[-1].scenario is not None]
    question_calls = _write_questions(job, targets, 0)
    _check_round(job, targets, 0)
    for round_no in range(1, job.request.repair_rounds + 1):
        if _repair_round(job, targets, round_no) is None:
            break
    kept_new = sum(r.current is r.attempts[-1] for r in reports)
    return {**_scenario_call_info(calls, job.services), "scenarios": [r.slot.id for r in reports],
            "questions": generation_info(question_calls, model_name(job.services.generator)),
            "kept_new": kept_new, "stats": asdict(stats)}


def _scenario_call_info(calls: Sequence[ScenarioCall], services: Services) -> dict[str, Any]:
    """
    @param calls scenario calls
    @param services the model clients
    @return model, calls, failed calls and their errors, token totals and wall seconds
    """
    results = [c.result for c in calls if c.result is not None]
    return {"model": results[0].model if results else model_name(services.generator),
            "calls": len(calls), "failed_calls": sum(c.scenario is None for c in calls),
            "call_errors": [c.error for c in calls if c.error],
            "prompt_tokens": sum(r.prompt_tokens or 0 for r in results),
            "completion_tokens": sum(r.completion_tokens or 0 for r in results),
            "wall_s": sum(r.wall_s for r in results)}


def check_pass_counts_scenarios(reports: Sequence[ScenarioReport]) -> dict[str, dict[str, int]]:
    """
    @param reports scenario reports
    @return {check: {"passed", "failed"}} over their current attempts, in SCENARIO_CHECK_ORDER
    """
    counts: dict[str, Counter] = {}
    for report in reports:
        attempt = report.current
        for check in attempt.checks if attempt is not None else []:
            counts.setdefault(check.name, Counter())["passed" if check.passed else "failed"] += 1
    return {name: {"passed": counts[name]["passed"], "failed": counts[name]["failed"]}
            for name in SCENARIO_CHECK_ORDER if name in counts}


def scenario_summary(result: JobResult) -> dict[str, Any]:
    """
    The scenario figures of a scenario job (docs/design/scenario-sets.md, "Metrics").

    @param result a scenario job's result
    @return requested, planned and kept scenarios, status counts, the share of kept scenarios that
            passed the grounded check (scenario_grounded with scenario_evidence) in their first
            and kept versions, questions passing per scenario, the uses_scenario and
            scenario_leak pass rates of the kept questions, their Bloom's mix, seconds per passed
            question, and the source used
    """
    reports = result.scenarios
    kept = [r for r in reports if r.kept is not None and r.kept.scenario is not None]
    plan = next((s.info for s in result.trace if s.name == "plan"), {})

    def grounded(attempt: ScenarioAttempt | None) -> bool:
        """
        @return true if the attempt's grounded and evidence checks both passed
        """
        if attempt is None or attempt.scenario is None:
            return False
        names = {c.name: c.passed for c in attempt.checks}
        return names.get(SCENARIO_GROUNDED, True) and names.get("scenario_evidence", False)

    def rate(name: str) -> float | None:
        """
        @return the share of kept questions that passed the check, None when it never ran
        """
        judged = [r.check(name) for r in result.reports if r.check(name) is not None]
        return sum(c.passed for c in judged) / len(judged) if judged else None

    passed = [r for r in result.reports if r.passed]
    first = [r.attempts[0] if r.attempts else None for r in reports]
    return {
        "scenarios_requested": plan.get("scenarios_requested"),
        "scenarios_planned": len(reports),
        "scenarios_kept": len(kept),
        "status": dict(Counter(r.status.value for r in kept)),
        "source": plan.get("source"),
        "source_requested": plan.get("source_requested"),
        "grounded_first_share": sum(grounded(a) for a in first) / len(first) if first else None,
        "grounded_share": sum(grounded(r.kept) for r in kept) / len(kept) if kept else None,
        "questions_passed_per_scenario": (sum(r.kept.n_passed for r in kept) / len(kept)
                                          if kept else None),
        "uses_scenario_pass_rate": rate(USES_SCENARIO),
        "scenario_leak_pass_rate": rate(SCENARIO_LEAK),
        "duplicate_pass_rate": rate(DUPLICATE),
        "bloom_passed": dict(Counter(r.item.bloom.value for r in passed)),
        "seconds_per_passed_question": result.seconds / len(passed) if passed else None,
        "regenerated": sum(len(r.attempts) > 1 for r in reports),
    }
