"""
How it works, as data: what every stage of a job produced and how long it took, and where to
tune when an item fails a check (GET /api/jobs/{id}/inspector); and the pipeline's stages with
their tuning hints (GET /api/how-it-works).

It is docs/architecture.md's pipeline table made live. Each stage of the job's trace is mapped to
its docs/architecture.md row (TRACE_STAGES, PLAN_STAGES: what measures it, what to tune when it
is wrong or slow), and each check to the stage and the knob to change when it fails
(WHERE_TO_TUNE). inspector_json gives, in order:

- the summary: settings, item counts, length-cue rates and every error;
- the stages: one row per stage with its seconds, its share of the job and where its bar starts,
  tokens in and out, tokens/s, load, prompt and generate seconds, what it produced
  (qgen.describe.describe_stage) and the speed knob (a topic job: also one group per lesson job);
- the checks: pass counts per check in the first round, at the end of the job and now (after
  edits and regenerations), the key of its tuning hint when it failed, and the items failing one
  now;
- retrieval (topic jobs): every hit's fused score split into its BM25 and dense parts, with each
  retriever's rank and score, and the questions planned on it;
- per lesson job: the plan (slots per chunk, Bloom's and difficulty mix against the request),
  every generation call (prompt messages and raw reply) and every attempt across repair rounds;
- the item history: each regeneration and re-check, with its call and checks.

Tuning knobs: PREVIEW_CHARS, STEM_CLIP.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from qgen.checks import (
    ANSWERABLE,
    BANNED_OPTION,
    CHECK_ORDER,
    DUPLICATE,
    EVIDENCE,
    EVIDENCE_LENGTH,
    FORM,
    LANGUAGE,
    LENGTH_CUE,
    NEEDS_LESSON,
    SINGLE_ANSWER,
    SCENARIO_LEAK,
    STANDALONE,
    STEM_ECHO,
    USES_SCENARIO,
    WARN,
)
from qgen.describe import describe_stage
from qgen.library import DONE, FAILED, ItemHistory
from qgen.pipeline import StageTrace
from qgen.planner import DEFAULT_BLOOM_MIX, DEFAULT_DIFFICULTY_MIX

from qgen_api.jobview import ItemView, JobView
from qgen_api.presets import setup_label


PREVIEW_CHARS = 160
"""How much of a retrieved chunk the retrieval table shows."""

STEM_CLIP = 120
"""How much of a failing item's stem the checks list shows."""


@dataclass(frozen=True)
class PlanStage:
    """
    One row of docs/architecture.md's pipeline table ("The pipeline, as an engineer sees it").

    @param number the row number
    @param name the stage
    @param measured_by the stage's metric
    @param if_wrong what to tune when its output is wrong
    @param if_slow what to tune when it is slow
    """

    number: int
    name: str
    measured_by: str
    if_wrong: str
    if_slow: str


PLAN_STAGES: dict[int, PlanStage] = {
    1: PlanStage(1, "Extract", "% pages with usable text", "Thai text-layer repairs, OCR page rule, OCR model",
                 "cache by file hash"),
    2: PlanStage(2, "Normalize + segment", "spot checks; tokens per character",
                 "normalizer rules, newmm dictionary, sentence splitter", "-"),
    3: PlanStage(3, "Chunk", "size distribution; % chunks that cut a sentence",
                 "chunk size, overlap, heading-aware splits",
                 "fewer, larger chunks (qgen.pipeline.CHUNK_MAX_TOKENS)"),
    4: PlanStage(4, "Embed + index", "recall@k of the embedder on labelled pairs",
                 "embedding model",
                 "smaller embedder, batching (qgen.embed.DEFAULT_BATCH_SIZE), cache by hash"),
    5: PlanStage(5, "Retrieve", "recall@k / MRR on labelled queries",
                 "BM25 vs dense vs hybrid (RRF), k", "cached vectors, smaller k"),
    6: PlanStage(6, "Plan", "chunk coverage; Bloom's mix vs requested", "allocation weights", "-"),
    7: PlanStage(7, "Generate", "schema pass rate; tokens/s",
                 "prompt, temperature, model, fine-tune",
                 "quantization, shorter prompt (style short), fine-tune"),
    8: PlanStage(8, "Check + repair", "pass rate per check; verifier agreement with human labels",
                 "verifier model, thresholds, repair prompt",
                 "group calls by model (fewer model swaps); no closed-book check halves the "
                 "verifier calls"),
    9: PlanStage(9, "Ground", "% items with a located sentence", "match threshold, embedder",
                 "precomputed sentence vectors"),
}
"""docs/architecture.md's pipeline table, row by row, as the inspector shows it."""

TRACE_STAGES = {"extract": 1, "normalize": 2, "chunk": 3, "retrieve": 5, "plan": 6,
                "generate": 7, "check": 8, "merge": 8}
"""
Trace stage name -> docs/architecture.md row. "repair-N" is row 8 too (it regenerates and checks again); a
topic job's "lesson <id>" stage is a whole lesson job, with its own stage table. The embedding of
chunks the index lacks (row 4) runs inside "retrieve" and shows in its timings ("index").
"""


@dataclass(frozen=True)
class TuneHint:
    """
    Where to look when a check fails.

    @param stages the docs/architecture.md rows to look at, the most likely first
    @param cause what a failure usually means
    @param knobs the module constants to change (qualified names; tests check they exist)
    @param levers other things to change: models, settings, the plan
    """

    stages: tuple[int, ...]
    cause: str
    knobs: tuple[str, ...]
    levers: tuple[str, ...] = ()


NO_ITEM = "no_item"
"""WHERE_TO_TUNE key for an attempt that gave no usable item (a failed call, a schema error)."""

VERIFIER_UNUSABLE = "verifier_unusable"
"""WHERE_TO_TUNE key for a verifier check that failed because the reply was unusable."""

WHERE_TO_TUNE: dict[str, TuneHint] = {
    EVIDENCE: TuneHint(
        (7, 9), "The model did not copy its evidence from the excerpt word for word, or the match "
        "threshold is too strict for this text.",
        ("qgen.prompts.FIELD_GUIDE", "qgen.prompts.FULL_SYSTEM_PROMPT",
         "qgen.ground.EVIDENCE_MIN_SCORE"),
        ("generator model or the fine-tune", "a lower temperature copies more literally")),
    EVIDENCE_LENGTH: TuneHint(
        (7, 9), "The evidence cites more of the lesson than one question needs (a warning).",
        ("qgen.prompts.FIELD_GUIDE", "qgen.ground.EVIDENCE_MAX_CHARS")),
    LANGUAGE: TuneHint(
        (7,), "The item is not in the lesson's language, or mixes in another script.",
        ("qgen.prompts.FULL_SYSTEM_PROMPT", "qgen.checks.LANGUAGE_MIN_THAI_SHARE",
         "qgen.checks.LANGUAGE_TERM_MAX_WORDS"),
        ("generator model: Typhoon has Thai pretraining, Qwen3 does not",)),
    BANNED_OPTION: TuneHint(
        (7,), "A catch-all option (\"all of the above\"), a list of option labels, or two "
        "options that are the same answer.",
        ("qgen.prompts.FULL_SYSTEM_PROMPT", "qgen.checks.BANNED_OPTION_EXAMPLES",
         "qgen.checks.REPAIR_INSTRUCTIONS")),
    LENGTH_CUE: TuneHint(
        (7,), "The key stands out by its length, so a test-wise student can guess it.",
        ("qgen.prompts.FULL_SYSTEM_PROMPT", "qgen.prompts.FIELD_GUIDE",
         "qgen.checks.LENGTH_CUE_RATIO", "qgen.checks.LENGTH_CUE_MIN_DIFF")),
    STEM_ECHO: TuneHint(
        (7,), "Only the key repeats the question's words, which gives it away.",
        ("qgen.prompts.FULL_SYSTEM_PROMPT", "qgen.checks.STEM_ECHO_MIN_SHARED",
         "qgen.checks.STEM_ECHO_MIN_WORD_CHARS")),
    ANSWERABLE: TuneHint(
        (7, 8), "The verifier read the excerpt and picked another option: the key is wrong or "
        "not supported by the excerpt, or the verifier misread it (check its reasoning in the "
        "detail).",
        ("qgen.prompts.FULL_SYSTEM_PROMPT", "qgen.checks.VERIFIER_SYSTEM_PROMPT",
         "qgen.checks.VERIFIER_TEMPERATURE"),
        ("generator model or the fine-tune", "verifier model (a family other than the generator's)")),
    SINGLE_ANSWER: TuneHint(
        (8, 7), "The verifier judged a distractor correct too: two right answers, or a verifier "
        "that is too lenient.",
        ("qgen.checks.VERIFIER_SYSTEM_PROMPT", "qgen.prompts.FULL_SYSTEM_PROMPT"),
        ("verifier model", "generator model or the fine-tune")),
    NEEDS_LESSON: TuneHint(
        (7, 6), "The verifier answered confidently without the lesson: general knowledge is "
        "enough (a warning and a metric, not a reject).",
        ("qgen.prompts.BLOOM_HINTS", "qgen.planner.DEFAULT_BLOOM_MIX",
         "qgen.checks.CLOSED_BOOK_CONFIDENT"),
        ("ask about details only this lesson has: higher Bloom's levels, topic mode on specific "
         "chunks",)),
    FORM: TuneHint(
        (7, 6), "The stem is not asked the way the plan said (a Why question came back as What, "
        "say). It rejects while a repair round is left and only warns on the last attempt, so a "
        "good question is never dropped for its form alone.",
        ("qgen.forms.TARGET_SHARES", "qgen.forms.BLOOM_FORMS", "qgen.forms.EN_CUES",
         "qgen.forms.TH_CUES", "qgen.forms.SHALLOW_CAP"),
        ("generator model or the fine-tune (the v1 fine-tune copies SciQ's What habit)",
         "turn question forms off in the composer's More settings")),
    STANDALONE: TuneHint(
        (7, 8), "The verifier found the question only makes sense with the slide or lesson in "
        "front of the student (\"in the example above\", \"according to the table\"), or it asks "
        "about an incidental detail of a worked example.",
        ("qgen.checks.STANDALONE_VERIFIER_STEPS", "qgen.checks.CLOSED_BOOK_SYSTEM_PROMPT",
         "qgen.prompts.FULL_SYSTEM_PROMPT"),
        ("generator model or the fine-tune", "verifier model",
         "it runs in the closed-book call: no closed-book check, no stand-alone check")),
    USES_SCENARIO: TuneHint(
        (7, 8), "The verifier answered the question from the lesson alone, without the "
        "scenario: it belongs in a standalone set, or it does not use the case it sits under.",
        ("qgen.scenario_checks.USES_SCENARIO_PROMPT", "qgen.scenario_checks.USES_SCENARIO_CONFIDENT",
         "qgen.prompts.FULL_SYSTEM_PROMPT"),
        ("generator model", "verifier model", "more questions per scenario make some lean on "
         "the lesson")),
    SCENARIO_LEAK: TuneHint(
        (7, 8), "The scenario states the answer outright: the verifier quoted a sentence of it "
        "that holds most of the key's content words.",
        ("qgen.scenario_checks.LEAK_PROMPT", "qgen.scenario_checks.LEAK_MIN_ANSWER_SHARE"),
        ("generator model", "regenerate the scenario")),
    DUPLICATE: TuneHint(
        (6, 8, 4), "The item asks what another item of the set already asks.",
        ("qgen.planner.DEFAULT_MAX_PER_CHUNK", "qgen.pipeline.TOPIC_MIN_CHUNKS",
         "qgen.checks.DUPLICATE_THRESHOLD", "qgen.checks.DUPLICATE_KEY_THRESHOLD"),
        ("fewer items per chunk", "embedding model (bge-m3 or qwen3-embedding)")),
    NO_ITEM: TuneHint(
        (7,), "The model gave no usable item: the call failed (server down, timeout), the reply "
        "was not JSON, or an item broke the schema (see the call's error and raw reply).",
        ("qgen.generate.MAX_TOKENS_PER_ITEM", "qgen.generate.DEFAULT_TEMPERATURE",
         "qgen.prompts.FULL_SYSTEM_PROMPT"),
        ("generator model or the fine-tune", "is Ollama running? (qgen.pipeline.DEFAULT_OLLAMA_URL)")),
    VERIFIER_UNUSABLE: TuneHint(
        (8,), "The verifier's reply was cut off or malformed, so the check could not judge the "
        "item.",
        ("qgen.checks.VERIFIER_MAX_TOKENS", "qgen.checks.VERIFIER_REASONING_MAX_CHARS",
         "qgen.checks.VERIFIER_SYSTEM_PROMPT"),
        ("verifier model",)),
}
"""
Where to tune when an item fails a check: check name -> the docs/architecture.md rows, what the failure
usually means and the knobs to change (module constants; each has a docstring with the measurement
behind its value). NO_ITEM and VERIFIER_UNUSABLE cover failures that are not a check's verdict.
"""

WARN_CHECKS = frozenset({EVIDENCE_LENGTH, NEEDS_LESSON})
"""Checks that warn instead of rejecting (qgen.checks)."""


# --- data helpers ------------------------------------------------------------------------

def plan_row(stage_name: str) -> int | None:
    """
    @param stage_name a trace stage name
    @return its docs/architecture.md row (TRACE_STAGES; "repair-N" is 8), or None for a lesson job's stage
    """
    if stage_name.startswith("repair"):
        return 8
    return TRACE_STAGES.get(stage_name)


def _describe(stage: Mapping[str, Any]) -> str:
    """
    @param stage a StageTrace dict
    @return the CLI's one-line summary of it (qgen.describe.describe_stage), or "" if the info lacks a
            field the CLI expects (a result from an older version)
    """
    try:
        return describe_stage(StageTrace(stage.get("name", ""), stage.get("seconds") or 0.0,
                                         dict(stage.get("info") or {})))
    except (KeyError, TypeError, IndexError, ValueError):
        return ""


def _add_counts(total: dict[str, dict[str, int]], counts: Mapping[str, Mapping[str, int]]) -> None:
    """
    @param total check name -> {"passed", "failed"}, added to in place
    @param counts more counts of the same shape
    """
    for name, pair in (counts or {}).items():
        entry = total.setdefault(name, {"passed": 0, "failed": 0})
        entry["passed"] += pair.get("passed", 0)
        entry["failed"] += pair.get("failed", 0)


def check_counts(view: JobView, lessons: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, int]]]:
    """
    @param view the job
    @param lessons the lesson jobs' results
    @return {"first": ..., "final": ..., "now": ...}: check name -> {"passed", "failed"} for the
            first round, the job's end (a topic job: the merged set, with cross-lesson
            duplicates) and the stored items now (not deleted; after edits and regenerations)
    """
    first: dict[str, dict[str, int]] = {}
    for lesson in lessons:
        _add_counts(first, (lesson.get("summary") or {}).get("first_round_checks") or {})
    final: dict[str, dict[str, int]] = {}
    _add_counts(final, ((view.job.result or {}).get("summary") or {}).get("checks") or {})
    now: dict[str, dict[str, int]] = {}
    for item in view.items:
        for check in item.stored.checks:
            entry = now.setdefault(check["name"], {"passed": 0, "failed": 0})
            entry["passed" if check["passed"] else "failed"] += 1
    return {"first": first, "final": final, "now": now}


def _hint_key(check: Mapping[str, Any]) -> str:
    """
    @param check a failed check (dict)
    @return its WHERE_TO_TUNE key: VERIFIER_UNUSABLE for an unusable verifier reply, else its name
    """
    if str(check.get("detail", "")).startswith("Verifier reply unusable"):
        return VERIFIER_UNUSABLE
    return check["name"]


def pretty_reply(reply: str | None) -> str:
    """
    @param reply a model's raw reply, or None
    @return it indented if it is JSON, else as it came; "(no reply)" for None
    """
    if reply is None:
        return "(no reply)"
    try:
        return json.dumps(json.loads(reply), ensure_ascii=False, indent=1)
    except ValueError:
        return reply


def _clip(text: str, limit: int) -> str:
    """
    @param text any text
    @param limit most characters to keep
    @return the text on one line, cut with an ellipsis past limit
    """
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit - 1].rstrip() + "…"


def knob_names() -> Iterable[str]:
    """
    @return every module constant WHERE_TO_TUNE names (for the test that they all exist)
    """
    for hint in WHERE_TO_TUNE.values():
        yield from hint.knobs


# --- How it works -----------------------------------------------------------------------------


def how_it_works_json() -> dict[str, Any]:
    """
    @return the contract's HowItWorks: the pipeline's stages (PLAN_STAGES), the trace stage names'
            rows (TRACE_STAGES) and where to tune each check (WHERE_TO_TUNE; levers joined with
            "; ")
    """
    return {
        "plan_stages": [{"number": stage.number, "name": stage.name,
                         "measured_by": stage.measured_by, "if_wrong": stage.if_wrong,
                         "if_slow": stage.if_slow} for stage in PLAN_STAGES.values()],
        "trace_stages": dict(TRACE_STAGES),
        "where_to_tune": {name: {"stages": list(hint.stages), "cause": hint.cause,
                                 "knobs": list(hint.knobs),
                                 "levers": "; ".join(hint.levers) if hint.levers else None}
                          for name, hint in WHERE_TO_TUNE.items()},
    }


# --- stages -----------------------------------------------------------------------------------


def _timing(load_s: Any = None, prompt_s: Any = None, generate_s: Any = None,
            total_s: Any = None) -> dict[str, float | None]:
    """
    @return the contract's StageTiming
    """
    return {"load_s": load_s, "prompt_s": prompt_s, "generate_s": generate_s, "total_s": total_s}


def stage_numbers(stage: Mapping[str, Any]) -> dict[str, Any]:
    """
    @param stage one trace stage
    @return its tokens_in, tokens_out, speed (output tokens/s) and timing: the generator's for
            generate and repair stages, the verifier's for check stages; None where the stage
            ran no model
    """
    info = stage.get("info") or {}
    name = stage.get("name", "")
    if name == "generate" or name.startswith("repair"):
        gen = (info.get("generate") if name.startswith("repair") else info) or {}
        return {"tokens_in": gen.get("prompt_tokens"), "tokens_out": gen.get("completion_tokens"),
                "speed": gen.get("tokens_per_s"),
                "timing": _timing(gen.get("load_s"), gen.get("prompt_s"),
                                  gen.get("generate_s"))}
    if name == "check":
        stats = info.get("stats") or {}
        if stats.get("verifier_calls"):
            generate_s = stats.get("verifier_generate_s") or 0.0
            out_tokens = stats.get("verifier_completion_tokens") or 0
            return {"tokens_in": stats.get("verifier_prompt_tokens"), "tokens_out": out_tokens,
                    "speed": round(out_tokens / generate_s, 1) if generate_s else None,
                    "timing": _timing(stats.get("verifier_load_s"), None, generate_s)}
    return {"tokens_in": None, "tokens_out": None, "speed": None, "timing": _timing()}


def stage_rows(trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    @param trace a job's (or a lesson job's, or a history entry's) stages, in order
    @return the contract's StageRow per stage: its docs/architecture.md row, seconds, share of
            the job's time, where its bar starts, tokens, speed, timing, what it produced and the
            speed knob
    """
    total = sum(stage.get("seconds") or 0.0 for stage in trace)
    rows, start = [], 0.0
    for stage in trace:
        name, spent = stage.get("name", ""), stage.get("seconds") or 0.0
        number = plan_row(name)
        plan = PLAN_STAGES.get(number) if number else None
        rows.append({"name": name, "plan_row": number, "seconds": spent,
                     "share": spent / total if total else 0.0,
                     "offset": start / total if total else 0.0,
                     **stage_numbers(stage), "describe": _describe(stage),
                     "if_slow": None if plan is None else plan.if_slow})
        start += spent
    return rows


def stage_group(lesson_id: str | None, trace: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """
    @param lesson_id the lesson job's lesson, or None for the job's own trace
    @param trace its stages
    @return the contract's StageGroup
    """
    return {"lesson_id": lesson_id, "total_s": sum(stage.get("seconds") or 0.0 for stage in trace),
            "rows": stage_rows(trace)}


# --- summary and checks -----------------------------------------------------------------------


def summary_json(view: JobView, lessons: list[dict[str, Any]]) -> dict[str, Any]:
    """
    @param view the job
    @param lessons its lesson jobs' results
    @return the contract's InspectorSummary: settings, counts, length-cue rates, time
    """
    job, result = view.job, view.job.result or {}
    request = job.request
    summary = result.get("summary") or {}
    first = lessons[0] if lessons else {}
    first_round = (summary.get("n_passed_first_round") if job.kind == "lesson" else sum(
        (lesson.get("summary") or {}).get("n_passed_first_round") or 0 for lesson in lessons))
    unverified = summary.get("n_unverified") or sum(
        (lesson.get("summary") or {}).get("n_unverified") or 0 for lesson in lessons)
    counts = view.counts()
    return {
        "kind": job.kind, "status": job.status, "created_at": job.created_at,
        "started_at": job.started_at, "finished_at": job.finished_at,
        "setup": setup_label(request), "embedder": request.get("embedder") or None,
        "seed": int(request.get("seed", 0) or 0),
        "repair_rounds": int(request.get("repair_rounds", 1) or 0),
        "closed_book": bool(request.get("closed_book", True)),
        "prompt_version": first.get("prompt_version"),
        "verifier_prompt_version": first.get("verifier_prompt_version"),
        "n_requested": summary.get("n_requested"), "n_planned": summary.get("n_planned"),
        "n_with_item": summary.get("n_with_item"), "n_passed": summary.get("n_passed"),
        "n_passed_first_round": first_round if summary else None,
        "now_passed": counts["passed"], "now_all": counts["all"],
        "key_longest_share": summary.get("key_longest_share"),
        "key_shortest_share": summary.get("key_shortest_share"),
        "seconds": result.get("seconds"),
        "n_unverified": (unverified or 0) if summary else None,
    }


def _severity(name: str) -> str:
    """
    @param name a check
    @return how it counts: "reject", "warn", or for the form check "reject, warn on the last try"
    """
    if name == FORM:
        return "reject, warn on the last try"
    return "warn" if name in WARN_CHECKS else "reject"


def checks_json(view: JobView, lessons: list[dict[str, Any]]) -> dict[str, Any]:
    """
    @param view the job
    @param lessons its lesson jobs' results
    @return the contract's Inspector.checks: pass counts per check (first round, end of job,
            now) with the hint key of every check that failed, the attempts that gave no item,
            the unusable verifier replies, and the items failing a check now
    """
    counts = check_counts(view, lessons)
    names = [name for name in CHECK_ORDER if any(name in counts[column] for column in counts)]
    names += sorted({name for column in counts.values() for name in column} - set(CHECK_ORDER))
    rows = []
    for name in names:
        failed = any((counts[column].get(name) or {}).get("failed") for column in counts)
        rows.append({"name": name, "severity": _severity(name),
                     **{column: counts[column].get(name) for column in ("first", "final", "now")},
                     "hint_key": name if failed and name in WHERE_TO_TUNE else None})
    no_item = sum(1 for lesson in lessons for attempt in lesson.get("attempts") or []
                  if attempt.get("error") and attempt.get("stem") is None)
    unusable = sum(1 for item in view.items for check in item.stored.checks
                   if not check["passed"] and str(check.get("detail", "")).startswith(
                       "Verifier reply unusable"))
    failing = [_failing_item(item) for item in view.items if item.failures or item.warnings]
    return {"rows": rows, "no_item": no_item, "verifier_unusable": unusable,
            "failing_items": failing}


def _failing_item(item: ItemView) -> dict[str, Any]:
    """
    @param item a question failing a check now
    @return the contract's FailingItem
    """
    return {"item_id": item.stored.id, "number": item.number, "chunk_id": item.chunk_id,
            "stem": _clip(item.stored.item.stem, STEM_CLIP),
            "failed": [{"name": check["name"],
                        "severity": "warn" if check["severity"] == WARN else "reject",
                        "detail": check.get("detail"), "hint_key": _hint_key(check)}
                       for check in [*item.failures, *item.warnings]]}


# --- retrieval --------------------------------------------------------------------------------


def retrieval_json(result: Mapping[str, Any], lessons: list[dict[str, Any]]) -> dict[str, Any]:
    """
    @param result a topic job's result
    @param lessons its lesson jobs' results
    @return the contract's Retrieval: the search settings and timings, then every hit with its
            fused score, the BM25 and dense parts of it (hybrid search) and each retriever's rank
            and score, and the questions planned on it
    """
    search = result.get("retrieve") or {}
    mode = search.get("mode_used") or search.get("mode")
    rrf_k = search.get("rrf_k", 1)
    planned: Counter[str] = Counter()
    for lesson in lessons:
        for stage in lesson.get("trace") or []:
            if stage.get("name") == "plan":
                planned.update((stage.get("info") or {}).get("slots_per_chunk") or {})
    hybrid = mode == "hybrid"
    hits = []
    for hit in search.get("hits") or []:
        bm25_rank, dense_rank = hit.get("bm25_rank"), hit.get("dense_rank")
        hits.append({
            "rank": hit.get("rank"), "chunk_id": hit.get("chunk_id"),
            "heading": hit.get("heading"),
            "preview": _clip(hit.get("text") or "", PREVIEW_CHARS),
            "score": hit.get("score"), "bm25_rank": bm25_rank,
            "bm25_score": hit.get("bm25_score"), "dense_rank": dense_rank,
            "dense_score": hit.get("dense_score"),
            "from_bm25": 1 / (rrf_k + bm25_rank) if hybrid and bm25_rank else None,
            "from_dense": 1 / (rrf_k + dense_rank) if hybrid and dense_rank else None,
            "slots": int(planned.get(hit.get("chunk_id"), 0))})
    asked = search.get("mode")
    return {"query": search.get("query"),
            "mode": asked if asked in ("hybrid", "bm25", "dense") else None,
            "mode_used": mode, "rrf_k": search.get("rrf_k"), "embedder": search.get("embedder"),
            "lesson_ids": list(search.get("lesson_ids") or []),
            "timings": dict(search.get("timings") or {}),
            "errors": list(search.get("errors") or []), "hits": hits,
            "allocation": dict(result.get("allocation") or {}),
            "whole_lessons": (list(search["whole_lessons"]) if search.get("whole_lessons")
                              else None)}


# --- one lesson job ---------------------------------------------------------------------------


def _mix_rows(planned: list[str], requested: Mapping[str, float]) -> list[dict[str, Any]]:
    """
    @param planned the value of every planned slot (Bloom's level or difficulty)
    @param requested the requested share per value
    @return the contract's MixRow per value: planned count and share, requested share
    """
    counts = Counter(planned)
    total_requested = sum(requested.values()) or 1.0
    return [{"name": value, "planned": counts.get(value, 0),
             "planned_share": counts.get(value, 0) / len(planned) if planned else 0.0,
             "requested_share": requested.get(value, 0.0) / total_requested}
            for value in dict.fromkeys([*requested, *counts])]


def plan_json(lesson: Mapping[str, Any]) -> dict[str, Any] | None:
    """
    @param lesson a lesson job's result
    @return the contract's InspectorLesson.plan: strategy, slots per chunk, coverage, and the
            Bloom's and difficulty mix against the request; None without a plan stage
    """
    plan = next((stage.get("info") or {} for stage in lesson.get("trace") or []
                 if stage.get("name") == "plan"), None)
    if plan is None:
        return None
    slots = lesson.get("slots") or []
    chunks = lesson.get("chunks") or []
    by_chunk: dict[int, list[dict[str, Any]]] = {}
    for slot in slots:
        by_chunk.setdefault(slot.get("chunk_index"), []).append(slot)
    covered = sum(1 for index in range(len(chunks)) if by_chunk.get(index))
    request = lesson.get("request") or {}
    return {
        "strategy": "top" if plan.get("strategy") == "top" else "spread",
        "n_slots": len(slots), "covered": covered,
        "coverage": covered / len(chunks) if chunks else 0.0,
        "heading_only": int(plan.get("chunks_without_text") or 0),
        "rows": [{"chunk_id": chunk.get("id"), "heading": chunk.get("heading"),
                  "tokens": int(chunk.get("n_tokens") or 0),
                  "slots": len(by_chunk.get(index, [])),
                  "levels": ", ".join(f"{s['bloom']}/{s['difficulty']}"
                                      for s in by_chunk.get(index, []))}
                 for index, chunk in enumerate(chunks)],
        "bloom": _mix_rows([s.get("bloom") for s in slots],
                           request.get("bloom_mix")
                           or {str(k): v for k, v in DEFAULT_BLOOM_MIX.items()}),
        "difficulty": _mix_rows([s.get("difficulty") for s in slots],
                                request.get("difficulty_mix")
                                or {str(k): v for k, v in DEFAULT_DIFFICULTY_MIX.items()}),
    }


def ranking_json(lesson: Mapping[str, Any]) -> dict[str, Any] | None:
    """
    @param lesson a lesson job's result
    @return its chunk ranking (the library search's weights, or its own single-lesson ranking),
            or None when it had none
    """
    retrieve = next((stage.get("info") or {} for stage in lesson.get("trace") or []
                     if stage.get("name") == "retrieve"), {})
    ranking = retrieve.get("ranking")
    if not ranking:
        return None
    headings = {chunk.get("id"): chunk.get("heading") for chunk in lesson.get("chunks") or []}
    caller = retrieve.get("source") == "caller"
    label = ("Chunk weights from the library search" if caller
             else f"Chunk ranking ({retrieve.get('mode', 'dense')})")
    return {"label": label,
            "rows": [{"rank": position, "chunk_id": row.get("chunk"),
                      "heading": headings.get(row.get("chunk")),
                      "score": (row.get("weight") if caller else row.get("score")) or 0.0}
                     for position, row in enumerate(ranking, 1)]}


def call_json(call: Mapping[str, Any], index: int, chunk_id: Any) -> dict[str, Any]:
    """
    @param call one generation call's record
    @param index its position, 1-based
    @param chunk_id the chunk it wrote about, or None
    @return the contract's Call: numbers, timing, errors, messages and the raw reply (indented
            when it is JSON)
    """
    timings = call.get("timings") or {}
    return {"index": index, "round": int(call.get("round", 0) or 0),
            "chunk_index": call.get("chunk_index") if isinstance(call.get("chunk_index"), int)
            else None,
            "chunk_id": None if chunk_id is None else str(chunk_id),
            "slots": list(call.get("slots") or []), "model": call.get("model"),
            "prompt_tokens": call.get("prompt_tokens"),
            "completion_tokens": call.get("completion_tokens"), "wall_s": call.get("wall_s"),
            "timing": _timing(timings.get("load_s"), timings.get("prompt_s"),
                              timings.get("generate_s"), timings.get("total_s")),
            "error": call.get("error"),
            "item_errors": [error for error in call.get("item_errors") or [] if error],
            "messages": [{"role": str(message.get("role")),
                          "content": str(message.get("content") or "")}
                         for message in call.get("messages") or []],
            "reply": None if call.get("reply") is None else pretty_reply(call.get("reply"))}


def lesson_json(lesson: Mapping[str, Any]) -> dict[str, Any]:
    """
    @param lesson a lesson job's result
    @return the contract's InspectorLesson: its plan, ranking, calls and attempts
    """
    chunks = lesson.get("chunks") or []
    calls = []
    for position, call in enumerate(lesson.get("calls") or [], 1):
        index = call.get("chunk_index")
        chunk_id = (chunks[index]["id"] if isinstance(index, int) and 0 <= index < len(chunks)
                    else index)
        calls.append(call_json(call, position, chunk_id))
    attempts = sorted(lesson.get("attempts") or [],
                      key=lambda a: (a.get("slot", 0), a.get("round", 0)))
    return {
        "lesson_id": lesson.get("lesson_id"), "title": lesson.get("title"),
        "lang": lesson.get("lang") or "en",
        "seed": int((lesson.get("request") or {}).get("seed", 0) or 0),
        "n_chunks": len(chunks), "plan": plan_json(lesson), "ranking": ranking_json(lesson),
        "calls": calls,
        "attempts": [{"slot": int(a.get("slot", 0) or 0), "round": int(a.get("round", 0) or 0),
                      "kept": bool(a.get("kept")),
                      "passed": None if a.get("stem") is None else bool(a.get("passed")),
                      "failures": list(a.get("failures") or []),
                      "warnings": list(a.get("warnings") or []),
                      "stem": a.get("stem"), "error": a.get("error")} for a in attempts],
    }


# --- item history -----------------------------------------------------------------------------


def history_json(view: JobView, history: Sequence[ItemHistory]) -> list[dict[str, Any]]:
    """
    @param view the job
    @param history its items' regenerations and re-checks, oldest first
    @return the contract's HistoryEntry per entry
    """
    numbers = {item.stored.id: item.number for item in [*view.items, *view.deleted]}
    entries = []
    for entry in history:
        data = entry.data
        before = (data.get("before") or {}).get("item") or {}
        after = (data.get("after") or {}).get("item") or {}
        call = data.get("call")
        entries.append({
            "id": entry.id, "item_id": entry.item_id, "number": numbers.get(entry.item_id),
            "kind": entry.kind, "created_at": entry.created_at, "round": data.get("round"),
            "seed": data.get("seed"), "changed": bool(data.get("changed")),
            "passed": None if data.get("passed") is None else bool(data.get("passed")),
            "seconds": data.get("seconds"),
            "before_stem": before.get("stem") if entry.kind == "regenerate" else None,
            "after_stem": after.get("stem") if entry.kind == "regenerate" else None,
            "failed_checks": [{"name": check.get("name"), "passed": False,
                               "severity": check.get("severity") or "reject",
                               "detail": check.get("detail"), "score": check.get("score")}
                              for check in data.get("checks") or [] if not check.get("passed")],
            "errors": list(data.get("errors") or []),
            "trace": stage_rows(data.get("trace") or []),
            "call": call_json(call, 1, data.get("chunk_id")) if call else None})
    return entries


# --- the whole view ---------------------------------------------------------------------------


def inspector_json(view: JobView, history: Sequence[ItemHistory], *, job: Mapping[str, Any],
                   name: str, lang: str | None) -> dict[str, Any]:
    """
    @param view the job with its items
    @param history its items' regenerations and re-checks
    @param job its JobStatus (qgen_api.services.job_json)
    @param name its heading (qgen_api.views.set_name)
    @param lang that heading's language
    @return the contract's Inspector
    """
    record = view.job
    result = record.result or {}
    finished = record.status in (DONE, FAILED) and bool(result)
    lessons = list(view.result_lessons.values()) if finished else []
    errors = list(result.get("errors") or [])
    if record.error:
        errors.insert(0, record.error)
    lesson_groups = ([stage_group(lesson.get("lesson_id"), lesson.get("trace") or [])
                      for lesson in lessons] if record.kind == "topic" else [])
    return {
        "job": dict(job), "name": name, "lang": lang, "title": view.title,
        "finished": finished, "summary": summary_json(view, lessons), "errors": errors,
        "stages": {"job": stage_group(None, result.get("trace") or [] if finished else []),
                   "lessons": lesson_groups},
        "checks": checks_json(view, lessons),
        "retrieval": retrieval_json(result, lessons) if finished and record.kind == "topic"
        else None,
        "lessons": [lesson_json(lesson) for lesson in lessons],
        "history": history_json(view, history),
    }
