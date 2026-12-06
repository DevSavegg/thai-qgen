"""
Checker calibration: how far the small verifier (gemma3:4b) disagrees with a strong judge
(DeepSeek V4 Pro) on the items it already checked in the scorecards.

    uv run python evaluation/calibrate_checker.py --plan          # the sample and a cost estimate
    uv run python evaluation/calibrate_checker.py                 # run (waits for off-peak), report
    uv run python evaluation/calibrate_checker.py --report-only   # rebuild the report from disk

No new items are generated. The scorecard runs (runs/scorecard-v2, runs/scorecard-v2-features and
the v1 setups in runs/scorecard-cloud/runs/scorecard) hold every item with its lesson chunk and
gemma's result for each check. A stratified sample of them (Thai/English x single/multi/true-false
x run x whether gemma rejected the item, rejected strata weighted up, REJECT_WEIGHT) goes to the
judge with the very prompts gemma got: qgen.checks builds the messages (verifier_messages,
closed_book_messages), asks with the same schema, temperature and token cap, and parses the reply
with the same parse_verdict into the same check results. The one transport difference is that
DeepSeekClient appends a shape example of the schema to the user message, since DeepSeek's JSON
mode does not enforce a schema the way Ollama's `format` does for gemma.

A call is judged only where gemma saw today's prompt: the closed-book call (standalone,
needs_lesson) on runs made with VERIFIER_PROMPT_VERSION; the with-chunk call (answerable,
single_answer) there too, and on verify-v2 runs for four-option single-answer items, whose prompt
verify-v3 kept word for word. Where the plain judge disagrees with gemma on a call, the call is
asked once more with thinking on (the tie-break), round-robin over the cells so a budget stop
leaves every cell some tie-breaks.

Spending: one Budget (worst-case reservation per request) capped at --cap, minus what the ledger
already holds for the batch; every call writes a start and a finish line to the shared DeepSeek
spend ledger (data/sft/distill/deepseek.ledger.jsonl) under batch "calibration". No call starts in
DeepSeek's peak hours or PEAK_MARGIN_S before them (training/distill_deepseek.py's can_start); the
run waits instead. Replies go to PROGRESS_FILE as they arrive, so a rerun resumes.

The report (evaluation/reports/checker_calibration.md) gives, per check x language x type: n, agreement,
gemma's false-reject and false-accept rates, Cohen's kappa and how often the thinking tie-break
sided with gemma, plus short examples from the worst cells and the cost. Rates are weighted back
to the scorecard pool (each item counts its stratum's size over its sample size), so the
over-sampled rejects do not skew them. A "## Recommendations" section already in the report is
kept when the report is rebuilt.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]

from qgen.checks import (  # noqa: E402
    ANSWERABLE,
    NEEDS_LESSON,
    SINGLE_ANSWER,
    STANDALONE,
    VERIFIER_MAX_TOKENS,
    VERIFIER_PROMPT_VERSION,
    _verify_closed_book,
    _verify_with_chunk,
    closed_book_messages,
    verifier_messages,
    verifier_schema,
)
from qgen.llm import (  # noqa: E402
    Budget,
    BudgetExceeded,
    LLMError,
    deepseek_cost,
    with_json_example,
)
from qgen.schema import MCQItem, QuestionType  # noqa: E402
from qgen.text import Chunk, estimate_tokens  # noqa: E402

_spec = importlib.util.spec_from_file_location("distill_deepseek",
                                               ROOT / "training" / "distill_deepseek.py")
_dd = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("distill_deepseek", _dd)
_spec.loader.exec_module(_dd)
can_start = _dd.can_start
ledger_spent = _dd.ledger_spent
read_jsonl = _dd.read_jsonl
append_jsonl = _dd.append_jsonl
LEDGER_FILE = _dd.LEDGER_FILE
PEAK_WAIT_S = _dd.PEAK_WAIT_S

RUN_SOURCES = (
    ("v2", ROOT / "runs" / "scorecard-v2"),
    ("v2-features", ROOT / "runs" / "scorecard-v2-features"),
    ("v1", ROOT / "runs" / "scorecard-cloud" / "runs" / "scorecard"),
)
"""The scorecard runs to sample from: (label, folder of <setup>/<lesson>.json run files)."""

LEGACY_WITH_CHUNK_VERSION = "verify-v2"
"""
An older verifier prompt version whose four-option single-answer with-chunk prompt is today's word
for word (VERIFIER_PROMPT_VERSION's note), so those calls can be compared; its closed-book prompt
had no standalone steps, so that call is not.
"""

GEMMA = "gemma"
"""The verifier alias the scorecard runs must name: only gemma's verdicts are calibrated."""

JUDGE_MODEL = "deepseek-v4-pro"
"""The judge."""

BATCH = "calibration"
"""The ledger batch every judge call is recorded under."""

CAP_USD = 2.00
"""The hard cap on the batch's spending (ledger included), in US dollars."""

TARGET_ITEMS = 560
"""Items in the sample (about 500-600 asked for)."""

REJECT_WEIGHT = 2.0
"""How much more of its share a stratum where gemma rejected gets than one where it passed."""

SEED = 0
"""Seed of the sample."""

WORKERS = 8
"""Calls in flight at once."""

PROGRESS_FILE = ROOT / "runs" / "calibration" / "progress.jsonl"
"""Every judge reply, one line per call, appended as it arrives (the run resumes from it)."""

REPORT_FILE = ROOT / "evaluation" / "reports" / "checker_calibration.md"
"""The report."""

WITH_LESSON = "with_lesson"
"""The with-chunk call: answerable and single_answer."""

CLOSED_BOOK = "closed_book"
"""The closed-book call: standalone and needs_lesson (a warning)."""

PLAIN = "plain"
"""A judge call with thinking off."""

THINKING = "thinking"
"""A tie-break call with thinking on."""

CALL_CHECKS = {WITH_LESSON: (ANSWERABLE, SINGLE_ANSWER), CLOSED_BOOK: (STANDALONE, NEEDS_LESSON)}
"""The checks each call decides."""

REJECT_CHECKS = (ANSWERABLE, SINGLE_ANSWER, STANDALONE)
"""Checks that reject an item; a stratum is "rejected" when gemma failed one of the item's."""

CHECK_ROWS = (ANSWERABLE, SINGLE_ANSWER, STANDALONE, NEEDS_LESSON)
"""The report's checks, in order."""

TYPE_ROWS = ("single", "multi", "true_false")
"""The report's question types, in order."""

EST_PLAIN_OUTPUT_TOKENS = 200
"""Assumed output of a plain judge reply, for the --plan estimate only."""

EST_THINKING_OUTPUT_TOKENS = 2500
"""Assumed output (reasoning included) of a thinking reply, for the --plan estimate only."""

EST_DISAGREEMENT_SHARE = 0.25
"""Assumed share of calls that need a tie-break, for the --plan estimate only."""

EXAMPLE_CELLS = 3
"""Worst cells that get examples in the report."""

EXAMPLES_PER_CELL = 3
"""Examples per worst cell."""

MIN_CELL_N = 5
"""A cell needs this many compared items to be ranked among the worst."""

EXCERPT_CHARS = 90
"""Length of a quoted stem or detail in the report's examples."""

UNUSABLE_PREFIX = "Verifier reply unusable"
"""How qgen.checks starts the detail of a check failed by an unusable reply."""


@dataclass
class PoolItem:
    """
    One scorecard item with gemma's results, ready to send to the judge.

    @param id unique id "<source>/<setup>/<lesson>/<slot>"
    @param source the RUN_SOURCES label
    @param lang "th" or "en"
    @param qtype "single", "multi" or "true_false"
    @param item the item
    @param chunk the chunk it was generated from (and gemma checked it against)
    @param calls the judge calls it can be compared on (WITH_LESSON, CLOSED_BOOK)
    @param gemma gemma's pass/fail per check of those calls
    @param gemma_detail gemma's detail per check
    """

    id: str
    source: str
    lang: str
    qtype: str
    item: MCQItem
    chunk: Chunk
    calls: tuple[str, ...]
    gemma: dict[str, bool]
    gemma_detail: dict[str, str] = field(default_factory=dict)

    @property
    def rejected(self) -> bool:
        """
        @return true if gemma failed any reject check this item is compared on
        """
        return any(not self.gemma[name] for name in REJECT_CHECKS if name in self.gemma)

    @property
    def stratum(self) -> tuple[str, str, str, bool]:
        """
        @return (lang, type, source, rejected), the sampling stratum
        """
        return (self.lang, self.qtype, self.source, self.rejected)


@dataclass
class Sampled:
    """
    @param item a sampled pool item
    @param weight its stratum's pool size over its sample size (1 for a stratum taken whole)
    """

    item: PoolItem
    weight: float


@dataclass(frozen=True)
class Job:
    """
    One judge call to make.

    @param item the item
    @param call WITH_LESSON or CLOSED_BOOK
    @param mode PLAIN or THINKING
    """

    item: PoolItem
    call: str
    mode: str

    @property
    def key(self) -> str:
        """
        @return its id in the ledger and the progress file
        """
        return f"{self.item.id}|{self.call}|{self.mode}"


@dataclass
class Comparison:
    """
    One check on one item, as gemma and the judge saw it.

    @param check the check name
    @param lang "th" or "en"
    @param qtype the question type
    @param item_id the pool item's id
    @param weight the item's sampling weight
    @param gemma gemma's pass/fail
    @param judge the plain judge's pass/fail
    @param thinking the thinking tie-break's pass/fail, or None if there was none
    """

    check: str
    lang: str
    qtype: str
    item_id: str
    weight: float
    gemma: bool
    judge: bool
    thinking: bool | None = None


# ---------------------------------------------------------------------------------------------
# The pool and the sample


def comparable_calls(prompt_version: str | None, qtype: str, n_options: int) -> tuple[str, ...]:
    """
    @param prompt_version the run's verifier_prompt_version
    @param qtype the item's type
    @param n_options its option count
    @return the calls on which gemma saw today's prompt (see the module notes)
    """
    if prompt_version == VERIFIER_PROMPT_VERSION:
        return (WITH_LESSON, CLOSED_BOOK)
    if prompt_version == LEGACY_WITH_CHUNK_VERSION and qtype == "single" and n_options == 4:
        return (WITH_LESSON,)
    return ()


def pool_from_run(run: dict[str, Any], source: str, setup: str) -> list[PoolItem]:
    """
    @param run one scorecard run file's contents (a JobResult)
    @param source the RUN_SOURCES label
    @param setup the setup's folder name
    @return its items that can be compared on at least one call; none if gemma was not the verifier
    """
    if run.get("request", {}).get("verifier") != GEMMA:
        return []
    lang, lesson = run["lang"], run["lesson_id"]
    chunks = [Chunk(lesson_id=c.get("lesson_id", lesson), index=c["index"], start=c["start"],
                    end=c["end"], text=c["text"], heading=c.get("heading"),
                    n_tokens=c.get("n_tokens", 0)) for c in run["chunks"]]
    out = []
    for entry in run["items"]:
        item = MCQItem.model_validate(entry["item"])
        qtype = str(item.type)
        calls = comparable_calls(run.get("verifier_prompt_version"), qtype, item.n_options)
        results = {c["name"]: c for c in entry["checks"]}
        calls = tuple(call for call in calls if all(n in results for n in CALL_CHECKS[call]))
        if not calls:
            continue
        names = [n for call in calls for n in CALL_CHECKS[call]]
        out.append(PoolItem(
            id=f"{source}/{setup}/{lesson}/{entry['slot']}", source=source, lang=lang, qtype=qtype,
            item=item, chunk=chunks[entry["chunk_index"]], calls=calls,
            gemma={n: bool(results[n]["passed"]) for n in names},
            gemma_detail={n: results[n].get("detail", "") for n in names}))
    return out


def load_pool(sources=None) -> list[PoolItem]:
    """
    @param sources (label, folder) pairs, each folder holding <setup>/<lesson>.json run files;
           None for RUN_SOURCES
    @return every comparable item, in a stable order
    """
    pool = []
    for label, folder in RUN_SOURCES if sources is None else sources:
        for path in sorted(Path(folder).glob("*/*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            pool += pool_from_run(run, label, path.parent.name)
    return pool


def allocate(sizes: dict[Any, int], target: int, weights: dict[Any, float]) -> dict[Any, int]:
    """
    Splits a sample size over strata in proportion to their weights, never giving a stratum more
    than it holds; what a full stratum cannot take goes to the others (water-filling). Leftover
    units after rounding down go to the largest remainders, ties broken by the strata's order.

    @param sizes items per stratum
    @param target the sample size (all of every stratum if it is at least their total)
    @param weights each stratum's weight (positive)
    @return items to draw per stratum, summing to min(target, total)
    """
    quota = {k: 0 for k in sizes}
    remaining = min(target, sum(sizes.values()))
    open_ = sorted((k for k in sizes if sizes[k] > 0), key=repr)
    while remaining > 0 and open_:
        total_w = sum(weights[k] for k in open_)
        share = {k: remaining * weights[k] / total_w for k in open_}
        full = [k for k in open_ if quota[k] + share[k] >= sizes[k]]
        if full:
            for k in full:
                remaining -= sizes[k] - quota[k]
                quota[k] = sizes[k]
            open_ = [k for k in open_ if k not in full]
            continue
        floors = {k: int(share[k]) for k in open_}
        for k in open_:
            quota[k] += floors[k]
        left = remaining - sum(floors.values())
        by_remainder = sorted(open_, key=lambda k: (-(share[k] - floors[k]), open_.index(k)))
        for k in by_remainder[:left]:
            quota[k] += 1
        remaining = 0
    return quota


def stratified_sample(pool: list[PoolItem], target: int = TARGET_ITEMS,
                      reject_weight: float = REJECT_WEIGHT, seed: int = SEED) -> list[Sampled]:
    """
    @param pool the comparable items
    @param target the sample size
    @param reject_weight the weight of strata where gemma rejected (others weigh 1)
    @param seed the random seed
    @return the sample, each item with its weight (stratum size / items drawn from it)
    """
    strata: dict[tuple, list[PoolItem]] = defaultdict(list)
    for p in pool:
        strata[p.stratum].append(p)
    sizes = {k: len(v) for k, v in strata.items()}
    quota = allocate(sizes, target, {k: (reject_weight if k[3] else 1.0) for k in strata})
    rng = random.Random(seed)
    out = []
    for k in sorted(strata, key=repr):
        if not quota[k]:
            continue
        members = sorted(strata[k], key=lambda p: p.id)
        weight = sizes[k] / quota[k]
        out += [Sampled(p, weight) for p in rng.sample(members, quota[k])]
    return out


# ---------------------------------------------------------------------------------------------
# Judge calls


def plain_jobs(sample: list[Sampled]) -> list[Job]:
    """
    @param sample the sample
    @return a plain judge call per item and comparable call, grouped by chunk so DeepSeek's
            prompt cache sees the shared excerpt back to back
    """
    jobs = [Job(s.item, call, PLAIN) for s in sample for call in s.item.calls]
    return sorted(jobs, key=lambda j: (j.call, j.item.lang, j.item.chunk.id, j.item.id))


def run_job(job: Job, judge) -> dict[str, Any]:
    """
    Asks the judge one call through qgen.checks, exactly as the pipeline asks gemma.

    @param job the call
    @param judge an LLMClient (thinking on for a THINKING job)
    @return the progress row: results and details per check, whether the reply was unusable, the
            reply text, its cost and whether it came from a thinking attempt; "error" if the call
            itself failed (no row is then counted as done)
    """
    row: dict[str, Any] = {"key": job.key, "item_id": job.item.id, "call": job.call,
                           "mode": job.mode, "error": None}
    try:
        if job.call == WITH_LESSON:
            results, reply, unusable = _verify_with_chunk(judge, job.item.item, job.item.chunk,
                                                          job.item.lang)
        else:
            results, reply, unusable = _verify_closed_book(judge, job.item.item, job.item.lang)
    except BudgetExceeded as e:
        row["error"] = f"budget: {e}"
        row["cost_usd"] = 0.0
        return row
    except LLMError as e:
        row["error"] = f"{type(e).__name__}: {e}"
        row["cost_usd"] = 0.0
        return row
    usage = (reply.usage if reply is not None else {}) or {}
    row.update({
        "results": {r.name: r.passed for r in results},
        "details": {r.name: r.detail for r in results},
        "unusable": unusable,
        "reply": reply.text if reply is not None else "",
        "cost_usd": float(usage.get("cost_usd", 0.0)),
        "reply_thinking": bool(usage.get("reply_thinking", False)),
        "attempts": int(usage.get("attempts", 1)),
    })
    return row


def execute(jobs: list[Job], make_judge: Callable[[str], Any], *, ledger_file: Path,
            progress_file: Path, batch: str = BATCH, workers: int = WORKERS,
            now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
            sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """
    Sends jobs on a thread pool, off-peak only, writing the ledger and the progress file from
    this thread. A refused budget reservation stops new calls.

    @param jobs the calls, in order
    @param make_judge returns the judge client for a mode (PLAIN or THINKING)
    @param ledger_file the DeepSeek spend ledger
    @param progress_file the progress file
    @param batch the ledger batch
    @param workers calls in flight at once
    @param now the clock (UTC)
    @param sleep waits while it is peak
    @return calls done, failed, and why it stopped early (None if it did not)
    """
    run: dict[str, Any] = {"jobs": len(jobs), "done": 0, "failed": 0, "stopped": None}
    queue = list(jobs)
    pending: dict[Future, Job] = {}
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while queue or pending:
                while queue and len(pending) < workers and run["stopped"] is None:
                    if not can_start(now()):
                        if not pending:
                            print("peak hours (DeepSeek bills twice): waiting for off-peak...",
                                  flush=True)
                            sleep(PEAK_WAIT_S)
                        break
                    job = queue.pop(0)
                    append_jsonl(ledger_file, [{
                        "event": "start", "batch": batch, "job": job.key,
                        "at": now().isoformat(timespec="seconds")}])
                    pending[pool.submit(run_job, job, make_judge(job.mode))] = job
                if run["stopped"] is not None:
                    queue.clear()
                if not pending:
                    continue
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    job = pending.pop(future)
                    row = future.result()
                    row["at"] = now().isoformat(timespec="seconds")
                    append_jsonl(ledger_file, [{
                        "event": "finish", "batch": batch, "job": job.key,
                        "finished": row["error"] is None, "cost_usd": round(row["cost_usd"], 6),
                        "at": row["at"]}])
                    append_jsonl(progress_file, [row])
                    if row["error"] is None:
                        run["done"] += 1
                    else:
                        run["failed"] += 1
                        print(f"  {job.key}: not finished ({row['error'][:160]})", flush=True)
                        if row["error"].startswith("budget"):
                            run["stopped"] = run["stopped"] or "budget"
                    total = run["done"] + run["failed"]
                    if total % 25 == 0 or not (queue or pending):
                        print(f"[{total}/{len(jobs)}] calls back", flush=True)
    except KeyboardInterrupt:
        run["stopped"] = "interrupted"
    return run


def done_rows(progress_file: Path) -> dict[str, dict[str, Any]]:
    """
    @param progress_file the progress file
    @return the latest finished row per job key
    """
    return {r["key"]: r for r in read_jsonl(progress_file) if r.get("error") is None}


def disagreeing_calls(sample: list[Sampled], rows: dict[str, dict[str, Any]]) -> list[Job]:
    """
    @param sample the sample
    @param rows the finished progress rows by key
    @return a THINKING job for every plain call whose usable verdict differs from gemma's on any
            of its checks: first those that differ on a reject check, then those that differ on
            the needs_lesson warning only; each group round-robin over (lang, type, call) cells,
            Thai cells first, so a budget stop leaves every cell some tie-breaks
    """
    groups: list[dict[tuple, list[Job]]] = [defaultdict(list), defaultdict(list)]
    for s in sample:
        for call in s.item.calls:
            row = rows.get(Job(s.item, call, PLAIN).key)
            if row is None or row.get("unusable"):
                continue
            split = [name for name in CALL_CHECKS[call]
                     if name in row["results"] and row["results"][name] != s.item.gemma[name]]
            if split:
                group = groups[0 if any(n in REJECT_CHECKS for n in split) else 1]
                group[(s.item.lang != "th", TYPE_ROWS.index(s.item.qtype), call)].append(
                    Job(s.item, call, THINKING))
    out = []
    for cells in groups:
        ordered = [sorted(cells[k], key=lambda j: j.item.id) for k in sorted(cells)]
        for i in range(max((len(c) for c in ordered), default=0)):
            out += [c[i] for c in ordered if i < len(c)]
    return out


# ---------------------------------------------------------------------------------------------
# Metrics


def comparisons(sample: list[Sampled], rows: dict[str, dict[str, Any]]) -> list[Comparison]:
    """
    @param sample the sample
    @param rows the finished progress rows by key
    @return one Comparison per item and check where the plain judge gave a usable verdict
    """
    out = []
    for s in sample:
        p = s.item
        for call in p.calls:
            plain = rows.get(Job(p, call, PLAIN).key)
            if plain is None or plain.get("unusable"):
                continue
            think = rows.get(Job(p, call, THINKING).key)
            if think is not None and think.get("unusable"):
                think = None
            for name in CALL_CHECKS[call]:
                if name not in plain["results"]:
                    continue
                thinking = think["results"].get(name) if think is not None else None
                out.append(Comparison(name, p.lang, p.qtype, p.id, s.weight, p.gemma[name],
                                      plain["results"][name], thinking))
    return out


def cohen_kappa(table: dict[tuple[bool, bool], float]) -> float | None:
    """
    @param table weighted counts by (gemma pass, judge pass)
    @return Cohen's kappa, or None when chance agreement is total (both always say the same)
    """
    total = sum(table.values())
    if total <= 0:
        return None
    observed = (table.get((True, True), 0.0) + table.get((False, False), 0.0)) / total
    g = (table.get((True, True), 0.0) + table.get((True, False), 0.0)) / total
    j = (table.get((True, True), 0.0) + table.get((False, True), 0.0)) / total
    chance = g * j + (1 - g) * (1 - j)
    if chance >= 1.0 - 1e-12:
        return None
    return (observed - chance) / (1 - chance)


def cell_metrics(rows: list[Comparison]) -> dict[str, Any]:
    """
    Agreement figures for one cell, weighted back to the pool.

    @param rows the cell's comparisons
    @return n (items), n_gemma_fail, agreement, false_reject (of gemma's fails, the share the
            judge passes), false_accept (of gemma's passes, the share the judge fails), kappa,
            disagreements, tiebreaks (disagreements with a thinking verdict) and tb_gemma (of
            those, how many the thinking judge decided as gemma did); rates are None without data
    """
    table: dict[tuple[bool, bool], float] = defaultdict(float)
    for r in rows:
        table[(r.gemma, r.judge)] += r.weight
    total = sum(table.values())
    g_fail = table[(False, True)] + table[(False, False)]
    g_pass = table[(True, True)] + table[(True, False)]
    split = [r for r in rows if r.gemma != r.judge]
    broken = [r for r in split if r.thinking is not None]
    return {
        "n": len(rows),
        "n_gemma_fail": sum(not r.gemma for r in rows),
        "agreement": (table[(True, True)] + table[(False, False)]) / total if total else None,
        "false_reject": table[(False, True)] / g_fail if g_fail else None,
        "false_accept": table[(True, False)] / g_pass if g_pass else None,
        "kappa": cohen_kappa(table),
        "disagreements": len(split),
        "tiebreaks": len(broken),
        "tb_gemma": sum(r.thinking == r.gemma for r in broken),
    }


def metrics_by_cell(rows: list[Comparison]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """
    @param rows every comparison
    @return cell_metrics per (check, lang, type) that has comparisons
    """
    cells: dict[tuple[str, str, str], list[Comparison]] = defaultdict(list)
    for r in rows:
        cells[(r.check, r.lang, r.qtype)].append(r)
    return {k: cell_metrics(v) for k, v in cells.items()}


# ---------------------------------------------------------------------------------------------
# Plan and report


def estimate_cost(sample: list[Sampled]) -> dict[str, float]:
    """
    A rough off-peak estimate (EST_* assumptions, no cache hits) and the worst case.

    @param sample the sample
    @return plain, tiebreak (EST_DISAGREEMENT_SHARE of calls) and worst_plain dollars
    """
    plain = worst = think = 0.0
    for job in plain_jobs(sample):
        p = job.item
        messages = (verifier_messages(p.item, p.chunk, p.lang) if job.call == WITH_LESSON
                    else closed_book_messages(p.item))
        schema = verifier_schema(closed_book=job.call == CLOSED_BOOK, question_type=p.item.type,
                                 n_options=p.item.n_options)
        text = "".join(m["content"] for m in with_json_example(messages, schema))
        tokens = estimate_tokens(text, p.lang)
        plain += deepseek_cost(JUDGE_MODEL, cache_miss_tokens=tokens, cache_hit_tokens=0,
                               output_tokens=EST_PLAIN_OUTPUT_TOKENS, off_peak=True)
        think += deepseek_cost(JUDGE_MODEL, cache_miss_tokens=tokens, cache_hit_tokens=0,
                               output_tokens=EST_THINKING_OUTPUT_TOKENS, off_peak=True)
        worst += deepseek_cost(JUDGE_MODEL, cache_miss_tokens=len(text), cache_hit_tokens=0,
                               output_tokens=VERIFIER_MAX_TOKENS, off_peak=True)
    return {"plain": plain, "tiebreak": think * EST_DISAGREEMENT_SHARE, "worst_plain": worst}


def describe_sample(pool: list[PoolItem], sample: list[Sampled]) -> list[str]:
    """
    @param pool the comparable items
    @param sample the sample
    @return lines: per stratum, pool size and items drawn
    """
    sizes: dict[tuple, int] = defaultdict(int)
    drawn: dict[tuple, int] = defaultdict(int)
    for p in pool:
        sizes[p.stratum] += 1
    for s in sample:
        drawn[s.item.stratum] += 1
    lines = ["| lang | type | run | gemma | pool | sampled |", "|---|---|---|---|---:|---:|"]
    for k in sorted(sizes, key=lambda k: (k[0] != "th", TYPE_ROWS.index(k[1]), k[2], k[3])):
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {'rejected' if k[3] else 'passed'} | "
                     f"{sizes[k]} | {drawn[k]} |")
    return lines


def _pct(x: float | None) -> str:
    """
    @param x a share, or None
    @return it as a whole percentage, or "-"
    """
    return "-" if x is None else f"{100 * x:.0f}%"


def _excerpt(text: str, n: int = EXCERPT_CHARS) -> str:
    """
    @param text any text
    @param n the most characters to keep
    @return one line of it, cut to n characters with an ellipsis, pipes escaped for a table
    """
    one = " ".join(str(text).split()).replace("|", "/")
    return one if len(one) <= n else one[: n - 1] + "…"


def worst_cells(metrics: dict[tuple, dict[str, Any]], k: int = EXAMPLE_CELLS) -> list[tuple]:
    """
    @param metrics cell_metrics by cell
    @param k how many reject-check cells
    @return among cells with at least MIN_CELL_N items and disagreements, lowest agreement first:
            the k worst cells of the reject checks, then the worst cell of the needs_lesson warning
    """
    ranked = sorted((c for c, m in metrics.items()
                     if m["n"] >= MIN_CELL_N and m["disagreements"] and m["agreement"] is not None),
                    key=lambda c: (metrics[c]["agreement"], -metrics[c]["n"], c))
    return ([c for c in ranked if c[0] in REJECT_CHECKS][:k]
            + [c for c in ranked if c[0] not in REJECT_CHECKS][:1])


def final_verdicts(p: PoolItem, rows: dict[str, dict[str, Any]]) -> dict[str, bool] | None:
    """
    @param p a pool item
    @param rows finished progress rows by key
    @return the judge's pass/fail per reject check the item is compared on, the thinking verdict
            where a tie-break was asked and usable, else the plain one; None if a call has no
            usable plain verdict
    """
    out = {}
    for call in p.calls:
        plain = rows.get(Job(p, call, PLAIN).key)
        if plain is None or plain.get("unusable"):
            return None
        think = rows.get(Job(p, call, THINKING).key)
        use = think if think is not None and not think.get("unusable") else plain
        for name in CALL_CHECKS[call]:
            if name in REJECT_CHECKS and name in use["results"]:
                out[name] = use["results"][name]
    return out


def pass_rates(sample: list[Sampled], rows: dict[str, dict[str, Any]],
               sources: tuple[str, ...] = ("v2", "v2-features")) -> dict[tuple[str, str], dict]:
    """
    How many items would pass every calibrated reject check by gemma's verdicts and by the judge's
    (final_verdicts), on the runs whose items are compared on both calls.

    @param sample the sample
    @param rows finished progress rows by key
    @param sources the runs counted
    @return per (lang, type): n, gemma (weighted pass share) and judge (weighted pass share)
    """
    acc: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for s in sample:
        p = s.item
        if p.source not in sources:
            continue
        judge = final_verdicts(p, rows)
        if judge is None:
            continue
        a = acc[(p.lang, p.qtype)]
        a[0] += 1
        a[1] += s.weight
        a[2] += s.weight * all(p.gemma[n] for n in REJECT_CHECKS if n in p.gemma)
        a[3] += s.weight * all(judge.values())
    return {k: {"n": a[0], "gemma": a[2] / a[1], "judge": a[3] / a[1]} for k, a in acc.items()}


def examples(cell: tuple, comps: list[Comparison], pool_by_id: dict[str, PoolItem],
             rows: dict[str, dict[str, Any]], n: int = EXAMPLES_PER_CELL) -> list[str]:
    """
    @param cell (check, lang, type)
    @param comps every comparison
    @param pool_by_id pool items by id
    @param rows finished progress rows by key
    @param n how many
    @return Markdown table rows of disagreements in the cell: stem, key, gemma, judge, thinking
    """
    check, lang, qtype = cell
    picked = sorted((c for c in comps if (c.check, c.lang, c.qtype) == cell and c.gemma != c.judge),
                    key=lambda c: c.item_id)[:n]
    out = []
    for c in picked:
        p = pool_by_id[c.item_id]
        call = next(call for call, names in CALL_CHECKS.items() if check in names)
        judge = rows[Job(p, call, PLAIN).key]["details"].get(check, "")
        key = ", ".join(p.item.correct_answers) if p.qtype == "multi" else p.item.correct_answer
        think = "-" if c.thinking is None else ("pass" if c.thinking else "fail")
        out.append(f"| {_excerpt(p.item.stem, 70)} | {_excerpt(key, 30)} | "
                   f"{'pass' if c.gemma else 'fail'}: {_excerpt(p.gemma_detail.get(check, ''))} | "
                   f"{'pass' if c.judge else 'fail'}: {_excerpt(judge)} | {think} |")
    return out


def spend_lines(progress: list[dict[str, Any]], ledger: list[dict[str, Any]],
                batch: str) -> list[str]:
    """
    @param progress every progress row
    @param ledger the ledger's rows
    @param batch the ledger batch
    @return the cost and call-count lines of the report
    """
    lines = []
    for mode in (PLAIN, THINKING):
        rows = [r for r in progress if r["mode"] == mode]
        ok = [r for r in rows if r.get("error") is None]
        cost = sum(r.get("cost_usd", 0.0) for r in rows)
        unusable = sum(bool(r.get("unusable")) for r in ok)
        extra = ""
        if mode == THINKING:
            extra = f", {sum(not r.get('reply_thinking') for r in ok)} fell back to a plain reply"
        lines.append(f"- {mode}: {len(ok)} calls answered ({len(rows) - len(ok)} not finished, "
                     f"{unusable} unusable replies{extra}), ${cost:.3f}")
    spent, orphans = ledger_spent(ledger, batch)
    lines.append(f"- ledger batch `{batch}`: ${spent:.3f} in all"
                 + (f" ({orphans} unfinished calls counted at the orphan rate)" if orphans else ""))
    return lines


def preserved_section(path: Path, heading: str = "## Recommendations") -> str | None:
    """
    @param path the existing report
    @param heading the section heading to keep
    @return that section's text (heading included, up to the next "## " heading), or None
    """
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    start = text.find(heading + "\n")
    if start < 0:
        return None
    end = text.find("\n## ", start + len(heading))
    return text[start:] if end < 0 else text[start:end + 1]


def render_report(pool: list[PoolItem], sample: list[Sampled], rows: dict[str, dict[str, Any]],
                  progress: list[dict[str, Any]], ledger: list[dict[str, Any]], *,
                  batch: str = BATCH, keep: str | None = None) -> str:
    """
    @param pool the comparable items
    @param sample the sample
    @param rows finished progress rows by key
    @param progress every progress row (for cost and call counts)
    @param ledger the ledger's rows
    @param batch the ledger batch
    @param keep a Recommendations section to carry over, or None for a placeholder
    @return the report's Markdown
    """
    comps = comparisons(sample, rows)
    metrics = metrics_by_cell(comps)
    pool_by_id = {p.id: p for p in pool}
    lines = [
        "# Checker calibration: gemma3:4b against DeepSeek V4 Pro",
        "",
        f"`evaluation/calibrate_checker.py`: {len(sample)} scorecard items (of {len(pool)} "
        f"comparable), re-checked by `{JUDGE_MODEL}` with gemma's own verifier prompts "
        f"(`{VERIFIER_PROMPT_VERSION}`), schema, temperature and parser, thinking off; where it "
        "disagreed with gemma, the call was asked once more with thinking on.",
        "",
        "Reading the table: *false reject* is the share of gemma's fails the judge passes; "
        "*false accept* the share of gemma's passes the judge fails. Rates and kappa are weighted "
        "back to the scorecard pool (rejects were over-sampled); n is items compared. "
        "*Thinking sided with gemma* counts tie-breaks on disagreements. needs_lesson is a "
        "warning; \"pass\" means not flagged.",
        "",
        "| check | lang | type | n | gemma fails | agreement | false reject | false accept | "
        "kappa | thinking sided with gemma |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for check in CHECK_ROWS:
        for lang in ("th", "en"):
            for qtype in TYPE_ROWS:
                m = metrics.get((check, lang, qtype))
                if m is None:
                    continue
                kappa = "-" if m["kappa"] is None else f"{m['kappa']:.2f}"
                tb = f"{m['tb_gemma']} of {m['tiebreaks']}" if m["tiebreaks"] else "-"
                lines.append(f"| {check} | {lang} | {qtype} | {m['n']} | {m['n_gemma_fail']} | "
                             f"{_pct(m['agreement'])} | {_pct(m['false_reject'])} | "
                             f"{_pct(m['false_accept'])} | {kappa} | {tb} |")
    rates = pass_rates(sample, rows)
    lines += ["", "Items of the v2 runs passing answerable, single_answer and standalone, by "
              "gemma and by the judge (the thinking verdict where a tie-break was asked; weighted):",
              "", "| lang | type | n | gemma | judge |", "|---|---|---:|---:|---:|"]
    for lang in ("th", "en"):
        for qtype in TYPE_ROWS:
            r = rates.get((lang, qtype))
            if r is not None:
                lines.append(f"| {lang} | {qtype} | {r['n']} | {_pct(r['gemma'])} | "
                             f"{_pct(r['judge'])} |")
    lines += ["", "## Worst cells: examples", ""]
    for cell in worst_cells(metrics):
        lines += [f"**{' / '.join(cell)}** (agreement {_pct(metrics[cell]['agreement'])})", "",
                  "| stem | key | gemma | judge (plain) | thinking |", "|---|---|---|---|---|"]
        lines += examples(cell, comps, pool_by_id, rows) + [""]
    lines += ["## Cost and calls", ""] + spend_lines(progress, ledger, batch)
    lines += ["", "## Sample", ""] + describe_sample(pool, sample) + [""]
    lines += [keep.rstrip("\n") if keep else "## Recommendations\n\n(to be written)", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Main


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv the arguments, or None for sys.argv
    @return the parsed arguments
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", action="store_true", help="print the sample and estimate only")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from disk")
    parser.add_argument("--no-tiebreak", action="store_true", help="skip the thinking calls")
    parser.add_argument("--target", type=int, default=TARGET_ITEMS)
    parser.add_argument("--reject-weight", type=float, default=REJECT_WEIGHT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cap", type=float, default=CAP_USD)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--batch", default=BATCH)
    parser.add_argument("--ledger-file", type=Path, default=LEDGER_FILE)
    parser.add_argument("--progress-file", type=Path, default=PROGRESS_FILE)
    parser.add_argument("--report-file", type=Path, default=REPORT_FILE)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, make_judge_for: Callable[[Budget], Callable] | None = None) -> int:
    """
    @param argv the arguments, or None for sys.argv
    @param make_judge_for builds the judge factory (mode -> client) for a budget; None for
           DeepSeek clients, tests pass fakes
    @return the exit status
    """
    args = parse_args(argv)
    pool = load_pool()
    sample = stratified_sample(pool, args.target, args.reject_weight, args.seed)
    print(f"{len(pool)} comparable items, {len(sample)} sampled; "
          f"{len(plain_jobs(sample))} plain calls", flush=True)
    if args.plan:
        print("\n".join(describe_sample(pool, sample)))
        est = estimate_cost(sample)
        print(f"estimate off-peak: plain ${est['plain']:.2f}, tie-breaks ~${est['tiebreak']:.2f}; "
              f"worst case of the plain calls ${est['worst_plain']:.2f}")
        return 0
    if not args.report_only:
        spent, orphans = ledger_spent(read_jsonl(args.ledger_file), args.batch)
        budget = Budget(args.cap, spent)
        print(f"batch {args.batch!r}: ${spent:.4f} already spent of ${args.cap:.2f}", flush=True)
        if make_judge_for is None:
            from qgen.llm import DeepSeekClient
            clients = {PLAIN: DeepSeekClient(JUDGE_MODEL, thinking=False, budget=budget),
                       THINKING: DeepSeekClient(JUDGE_MODEL, thinking=True, budget=budget)}
            make_judge = clients.__getitem__
        else:
            make_judge = make_judge_for(budget)
        done = done_rows(args.progress_file)
        todo = [j for j in plain_jobs(sample) if j.key not in done]
        run = execute(todo, make_judge, ledger_file=args.ledger_file,
                      progress_file=args.progress_file, batch=args.batch, workers=args.workers)
        print(f"plain: {run}", flush=True)
        if not args.no_tiebreak and run["stopped"] is None:
            done = done_rows(args.progress_file)
            ties = [j for j in disagreeing_calls(sample, done) if j.key not in done]
            print(f"{len(ties)} tie-break calls; ${budget.remaining_usd:.3f} left", flush=True)
            run = execute(ties, make_judge, ledger_file=args.ledger_file,
                          progress_file=args.progress_file, batch=args.batch, workers=args.workers)
            print(f"thinking: {run}", flush=True)
        print(f"spent ${budget.spent_usd:.4f} of ${args.cap:.2f}", flush=True)
    progress = read_jsonl(args.progress_file)
    rows = {r["key"]: r for r in progress if r.get("error") is None}
    report = render_report(pool, sample, rows, progress, read_jsonl(args.ledger_file),
                           batch=args.batch,
                           keep=preserved_section(args.report_file))
    args.report_file.parent.mkdir(parents=True, exist_ok=True)
    args.report_file.write_text(report, encoding="utf-8")
    print(f"wrote {args.report_file}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
