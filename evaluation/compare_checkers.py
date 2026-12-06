"""
Checker comparison: which local model makes the best verifier, measured against DeepSeek V4 Pro's
verdicts from the checker calibration (evaluation/calibrate_checker.py, runs/calibration).

    uv run python evaluation/compare_checkers.py --plan             # the subset and the call count
    uv run python evaluation/compare_checkers.py --target 300       # run every model, then report
    uv run python evaluation/compare_checkers.py --report-only      # rebuild the report from disk

Local only: every call goes to Ollama, no DeepSeek or other external call is made.

The items are the calibration's sample (same pool, seed and weights). The labels are the judge's
plain verdicts there; replies the parser could not use (the blank `best_option` ones) are left
out, as the calibration did. Each candidate model is asked exactly as the app asks gemma:
calibrate_checker.run_job calls qgen.checks (same messages, schema, temperature, seed, token cap
and parser) through an OllamaClient with the pipeline's VERIFIER_NUM_CTX. An unusable reply fails
its checks, as in the app. With --target the sample is cut to a stratified subset that keeps
every item gemma rejected; the passes are drawn per stratum and the weights adjusted so rates
still stand for the scorecard pool.

Models run one after another (gemma3:4b first, a second run to measure how often its verdicts
flip from the stored ones), each loaded once and unloaded after its last reply, so the 8 GB GPU
never swaps mid-run. No call starts while the library has a queued or running job. Replies go to
OUT_DIR/<label>.jsonl as they arrive, so a rerun resumes.

The report (evaluation/reports/checker_comparison.md) gives, per check x language (and per type in the
appendix): n, agreement, Cohen's kappa, false-reject and false-accept rates against the judge and
the pass rate, for each model alone, for the stored gemma verdicts, and for two-model rules
(reject only when both reject; reject when either rejects), plus seconds per call, VRAM and load
time. A "## Recommendation" section already in the report is kept when it is rebuilt.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sqlite3
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

ROOT = Path(__file__).resolve().parents[1]

from qgen.llm import OllamaClient  # noqa: E402
from qgen.pipeline import DEFAULT_OLLAMA_URL, VERIFIER_NUM_CTX  # noqa: E402

_spec = importlib.util.spec_from_file_location("calibrate_checker",
                                               ROOT / "evaluation" / "calibrate_checker.py")
cc = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("calibrate_checker", cc)
_spec.loader.exec_module(cc)

MODELS = (
    ("gemma-rerun", "gemma3:4b"),
    ("qwen3", "qwen3:4b-instruct-2507-q4_K_M"),
    ("typhoon", "hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M"),
)
"""(label, Ollama model) of each checker run, in run order."""

STORED = "gemma-stored"
"""The label of gemma's verdicts as the scorecard runs stored them."""

OUT_DIR = ROOT / "runs" / "checker_comparison"
"""One progress file per model (<label>.jsonl) and the run log (meta.json)."""

REPORT_FILE = ROOT / "evaluation" / "reports" / "checker_comparison.md"
"""The report."""

LIBRARY_DB = ROOT / "data" / "library" / "library.sqlite"
"""The app's library; its jobs table says whether a generation is under way."""

BUSY_STATUSES = ("queued", "running")
"""Job statuses that make the run wait."""

BUSY_WAIT_S = 30.0
"""Seconds between library checks while a job runs."""

SEED = 0
"""Seed of the subset."""

KEEP_SECTION = "## Recommendation"
"""The report section kept when the report is rebuilt."""


@dataclass(frozen=True)
class Verdict:
    """
    One check on one item, as one checker (or rule) and the judge decided it.

    @param check the check name
    @param lang "th" or "en"
    @param qtype the question type
    @param item_id the pool item's id
    @param weight the item's weight back to the pool
    @param passed the checker's pass/fail
    @param judge the judge's pass/fail
    """

    check: str
    lang: str
    qtype: str
    item_id: str
    weight: float
    passed: bool
    judge: bool


# ---------------------------------------------------------------------------------------------
# Labels and the subset


def judge_labels(sample: list[Any], rows: dict[str, dict[str, Any]]) -> dict[tuple[str, str], dict]:
    """
    @param sample the calibration sample (calibrate_checker.Sampled)
    @param rows the calibration's finished progress rows by key
    @return the plain judge's results per (item id, call), for calls with a usable reply only
            (blank best_option and other unusable replies are left out)
    """
    out = {}
    for s in sample:
        for call in s.item.calls:
            row = rows.get(cc.Job(s.item, call, cc.PLAIN).key)
            if row is not None and not row.get("unusable"):
                out[(s.item.id, call)] = row["results"]
    return out


def subset(sample: list[Any], target: int | None, seed: int = SEED) -> tuple[list[Any], list[Any]]:
    """
    Cuts the sample to about target items: every item gemma rejected stays; the passed items are
    split over their strata in proportion to their sample counts (calibrate_checker.allocate) and
    drawn at random. Each kept item's weight grows by its stratum's sample count over its kept
    count, so weighted rates still stand for the scorecard pool.

    @param sample the calibration sample
    @param target items to keep, or None (or at least the sample) for all of it
    @param seed the random seed
    @return the kept items (new Sampled with adjusted weights) and the dropped ones
    """
    if target is None or target >= len(sample):
        return list(sample), []
    strata: dict[tuple, list[Any]] = defaultdict(list)
    for s in sample:
        strata[s.item.stratum].append(s)
    rejected = [k for k in strata if k[3]]
    passed = {k: len(v) for k, v in strata.items() if not k[3]}
    room = max(0, target - sum(len(strata[k]) for k in rejected))
    quota = cc.allocate(passed, room, {k: float(n) for k, n in passed.items()})
    quota.update({k: len(strata[k]) for k in rejected})
    rng = random.Random(seed)
    kept, dropped = [], []
    for k in sorted(strata, key=repr):
        members = sorted(strata[k], key=lambda s: s.item.id)
        take = set(id(s) for s in rng.sample(members, quota[k])) if quota[k] else set()
        for s in members:
            if id(s) in take:
                kept.append(cc.Sampled(s.item, s.weight * len(members) / quota[k]))
            else:
                dropped.append(s)
    return kept, dropped


def checker_jobs(kept: list[Any], labels: dict[tuple[str, str], dict]) -> list[Any]:
    """
    @param kept the items to check
    @param labels the judge labels by (item id, call)
    @return one calibrate_checker.Job per item and labelled call, grouped by call and chunk
    """
    jobs = [cc.Job(s.item, call, cc.PLAIN) for s in kept for call in s.item.calls
            if (s.item.id, call) in labels]
    return sorted(jobs, key=lambda j: (j.call, j.item.lang, j.item.chunk.id, j.item.id))


# ---------------------------------------------------------------------------------------------
# Running a model


def library_busy(db: Path = LIBRARY_DB) -> bool:
    """
    @param db the library database
    @return true if a job is queued or running (false if there is no library)
    """
    if not db.exists():
        return False
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        marks = ",".join("?" * len(BUSY_STATUSES))
        return con.execute(f"select count(*) from jobs where status in ({marks})",
                           BUSY_STATUSES).fetchone()[0] > 0
    finally:
        con.close()


def wait_for_library(busy: Callable[[], bool] = library_busy,
                     sleep: Callable[[float], None] = time.sleep) -> None:
    """
    Waits while the library has a job under way.

    @param busy says whether a job is under way
    @param sleep waits
    """
    told = False
    while busy():
        if not told:
            print("a library job is queued or running: waiting...", flush=True)
            told = True
        sleep(BUSY_WAIT_S)


def load_model(model: str, url: str = DEFAULT_OLLAMA_URL) -> dict[str, Any]:
    """
    Loads a model with the verifier's context window and reports its load time and VRAM.

    @param model the Ollama model
    @param url the Ollama server
    @return load_s (wall seconds of the load request) and vram_bytes (None if not listed)
    """
    t0 = time.perf_counter()
    httpx.post(f"{url}/api/generate", timeout=600.0, json={
        "model": model, "keep_alive": "30m", "options": {"num_ctx": VERIFIER_NUM_CTX}})
    load_s = time.perf_counter() - t0
    vram = None
    for m in httpx.get(f"{url}/api/ps", timeout=30.0).json().get("models", []):
        if m.get("name") == model or m.get("model") == model:
            vram = m.get("size_vram")
    return {"load_s": load_s, "vram_bytes": vram}


def unload_model(model: str, url: str = DEFAULT_OLLAMA_URL) -> None:
    """
    Unloads a model once nothing of ours is in flight (keep_alive 0).

    @param model the Ollama model
    @param url the Ollama server
    """
    httpx.post(f"{url}/api/generate", timeout=120.0, json={"model": model, "keep_alive": 0})


def run_model(jobs: list[Any], client, progress_file: Path, *,
              busy: Callable[[], bool] = library_busy,
              sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.perf_counter) -> dict[str, int]:
    """
    Asks one checker every job not yet in its progress file, one call at a time.

    @param jobs the calls
    @param client the checker (an LLMClient)
    @param progress_file its progress file, appended to as replies arrive
    @param busy says whether a library job is under way (checked before every call)
    @param sleep waits while it is
    @param clock seconds, for the wall time of each call
    @return calls done and failed
    """
    done = cc.done_rows(progress_file) if progress_file.exists() else {}
    todo = [j for j in jobs if j.key not in done]
    out = {"done": 0, "failed": 0, "skipped": len(jobs) - len(todo)}
    for i, job in enumerate(todo, 1):
        wait_for_library(busy, sleep)
        t0 = clock()
        row = cc.run_job(job, client)
        row["wall_s"] = clock() - t0
        row.pop("cost_usd", None)
        cc.append_jsonl(progress_file, [row])
        out["done" if row["error"] is None else "failed"] += 1
        if i % 50 == 0 or i == len(todo):
            print(f"  [{i}/{len(todo)}]", flush=True)
    return out


# ---------------------------------------------------------------------------------------------
# Metrics


def model_verdicts(rows: dict[str, dict[str, Any]]) -> dict[tuple[str, str], bool]:
    """
    @param rows a checker's finished progress rows by key
    @return its pass/fail per (item id, check); an unusable reply's failed checks count, as in
            the app
    """
    return {(r["item_id"], name): bool(passed) for r in rows.values()
            for name, passed in r["results"].items()}


def stored_verdicts(kept: list[Any]) -> dict[tuple[str, str], bool]:
    """
    @param kept the items
    @return gemma's stored pass/fail per (item id, check)
    """
    return {(s.item.id, name): passed for s in kept for name, passed in s.item.gemma.items()}


def verdict_rows(kept: list[Any], labels: dict[tuple[str, str], dict],
                 verdicts: dict[tuple[str, str], bool]) -> list[Verdict]:
    """
    @param kept the items with their weights
    @param labels the judge labels by (item id, call)
    @param verdicts a checker's pass/fail by (item id, check)
    @return one Verdict per item and check with both a label and a verdict
    """
    out = []
    for s in kept:
        p = s.item
        for call in p.calls:
            label = labels.get((p.id, call))
            if label is None:
                continue
            for name in cc.CALL_CHECKS[call]:
                if name in label and (p.id, name) in verdicts:
                    out.append(Verdict(name, p.lang, p.qtype, p.id, s.weight,
                                       verdicts[(p.id, name)], bool(label[name])))
    return out


def combine(first: dict[tuple[str, str], bool], second: dict[tuple[str, str], bool],
            rule: str) -> dict[tuple[str, str], bool]:
    """
    @param first one checker's verdicts
    @param second another's
    @param rule "both_reject" (fail only when both fail, i.e. the second is asked on the first's
           fails) or "either_rejects" (fail when either fails)
    @return the rule's verdict where both checkers have one
    @throws ValueError for an unknown rule
    """
    if rule not in ("both_reject", "either_rejects"):
        raise ValueError(f"unknown rule {rule!r}")
    keys = first.keys() & second.keys()
    if rule == "both_reject":
        return {k: first[k] or second[k] for k in keys}
    return {k: first[k] and second[k] for k in keys}


def metrics(rows: list[Verdict]) -> dict[str, Any]:
    """
    calibrate_checker.cell_metrics with the checker in gemma's place, plus pass rates.

    @param rows one group's verdicts
    @return n, fails (unweighted), agreement, false_reject (of the checker's fails, the share
            the judge passes), false_accept (of its passes, the share the judge fails), kappa,
            pass_rate (the checker's, weighted) and judge_pass (the judge's, weighted)
    """
    comps = [cc.Comparison(r.check, r.lang, r.qtype, r.item_id, r.weight, r.passed, r.judge)
             for r in rows]
    m = cc.cell_metrics(comps)
    total = sum(r.weight for r in rows)
    return {"n": m["n"], "fails": m["n_gemma_fail"], "agreement": m["agreement"],
            "false_reject": m["false_reject"], "false_accept": m["false_accept"],
            "kappa": m["kappa"],
            "pass_rate": sum(r.weight for r in rows if r.passed) / total if total else None,
            "judge_pass": sum(r.weight for r in rows if r.judge) / total if total else None}


def grouped(rows: list[Verdict], by: Callable[[Verdict], tuple]) -> dict[tuple, dict[str, Any]]:
    """
    @param rows verdicts
    @param by the group key of a verdict
    @return metrics per group
    """
    groups: dict[tuple, list[Verdict]] = defaultdict(list)
    for r in rows:
        groups[by(r)].append(r)
    return {k: metrics(v) for k, v in groups.items()}


def item_rows(rows: list[Verdict]) -> list[Verdict]:
    """
    Folds the reject checks into one verdict per item: it passes if every reject check it was
    compared on passes.

    @param rows verdicts (the needs_lesson warning is ignored)
    @return one Verdict per item, check "item"
    """
    items: dict[str, list[Verdict]] = defaultdict(list)
    for r in rows:
        if r.check in cc.REJECT_CHECKS:
            items[r.item_id].append(r)
    return [Verdict("item", v[0].lang, v[0].qtype, k, v[0].weight,
                    all(r.passed for r in v), all(r.judge for r in v)) for k, v in items.items()]


def flips(a: dict[tuple[str, str], bool], b: dict[tuple[str, str], bool]) -> dict[str, list[int]]:
    """
    @param a one run's verdicts
    @param b another's
    @return per check, [verdicts compared, verdicts that differ]
    """
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for k in a.keys() & b.keys():
        out[k[1]][0] += 1
        out[k[1]][1] += a[k] != b[k]
    return dict(out)


def second_call_share(first: dict[tuple[str, str], bool], kept: list[Any],
                      labels: dict[tuple[str, str], dict]) -> float | None:
    """
    How often a second-opinion rule must ask the second checker: the share of labelled calls in
    which the first checker failed a reject check (weighted).

    @param first the first checker's verdicts
    @param kept the items
    @param labels the judge labels by (item id, call)
    @return the share, or None without calls
    """
    total = asked = 0.0
    for s in kept:
        for call in s.item.calls:
            if (s.item.id, call) not in labels:
                continue
            names = [n for n in cc.CALL_CHECKS[call] if n in cc.REJECT_CHECKS
                     and (s.item.id, n) in first]
            if not names:
                continue
            total += s.weight
            asked += s.weight * any(not first[(s.item.id, n)] for n in names)
    return asked / total if total else None


def timing(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    @param rows a checker's finished progress rows by key
    @return mean wall seconds per call for each call kind, the unusable share and the call count
    """
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows.values():
        if "wall_s" in r:
            by[r["call"]].append(r["wall_s"])
    return {"n": len(rows),
            "unusable": sum(bool(r.get("unusable")) for r in rows.values()) / len(rows)
            if rows else None,
            **{call: sum(v) / len(v) for call, v in by.items() if v}}


# ---------------------------------------------------------------------------------------------
# Report


_pct = cc._pct


def _k(x: float | None) -> str:
    """
    @param x a kappa or None
    @return it with two decimals, or "-"
    """
    return "-" if x is None else f"{x:.2f}"


def rules(checkers: dict[str, dict[tuple[str, str], bool]]) -> dict[str, dict]:
    """
    @param checkers verdicts per checker label (STORED and the model labels that ran)
    @return verdicts per rule name: each checker alone, then for each candidate both
            "gemma + X" orders of the both-reject rule (same verdicts, different cost) folded into
            one, and the either-rejects rule
    """
    out = dict(checkers)
    for label in checkers:
        if label in (STORED, "gemma-rerun"):
            continue
        out[f"gemma + {label} (both reject)"] = combine(checkers[STORED], checkers[label],
                                                        "both_reject")
        out[f"gemma + {label} (either rejects)"] = combine(checkers[STORED], checkers[label],
                                                           "either_rejects")
    return out


def render_report(kept: list[Any], dropped: list[Any], labels: dict, checkers: dict[str, dict],
                  progress: dict[str, dict], meta: dict[str, Any], keep: str | None) -> str:
    """
    @param kept the items checked
    @param dropped the sample items left out of the subset
    @param labels the judge labels
    @param checkers verdicts per checker label
    @param progress finished progress rows per model label
    @param meta load time and VRAM per model label, and run times
    @param keep a section to carry over, or None
    @return the report's markdown
    """
    all_rules = rules(checkers)
    rows = {name: verdict_rows(kept, labels, v) for name, v in all_rules.items()}
    lines = ["# Checker comparison: local models against DeepSeek V4 Pro", "",
             f"`evaluation/compare_checkers.py`: {len(kept)} items of the calibration's "
             f"{len(kept) + len(dropped)}-item sample ({len(dropped)} gemma-passed items dropped, "
             "every gemma reject kept), each local model asked with the app's verifier prompts, "
             f"schema, temperature 0, seed, token cap, parser and num_ctx {VERIFIER_NUM_CTX} "
             "through Ollama. Labels: DeepSeek V4 Pro's plain verdicts from the calibration "
             "(unusable judge replies left out). Rates are weighted back to the scorecard pool. "
             "*False reject*: of the checker's fails, the share the judge passes; *false accept*: "
             "of its passes, the share the judge fails. *Item* folds answerable, single_answer and "
             "standalone into one pass/fail. *both reject*: fail only when gemma and X both fail "
             "(the second model is asked only on the first one's fails; the verdicts are the same "
             "whichever goes first). *either rejects*: fail when either fails.", ""]
    for lang in ("th", "en"):
        lines += [f"## Headline: {'Thai' if lang == 'th' else 'English'}", "",
                  "| checker | answerable FR / FA / κ | single_answer FR / FA / κ | "
                  "standalone FR / FA / κ | item FR / FA | item pass (judge) |",
                  "|---|---|---|---|---|---|"]
        for name, vr in rows.items():
            mine = [r for r in vr if r.lang == lang]
            cells = []
            for check in cc.REJECT_CHECKS:
                m = metrics([r for r in mine if r.check == check])
                cells.append(f"{_pct(m['false_reject'])} / {_pct(m['false_accept'])} / "
                             f"{_k(m['kappa'])}")
            it = metrics(item_rows(mine))
            lines.append(f"| {name} | " + " | ".join(cells)
                         + f" | {_pct(it['false_reject'])} / {_pct(it['false_accept'])} | "
                           f"{_pct(it['pass_rate'])} ({_pct(it['judge_pass'])}) |")
        lines.append("")
    lines += ["## Cost", "",
              "| checker | VRAM | load s | s / with-lesson call | s / closed-book call | "
              "unusable replies | calls |", "|---|---:|---:|---:|---:|---:|---:|"]
    for label, model in MODELS:
        if label not in progress:
            continue
        t, m = timing(progress[label]), meta.get(label, {})
        vram = m.get("vram_bytes")
        lines.append(f"| {label} (`{model}`) | {'-' if vram is None else f'{vram / 2**30:.1f} GB'}"
                     f" | {m.get('load_s', 0):.1f} | {t.get(cc.WITH_LESSON, 0):.2f} | "
                     f"{t.get(cc.CLOSED_BOOK, 0):.2f} | {_pct(t['unusable'])} | {t['n']} |")
    lines.append("")
    for label in checkers:
        if label in (STORED, "gemma-rerun"):
            continue
        share = second_call_share(checkers[STORED], kept, labels)
        back = second_call_share(checkers[label], kept, labels)
        lines.append(f"- gemma + {label}, both reject: the second model is asked on "
                     f"{_pct(share)} of calls with gemma first, {_pct(back)} with {label} first.")
    if "gemma-rerun" in checkers:
        f = flips(checkers[STORED], checkers["gemma-rerun"])
        parts = [f"{c} {f[c][1]} of {f[c][0]}" for c in cc.CHECK_ROWS if c in f]
        lines += ["", "## Determinism", "",
                  "gemma3:4b rerun against its stored scorecard verdicts, verdicts that flipped: "
                  + "; ".join(parts) + "."]
    if meta.get("runtime"):
        lines += ["", "Runtime: " + "; ".join(f"{k} {v / 60:.1f} min"
                                             for k, v in meta["runtime"].items()) + "."]
    lines += ["", "## Every cell (each checker alone)", "",
              "| checker | check | lang | type | n | fails | agreement | κ | FR | FA | pass | "
              "judge pass |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in checkers:
        cells = grouped(rows[name], lambda r: (r.check, r.lang, r.qtype))
        for check in cc.CHECK_ROWS:
            for lang in ("th", "en"):
                for qtype in cc.TYPE_ROWS:
                    m = cells.get((check, lang, qtype))
                    if m is None:
                        continue
                    lines.append(
                        f"| {name} | {check} | {lang} | {qtype} | {m['n']} | {m['fails']} | "
                        f"{_pct(m['agreement'])} | {_k(m['kappa'])} | {_pct(m['false_reject'])} | "
                        f"{_pct(m['false_accept'])} | {_pct(m['pass_rate'])} | "
                        f"{_pct(m['judge_pass'])} |")
    lines.append("")
    if dropped:
        by: dict[tuple, int] = defaultdict(int)
        for s in dropped:
            by[s.item.stratum[:3]] += 1
        lines += ["Dropped from the sample (all gemma-passed): " + ", ".join(
            f"{lang}/{qtype}/{src} {n}" for (lang, qtype, src), n in sorted(by.items())) + ".", ""]
    if keep:
        lines += [keep.rstrip(), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Main


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv the arguments, or None for sys.argv
    @return the parsed arguments
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", action="store_true", help="print the subset and call count")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from disk")
    parser.add_argument("--target", type=int, default=None, help="subset size (default: all)")
    parser.add_argument("--models", nargs="*", default=None, help="labels to run (default: all)")
    parser.add_argument("--limit", type=int, default=None, help="at most this many calls each")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--report-file", type=Path, default=REPORT_FILE)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None,
         make_client: Callable[[str], Any] | None = None,
         loader: Callable[[str], dict] | None = None,
         unloader: Callable[[str], None] | None = None,
         busy: Callable[[], bool] = library_busy) -> int:
    """
    @param argv the arguments, or None for sys.argv
    @param make_client builds the checker client for an Ollama model; None for OllamaClient with
           the pipeline's verifier settings (tests pass fakes)
    @param loader loads a model and reports load_s and vram_bytes; None for load_model
    @param unloader unloads a model; None for unload_model
    @param busy says whether a library job is under way
    @return the exit status
    """
    args = parse_args(argv)
    pool = cc.load_pool()
    sample = cc.stratified_sample(pool)
    labels = judge_labels(sample, cc.done_rows(cc.PROGRESS_FILE))
    kept, dropped = subset(sample, args.target)
    jobs = checker_jobs(kept, labels)
    if args.limit is not None:
        jobs = jobs[:args.limit]
    print(f"{len(sample)} sampled, {len(kept)} kept ({len(dropped)} dropped), "
          f"{len(labels)} labelled calls, {len(jobs)} calls per model", flush=True)
    if args.plan:
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_file = args.out_dir / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    meta.setdefault("runtime", {})
    if not args.report_only:
        make_client = make_client or (lambda m: OllamaClient(m, DEFAULT_OLLAMA_URL,
                                                             num_ctx=VERIFIER_NUM_CTX))
        loader, unloader = loader or load_model, unloader or unload_model
        for label, model in MODELS:
            if args.models is not None and label not in args.models:
                continue
            wait_for_library(busy)
            print(f"{label}: loading {model}", flush=True)
            meta[label] = {**meta.get(label, {}), **loader(model), "model": model}
            t0 = time.perf_counter()
            run = run_model(jobs, make_client(model), args.out_dir / f"{label}.jsonl", busy=busy)
            meta["runtime"][label] = meta["runtime"].get(label, 0.0) + time.perf_counter() - t0
            print(f"{label}: {run}", flush=True)
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            if model != MODELS[0][1]:
                unloader(model)
    checkers = {STORED: stored_verdicts(kept)}
    progress = {}
    for label, _ in MODELS:
        path = args.out_dir / f"{label}.jsonl"
        if path.exists():
            progress[label] = cc.done_rows(path)
            checkers[label] = model_verdicts(progress[label])
    report = render_report(kept, dropped, labels, checkers, progress, meta,
                           cc.preserved_section(args.report_file, KEEP_SECTION))
    args.report_file.parent.mkdir(parents=True, exist_ok=True)
    args.report_file.write_text(report, encoding="utf-8")
    print(f"wrote {args.report_file}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
