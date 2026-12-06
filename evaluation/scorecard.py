"""
Generation scorecard: runs whole-lesson jobs over the frozen test lessons for one or more model
setups and writes the comparison report.

    uv run python evaluation/scorecard.py --config base=typhoon:full --config sft=qgen-typhoon-sft:short
    uv run python evaluation/scorecard.py --config qwen=qwen:full --lessons th-dna en-dna -n 6
    uv run python evaluation/scorecard.py --config app=typhoon:full --types single,multi,true_false --options 5

A setup is NAME=MODEL:STYLE (style "full" is the app's prompt, "short" the one the fine-tuned
model is trained on). Every job is saved as runs/scorecard/<name>/<lesson>.json (the whole
JobResult, prompts and replies included), so a rerun skips finished jobs and the report can be
rebuilt from disk with --report-only. Jobs run setup by setup, so Ollama loads each generator once
per setup instead of once per job.

The report has, per setup and language, with and without the dev lessons (prompts and thresholds
were tuned on those; evaluation/try_generate.py's DEV_LESSON_IDS): pass rate after the repair round
and in the first round, schema pass rate, the pass rate of every check in the first round, the
length-cue rates, how often the model's Bloom's/difficulty labels match the slot it was asked for,
chunk coverage, and the time and token figures; per question type (--types, --options), the
pass rates after the repair round and in the first round, with the key-position spread; and the
question forms (qgen.forms.classify, the form check's classifier): the form mix of the passed
single-answer stems with the What share, the form-follow rate (final items whose stem has the form
their slot asked for, --forms) and the pass rate per requested form.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

from qgen.forms import FORM_ORDER, classify  # noqa: E402
from qgen.pipeline import JobRequest, run_job, types_to_json  # noqa: E402
from qgen.schema import DEFAULT_OPTIONS, QuestionType  # noqa: E402
from qgen.text import detect_language, has_body_text, normalize  # noqa: E402

LESSON_DIR = ROOT / "data" / "test" / "lessons"
"""The 40 frozen test lessons (20 Thai, 20 English, same subjects)."""

OUT_DIR = ROOT / "runs" / "scorecard"
"""Where each job's JobResult JSON goes, one folder per setup."""

REPORT = ROOT / "evaluation" / "reports" / "scorecard.md"
"""The Markdown report."""

DEFAULT_VERIFIER = "typhoon"
"""
Verifier alias the scorecard uses unless --verifier says otherwise: the one the app uses
(qgen_api.presets.VERIFIER). The committed v2 reports were made with --verifier gemma.
"""

DEV_LESSON_IDS = ("th-photosynthesis", "en-photosynthesis", "th-cell", "en-cell")
"""Lessons the prompts and check thresholds were tuned on; the report also shows every figure
without them. Same list as evaluation/try_generate.py."""

DEFAULT_ITEMS = 6
"""Items per lesson. Six covers 3-8 chunks per lesson and keeps a 40-lesson run near one hour per
setup on the RTX 4060 (about 80 s per job with the verifier and one repair round)."""

REJECT_CHECKS = ("evidence", "evidence_length", "language", "banned_option", "length_cue",
                 "stem_echo", "answerable", "single_answer", "standalone", "duplicate")
"""Checks that reject an item, in the order the report lists them."""

WARN_CHECKS = ("needs_lesson",)
"""Checks that only warn (reported, never reject)."""


@dataclass(frozen=True)
class Setup:
    """
    One model setup in the comparison.

    @param name short label used in folders and tables (e.g. "base", "sft")
    @param model Ollama model or qgen.llm alias
    @param style prompt style, "full" or "short"
    """

    name: str
    model: str
    style: str


def parse_setup(text: str) -> Setup:
    """
    Parses NAME=MODEL:STYLE. The style is after the last colon, so model tags may contain colons.

    @param text e.g. "sft=qgen-typhoon-sft:short" or "base=hf.co/typhoon-ai/x-gguf:Q4_K_M:full"
    @return the setup
    @throws argparse.ArgumentTypeError if the text has no name, model or valid style
    """
    name, sep, rest = text.partition("=")
    model, colon, style = rest.rpartition(":")
    if not sep or not name or not colon or not model or style not in ("full", "short"):
        raise argparse.ArgumentTypeError(f"expected NAME=MODEL:STYLE with STYLE full|short, got {text!r}")
    return Setup(name=name, model=model, style=style)


def load_test_lesson(path: Path) -> dict[str, Any]:
    """
    Reads a data/test lesson JSON the way the CLI does.

    @param path the lesson file
    @return id, title, lang and the normalized text
    @throws ValueError if the file has no "text" field
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("text"), str):
        raise ValueError(f"{path} has no 'text' field")
    text = normalize(data["text"])
    return {"id": data.get("id") or path.stem, "title": data.get("title"),
            "lang": data.get("lang") or detect_language(text), "text": text}


def run_setup(setup: Setup, lessons: list[Path], args: argparse.Namespace) -> None:
    """
    Runs (or skips, when already saved) one job per lesson for a setup.

    @param setup the model setup
    @param lessons lesson files
    @param args parsed command line (n, seed, verifier, embedder, out_dir, repair_rounds)
    """
    folder = args.out_dir / setup.name
    folder.mkdir(parents=True, exist_ok=True)
    for number, path in enumerate(lessons, 1):
        out = folder / f"{path.stem}.json"
        if out.exists() and _same_request(out, setup, args):
            print(f"[{setup.name}] {number}/{len(lessons)} {path.stem}: done before", file=sys.stderr)
            continue
        lesson = load_test_lesson(path)
        request = JobRequest(
            text=lesson["text"], lesson_id=lesson["id"], title=lesson["title"], lang=lesson["lang"],
            n_items=args.n, generator=setup.model, style=setup.style, seed=args.seed,
            verifier=None if args.verifier == "none" else args.verifier,
            embedder=None if args.embedder == "none" else args.embedder,
            repair_rounds=args.repair_rounds, types=args.types, n_options=args.options,
            forms=args.forms,
        )
        started = time.perf_counter()
        result = run_job(request)
        data = result.to_dict() | {"setup": {"name": setup.name, "model": setup.model, "style": setup.style}}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)
        summary = result.summary()
        print(f"[{setup.name}] {number}/{len(lessons)} {path.stem}: {summary['n_passed']}/{summary['n_planned']} "
              f"passed in {time.perf_counter() - started:.0f} s", file=sys.stderr)


def _same_request(path: Path, setup: Setup, args: argparse.Namespace) -> bool:
    """
    @param path a saved job
    @param setup the setup it should belong to
    @param args the current command line
    @return whether the saved job used the same model, style, item count, seed and repair rounds
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    request = data.get("request") or {}
    return (data.get("setup", {}).get("model") == setup.model and request.get("style") == setup.style
            and request.get("n_items") == args.n and request.get("seed") == args.seed
            and request.get("repair_rounds") == args.repair_rounds
            and request.get("types") == types_to_json(args.types)
            and request.get("n_options", DEFAULT_OPTIONS) == args.options
            and bool(request.get("forms", False)) == bool(getattr(args, "forms", False)))


def job_figures(data: dict[str, Any]) -> dict[str, Any]:
    """
    Extracts the scorecard numbers from one saved job.

    @param data a saved JobResult dict
    @return planned/passed counts, per-check first-round counts, label matches, coverage, timing
    """
    summary = data["summary"]
    trace = {stage["name"]: stage for stage in data["trace"]}
    generation = [trace["generate"]["info"]] if "generate" in trace else []
    generation += [stage["info"]["generate"] for name, stage in trace.items()
                   if name.startswith("repair-") and "generate" in stage["info"]]
    passed_items = [item for item in data["items"] if item["passed"]]
    body_chunks = [chunk for chunk in data["chunks"] if has_body_text(chunk["text"])]
    first_gen = trace.get("generate", {}).get("info", {})
    return {
        "lesson_id": data["lesson_id"],
        "lang": data["lang"],
        "planned": summary["n_planned"],
        "passed": summary["n_passed"],
        "passed_first": summary["n_passed_first_round"],
        "unverified": summary["n_unverified"],
        "first_checks": summary["first_round_checks"],
        "key_longest": summary.get("key_longest_share"),
        "key_shortest": summary.get("key_shortest_share"),
        "items_requested": first_gen.get("items_requested", 0),
        "items_valid": first_gen.get("items_valid", 0),
        "label_mismatches": first_gen.get("label_mismatches", 0),
        "covered": len({item["chunk_index"] for item in passed_items}),
        "by_type": summary.get("by_type") or {"single": {
            "planned": summary["n_planned"], "passed": summary["n_passed"],
            "passed_first_round": summary["n_passed_first_round"]}},
        "key_positions": summary.get("key_positions") or {},
        "forms": form_figures(data),
        "body_chunks": len(body_chunks),
        "seconds": data["seconds"],
        "prompt_tokens": sum(g.get("prompt_tokens", 0) for g in generation),
        "completion_tokens": sum(g.get("completion_tokens", 0) for g in generation),
        "generate_s": sum(g.get("generate_s", 0.0) for g in generation),
        "calls": sum(g.get("calls", 0) for g in generation),
        "stage_seconds": {name: stage["seconds"] for name, stage in trace.items()},
    }


def form_figures(data: dict[str, Any]) -> dict[str, dict[str, int]]:
    """
    The question-form counts of one saved job (single-answer items only).

    @param data a saved JobResult dict
    @return "mix" (the classified form of every passed stem), "asked" (planned slots per form),
            "with_form" / "followed" (final items whose slot asked for a form / whose stem has it,
            per asked form) and "passed" (passed items per asked form)
    """
    forms = {name: {} for name in ("mix", "asked", "with_form", "followed", "passed")}

    def add(name: str, label: str) -> None:
        forms[name][label] = forms[name].get(label, 0) + 1

    for slot in data.get("slots", []):
        if slot.get("form"):
            add("asked", slot["form"])
    for entry in data.get("items", []):
        item = entry.get("item") or {}
        if item.get("type", "single") != "single":
            continue
        produced = classify(item.get("stem", ""))[1]
        if entry.get("passed"):
            add("mix", produced)
        asked = item.get("form")
        if asked:
            add("with_form", asked)
            if produced == asked:
                add("followed", asked)
            if entry.get("passed"):
                add("passed", asked)
    return forms


def aggregate(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Sums job figures into one table row.

    @param jobs figures from job_figures
    @return rates and means for the row (None where there is nothing to divide by)
    """
    def ratio(a: float, b: float) -> float | None:
        return a / b if b else None

    planned = sum(j["planned"] for j in jobs)
    checks: dict[str, dict[str, int]] = {}
    for job in jobs:
        for name, counts in job["first_checks"].items():
            entry = checks.setdefault(name, {"passed": 0, "failed": 0})
            entry["passed"] += counts["passed"]
            entry["failed"] += counts["failed"]
    longest = [j["key_longest"] for j in jobs if j["key_longest"] is not None]
    shortest = [j["key_shortest"] for j in jobs if j["key_shortest"] is not None]
    by_type: dict[str, dict[str, int]] = {}
    positions: dict[str, dict[str, int]] = {}
    for job in jobs:
        for name, counts in job.get("by_type", {}).items():
            entry = by_type.setdefault(name, {"planned": 0, "passed": 0, "passed_first_round": 0})
            for key in entry:
                entry[key] += counts.get(key, 0) or 0
        for group, counts in job.get("key_positions", {}).items():
            spread = positions.setdefault(group, {})
            for label, n in counts.items():
                spread[label] = spread.get(label, 0) + n
    forms: dict[str, dict[str, int]] = {}
    for job in jobs:
        for name, counts in job.get("forms", {}).items():
            total = forms.setdefault(name, {})
            for label, n in counts.items():
                total[label] = total.get(label, 0) + n
    mix = forms.get("mix", {})
    with_form = sum(forms.get("with_form", {}).values())
    return {
        "lessons": len(jobs),
        "planned": planned,
        "passed": sum(j["passed"] for j in jobs),
        "pass_rate": ratio(sum(j["passed"] for j in jobs), planned),
        "first_pass_rate": ratio(sum(j["passed_first"] for j in jobs), planned),
        "unverified": sum(j["unverified"] for j in jobs),
        "schema_rate": ratio(sum(j["items_valid"] for j in jobs), sum(j["items_requested"] for j in jobs)),
        "label_match": ratio(sum(j["items_valid"] - j["label_mismatches"] for j in jobs),
                             sum(j["items_valid"] for j in jobs)),
        "coverage": ratio(sum(j["covered"] for j in jobs), sum(j["body_chunks"] for j in jobs)),
        "checks": {name: ratio(c["passed"], c["passed"] + c["failed"]) for name, c in checks.items()},
        "key_longest": statistics.fmean(longest) if longest else None,
        "key_shortest": statistics.fmean(shortest) if shortest else None,
        "job_s": statistics.fmean(j["seconds"] for j in jobs) if jobs else None,
        "s_per_passed": ratio(sum(j["seconds"] for j in jobs), sum(j["passed"] for j in jobs)),
        "prompt_tokens_per_call": ratio(sum(j["prompt_tokens"] for j in jobs), sum(j["calls"] for j in jobs)),
        "tokens_per_s": ratio(sum(j["completion_tokens"] for j in jobs), sum(j["generate_s"] for j in jobs)),
        "by_type": {name: {**c, "pass_rate": ratio(c["passed"], c["planned"]),
                           "first_pass_rate": ratio(c["passed_first_round"], c["planned"])}
                    for name, c in by_type.items()},
        "key_positions": positions,
        "form_mix": mix,
        "what_share": ratio(mix.get("what", 0), sum(mix.values())),
        "form_follow_rate": ratio(sum(forms.get("followed", {}).values()), with_form),
        "form_pass_rates": {form: ratio(forms.get("passed", {}).get(form, 0), n)
                            for form, n in forms.get("asked", {}).items()},
    }


def _pct(value: float | None) -> str:
    """@param value a rate or None  @return it as a whole percentage, or an en dash"""
    return "–" if value is None else f"{value:.0%}"


def _num(value: float | None, digits: int = 0) -> str:
    """@param value a number or None  @param digits decimals  @return it formatted, or an en dash"""
    return "–" if value is None else f"{value:,.{digits}f}"


def write_report(setups: list[Setup], args: argparse.Namespace) -> str:
    """
    Builds the Markdown report from every saved job of the given setups.

    @param setups the setups to compare, in table order
    @param args parsed command line (out_dir, report, n, and verifier if given)
    @return the report text (also written to args.report)
    """
    rows: list[tuple[str, str, str, dict[str, Any]]] = []
    for setup in setups:
        jobs = [job_figures(json.loads(p.read_text(encoding="utf-8")))
                for p in sorted((args.out_dir / setup.name).glob("*.json"))]
        for lang in ("th", "en"):
            in_lang = [j for j in jobs if j["lang"] == lang]
            without_dev = [j for j in in_lang if j["lesson_id"] not in DEV_LESSON_IDS]
            if in_lang:
                rows.append((setup.name, lang, "all", aggregate(in_lang)))
            if without_dev and len(without_dev) < len(in_lang):   # only when a dev lesson is in the set
                rows.append((setup.name, lang, "without dev", aggregate(without_dev)))
    setup_text = ", ".join(f"`{s.name}` = `{s.model}` with the {s.style} prompt" for s in setups)
    lines = [
        "# Generation scorecard",
        "",
        f"Generated by `evaluation/scorecard.py` on {time.strftime('%Y-%m-%d %H:%M')}. Setups: {setup_text}. "
        f"{args.n} items per lesson (whole-lesson mode), one repair round, verifier "
        f"`{getattr(args, 'verifier', DEFAULT_VERIFIER)}`, "
        "duplicates with `bge-m3`. Dev lessons (prompts and thresholds were tuned on them): "
        + ", ".join(f"`{d}`" for d in DEV_LESSON_IDS) + ".",
        "",
        "## Pass rates and quality signals",
        "",
        "| Setup | Lang | Lessons | Items planned | Passed | Pass rate | First round | Schema valid "
        "| Labels match slot | Chunk coverage | Key longest | Key shortest |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, lang, subset, row in rows:
        label = lang if subset == "all" else f"{lang}, {subset}"
        lines.append(
            f"| {name} | {label} | {row['lessons']} | {row['planned']} | {row['passed']} | {_pct(row['pass_rate'])} "
            f"| {_pct(row['first_pass_rate'])} | {_pct(row['schema_rate'])} | {_pct(row['label_match'])} "
            f"| {_pct(row['coverage'])} | {_pct(row['key_longest'])} | {_pct(row['key_shortest'])} |")
    lines += [
        "",
        "Pass rate: items passing every reject check after the repair round, over items planned. "
        "Key longest / shortest: with no length cue each is about 25%.",
        "",
        "## First-round pass rate per check",
        "",
        "| Setup | Lang | " + " | ".join(REJECT_CHECKS + WARN_CHECKS) + " |",
        "|---|---|" + "---|" * len(REJECT_CHECKS + WARN_CHECKS),
    ]
    for name, lang, subset, row in rows:
        if subset != "all":
            continue
        lines.append(f"| {name} | {lang} | " + " | ".join(_pct(row["checks"].get(c)) for c in REJECT_CHECKS + WARN_CHECKS) + " |")
    lines += [
        "",
        "`needs_lesson` only warns: it fails when the verifier answers without the lesson.",
        "",
        "## Time and tokens",
        "",
        "| Setup | Lang | Seconds per job | Seconds per passed item | Prompt tokens per call | Generation tokens/s |",
        "|---|---|---|---|---|---|",
    ]
    for name, lang, subset, row in rows:
        if subset != "all":
            continue
        lines.append(f"| {name} | {lang} | {_num(row['job_s'])} | {_num(row['s_per_passed'], 1)} "
                     f"| {_num(row['prompt_tokens_per_call'])} | {_num(row['tokens_per_s'], 1)} |")
    lines += [
        "",
        "## Per question type",
        "",
        "| Setup | Lang | Type | Items planned | Passed | Pass rate | First round | Key positions |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, lang, subset, row in rows:
        if subset != "all":
            continue
        for qtype in QuestionType:
            counts = row["by_type"].get(qtype.value)
            if not counts:
                continue
            spread = "; ".join(
                f"{group}: " + " ".join(f"{label} {n}" for label, n in sorted(c.items()))
                for group, c in sorted(row["key_positions"].items())
                if group == qtype.value or group.startswith(f"{qtype.value}-"))
            lines.append(f"| {name} | {lang} | {qtype.value} | {counts['planned']} | "
                         f"{counts['passed']} | {_pct(counts['pass_rate'])} | "
                         f"{_pct(counts['first_pass_rate'])} | {spread or '–'} |")
    lines += ["", "Key positions: how often each letter holds a key (true/false: how many "
              "statements are true and false), summed over the kept items."]
    form_names = [form.value for form in FORM_ORDER]
    lines += [
        "",
        "## Question forms (single-answer items)",
        "",
        "| Setup | Lang | Passed | " + " | ".join(form_names) + " | other | What share | Form follow |",
        "|---|---|---|" + "---|" * (len(form_names) + 3),
    ]
    for name, lang, subset, row in rows:
        if subset != "all":
            continue
        mix = row["form_mix"]
        total = sum(mix.values())
        other = sum(n for label, n in mix.items() if label not in form_names)
        lines.append(f"| {name} | {lang} | {total} | "
                     + " | ".join(_pct(mix.get(f, 0) / total if total else None) for f in form_names)
                     + f" | {_pct(other / total if total else None)} | {_pct(row['what_share'])} "
                     f"| {_pct(row['form_follow_rate'])} |")
    lines += [
        "",
        "Form mix: the form of every passed single-answer stem (`qgen.forms.classify`; other: "
        "yes/no, fill-in and unclassified stems). Form follow: final items whose stem has the form "
        "their slot asked for (only with `--forms`).",
    ]
    rate_rows = [(name, lang, row) for name, lang, subset, row in rows
                 if subset == "all" and row["form_pass_rates"]]
    if rate_rows:
        lines += [
            "",
            "Pass rate per requested form (`--forms`): passed items over planned slots of the form.",
            "",
            "| Setup | Lang | " + " | ".join(form_names) + " |",
            "|---|---|" + "---|" * len(form_names),
        ]
        lines += [f"| {name} | {lang} | "
                  + " | ".join(_pct(row["form_pass_rates"].get(f)) for f in form_names) + " |"
                  for name, lang, row in rate_rows]
    unverified = sum(row["unverified"] for _, _, subset, row in rows if subset == "all")
    if unverified:
        lines += ["", f"**{unverified} kept items have no verifier checks** (the verifier failed during their job)."]
    text = "\n".join(lines) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    return text


def _parse_types(text: str):
    """
    @param text --types as qgen's CLI takes it ("single,multi" or "single=0.5,true_false=0.5")
    @return the list or mix
    @throws argparse.ArgumentTypeError if a type is unknown
    """
    from qgen.cli import parse_types

    return parse_types(text)


def main(argv: list[str] | None = None) -> int:
    """
    @param argv command-line arguments (None: sys.argv)
    @return the exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=parse_setup, action="append", required=True,
                        help="NAME=MODEL:STYLE, repeat to compare")
    parser.add_argument("--lessons", nargs="*", default=None, help="lesson ids (default: all 40)")
    parser.add_argument("-n", type=int, default=DEFAULT_ITEMS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verifier", default=DEFAULT_VERIFIER)
    parser.add_argument("--embedder", default="bge-m3")
    parser.add_argument("--repair-rounds", type=int, default=1)
    parser.add_argument("--types", type=_parse_types, default=None,
                        help='question types, e.g. "single,multi,true_false" (default single only)')
    parser.add_argument("--options", type=int, default=DEFAULT_OPTIONS,
                        help="options per single or multi question")
    parser.add_argument("--forms", action="store_true",
                        help="ask each single-answer question for a question form (qgen.forms)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from saved jobs")
    args = parser.parse_args(argv)
    lessons = sorted(LESSON_DIR.glob("*.json"))
    if args.lessons:
        wanted = set(args.lessons)
        lessons = [p for p in lessons if p.stem in wanted]
        missing = wanted - {p.stem for p in lessons}
        if missing:
            parser.error(f"unknown lessons: {', '.join(sorted(missing))}")
    if not args.report_only:
        for setup in args.config:
            run_setup(setup, lessons, args)
    sys.stdout.reconfigure(encoding="utf-8")
    print(write_report(args.config, args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
