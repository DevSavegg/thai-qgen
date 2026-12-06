"""
Speed table: what each speed knob buys, measured one configuration at a time on a quiet GPU.

    uv run python evaluation/speed_table.py                      # the six default configurations
    uv run python evaluation/speed_table.py --lessons th-dna en-dna --configs app sft-q4

Every configuration runs the same whole-lesson jobs (SPEED_LESSONS, N_ITEMS items each). Its first
job is a warm-up that loads the models; its load seconds are reported as the cold start, and the
timed jobs then run with the models already loaded, so the table compares the knobs, not model
swaps. Nothing else may use the GPU meanwhile (evaluation/scorecard.py runs jobs concurrently and its
times are not for speed comparisons). Jobs are saved under runs/speed/<config>/ so the report can be
rebuilt with --report-only.

The configurations answer the Q&A question "it's slow; how do you make it faster?": quantization
(Q4 vs Q8 of the fine-tuned model), the shorter prompt the fine-tune allows, the closed-book check
(it doubles the verifier calls) and the verifier itself (code checks only), each with its effect on
the pass rate so the speed-quality trade-off is visible.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

from qgen.pipeline import DEFAULT_OLLAMA_URL, JobRequest, run_job  # noqa: E402
from qgen.text import detect_language, normalize  # noqa: E402

LESSON_DIR = ROOT / "data" / "test" / "lessons"
"""The frozen test lessons."""

OUT_DIR = ROOT / "runs" / "speed"
"""Saved jobs, one folder per configuration."""

REPORT = ROOT / "evaluation" / "reports" / "speed_table.md"
"""The Markdown report."""

SPEED_LESSONS = ("th-dna", "th-earthquake", "th-magnet", "en-dna", "en-earthquake", "en-magnet")
"""Three Thai and three English test lessons on the same subjects, none of them dev lessons. Six
jobs per configuration keep the run near half an hour on a data-centre GPU."""

WARMUP_LESSON = "en-moon"
"""Lesson of the untimed warm-up job that loads each configuration's models."""

N_ITEMS = 6
"""Items per job, as in the scorecard."""


@dataclass(frozen=True)
class SpeedConfig:
    """
    One row of the speed table.

    @param name short label
    @param label what the row changes, for the report
    @param model Ollama model or qgen.llm alias of the generator
    @param style prompt style, "full" or "short"
    @param verifier verifier alias, or None for code checks only
    @param closed_book whether the closed-book (needs_lesson) verifier call runs
    """

    name: str
    label: str
    model: str
    style: str
    verifier: str | None = "typhoon"
    closed_book: bool = True


CONFIGS = (
    SpeedConfig("app", "Typhoon 4B Q4, full prompt, all checks (baseline)", "typhoon", "full"),
    SpeedConfig("app-no-book", "same, closed-book check off", "typhoon", "full", closed_book=False),
    SpeedConfig("app-code-checks", "same, verifier off (code checks only)", "typhoon", "full", verifier=None),
    SpeedConfig("sft-q4", "fine-tuned Q4, short prompt, all checks", "qgen-typhoon-sft", "short"),
    SpeedConfig("sft-q8", "fine-tuned Q8, short prompt, all checks", "qgen-typhoon-sft:q8", "short"),
    SpeedConfig("sft-code-checks", "fine-tuned Q4, short prompt, verifier off", "qgen-typhoon-sft", "short",
                verifier=None),
)
"""The default rows, in report order."""


def load_lesson(lesson_id: str) -> dict[str, Any]:
    """
    @param lesson_id a test lesson id
    @return id, title, lang and normalized text of data/test/lessons/<id>.json
    @throws FileNotFoundError if there is no such lesson
    """
    data = json.loads((LESSON_DIR / f"{lesson_id}.json").read_text(encoding="utf-8"))
    text = normalize(data["text"])
    return {"id": data.get("id") or lesson_id, "title": data.get("title"),
            "lang": data.get("lang") or detect_language(text), "text": text}


def run_one(config: SpeedConfig, lesson_id: str, seed: int) -> dict[str, Any]:
    """
    Runs one job for a configuration.

    @param config the configuration
    @param lesson_id the lesson
    @param seed the job seed
    @return JobResult.to_dict() plus the configuration
    """
    lesson = load_lesson(lesson_id)
    request = JobRequest(
        text=lesson["text"], lesson_id=lesson["id"], title=lesson["title"], lang=lesson["lang"],
        n_items=N_ITEMS, generator=config.model, style=config.style, seed=seed,
        verifier=config.verifier, embedder="bge-m3", closed_book=config.closed_book,
    )
    return run_job(request).to_dict() | {"config": config.__dict__}


def figures(job: dict[str, Any]) -> dict[str, Any]:
    """
    @param job a saved job
    @return its time per stage group, token counts, server timings and pass counts
    """
    stages = {stage["name"]: stage for stage in job["trace"]}
    generations = [stages["generate"]["info"]] if "generate" in stages else []
    generations += [s["info"]["generate"] for n, s in stages.items() if n.startswith("repair-") and "generate" in s["info"]]
    repair_s = sum(s["seconds"] for n, s in stages.items() if n.startswith("repair-"))
    return {
        "seconds": job["seconds"],
        "generate_s": stages.get("generate", {}).get("seconds", 0.0),
        "check_s": stages.get("check", {}).get("seconds", 0.0),
        "repair_s": repair_s,
        "load_s": sum(g.get("load_s", 0.0) for g in generations),
        "prompt_tokens": sum(g.get("prompt_tokens", 0) for g in generations),
        "completion_tokens": sum(g.get("completion_tokens", 0) for g in generations),
        "server_generate_s": sum(g.get("generate_s", 0.0) for g in generations),
        "server_prompt_s": sum(g.get("prompt_s", 0.0) for g in generations),
        "calls": sum(g.get("calls", 0) for g in generations),
        "planned": job["summary"]["n_planned"],
        "passed": job["summary"]["n_passed"],
    }


def gpu_name() -> str:
    """@return the GPU name nvidia-smi reports, or "unknown" """
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError, IndexError):
        return "unknown"


def run_all(configs: list[SpeedConfig], lessons: list[str], args: argparse.Namespace) -> None:
    """
    Runs every configuration in turn: one warm-up job, then the timed jobs.

    @param configs the configurations
    @param lessons the timed lessons
    @param args parsed command line (out_dir, seed)
    """
    for config in configs:
        folder = args.out_dir / config.name
        folder.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        warm = run_one(config, args.warmup, args.seed)
        (folder / "_warmup.json").write_text(json.dumps(warm, ensure_ascii=False), encoding="utf-8")
        print(f"[{config.name}] warm-up {time.perf_counter() - started:.0f} s "
              f"(load {figures(warm)['load_s']:.1f} s)", file=sys.stderr, flush=True)
        for lesson_id in lessons:
            job = run_one(config, lesson_id, args.seed)
            (folder / f"{lesson_id}.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
            f = figures(job)
            print(f"[{config.name}] {lesson_id}: {f['seconds']:.1f} s, {f['passed']}/{f['planned']} passed, "
                  f"load {f['load_s']:.1f} s", file=sys.stderr, flush=True)


def write_report(configs: list[SpeedConfig], lessons: list[str], args: argparse.Namespace) -> str:
    """
    Builds the report from the saved jobs.

    @param configs the configurations, in table order
    @param lessons the timed lessons
    @param args parsed command line (out_dir, report)
    @return the report text (also written to args.report)
    """
    def mean(values: list[float]) -> float | None:
        return statistics.fmean(values) if values else None

    def fmt(value: float | None, digits: int = 1) -> str:
        return "–" if value is None else f"{value:,.{digits}f}"

    rows, cold = [], []
    for config in configs:
        folder = args.out_dir / config.name
        jobs = [json.loads((folder / f"{lesson}.json").read_text(encoding="utf-8"))
                for lesson in lessons if (folder / f"{lesson}.json").exists()]
        if not jobs:
            continue
        figs = [figures(job) for job in jobs]
        passed, planned = sum(f["passed"] for f in figs), sum(f["planned"] for f in figs)
        rows.append({
            "config": config, "jobs": len(figs),
            "seconds": mean([f["seconds"] for f in figs]),
            "per_passed": sum(f["seconds"] for f in figs) / passed if passed else None,
            "generate_s": mean([f["generate_s"] for f in figs]),
            "check_s": mean([f["check_s"] for f in figs]),
            "repair_s": mean([f["repair_s"] for f in figs]),
            "prompt_per_call": sum(f["prompt_tokens"] for f in figs) / max(sum(f["calls"] for f in figs), 1),
            "tok_s": (sum(f["completion_tokens"] for f in figs) / sum(f["server_generate_s"] for f in figs)
                      if sum(f["server_generate_s"] for f in figs) else None),
            "prompt_tok_s": (sum(f["prompt_tokens"] for f in figs) / sum(f["server_prompt_s"] for f in figs)
                             if sum(f["server_prompt_s"] for f in figs) else None),
            "pass_rate": passed / planned if planned else None,
            "load_s": mean([f["load_s"] for f in figs]),
        })
        warm_path = folder / "_warmup.json"
        if warm_path.exists():
            warm = json.loads(warm_path.read_text(encoding="utf-8"))
            check = next((s for s in warm["trace"] if s["name"] == "check"), {"info": {}})
            cold.append((config, figures(warm)["load_s"], check["info"].get("stats", {}).get("seconds", {})))
    base = rows[0]["seconds"] if rows else None
    lines = [
        "# Speed table",
        "",
        f"Made by `evaluation/speed_table.py` on {time.strftime('%Y-%m-%d %H:%M')}: GPU {gpu_name()}, "
        f"{platform.system()}, Ollama at {DEFAULT_OLLAMA_URL}. Each row: {len(lessons)} whole-lesson jobs "
        f"({', '.join(lessons)}), {N_ITEMS} items each, one repair round, seed {args.seed}, models already "
        "loaded (one untimed warm-up job per row), nothing else on the GPU.",
        "",
        "| Configuration | Seconds per job | vs first row | Seconds per passed item | Generate | Check | Repair "
        "| Prompt tokens per call | Generation tokens/s | Prompt tokens/s | Pass rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ratio = f"{row['seconds'] / base:.2f}×" if base else "–"
        pass_text = "–" if row["pass_rate"] is None else f"{row['pass_rate']:.0%}"
        lines.append(
            f"| {row['config'].label} | {fmt(row['seconds'])} | {ratio} | {fmt(row['per_passed'])} "
            f"| {fmt(row['generate_s'])} | {fmt(row['check_s'])} | {fmt(row['repair_s'])} "
            f"| {fmt(row['prompt_per_call'], 0)} | {fmt(row['tok_s'])} | {fmt(row['prompt_tok_s'], 0)} "
            f"| {pass_text} |")
    lines += [
        "",
        "Generate, Check and Repair are seconds per job (the repair round regenerates and re-checks the "
        "failed slots). Pass rate: items passing every reject check after the repair round; without the "
        "verifier only the code checks can fail, so its pass rate is not comparable with the others.",
        "",
        "## Cold start",
        "",
        "Model load seconds in each row's warm-up job (the first job after the models were unloaded):",
        "",
        "| Configuration | Generator load (s) | Check-stage seconds by part |",
        "|---|---:|---|",
    ]
    for config, load_s, parts in cold:
        part_text = ", ".join(f"{k} {v:.1f}" for k, v in parts.items()) if parts else "–"
        lines.append(f"| {config.label} | {load_s:.1f} | {part_text} |")
    text = "\n".join(lines) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    """
    @param argv command-line arguments (None: sys.argv)
    @return the exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--configs", nargs="*", default=None, help="config names (default: all)")
    parser.add_argument("--lessons", nargs="*", default=list(SPEED_LESSONS))
    parser.add_argument("--warmup", default=WARMUP_LESSON)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    by_name = {c.name: c for c in CONFIGS}
    unknown = set(args.configs or []) - set(by_name)
    if unknown:
        parser.error(f"unknown configs: {', '.join(sorted(unknown))}")
    configs = [by_name[n] for n in args.configs] if args.configs else list(CONFIGS)
    if not args.report_only:
        run_all(configs, args.lessons, args)
    sys.stdout.reconfigure(encoding="utf-8")
    print(write_report(configs, args.lessons, args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
