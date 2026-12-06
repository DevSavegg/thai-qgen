"""
Tests for the evaluation scripts evaluation/scorecard.py and evaluation/review_sheet.py, on synthetic
saved jobs (no Ollama, no network).
"""

import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    """
    @param name a script's file name without .py
    @return the script loaded as a module
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / "evaluation" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scorecard = _load("scorecard")
review_sheet = _load("review_sheet")


def make_job(lesson_id, lang, passed_flags, *, seconds=60.0, label_mismatches=0):
    """
    @param lesson_id the lesson id
    @param lang "th" or "en"
    @param passed_flags one bool per planned item: whether it passed
    @param seconds the job's wall time
    @param label_mismatches generated items whose labels differ from their slot
    @return a dict shaped like JobResult.to_dict() with the fields the scripts read
    """
    text = "Heading\n" + " ".join(f"Sentence {i} is here." for i in range(10))
    n = len(passed_flags)
    items = []
    for slot, passed in enumerate(passed_flags):
        start = text.index(f"Sentence {slot}")
        items.append({
            "slot": slot, "round": 0, "chunk_index": slot % 2, "passed": passed,
            "evidence_span": {"start": start, "end": start + 20},
            "item": {"bloom": "remember", "difficulty": "easy", "evidence": text[start:start + 20],
                     "stem": f"Question {slot}?", "options": ["a", "b", "c", "d"], "answer_index": slot % 4,
                     "rationale": "Because."},
        })
    half = len(text) // 2
    checks = {"answerable": {"passed": n, "failed": 0}, "single_answer": {"passed": sum(passed_flags), "failed": n - sum(passed_flags)}}
    return {
        "lesson_id": lesson_id, "lang": lang, "title": lesson_id, "seconds": seconds,
        "summary": {"n_planned": n, "n_passed": sum(passed_flags), "n_passed_first_round": sum(passed_flags),
                    "n_unverified": 0, "first_round_checks": checks,
                    "key_longest_share": 0.25, "key_shortest_share": 0.25},
        "trace": [{"name": "generate", "seconds": 10.0,
                   "info": {"items_requested": n, "items_valid": n, "label_mismatches": label_mismatches,
                            "prompt_tokens": 1000 * n, "completion_tokens": 100 * n, "generate_s": 2.0 * n, "calls": n}}],
        "chunks": [{"id": f"{lesson_id}#0", "index": 0, "start": 0, "end": half, "text": text[:half]},
                   {"id": f"{lesson_id}#1", "index": 1, "start": half, "end": len(text), "text": text[half:]}],
        "items": items,
        "request": {"style": "short", "n_items": n, "seed": 0, "repair_rounds": 1},
    }


# --- scorecard -------------------------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("sft=qgen-typhoon-sft:short", ("sft", "qgen-typhoon-sft", "short")),
    ("base=hf.co/typhoon-ai/x-gguf:Q4_K_M:full", ("base", "hf.co/typhoon-ai/x-gguf:Q4_K_M", "full")),
])
def test_parse_setup_keeps_colons_in_model_tags(text, expected):
    setup = scorecard.parse_setup(text)
    assert (setup.name, setup.model, setup.style) == expected


@pytest.mark.parametrize("text", ["sft", "sft=model", "sft=model:medium", "=model:full"])
def test_parse_setup_rejects_malformed_text(text):
    with pytest.raises(argparse.ArgumentTypeError):
        scorecard.parse_setup(text)


def test_aggregate_sums_jobs_into_rates():
    jobs = [scorecard.job_figures(make_job("th-a", "th", [True, False, True, True])),
            scorecard.job_figures(make_job("th-b", "th", [False, False], label_mismatches=1))]
    row = scorecard.aggregate(jobs)
    assert row["planned"] == 6 and row["passed"] == 3
    assert row["pass_rate"] == pytest.approx(0.5)
    assert row["label_match"] == pytest.approx(5 / 6)
    assert row["checks"]["single_answer"] == pytest.approx(0.5)
    assert row["prompt_tokens_per_call"] == pytest.approx(1000)
    assert row["coverage"] == pytest.approx(2 / 4)   # job a covers both chunks, job b none


def test_report_lists_each_setup_with_and_without_dev_lessons(tmp_path):
    for name, lesson in (("th-cell", "th"), ("th-dna", "th"), ("en-dna", "en")):
        folder = tmp_path / "sft"
        folder.mkdir(exist_ok=True)
        (folder / f"{name}.json").write_text(json.dumps(make_job(name, lesson, [True, False])), encoding="utf-8")
    args = argparse.Namespace(out_dir=tmp_path, report=tmp_path / "report.md", n=2)
    text = scorecard.write_report([scorecard.Setup("sft", "qgen-typhoon-sft", "short")], args)
    assert "| sft | th | 2 |" in text and "| sft | th, without dev | 1 |" in text and "| sft | en | 1 |" in text


# --- review sheet ----------------------------------------------------------------------------


def test_sample_spreads_questions_over_lessons():
    questions = [{"lesson_id": lesson, "n": i} for lesson in "abc" for i in range(5)]
    picked = review_sheet.sample(questions, 6, random.Random(0))
    counts = {lesson: sum(q["lesson_id"] == lesson for q in picked) for lesson in "abc"}
    assert len(picked) == 6 and set(counts.values()) == {2}


def test_build_then_score_round_trip(tmp_path):
    for setup in ("base", "sft"):
        folder = tmp_path / "runs" / setup
        folder.mkdir(parents=True)
        for lesson, lang in (("th-dna", "th"), ("en-dna", "en"), ("th-cell", "th")):
            (folder / f"{lesson}.json").write_text(json.dumps(make_job(lesson, lang, [True] * 4)), encoding="utf-8")
    out = tmp_path / "review"
    review_sheet.main(["build", "--setup", "base", "--setup", "sft", "--per-cell", "3", "--repeats", "2",
                       "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(out)])
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    page = (out / "review.html").read_text(encoding="utf-8")
    assert len(key["questions"]) == 14                       # 2 setups x 2 langs x 3 + 2 repeats
    assert all(q["lesson_id"] != "th-cell" for q in key["questions"].values())   # dev lesson never sampled
    assert '"setup"' not in page and "sft" not in page.split("const ITEMS")[1]    # blind
    scores = tmp_path / "scores.csv"
    with open(scores, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_id", *review_sheet.FIELDS, "note", "seconds"])
        for rid, meta in key["questions"].items():
            usable = "yes" if meta["setup"] == "sft" else "no"
            writer.writerow([rid, "yes", "yes", "yes", "3", "2", usable, "", "30"])
    results = tmp_path / "results.md"
    assert review_sheet.main(["score", str(scores), "--out-dir", str(out), "--results", str(results)]) == 0
    text = results.read_text(encoding="utf-8")
    assert "| sft | th | 3 | 100% |" in text and "| base | en | 3 | 0% |" in text
    assert "| usable | 2 of 2 |" in text


def test_score_refuses_scores_from_another_sheet(tmp_path):
    out = tmp_path / "review"
    out.mkdir()
    (out / "key.json").write_text(json.dumps({"sheet_id": "x", "setups": ["sft"], "questions": {"Q01": {}}}), encoding="utf-8")
    scores = tmp_path / "scores.csv"
    scores.write_text("review_id,key_correct\nQ99,yes\n", encoding="utf-8")
    assert review_sheet.main(["score", str(scores), "--out-dir", str(out), "--results", str(tmp_path / "r.md")]) == 1
