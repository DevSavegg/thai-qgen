"""Tests for the scorecard's question-form figures (evaluation/scorecard.py), on a synthetic job."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("scorecard_forms", ROOT / "evaluation" / "scorecard.py")
scorecard = importlib.util.module_from_spec(_spec)
sys.modules["scorecard_forms"] = scorecard
_spec.loader.exec_module(scorecard)


def entry(stem, form, passed, qtype="single"):
    return {"item": {"type": qtype, "stem": stem, "form": form}, "passed": passed}


JOB = {
    "slots": [{"form": "why"}, {"form": "why"}, {"form": "what"}, {"form": None}],
    "items": [
        entry("Why do rivers slow down?", "why", True),
        entry("What do rivers carry?", "why", True),   # asked why, wrote what
        entry("What is a delta?", "what", False),
        entry("Rivers carry sand.", None, True, qtype="true_false"),
    ],
}


def test_form_figures_count_the_mix_follow_and_passes():
    forms = scorecard.form_figures(JOB)
    assert forms["mix"] == {"why": 1, "what": 1}  # passed single-answer stems only
    assert forms["asked"] == {"why": 2, "what": 1}
    assert forms["with_form"] == {"why": 2, "what": 1}
    assert forms["followed"] == {"why": 1, "what": 1}
    assert forms["passed"] == {"why": 2}


def test_aggregate_gives_what_share_follow_rate_and_pass_rate_per_form():
    base = {"planned": 3, "passed": 2, "passed_first": 2, "unverified": 0, "first_checks": {},
            "key_longest": None, "key_shortest": None, "items_requested": 3, "items_valid": 3,
            "label_mismatches": 0, "covered": 1, "body_chunks": 1, "seconds": 1.0,
            "prompt_tokens": 0, "completion_tokens": 0, "generate_s": 0.0, "calls": 1,
            "lesson_id": "x", "lang": "en"}
    row = scorecard.aggregate([base | {"forms": scorecard.form_figures(JOB)}])
    assert row["what_share"] == 0.5
    assert row["form_follow_rate"] == 2 / 3
    assert row["form_pass_rates"] == {"why": 1.0, "what": 0.0}
