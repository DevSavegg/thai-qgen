"""
Tests for the v2 training-data rules of training/build_sft.py: every question type in the rows,
form labels on single-answer items, the SciQ What down-sampling, and the per-type readiness
rules. No network, no tokenizer.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

from qgen.schema import (
    GeneratedMCQ,
    GeneratedTrueFalse,
    QuestionForm,
    QuestionType,
    generated_item_model,
)

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_sft_v2", ROOT / "training" / "build_sft.py")
build_sft = importlib.util.module_from_spec(_spec)
sys.modules["build_sft_v2"] = build_sft
_spec.loader.exec_module(build_sft)

PASSAGE = "Rivers carry sand to the sea. Where a river meets the sea it slows down and drops sand."


def single(stem: str, form=None) -> GeneratedMCQ:
    return GeneratedMCQ(form=form, bloom="remember", difficulty="easy",
                        evidence="Rivers carry sand to the sea.", stem=stem,
                        correct_answer="sand", distractors=["ice", "salt", "gold"],
                        rationale="The passage says so.")


def source_record(items, *, source="sciq", lang="en", qtype=QuestionType.SINGLE, n_options=4,
                  pid="p1", thinking=False):
    return build_sft.SourceRecord(
        source=source, passage_id=pid, group_key=pid, lang=lang, title=None, heading=None,
        passage=PASSAGE, items=items, license="test", file="x.jsonl", question_type=qtype,
        n_options=n_options, thinking=thinking)


def test_single_items_are_labelled_with_their_stems_form():
    labelled = build_sft.labelled(single("Why does a river drop its sand?"))
    assert labelled.form is QuestionForm.WHY
    assert build_sft.labelled(single("Is sand carried to the sea?")).form is None
    statement = GeneratedTrueFalse(bloom="remember", difficulty="easy", evidence="e",
                                   statement="Rivers carry sand.", is_true=True, rationale="r")
    assert build_sft.labelled(statement) is statement


def test_sciq_what_rows_are_dropped_until_what_is_at_most_the_cap():
    what = [source_record([single(f"What do rivers carry {i}?")], pid=f"w{i}") for i in range(8)]
    why = [source_record([single(f"Why do rivers slow down {i}?")], pid=f"y{i}") for i in range(2)]
    deepseek_what = [source_record([single("What does the sea receive?")], source="deepseek",
                                   pid="d1")]
    records = what + why + deepseek_what
    stats = build_sft.BuildStats()
    kept = build_sft.downsample_what(records, seed=0, stats=stats)
    what_n, total = build_sft.english_what_share(kept)
    assert what_n / total <= build_sft.MAX_EN_WHAT_SHARE
    assert all(r in kept for r in why + deepseek_what)  # only SciQ What rows go
    assert stats.what_downsampled["rows_dropped"] == len(records) - len(kept)
    assert stats.what_downsampled["en_what_share_before"] == 9 / 11
    assert build_sft.downsample_what(records, seed=0, stats=build_sft.BuildStats()) == kept


def test_thai_rows_are_never_down_sampled():
    records = [source_record([single("ทรายคืออะไร")], lang="th", pid=f"t{i}") for i in range(5)]
    assert build_sft.downsample_what(records, seed=0, stats=build_sft.BuildStats()) == records


def test_the_form_mix_counts_single_answer_items_per_language():
    records = [source_record([single("What is sand?"), single("Why is sand dropped?")]),
               source_record([single("ทรายคืออะไร")], lang="th", pid="t")]
    mix = build_sft.form_mix(records)
    assert mix == {"en": {"what": 1, "why": 1}, "th": {"what": 1}}


def test_rows_carry_type_option_count_and_thinking():
    model = generated_item_model(QuestionType.MULTI, 4)
    item = model(bloom="remember", difficulty="easy", evidence="Rivers carry sand to the sea.",
                 stem="What do rivers carry? (Select all that apply.)", correct_answers=["sand"],
                 distractors=["ice", "salt", "gold"], rationale="r")
    row = build_sft.training_row(source_record([item], source="deepseek", qtype=QuestionType.MULTI,
                                               thinking=True))
    assert (row["type"], row["n_options"], row["thinking"]) == ("multi", 4, True)
    completion = json.loads(row["completion"][0]["content"])
    assert completion["items"][0]["correct_answers"] == ["sand"]
    labelled = build_sft.labelled(single("Why does a river drop its sand?"))
    row = build_sft.training_row(source_record([labelled]))
    assert "why" in row["prompt"][-1]["content"]
    assert json.loads(row["completion"][0]["content"])["items"][0]["form"] == "why"


def test_readiness_names_missing_types_thin_thai_and_option_counts():
    types = Counter({("single", 4, "th"): 200, ("single", 4, "en"): 100})
    problems = build_sft.type_problems(types)
    assert any("multi train rows" in p for p in problems)
    assert any("true_false train rows" in p for p in problems)
    assert any("single-2" in p for p in problems)
    thin = Counter({("multi", k, "en"): 60 for k in range(3, 7)} | {("multi", 4, "th"): 5})
    assert any("Thai is" in p and "multi" in p for p in build_sft.type_problems(thin))
    full = Counter()
    for qtype, (low, high) in build_sft.OPTION_LIMITS.items():
        for k in range(low, high + 1):
            full[(qtype.value, k, "th")] = 40
            full[(qtype.value, k, "en")] = 20
    assert build_sft.type_problems(full) == []
