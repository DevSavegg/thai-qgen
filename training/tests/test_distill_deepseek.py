"""
Tests for training/distill_deepseek.py: the plan (thinking share, forms, stable ids), the call order
for DeepSeek's prompt cache, the spend ledger and batch caps, the off-peak margin, the paired
comparison, and one call end to end with fake models. No network: the teacher and the verifier
are fakes, and the duplicate check runs on stems (embedder None).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qgen.llm import Budget, LLMResult
from qgen.schema import Bloom, Difficulty, QuestionForm, QuestionType
from qgen.text import chunk_lesson

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("distill_deepseek",
                                               ROOT / "training" / "distill_deepseek.py")
dd = importlib.util.module_from_spec(_spec)
sys.modules["distill_deepseek"] = dd
_spec.loader.exec_module(dd)

SENTENCES = [
    "Rivers carry sand and mud from the mountains down to the sea.",
    "Where a river meets the sea it slows down and drops its sand.",
    "Over many years the dropped sand builds a fan of land called a delta.",
    "Deltas have rich soil, so many farms and cities grow on them.",
]
TEXT = " ".join(SENTENCES * 3)


def passage(pid: str, lang: str = "en") -> dict:
    return {"id": pid, "lang": lang, "title": f"Rivers {pid}", "text": TEXT,
            "url": "https://example.org", "category": "geography"}


def chunks_for(n: int, lang: str) -> list:
    pairs = []
    for i in range(n):
        p = passage(f"{lang}-{i}", lang)
        for chunk in chunk_lesson(p["text"], p["id"], "en", max_tokens=400, min_tokens=20):
            pairs.append((p, chunk))
    return pairs


@pytest.fixture(scope="module")
def plan():
    chunks = {"th": chunks_for(40, "th"), "en": chunks_for(25, "en")}
    return dd.plan_calls(chunks, target_items=400, keep_rate=1.0, seed=0)


# --- the plan --------------------------------------------------------------------------------


def test_about_one_call_in_four_thinks_and_only_in_the_harder_band(plan):
    thinking = [c for c in plan if c.thinking]
    assert all(c.harder for c in thinking)
    assert 0.2 <= len(thinking) / len(plan) <= 0.3
    for qtype in QuestionType:
        group = [c for c in plan if c.question_type is qtype]
        assert any(c.thinking for c in group)  # spread over the types
    hard = {Bloom.APPLY, Bloom.ANALYZE}
    for call in plan:
        if call.harder:
            assert all(s.bloom in hard or s.difficulty is Difficulty.HARD for s in call.slots)


def test_the_thinking_share_does_not_change_the_calls_or_their_ids(plan):
    chunks = {"th": chunks_for(40, "th"), "en": chunks_for(25, "en")}
    plain = dd.plan_calls(chunks, target_items=400, keep_rate=1.0, seed=0, thinking_share=0.0)
    assert [c.call_id for c in plain] == [c.call_id for c in plan]
    assert [c.slots for c in plain] == [c.slots for c in plan]
    assert not any(c.thinking for c in plain)


def test_only_single_answer_slots_get_a_form(plan):
    for call in plan:
        for slot in call.slots:
            assert (slot.form is not None) == (call.question_type is QuestionType.SINGLE)


def test_cache_order_interleaves_groups_in_blocks(plan):
    calls = plan[:400]
    ordered = dd.cache_order(calls, block=8)
    assert sorted(c.call_id for c in ordered) == sorted(c.call_id for c in calls)
    key = lambda c: (c.lang, c.question_type, c.n_options)
    for group in {key(c) for c in calls}:  # plan order within a group
        assert [c.call_id for c in ordered if key(c) == group] == [
            c.call_id for c in calls if key(c) == group]
    runs = [1]  # consecutive calls of one group come in blocks
    for a, b in zip(ordered, ordered[1:]):
        runs[-1:] = [runs[-1] + 1] if key(a) == key(b) else [runs[-1], 1]
    assert max(runs) <= 2 * 8
    half = ordered[:len(ordered) // 2]  # a run cut halfway has covered every group
    for group in {key(c) for c in calls}:
        size = sum(key(c) == group for c in calls)
        done = sum(key(c) == group for c in half)
        assert done >= min(size, 8) or done >= size // 2 - 8, group
    n_groups = len({key(c) for c in calls})
    assert {key(c) for c in ordered[:n_groups * 8]} == {key(c) for c in calls}  # all start in round 1


def test_pair_calls_take_whole_harder_calls_to_exactly_the_slot_count(plan):
    done = {plan[0].call_id}
    pairs = dd.pair_calls(plan, done, skip=set(), per_lang=12)
    assert all(c.harder and c.call_id not in done for c in pairs)
    for lang in ("th", "en"):
        assert sum(len(c.slots) for c in pairs if c.lang == lang) == 12
    skipped = dd.pair_calls(plan, done, skip={pairs[0].call_id}, per_lang=12)
    assert pairs[0].call_id not in {c.call_id for c in skipped}


def test_forms_pilot_covers_every_form_in_both_languages(plan):
    calls = dd.forms_pilot_calls(plan, set())
    asked = {(s.form, c.lang) for c in calls for s in c.slots}
    available = {(s.form, c.lang) for c in plan if c.question_type is QuestionType.SINGLE
                 for s in c.slots}
    assert asked == available
    assert all(c.question_type is QuestionType.SINGLE for c in calls)


# --- spend: ledger, caps, off-peak -----------------------------------------------------------


def test_the_ledger_counts_failed_calls_and_orphans_per_batch():
    rows = [
        {"event": "start", "batch": "batch1", "job": "a"},
        {"event": "finish", "batch": "batch1", "job": "a", "cost_usd": 0.01, "finished": True},
        {"event": "start", "batch": "batch1", "job": "b"},
        {"event": "finish", "batch": "batch1", "job": "b", "cost_usd": 0.02, "finished": False},
        {"event": "start", "batch": "batch1", "job": "c"},  # the process was interrupted
        {"event": "start", "batch": "forms_pilot", "job": "a"},
        {"event": "finish", "batch": "forms_pilot", "job": "a", "cost_usd": 0.5},
    ]
    spent, orphans = dd.ledger_spent(rows, "batch1")
    assert orphans == 1
    assert spent == pytest.approx(0.03 + dd.ORPHAN_CALL_USD)
    assert dd.ledger_spent(rows, "batch2") == (0.0, 0)


def test_batches_carry_their_caps_and_budget_usd_can_only_lower_them():
    assert {name: b.cap_usd for name, b in dd.BATCHES.items()
            if name in ("batch1", "batch1_topup", "batch2", "calibration")} == {
        "batch1": 8.0, "batch1_topup": 4.0, "batch2": 0.0, "calibration": 2.0}
    assert dd.BATCHES["forms_pilot"].cap_usd + dd.BATCHES["thinking_pairs"].cap_usd < 1.0
    assert dd.parse_args(["--batch", "batch1"]).budget_usd == 8.0
    assert dd.parse_args(["--batch", "batch1", "--budget-usd", "3"]).budget_usd == 3.0
    assert dd.parse_args(["--batch", "batch1", "--budget-usd", "30"]).budget_usd == 8.0
    args = dd.parse_args(["--thinking-pairs"])
    assert args.batch == "thinking_pairs" and args.budget_usd == dd.BATCHES["thinking_pairs"].cap_usd
    for argv in (["--batch", "batch2"], ["--forms-pilot", "--thinking-pairs"], []):
        with pytest.raises(SystemExit):
            dd.parse_args(argv)
    assert dd.parse_args(["--dry-run"]).batch is None


def test_no_call_starts_in_or_just_before_peak_hours():
    monday = lambda h, m: datetime(2026, 11, 9, h, m, tzinfo=timezone.utc)  # noqa: E731
    assert dd.can_start(monday(0, 30))
    assert not dd.can_start(monday(0, 55))  # peak starts at 01:00
    assert not dd.can_start(monday(2, 0))
    assert dd.can_start(monday(4, 0)) and not dd.can_start(monday(5, 55))
    assert dd.can_start(datetime(2026, 11, 7, 2, 0, tzinfo=timezone.utc))  # Saturday


# --- one call end to end, with fakes ---------------------------------------------------------


class FakeTeacher:
    """Writes good single-answer items about the river text, echoing each slot's form."""

    model = "fake-teacher"
    write_order = "declared"
    prompt_layout = "shared_prefix"

    def __init__(self, thinking: bool):
        self.thinking = thinking
        self.messages = []

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        self.messages.append(messages)
        n = schema["properties"]["items"]["minItems"]
        forms = re.findall(r"form: (\w+)", messages[-1]["content"])
        good = [
            ("What do rivers carry down to the sea?", "sand and mud", SENTENCES[0],
             ["ice and snow", "salt and oil", "gold and silver"]),
            ("Why do farms grow on deltas?", "rich soil", SENTENCES[3],
             ["cold winds", "steep cliffs", "thin air"]),
            ("What landform does dropped sand build?", "a delta", SENTENCES[2],
             ["a glacier", "a canyon", "a dune"]),
        ]
        items = [{"form": forms[i] if i < len(forms) else None, "bloom": "apply",
                  "difficulty": "hard", "evidence": ev, "stem": stem, "correct_answer": key,
                  "distractors": wrong, "rationale": "The excerpt says so."}
                 for i, (stem, key, ev, wrong) in enumerate(good[:n])]
        usage = {"reply_thinking": self.thinking, "fallback_plain": False,
                 "finish_reasons": ["stop"], "reasoning_by_attempt": [0]}
        return LLMResult(json.dumps({"items": items}), self.model, 100, 60, 1.0, {}, usage)


class FakeVerifier:
    """Judges the known key right, open-book and closed-book, and every item stand-alone."""

    model = "fake-verifier"
    keys = {"sand and mud", "rich soil", "a delta"}

    def chat(self, messages, *, schema=None, temperature=0.0, max_tokens=None, seed=None):
        options = dict(re.findall(r"^([A-F])\. (.+)$", messages[-1]["content"], re.MULTILINE))
        right = [label for label, text in options.items() if text in self.keys] or ["A"]
        props = schema["properties"]
        reply = {"reasoning": "ok"}
        if "supported" in props:
            reply["supported"] = {label: label in right for label in props["supported"]["required"]}
        if "best_option" in props:
            reply["best_option"] = right[0]
        if "confidence" in props:
            reply["confidence"] = "low"
        if "self_contained" in props:
            reply.update(context_reason="", self_contained=True, example_trivia=False)
        return LLMResult(json.dumps(reply), self.model, 50, 10, 0.1, {})


def single_call(plan, harder=True):
    """@return an English single-answer call of the band (the fakes write English items)"""
    for call in plan:
        if (call.question_type is QuestionType.SINGLE and call.harder == harder
                and call.lang == "en" and call.n_options == 4 and 2 <= len(call.slots) <= 3):
            return call
    raise AssertionError("no such call")


def test_run_call_passes_the_plans_thinking_and_a_pair_side_overrides_it(plan):
    call = single_call(plan)
    seen = []

    def teacher(thinking):
        seen.append(thinking)
        return FakeTeacher(thinking)

    dd.run_call(call, Budget(1.0), 0, teacher_factory=teacher, verifier_factory=FakeVerifier)
    dd.run_call(call, Budget(1.0), 0, teacher_factory=teacher, verifier_factory=FakeVerifier,
                thinking=True)
    dd.run_call(call, Budget(1.0), 0, teacher_factory=teacher, verifier_factory=FakeVerifier,
                thinking=False)
    assert seen == [call.thinking, True, False]


def test_a_finished_call_keeps_its_items_and_writes_band_mode_and_forms(plan):
    call = single_call(plan)
    outcome = dd.run_call(call, Budget(1.0), 0, teacher_factory=FakeTeacher,
                          verifier_factory=FakeVerifier, thinking=True)
    assert outcome.error is None and outcome.reports
    assert outcome.report_slots == list(range(len(outcome.reports)))
    dd.finish(outcome, {}, None)
    assert outcome.kept
    line = dd.make_progress_line(outcome, "batch1")
    assert line["batch"] == "batch1" and line["thinking"] is True
    assert line["slot_band"] == "harder" and line["reply_thinking"] is True
    assert line["fallback_plain"] is False and line["finish_reasons"] == ["stop"]
    assert {f["planned"] for f in line["forms"]} <= {f.value for f in QuestionForm}
    record = dd.make_record(outcome)
    assert record["thinking"] is True and record["slot_band"] == "harder"
    assert record["type"] == "single" and record["n_options"] == call.n_options


def test_a_pair_line_holds_both_sides_for_the_review_sheet(plan):
    call = single_call(plan)
    sides = {}
    for side in ("thinking", "plain"):
        outcome = dd.run_call(call, Budget(1.0), 0, teacher_factory=FakeTeacher,
                              verifier_factory=FakeVerifier, thinking=side == "thinking")
        dd.finish(outcome, {}, None)
        sides[side] = dd.side_record(outcome)
    line = dd.pair_line(call, sides)
    assert line["pair_id"] == call.call_id and line["passage"] == call.chunk.text
    assert len(line["slots"]) == len(call.slots)
    for side in ("thinking", "plain"):
        record = line["sides"][side]
        assert record["thinking_asked"] is (side == "thinking")
        assert len(record["slots"]) == len(call.slots)
        first = record["slots"][0]
        assert {"item", "checks", "failed_checks", "passed_checks", "kept"} <= set(first)
        assert record["kept"] == len(record["kept_items"]) > 0
    summary = dd.summarize_pairs([line], {"calls": 2})
    assert summary["pairs"] == 1 and summary["slots"] == len(call.slots)
    assert summary["thinking"]["items_kept"] == summary["plain"]["items_kept"]
    assert summary["slot_outcomes"]["both_kept"] == summary["thinking"]["items_kept"]


# --- figures ---------------------------------------------------------------------------------


def progress_line(call_id, *, finished=True, cost=0.01, kept=1, requested=2, thinking=False,
                  hit=0, miss=100):
    return {"call_id": call_id, "finished": finished, "cost_usd": cost, "kept": kept if finished else 0,
            "requested": requested, "valid": requested, "passed_checks": kept, "thinking": thinking,
            "type": "single", "lang": "en", "seconds": 10.0, "failed_checks": {}, "item_errors": [],
            "generation_usage": {"cost_usd": cost, "cache_hit_tokens": hit, "cache_miss_tokens": miss},
            "verifier_usage": {"cost_usd": 0.0}}


def test_figures_count_failed_calls_spend_in_the_cost_per_kept_item():
    lines = [progress_line("a|single-4|plain", cost=0.01, kept=2, hit=300, miss=100),
             progress_line("b|single-4|think", finished=False, cost=0.05, thinking=True)]
    figures = dd.group_figures(lines)
    assert figures["calls"] == 1 and figures["failed_calls"] == 1
    assert figures["cost_usd"] == pytest.approx(0.06)
    assert figures["failed_calls_cost_usd"] == pytest.approx(0.05)
    assert figures["cost_per_kept_item_usd"] == pytest.approx(0.03)
    assert figures["items_requested"] == 2  # the failed call runs again; its items count then
    assert figures["generation_cache_hit_share"] == pytest.approx(300 / 500)
    assert dd.line_band(lines[1]) == "harder" and dd.line_band(lines[0]) == "easier"


def test_the_summary_projects_with_thinking_off_and_as_planned(plan):
    lines = [progress_line(f"p{i}|single-4|plain", cost=0.002, kept=2) for i in range(5)]
    lines += [progress_line(f"t{i}|single-4|think", cost=0.01, kept=2, thinking=True)
              for i in range(5)]
    summary = dd.summarize(lines, [], plan, 3, {})
    projections = summary["projections"]
    assert projections["thinking_off"]["cost_per_kept_item_usd"] == pytest.approx(0.001)
    share = projections["as_planned"]["thinking_share_of_items"]
    assert 0.15 < share < 0.35
    assert projections["as_planned"]["cost_per_kept_item_usd"] == pytest.approx(
        0.001 * (1 - share) + 0.005 * share)
    assert summary["projection"] == projections["as_planned"]
    assert set(summary["all_runs"]["by_mode"]) == {"thinking", "plain"}


def test_kept_true_false_statements_are_found_by_their_statement(plan):
    from qgen.schema import GeneratedTrueFalse

    call = next(c for c in plan if c.question_type is QuestionType.TRUE_FALSE)
    outcome = dd.CallOutcome(call, None)
    outcome.kept = [GeneratedTrueFalse(bloom="remember", difficulty="easy", evidence="e",
                                       statement="Rivers carry sand.", is_true=True, rationale="r")]
    assert dd.kept_texts(outcome) == {"Rivers carry sand."}
