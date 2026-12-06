"""
Tests for evaluation/compare_checkers.py: the judge labels, the reject-keeping subset and its
weights, the two-model rules, the metrics against the judge, verdict flips, the second-call share
and a model run that resumes and waits for the library. No network: the checker is a fake client.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    """
    @param name the module name
    @param path its file
    @return the loaded module
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return sys.modules[name]


cmp = _load("compare_checkers", ROOT / "evaluation" / "compare_checkers.py")
tcc = _load("_calibrate_checker_tests", ROOT / "evaluation" / "tests" / "test_calibrate_checker.py")
cc = cmp.cc


def sampled(pid: str, rejected: bool, weight: float = 1.0, lang: str = "en"):
    """
    @param pid the item id
    @param rejected whether gemma rejected it (answerable failed)
    @param weight its sampling weight
    @param lang its language
    @return a Sampled single-answer item compared on the with-lesson call
    """
    return cc.Sampled(tcc.pool_item(pid, lang, "single", "v2", rejected), weight)


def verdict(passed: bool, judge: bool, weight: float = 1.0, check: str = "answerable",
            item: str = "a") -> "cmp.Verdict":
    """
    @return a Verdict on an English single-answer item
    """
    return cmp.Verdict(check, "en", "single", item, weight, passed, judge)


def test_judge_labels_skip_unusable_replies():
    s = [sampled("a", False), sampled("b", False), sampled("c", False)]
    rows = {cc.Job(s[0].item, cc.WITH_LESSON, cc.PLAIN).key:
            {"results": {"answerable": True, "single_answer": False}, "unusable": False},
            cc.Job(s[1].item, cc.WITH_LESSON, cc.PLAIN).key:
            {"results": {"answerable": False, "single_answer": False}, "unusable": True}}
    labels = cmp.judge_labels(s, rows)
    assert labels == {("a", cc.WITH_LESSON): {"answerable": True, "single_answer": False}}


def test_subset_keeps_every_reject_and_reweights_the_passes():
    sample = ([sampled(f"r{i}", True, 2.0) for i in range(4)]
              + [sampled(f"p{i}", False, 3.0) for i in range(10)])
    kept, dropped = cmp.subset(sample, 6)
    assert len(kept) == 6 and len(dropped) == 8
    assert {s.item.id for s in kept if s.item.rejected} == {"r0", "r1", "r2", "r3"}
    assert all(not s.item.rejected for s in dropped)
    # the passed stratum keeps its pool weight in total: 10 x 3 = 2 x 15
    assert sum(s.weight for s in kept if not s.item.rejected) == pytest.approx(30.0)
    assert [s.weight for s in kept if s.item.rejected] == [2.0] * 4
    assert cmp.subset(sample, None) == (sample, [])
    assert cmp.subset(sample, 6) == (kept, dropped)


def test_rules_combine_verdicts():
    a = {("x", "answerable"): False, ("y", "answerable"): False, ("z", "answerable"): True}
    b = {("x", "answerable"): True, ("y", "answerable"): False, ("z", "answerable"): False}
    assert cmp.combine(a, b, "both_reject") == {("x", "answerable"): True,
                                                ("y", "answerable"): False,
                                                ("z", "answerable"): True}
    assert cmp.combine(a, b, "either_rejects") == {("x", "answerable"): False,
                                                   ("y", "answerable"): False,
                                                   ("z", "answerable"): False}
    with pytest.raises(ValueError):
        cmp.combine(a, b, "majority")


def test_metrics_rates_are_conditional_on_the_checker_and_weighted():
    rows = [verdict(False, True, 3.0), verdict(False, False), verdict(True, True),
            verdict(True, False)]
    m = cmp.metrics(rows)
    assert m["n"] == 4 and m["fails"] == 2
    assert m["false_reject"] == pytest.approx(3 / 4)
    assert m["false_accept"] == pytest.approx(1 / 2)
    assert m["pass_rate"] == pytest.approx(2 / 6)
    assert m["judge_pass"] == pytest.approx(4 / 6)
    assert m["agreement"] == pytest.approx(2 / 6)


def test_item_rows_fold_reject_checks_and_ignore_the_warning():
    rows = [verdict(True, True, check="answerable"), verdict(False, True, check="single_answer"),
            verdict(False, False, check="needs_lesson"),
            verdict(True, True, check="answerable", item="b"),
            verdict(True, False, check="needs_lesson", item="b")]
    by_id = {r.item_id: r for r in cmp.item_rows(rows)}
    assert (by_id["a"].passed, by_id["a"].judge) == (False, True)
    assert (by_id["b"].passed, by_id["b"].judge) == (True, True)


def test_flips_and_second_call_share():
    a = {("x", "answerable"): True, ("x", "single_answer"): False, ("y", "answerable"): True}
    b = {("x", "answerable"): False, ("x", "single_answer"): False}
    assert cmp.flips(a, b) == {"answerable": [1, 1], "single_answer": [1, 0]}
    kept = [sampled("x", False, 1.0), sampled("y", False, 3.0)]
    labels = {("x", cc.WITH_LESSON): {}, ("y", cc.WITH_LESSON): {}}
    assert cmp.second_call_share(a, kept, labels) == pytest.approx(1 / 4)


def test_run_model_waits_for_the_library_and_resumes(tmp_path):
    jobs = [cc.Job(sampled(pid, False).item, cc.WITH_LESSON, cc.PLAIN) for pid in "ab"]
    checker = tcc.FakeJudge()
    busy = iter([True, False, False])
    slept = []
    progress = tmp_path / "m.jsonl"
    run = cmp.run_model(jobs[:1], checker, progress, busy=lambda: next(busy), sleep=slept.append)
    assert run == {"done": 1, "failed": 0, "skipped": 0} and slept == [cmp.BUSY_WAIT_S]
    run = cmp.run_model(jobs, checker, progress, busy=lambda: False)
    assert run == {"done": 1, "failed": 0, "skipped": 1} and len(checker.calls) == 2
    # the checker got the app's own prompt
    assert checker.calls[0] == cc.verifier_messages(jobs[0].item.item, jobs[0].item.chunk, "en")
    rows = cc.done_rows(progress)
    assert all("wall_s" in r and "cost_usd" not in r for r in rows.values())
    assert cmp.model_verdicts(rows)[("a", "answerable")] is True
    assert cmp.timing(rows)["n"] == 2 and cmp.timing(rows)["unusable"] == 0


def test_report_has_every_rule_and_keeps_the_recommendation(tmp_path):
    kept = [sampled("a", True), sampled("b", False)]
    labels = {("a", cc.WITH_LESSON): {"answerable": True, "single_answer": True},
              ("b", cc.WITH_LESSON): {"answerable": True, "single_answer": True}}
    progress = tmp_path / "typhoon.jsonl"
    jobs = [cc.Job(s.item, cc.WITH_LESSON, cc.PLAIN) for s in kept]
    cmp.run_model(jobs, tcc.FakeJudge(), progress, busy=lambda: False)
    rows = cc.done_rows(progress)
    checkers = {cmp.STORED: cmp.stored_verdicts(kept), "typhoon": cmp.model_verdicts(rows)}
    report = tmp_path / "r.md"
    report.write_text("# old\n\n## Recommendation\n\nKeep this.\n", encoding="utf-8")
    text = cmp.render_report(kept, [], labels, checkers, {"typhoon": rows},
                             {"typhoon": {"load_s": 1.0, "vram_bytes": 2**30}},
                             cc.preserved_section(report, cmp.KEEP_SECTION))
    assert "| gemma + typhoon (both reject) |" in text
    assert "| gemma + typhoon (either rejects) |" in text
    # gemma failed item a, the judge passed it: gemma's answerable FR is 100% in English
    assert "| gemma-stored | 100% / 0% /" in text
    assert "1.0 GB" in text and text.rstrip().endswith("Keep this.")
