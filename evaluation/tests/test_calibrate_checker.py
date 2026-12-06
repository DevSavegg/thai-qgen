"""
Tests for evaluation/calibrate_checker.py: which calls are comparable, the stratified sample and its
weights, the agreement metrics (weighted rates, Cohen's kappa, tie-breaks), the tie-break order,
the off-peak wait, and a whole run with a fake judge. No network: the judge is a fake client.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qgen.llm import LLMResult

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("calibrate_checker",
                                               ROOT / "evaluation" / "calibrate_checker.py")
cc = importlib.util.module_from_spec(_spec)
sys.modules["calibrate_checker"] = cc
_spec.loader.exec_module(cc)

CHUNK = {"id": "en-x#0", "index": 0, "start": 0, "end": 60, "heading": "X", "n_tokens": 15,
         "text": "Cathode rays are made of negatively charged particles called electrons."}


def single(stem: str, key: int = 0) -> dict:
    """
    @param stem the stem
    @param key the key's index
    @return a four-option single-answer item dict as the run files store it
    """
    return {"type": "single", "bloom": "remember", "difficulty": "easy",
            "evidence": CHUNK["text"], "stem": stem,
            "options": ["Electrons", "Protons", "Neutrons", "Photons"], "answer_index": key,
            "answer_indices": [key], "rationale": "The excerpt says so."}


def true_false(stem: str) -> dict:
    """
    @param stem the statement
    @return a true/false item dict whose key is "True"
    """
    return {"type": "true_false", "bloom": "remember", "difficulty": "easy",
            "evidence": CHUNK["text"], "stem": stem, "options": ["True", "False"],
            "answer_index": 0, "answer_indices": [0], "rationale": "The excerpt says so."}


def checks(**failed: bool) -> list[dict]:
    """
    @param failed check names gemma failed (name=True)
    @return the item's stored check results for the four calibrated checks
    """
    return [{"name": n, "passed": not failed.get(n, False), "severity": "reject",
             "detail": f"gemma on {n}"} for n in ("answerable", "single_answer", "standalone",
                                                    "needs_lesson")]


def run_file(items: list[tuple[dict, list[dict]]], *, version: str = "verify-v3",
             verifier: str = "gemma", lesson: str = "en-x", lang: str = "en") -> dict:
    """
    @param items (item dict, checks) pairs
    @param version the run's verifier prompt version
    @param verifier the run's verifier alias
    @param lesson the lesson id
    @param lang the lesson language
    @return a scorecard run file's contents
    """
    return {"lesson_id": lesson, "lang": lang, "verifier_prompt_version": version,
            "request": {"verifier": verifier}, "chunks": [CHUNK],
            "items": [{"slot": i, "round": 0, "chunk_index": 0, "item": it, "checks": ch}
                      for i, (it, ch) in enumerate(items)]}


class FakeJudge:
    """
    A judge that passes everything: the key is the best and only supported option, statements
    are judged true, closed-book answers are low-confidence guesses at B and self-contained.

    @param thinking whether replies are marked as from a thinking attempt
    """

    model = "fake-judge"

    def __init__(self, thinking: bool = False):
        self.thinking = thinking
        self.calls = []

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        """
        @return a reply shaped for the call (closed-book when the system prompt has no excerpt)
        """
        self.calls.append(messages)
        system, user = messages[0]["content"], messages[-1]["content"]
        closed = "general knowledge" in system
        tf = "true/false" in system
        if closed:
            reply = {"reasoning": "guess", "confidence": "low", "context_reason": "fine",
                     "self_contained": True, "example_trivia": False}
            reply.update({"verdict": "false"} if tf else {"best_option": "B"})
        elif tf:
            reply = {"reasoning": "stated", "verdict": "true"}
        else:
            reply = {"reasoning": "A is stated", "best_option": "A",
                     "supported": {"A": True, "B": False, "C": False, "D": False}}
        return LLMResult(text=json.dumps(reply), model=self.model, completion_tokens=20,
                         usage={"cost_usd": 0.001, "reply_thinking": self.thinking})


def pool_item(pid: str, lang: str, qtype: str, source: str, rejected: bool) -> "cc.PoolItem":
    """
    @return a minimal pool item in the given stratum
    """
    item = cc.MCQItem.model_validate(single("Q?") if qtype == "single" else true_false("S."))
    chunk = cc.Chunk(lesson_id="en-x", index=0, start=0, end=60, text=CHUNK["text"], heading="X",
                     n_tokens=15)
    gemma = {"answerable": not rejected, "single_answer": True}
    return cc.PoolItem(pid, source, lang, qtype, item, chunk, (cc.WITH_LESSON,), gemma)


# -- comparable calls and the pool -------------------------------------------------------------


def test_comparable_calls_follow_the_prompt_version():
    assert cc.comparable_calls(cc.VERIFIER_PROMPT_VERSION, "multi", 4) == (cc.WITH_LESSON,
                                                                           cc.CLOSED_BOOK)
    assert cc.comparable_calls("verify-v2", "single", 4) == (cc.WITH_LESSON,)
    assert cc.comparable_calls("verify-v2", "single", 5) == ()
    assert cc.comparable_calls("verify-v2", "true_false", 2) == ()
    assert cc.comparable_calls("verify-v1", "single", 4) == ()


def test_pool_from_run_reads_gemma_results_and_skips_other_verifiers():
    run = run_file([(single("Which particle?"), checks(answerable=True)),
                    (true_false("Cathode rays are electrons."), checks())])
    pool = cc.pool_from_run(run, "v2", "sft-v2")
    assert [p.id for p in pool] == ["v2/sft-v2/en-x/0", "v2/sft-v2/en-x/1"]
    assert pool[0].calls == (cc.WITH_LESSON, cc.CLOSED_BOOK)
    assert pool[0].gemma["answerable"] is False and pool[0].rejected
    assert pool[1].qtype == "true_false" and not pool[1].rejected
    assert pool[0].chunk.text == CHUNK["text"]
    assert cc.pool_from_run(run_file([(single("Q?"), checks())], verifier="qwen"), "v2", "s") == []


def test_pool_from_legacy_run_compares_the_with_chunk_call_only():
    run = run_file([(single("Q?"), checks(standalone=True)[:2] + checks()[3:])],
                   version="verify-v2")
    [p] = cc.pool_from_run(run, "v1", "app")
    assert p.calls == (cc.WITH_LESSON,)
    assert set(p.gemma) == {"answerable", "single_answer"}
    assert not p.rejected


def test_needs_lesson_alone_does_not_make_an_item_rejected():
    [p] = cc.pool_from_run(run_file([(single("Q?"), checks(needs_lesson=True))]), "v2", "s")
    assert not p.rejected


# -- the sample --------------------------------------------------------------------------------


def test_allocate_fills_small_strata_and_weights_the_rest():
    quota = cc.allocate({"a": 3, "b": 100, "c": 100}, 63, {"a": 1.0, "b": 2.0, "c": 1.0})
    assert quota == {"a": 3, "b": 40, "c": 20}
    assert sum(cc.allocate({"a": 5, "b": 7}, 100, {"a": 1.0, "b": 1.0}).values()) == 12


def test_allocate_rounds_to_the_exact_target():
    quota = cc.allocate({"a": 50, "b": 50, "c": 50}, 10, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert sum(quota.values()) == 10 and max(quota.values()) - min(quota.values()) <= 1


def test_stratified_sample_oversamples_rejects_and_keeps_weights():
    pool = ([pool_item(f"p{i}", "th", "single", "v1", False) for i in range(60)]
            + [pool_item(f"r{i}", "th", "single", "v1", True) for i in range(60)]
            + [pool_item(f"t{i}", "th", "true_false", "v2", True) for i in range(4)])
    sample = cc.stratified_sample(pool, target=34, reject_weight=2.0, seed=1)
    by = {}
    for s in sample:
        by.setdefault(s.item.stratum, []).append(s)
    assert len(sample) == 34
    assert len(by[("th", "true_false", "v2", True)]) == 4
    assert len(by[("th", "single", "v1", True)]) == 20
    assert len(by[("th", "single", "v1", False)]) == 10
    assert by[("th", "single", "v1", False)][0].weight == pytest.approx(6.0)
    assert by[("th", "true_false", "v2", True)][0].weight == pytest.approx(1.0)
    again = cc.stratified_sample(pool, target=34, reject_weight=2.0, seed=1)
    assert [s.item.id for s in again] == [s.item.id for s in sample]


# -- metrics -----------------------------------------------------------------------------------


def comp(gemma: bool, judge: bool, weight: float = 1.0, thinking=None) -> "cc.Comparison":
    """
    @return a comparison in one fixed cell
    """
    return cc.Comparison("standalone", "th", "true_false", "x", weight, gemma, judge, thinking)


def test_cohen_kappa_known_values():
    assert cc.cohen_kappa({(True, True): 20, (False, False): 15, (True, False): 5,
                           (False, True): 10}) == pytest.approx(0.4)
    assert cc.cohen_kappa({(True, True): 10}) is None
    assert cc.cohen_kappa({(True, False): 5, (False, True): 5}) == pytest.approx(-1.0)


def test_cell_metrics_rates_are_conditional_on_gemma_and_weighted():
    rows = ([comp(False, True, thinking=True)] * 3 + [comp(False, False)]
            + [comp(True, True, weight=4.0)] * 2 + [comp(True, False, weight=4.0, thinking=True)])
    m = cc.cell_metrics(rows)
    assert m["n"] == 7 and m["n_gemma_fail"] == 4
    assert m["false_reject"] == pytest.approx(0.75)
    assert m["false_accept"] == pytest.approx(4 / 12)
    assert m["agreement"] == pytest.approx((1 + 8) / 16)
    assert m["disagreements"] == 4 and m["tiebreaks"] == 4
    assert m["tb_gemma"] == 1
    assert cc.cell_metrics([comp(True, True)])["false_reject"] is None


def test_tiebreaks_put_reject_checks_first_and_round_robin_cells():
    items = [pool_item("th1", "th", "single", "v2", True), pool_item("th2", "th", "single", "v2", True),
             pool_item("en1", "en", "single", "v2", True)]
    items.append(cc.PoolItem("nl", "v2", "th", "single", items[0].item, items[0].chunk,
                             (cc.CLOSED_BOOK,), {"standalone": True, "needs_lesson": True}))
    sample = [cc.Sampled(p, 1.0) for p in items]
    passed = {"answerable": True, "single_answer": True}
    rows = {cc.Job(p, cc.WITH_LESSON, cc.PLAIN).key: {"results": passed, "unusable": False}
            for p in items[:3]}
    rows[cc.Job(items[3], cc.CLOSED_BOOK, cc.PLAIN).key] = {
        "results": {"standalone": True, "needs_lesson": False}, "unusable": False}
    order = [j.item.id for j in cc.disagreeing_calls(sample, rows)]
    assert order == ["th1", "en1", "th2", "nl"]
    rows[cc.Job(items[2], cc.WITH_LESSON, cc.PLAIN).key]["unusable"] = True
    assert "en1" not in [j.item.id for j in cc.disagreeing_calls(sample, rows)]


# -- running -----------------------------------------------------------------------------------


def test_execute_waits_out_peak_and_writes_ledger_and_progress(tmp_path):
    times = iter([datetime(2026, 11, 9, 9, 55, tzinfo=timezone.utc)]
                 + [datetime(2026, 11, 9, 10, 30, tzinfo=timezone.utc)] * 20)
    slept = []
    job = cc.Job(pool_item("a", "en", "single", "v2", False), cc.WITH_LESSON, cc.PLAIN)
    run = cc.execute([job], lambda mode: FakeJudge(), ledger_file=tmp_path / "l.jsonl",
                     progress_file=tmp_path / "p.jsonl", workers=1, now=lambda: next(times),
                     sleep=slept.append)
    assert run["done"] == 1 and slept == [cc.PEAK_WAIT_S]
    ledger = cc.read_jsonl(tmp_path / "l.jsonl")
    assert [r["event"] for r in ledger] == ["start", "finish"]
    assert all(r["batch"] == "calibration" for r in ledger)
    assert cc.ledger_spent(ledger, "calibration") == (pytest.approx(0.001), 0)
    [row] = cc.read_jsonl(tmp_path / "p.jsonl")
    assert row["results"] == {"answerable": True, "single_answer": True}


def test_judge_gets_the_same_prompt_as_gemma():
    p = pool_item("a", "th", "single", "v2", False)
    judge = FakeJudge()
    cc.run_job(cc.Job(p, cc.WITH_LESSON, cc.PLAIN), judge)
    assert judge.calls == [cc.verifier_messages(p.item, p.chunk, p.lang)]


def test_whole_run_with_a_fake_judge(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    (runs / "sft-v2").mkdir(parents=True)
    items = [(single("Which particle carries negative charge?"), checks(answerable=True)),
             (single("Which particle is in cathode rays?"), checks()),
             (true_false("Cathode rays are made of electrons."), checks(standalone=True))]
    (runs / "sft-v2" / "en-x.json").write_text(json.dumps(run_file(items)), encoding="utf-8")
    monkeypatch.setattr(cc, "RUN_SOURCES", (("v2", runs),))
    monkeypatch.setattr(cc, "can_start", lambda now: True)
    judges = {cc.PLAIN: FakeJudge(), cc.THINKING: FakeJudge(thinking=True)}
    report = tmp_path / "report.md"
    report.write_text("# old\n\n## Recommendations\n\nKeep this.\n", encoding="utf-8")
    args = ["--ledger-file", str(tmp_path / "l.jsonl"), "--progress-file", str(tmp_path / "p.jsonl"),
            "--report-file", str(report), "--workers", "2"]
    assert cc.main(args, make_judge_for=lambda budget: judges.__getitem__) == 0
    # 3 items x 2 calls plain; disagreements: item 0 (answerable), item 2 (standalone) and every
    # closed-book call is fine for needs_lesson (gemma passed it, the judge guesses B / "false")
    assert len(judges[cc.PLAIN].calls) == 6
    assert len(judges[cc.THINKING].calls) == 2
    text = report.read_text(encoding="utf-8")
    assert "| answerable | en | single | 2 | 1 | 50% | 100% | 0% |" in text
    assert "| standalone | en | true_false | 1 | 1 |" in text
    assert "Keep this." in text and "(to be written)" not in text
    spent, _ = cc.ledger_spent(cc.read_jsonl(tmp_path / "l.jsonl"), "calibration")
    assert spent == pytest.approx(0.008)
    # a rerun resumes: nothing is asked again
    assert cc.main(args, make_judge_for=lambda budget: judges.__getitem__) == 0
    assert len(judges[cc.PLAIN].calls) == 6 and len(judges[cc.THINKING].calls) == 2


def test_preserved_section_keeps_only_recommendations(tmp_path):
    path = tmp_path / "r.md"
    path.write_text("# T\n\n## Recommendations\n\n- a\n\n## Later\n\nx\n", encoding="utf-8")
    assert cc.preserved_section(path) == "## Recommendations\n\n- a\n\n"
    assert cc.preserved_section(tmp_path / "missing.md") is None


def test_worst_cells_put_reject_checks_first_then_one_warning_cell():
    m = {"n": 10, "disagreements": 2}
    metrics = {("needs_lesson", "en", "single"): {**m, "agreement": 0.1},
               ("needs_lesson", "th", "single"): {**m, "agreement": 0.2},
               ("answerable", "th", "single"): {**m, "agreement": 0.8},
               ("standalone", "th", "true_false"): {**m, "agreement": 0.6},
               ("single_answer", "en", "multi"): {**m, "n": 3, "agreement": 0.0}}
    assert cc.worst_cells(metrics, k=2) == [("standalone", "th", "true_false"),
                                            ("answerable", "th", "single"),
                                            ("needs_lesson", "en", "single")]


def test_pass_rates_use_the_thinking_verdict_where_asked():
    p = pool_item("v2/a", "th", "single", "v2", True)
    q = pool_item("v2/b", "th", "single", "v2", False)
    legacy = pool_item("v1/c", "th", "single", "v1", True)
    sample = [cc.Sampled(p, 1.0), cc.Sampled(q, 3.0), cc.Sampled(legacy, 1.0)]
    ok = {"answerable": True, "single_answer": True}
    rows = {cc.Job(x, cc.WITH_LESSON, cc.PLAIN).key: {"results": ok, "unusable": False}
            for x in (p, q, legacy)}
    rows[cc.Job(p, cc.WITH_LESSON, cc.THINKING).key] = {
        "results": {"answerable": False, "single_answer": True}, "unusable": False}
    rates = cc.pass_rates(sample, rows)
    assert rates == {("th", "single"): {"n": 2, "gemma": pytest.approx(0.75),
                                        "judge": pytest.approx(0.75)}}
    del rows[cc.Job(p, cc.WITH_LESSON, cc.THINKING).key]
    assert cc.pass_rates(sample, rows)[("th", "single")]["judge"] == pytest.approx(1.0)
