"""Tests for training/distill.py: chunk selection, resume, filtering and records, with fake models."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from qgen.llm import LLMResult
from qgen.schema import GeneratedMCQ

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("distill", ROOT / "training" / "distill.py")
distill = importlib.util.module_from_spec(_spec)
sys.modules["distill"] = distill
_spec.loader.exec_module(distill)

SENTENCES = [
    "Rivers carry sand and mud from the mountains down to the sea.",
    "Where a river meets the sea it slows down and drops its sand.",
    "Over many years the dropped sand builds a fan of land called a delta.",
    "Deltas have rich soil, so many farms and cities grow on them.",
]
PASSAGE_TEXT = "# Rivers\n\n" + " ".join(SENTENCES * 6)


def item(stem, key, evidence, distractors=("a glacier", "a canyon", "a dune")):
    return {"bloom": "remember", "difficulty": "easy", "evidence": evidence, "stem": stem,
            "correct_answer": key, "distractors": list(distractors), "rationale": "It says so."}


GOOD = [item("What do rivers bring down from the mountains?", "sand and mud", SENTENCES[0],
             ("ice and snow", "salt and oil", "gold and silver")),
        item("What landform builds up where sand is dropped?", "a delta", SENTENCES[2]),
        item("Why do farms grow on these landforms?", "rich soil", SENTENCES[3],
             ("cold winds", "steep cliffs", "thin air"))]
BANNED = item("What landform builds up where sand is dropped?", "a delta", SENTENCES[2],
              ("a glacier", "all of the above", "a dune"))


class FakeGenerator:
    model = "fake-gen"

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        n = schema["properties"]["items"]["minItems"]
        items = self.replies.pop(0)[:n]
        return LLMResult(json.dumps({"items": items}), self.model, 100, 60, 1.0,
                         {"load_s": 0.0, "generate_s": 1.0, "total_s": 1.2})


class FakeVerifier:
    """Judges the option equal to a GOOD key correct."""

    model = "fake-verifier"
    keys = {entry["correct_answer"] for entry in GOOD}

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        options = dict(re.findall(r"^([ABCD])\. (.+)$", messages[-1]["content"], re.MULTILINE))
        correct = [label for label, text in options.items() if text in self.keys] or ["A"]
        reply = {"reasoning": "ok", "supported": {k: k in correct for k in "ABCD"},
                 "best_option": correct[0]}
        return LLMResult(json.dumps(reply), self.model, 50, 10, 0.1, {"total_s": 0.1})


def passage(passage_id="en-1", text=PASSAGE_TEXT):
    return {"id": passage_id, "lang": "en", "title": "Rivers", "text": text,
            "url": "https://example.org", "category": "geography"}


@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(distill, "CHUNK_MAX_TOKENS", 80)
    monkeypatch.setattr(distill, "CHUNK_MIN_TOKENS", 20)
    monkeypatch.setattr(distill, "MIN_CHUNK_TOKENS", 20)


def test_plan_gives_three_slots_per_chunk_and_selection_skips_done_chunks(small_chunks):
    jobs = distill.plan_passage(passage(), seed=0)
    assert len(jobs) >= 3 and all(len(job.slots) == distill.ITEMS_PER_CHUNK for job in jobs)
    passages = [passage("en-1"), passage("en-2")]
    done = {jobs[0].chunk.id}
    picked = distill.select_jobs(passages, done, seed=0, limit_chunks=None,
                                 max_chunks_per_passage=2)
    ids = [job.chunk.id for job in picked]
    assert jobs[0].chunk.id not in ids and len(ids) == 3
    assert len(distill.select_jobs(passages, set(), seed=0, limit_chunks=2,
                                   max_chunks_per_passage=None)) == 2


def test_run_batch_keeps_only_passing_items_and_dedupes_against_kept(small_chunks):
    jobs = distill.plan_passage(passage(), seed=0)[:1]
    already = {"en-1": [GeneratedMCQ.model_validate(GOOD[2])]}  # kept by an earlier run
    generator = FakeGenerator([[GOOD[0], BANNED, GOOD[2]]])
    outcomes, info = distill.run_batch(jobs, generator, FakeVerifier(), None, already,
                                       lang="en", seed=0, temperature=0.7, closed_book=False)
    kept_stems = [entry.stem for entry in outcomes[0].kept]
    assert kept_stems == [GOOD[0]["stem"]]          # banned option and repeated stem dropped
    assert [i.stem for i in already["en-1"]] == [GOOD[2]["stem"], GOOD[0]["stem"]]
    assert info["generation"]["items_valid"] == 3

    record = distill.make_record(outcomes[0], generator="g", verifier="v")
    assert record["source"] == "selfgen" and record["passage_id"] == jobs[0].chunk.id
    assert record["document_id"] == "en-1" and record["passage"] == jobs[0].chunk.text
    assert record["license"] == "CC BY-SA 4.0"
    assert set(record["items"][0]) == set(GeneratedMCQ.model_fields)
    line = distill.make_progress_line(outcomes[0])
    assert (line["requested"], line["valid"], line["kept"]) == (3, 3, 1)
    assert line["checks"]["banned_option"] == {"passed": 2, "failed": 1}


def test_resume_reads_done_chunks_and_kept_items(tmp_path):
    out = tmp_path / "selfgen-en.jsonl"
    distill.append_jsonl(out, [{"passage_id": "en-1#0", "document_id": "en-1", "items": [GOOD[0]]}])
    with out.open("a", encoding="utf-8") as f:
        f.write('{"passage_id": "en-1#1", "ite')  # a line cut off by a crash
    records = distill.read_jsonl(out)
    progress = [{"chunk_id": "en-1#2"}]
    assert distill.finished_chunks(progress, records) == {"en-1#0", "en-1#2"}
    assert [i.stem for i in distill.kept_by_document(records)["en-1"]] == [GOOD[0]["stem"]]


def test_summary_projects_time_per_kept_item():
    progress = [{"requested": 3, "valid": 3, "kept": 2,
                 "checks": {"evidence": {"passed": 3, "failed": 0}}}] * 2
    summary = distill.summarize(progress, {"wall_s": 40.0, "kept": 4})
    assert summary["all_runs"]["items_kept"] == 4 and summary["seconds_per_kept_item"] == 10.0
    assert summary["projected_hours_for_1000_kept"] == pytest.approx(10000 / 3600)
    assert summary["all_runs"]["checks"]["evidence"]["pass_rate"] == 1.0


def test_append_after_a_torn_line_starts_on_a_new_line(tmp_path):
    out = tmp_path / "selfgen-en.jsonl"
    out.write_text(json.dumps({"passage_id": "en-1#0", "items": []}) + "\n"
                   + '{"passage_id": "en-1#1", "ite', encoding="utf-8")
    distill.append_jsonl(out, [{"passage_id": "en-1#2", "items": []}])
    assert [r["passage_id"] for r in distill.read_jsonl(out)] == ["en-1#0", "en-1#2"]


def test_kept_items_store_evidence_copied_exactly_from_the_chunk(small_chunks):
    jobs = distill.plan_passage(passage(), seed=0)[:1]
    slipped = dict(GOOD[0], evidence=SENTENCES[0].replace("mountains", "mountain"))
    generator = FakeGenerator([[slipped, GOOD[1], GOOD[2]]])
    outcomes, _ = distill.run_batch(jobs, generator, FakeVerifier(), None, {}, lang="en", seed=0,
                                    temperature=0.7, closed_book=False)
    kept = {entry.stem: entry.evidence for entry in outcomes[0].kept}
    assert kept[GOOD[0]["stem"]] in jobs[0].chunk.text
    assert "mountains" in kept[GOOD[0]["stem"]]


def test_a_rejected_item_in_another_document_never_rejects_a_good_one(small_chunks):
    first = distill.plan_passage(passage("en-1"), seed=0)[0]
    second = distill.plan_passage(passage("en-2"), seed=0)[0]
    generator = FakeGenerator([[BANNED], [GOOD[1]]])
    first.slots, second.slots = [first.slots[0]], [second.slots[0]]
    outcomes, _ = distill.run_batch([first, second], generator, FakeVerifier(), None, {},
                                    lang="en", seed=0, temperature=0.7, closed_book=False)
    assert [len(o.kept) for o in outcomes] == [0, 1]
    assert all(r.check("duplicate") is None or r.check("duplicate").passed
               for r in outcomes[1].reports)
