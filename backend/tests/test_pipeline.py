"""Tests for qgen.pipeline: a whole job with a fake generator, verifier and embedder."""

import json
import re
import zlib

import numpy as np
import pytest

from qgen import pipeline
from qgen.checks import ANSWERABLE, BANNED_OPTION, DUPLICATE, ItemReport, CheckResult
from qgen.llm import MODEL_ALIASES, LLMError, LLMResult, OllamaClient
from qgen.pipeline import (
    Attempt,
    JobRequest,
    check_pass_counts,
    first_heading,
    generation_info,
    length_cue_rates,
    rank_chunks,
    run_job,
    slot_rng,
    topic_weights,
)
from qgen.schema import MCQItem
from qgen.text import Chunk, Span

LESSON = (
    "# Plants\n\n"
    "## Leaves\n\n"
    "Photosynthesis takes place in the chloroplasts of leaf cells. Chlorophyll absorbs mostly red "
    "and blue light. The process releases oxygen as a by-product.\n\n"
    "## Roots\n\n"
    "Roots absorb water and minerals from the soil. Root hairs increase the surface area for "
    "absorption. Some roots store food such as starch."
)


def item(stem, key, distractors, evidence, bloom="remember", difficulty="easy"):
    return {
        "bloom": bloom,
        "difficulty": difficulty,
        "evidence": evidence,
        "stem": stem,
        "correct_answer": key,
        "distractors": list(distractors),
        "rationale": "The excerpt says so.",
    }


LEAF_OXYGEN = item("Which gas does the process give off?", "oxygen",
                   ["nitrogen", "hydrogen", "methane"],
                   "The process releases oxygen as a by-product.")
LEAF_PLACE = item("In which organelles does photosynthesis happen?", "chloroplasts",
                  ["mitochondria", "ribosomes", "vacuoles"],
                  "Photosynthesis takes place in the chloroplasts of leaf cells.")
LEAF_BANNED = item("Which colours does chlorophyll mostly absorb?", "red and blue",
                   ["green and yellow", "all of the above", "orange and violet"],
                   "Chlorophyll absorbs mostly red and blue light.")
LEAF_COLOURS = item("Which colours does chlorophyll mostly absorb?", "red and blue",
                    ["green and yellow", "white and grey", "orange and violet"],
                    "Chlorophyll absorbs mostly red and blue light.")
ROOT_ABSORB = item("What do roots take up from the soil?", "water and minerals",
                   ["sugar and starch", "oxygen and light", "salt and sand"],
                   "Roots absorb water and minerals from the soil.")
ROOT_WRONG_KEY = item("What do some roots store?", "nitrogen gas",
                      ["starch", "chlorophyll", "seawater"],
                      "Some roots store food such as starch.")
ROOT_STORE = item("What food do some roots keep?", "starch",
                  ["chlorophyll", "seawater", "nitrogen gas"],
                  "Some roots store food such as starch.")
ROOT_HAIRS = item("What do root hairs increase?", "the surface area",
                  ["the root length", "the leaf colour", "the stem height"],
                  "Root hairs increase the surface area for absorption.")

TRUE_ANSWERS = {"oxygen", "chloroplasts", "red and blue", "water and minerals", "starch",
                "the surface area"}


class FakeGenerator:
    """Answers each chat call with the next scripted list of items (or an exception / raw text)."""

    def __init__(self, replies):
        self.model = "fake-gen"
        self.replies = list(replies)
        self.requests = []

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        self.requests.append({"messages": messages, "schema": schema, "seed": seed})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps({"items": reply})
        return LLMResult(text=text, model=self.model, prompt_tokens=100, completion_tokens=50,
                         wall_s=1.0, timings={"load_s": 0.1, "prompt_s": 0.2,
                                              "generate_s": 0.5, "total_s": 0.8})


class FakeVerifier:
    """Judges an option correct if its text is in TRUE_ANSWERS; closed-book answers are guesses."""

    def __init__(self, fail=False):
        self.model = "fake-verifier"
        self.fail = fail
        self.calls = 0

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        self.calls += 1
        if self.fail:
            raise LLMError("verifier server is down")
        options = dict(re.findall(r"^([ABCD])\. (.+)$", messages[-1]["content"], re.MULTILINE))
        correct = [label for label, text in options.items() if text in TRUE_ANSWERS]
        best = correct[0] if correct else "A"
        if "confidence" in schema["properties"]:
            reply = {"reasoning": "guess", "best_option": best, "confidence": "low"}
        else:
            reply = {"reasoning": "checked", "supported": {k: k in correct for k in "ABCD"},
                     "best_option": best}
        return LLMResult(text=json.dumps(reply), model=self.model, prompt_tokens=80,
                         completion_tokens=20, wall_s=0.5, timings={"total_s": 0.4})


class FakeEmbedder:
    """Bag-of-words vectors: identical texts get cosine 1, texts sharing no word get 0."""

    def __init__(self, fail=False):
        self.model = "fake-embed"
        self.fail = fail
        self.calls = 0

    def _vectors(self, texts):
        self.calls += 1
        if self.fail:
            raise LLMError("embedder server is down")
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 256] += 1
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
        return vectors

    def embed_documents(self, texts):
        return self._vectors(texts)

    def embed_queries(self, texts):
        return self._vectors(texts)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    """Two chunks (Leaves, Roots) instead of one, so a job spans several generation calls."""
    monkeypatch.setattr(pipeline, "CHUNK_MAX_TOKENS", 60)
    monkeypatch.setattr(pipeline, "CHUNK_MIN_TOKENS", 20)


def job(generator, *, verifier=None, embedder=None, **overrides):
    """Runs a job on LESSON; a missing fake means no verifier or embedder (never a real server)."""
    fields = {"n_items": 4, "verifier": verifier and "fake", "embedder": embedder and "fake",
              **overrides}
    request = JobRequest(text=LESSON, lesson_id="plants", **fields)
    return run_job(request, generator_client=generator, verifier_client=verifier,
                   embedder_client=embedder)


REAL_MAKE_VERIFIER = pipeline.make_verifier


@pytest.fixture(autouse=True)
def no_real_servers(monkeypatch):
    """Fails any test that would build a real Ollama verifier or embedder."""
    def refuse(field):
        def build(request):
            if getattr(request, field) is not None:
                raise AssertionError(f"a test tried to build a real {field}")
            return None
        return build
    monkeypatch.setattr(pipeline, "make_verifier", refuse("verifier"))
    monkeypatch.setattr(pipeline, "make_embedder", refuse("embedder"))


# --- a whole job ------------------------------------------------------------------------------


def test_whole_job_repairs_failed_slots_and_keeps_the_repaired_items():
    generator = FakeGenerator([
        [LEAF_OXYGEN, LEAF_BANNED],          # chunk 0: the second item has a banned option
        [ROOT_ABSORB, ROOT_WRONG_KEY],       # chunk 1: the second item's key is wrong
        [LEAF_COLOURS],                      # repair, chunk 0
        [ROOT_STORE],                        # repair, chunk 1
    ])
    result = job(generator, verifier=FakeVerifier(), embedder=FakeEmbedder())

    assert [stage.name for stage in result.trace] == [
        "normalize", "chunk", "plan", "generate", "check", "repair-1"]
    assert result.lang == "en" and result.title == "Plants"
    assert len(result.chunks) == 2 and len(result.slots) == 4
    assert result.call_rounds == [0, 0, 1, 1]
    assert len(result.reports) == 4 and all(report.passed for report in result.reports)

    first_round = [a for a in result.attempts if a.round == 0]
    failed = {a.slot_index: [c.name for c in a.report.failures] for a in first_round if not a.passed}
    assert sorted(failed.values()) == [[ANSWERABLE, "single_answer"], [BANNED_OPTION]]
    repaired = [a for a in result.attempts if a.round == 1]
    assert sorted(a.slot_index for a in repaired) == sorted(failed)
    assert all(a.kept and a.passed for a in repaired)
    assert not any(a.kept for a in first_round if a.slot_index in failed)

    summary = result.summary()
    assert summary["n_passed_first_round"] == 2 and summary["n_passed"] == 4
    assert summary["first_round_checks"][BANNED_OPTION] == {"passed": 3, "failed": 1}
    assert summary["checks"][BANNED_OPTION] == {"passed": 4, "failed": 0}

    repair_info = result.trace[-1].info
    assert repair_info["improved"] == 2 and repair_info["passing_after"] == 4
    assert repair_info["generate"]["calls"] == 2


def test_repair_call_carries_feedback_avoid_stems_and_a_new_seed():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS],
                               [LEAF_COLOURS]])
    result = job(generator, verifier=FakeVerifier(), embedder=FakeEmbedder(), seed=7)

    repair = generator.requests[-1]
    user = repair["messages"][-1]["content"]
    assert "Your previous attempt had these problems" in user
    assert "all of the above" in user                    # the banned option is quoted back
    assert "These questions are already in the set" in user
    for kept in (LEAF_OXYGEN, ROOT_ABSORB, ROOT_HAIRS):
        assert kept["stem"] in user
    assert repair["schema"]["properties"]["items"]["minItems"] == 1
    assert repair["seed"] == 7 + pipeline.REPAIR_SEED_STRIDE + 0
    assert [r["seed"] for r in generator.requests[:2]] == [7, 8]
    assert all(report.passed for report in result.reports)


def test_failed_repair_keeps_the_better_first_attempt():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS],
                               "not json at all"])
    result = job(generator, verifier=FakeVerifier(), embedder=FakeEmbedder())

    banned_slot = next(a for a in result.attempts if a.round == 0 and not a.passed).slot_index
    repair = next(a for a in result.attempts if a.round == 1)
    assert repair.report is None and "unparseable JSON" in repair.error
    kept = next(a for a in result.attempts if a.slot_index == banned_slot and a.kept)
    assert kept.round == 0 and not kept.passed
    assert len(result.reports) == 4 and len(result.passed_reports) == 3


def test_repaired_item_that_repeats_a_kept_item_fails_duplicate_and_the_tie_keeps_the_first():
    duplicate_of_kept = dict(LEAF_OXYGEN)  # same stem and key as a kept item
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS],
                               [duplicate_of_kept]])
    result = job(generator, verifier=FakeVerifier(), embedder=FakeEmbedder())

    repair = next(a for a in result.attempts if a.round == 1)
    assert [c.name for c in repair.report.failures] == [DUPLICATE]
    assert not repair.kept
    kept_round = {a.slot_index: a.round for a in result.attempts if a.kept}
    assert sorted(kept_round.values()) == [0, 0, 0, 0]


def test_no_repair_round_when_every_item_passes():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]])
    result = job(generator, verifier=FakeVerifier(), embedder=FakeEmbedder(), repair_rounds=3)
    assert [stage.name for stage in result.trace][-1] == "check"
    assert len(result.calls) == 2 and len(result.passed_reports) == 4


def test_repair_rounds_zero_keeps_failures():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS]])
    result = job(generator, verifier=FakeVerifier(), repair_rounds=0)
    assert len(result.calls) == 2 and len(result.passed_reports) == 3
    assert all(a.kept for a in result.attempts)


def test_two_repair_rounds_try_again_after_a_second_failure():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS],
                               [LEAF_BANNED], [LEAF_COLOURS]])
    result = job(generator, verifier=FakeVerifier(), embedder=FakeEmbedder(), repair_rounds=2)
    assert [s.name for s in result.trace][-2:] == ["repair-1", "repair-2"]
    assert result.call_rounds == [0, 0, 1, 2]
    assert len(result.passed_reports) == 4
    assert next(a for a in result.attempts if a.kept and a.round == 2)


# --- options and modes -----------------------------------------------------------------------


def test_topic_mode_ranks_chunks_and_plans_on_the_top_ones(monkeypatch):
    monkeypatch.setattr(pipeline, "TOPIC_MIN_CHUNKS", 1)
    generator = FakeGenerator([[ROOT_ABSORB, ROOT_HAIRS]])
    result = job(generator, embedder=FakeEmbedder(), n_items=2,
                 topic="roots absorb water and minerals from the soil")

    retrieve = next(stage for stage in result.trace if stage.name == "retrieve")
    assert retrieve.info["ranking"][0]["chunk"] == "plants#1"
    assert retrieve.info["chunks_used"] == 1
    assert {slot.chunk_index for slot in result.slots} == {1}
    assert next(s for s in result.trace if s.name == "plan").info["strategy"] == "top"


def test_topic_mode_ranks_with_hybrid_and_reports_both_ranks(monkeypatch):
    monkeypatch.setattr(pipeline, "TOPIC_MIN_CHUNKS", 1)
    topic = "root hairs absorb water"
    result = job(FakeGenerator([[ROOT_ABSORB, ROOT_HAIRS]]), embedder=FakeEmbedder(), n_items=2,
                 topic=topic)
    info = next(stage for stage in result.trace if stage.name == "retrieve").info
    assert info["mode"] == pipeline.TOPIC_RETRIEVAL == "hybrid"
    assert info["ranking"][0]["chunk"] == "plants#1"
    assert info["ranking"][0]["bm25_rank"] == 1 and info["ranking"][0]["dense_rank"] == 1

    monkeypatch.setattr(pipeline, "TOPIC_RETRIEVAL", "dense")
    dense = job(FakeGenerator([[ROOT_ABSORB, ROOT_HAIRS]]), embedder=FakeEmbedder(), n_items=2,
                topic=topic)
    ranking = next(stage for stage in dense.trace if stage.name == "retrieve").info["ranking"]
    expected = rank_chunks(topic, dense.chunks, FakeEmbedder())
    assert [r["chunk"] for r in ranking] == [dense.chunks[i].id for i, _ in expected]
    assert all(r["bm25_rank"] is None for r in ranking)


def test_chunk_weights_from_the_caller_replace_the_ranking():
    generator = FakeGenerator([[ROOT_ABSORB, ROOT_HAIRS]])
    request = JobRequest(text=LESSON, lesson_id="plants", n_items=2, topic="roots",
                         verifier=None, embedder=None)
    result = run_job(request, generator_client=generator, chunk_weights=[0.0, 0.7])
    retrieve = next(stage for stage in result.trace if stage.name == "retrieve")
    assert retrieve.info["source"] == "caller" and retrieve.info["chunks_used"] == 1
    assert retrieve.info["ranking"] == [{"chunk": "plants#1", "weight": 0.7}]
    assert {slot.chunk_index for slot in result.slots} == {1}
    assert next(s for s in result.trace if s.name == "plan").info["strategy"] == "top"
    assert len(result.passed_reports) == 2


@pytest.mark.parametrize("weights, message", [
    ([1.0], "1 chunk weights for 2 chunks"),
    ([0.0, 0.0], "positive"),
    ([-1.0, 1.0], "finite and"),
    ([float("nan"), 1.0], "finite and"),
])
def test_bad_chunk_weights_raise_before_any_call(weights, message):
    generator = FakeGenerator([])
    request = JobRequest(text=LESSON, lesson_id="plants", verifier=None, embedder=None)
    with pytest.raises(ValueError, match=message):
        run_job(request, generator_client=generator, chunk_weights=weights)
    assert generator.requests == []


def test_topic_mode_falls_back_to_the_whole_lesson_when_the_embedder_fails():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]])
    result = job(generator, embedder=FakeEmbedder(fail=True), topic="roots")
    assert any("retrieve" in error for error in result.errors)
    assert next(s for s in result.trace if s.name == "plan").info["strategy"] == "spread"
    assert len(result.reports) == 4


def test_verifier_failure_keeps_code_checks_and_drops_the_verifier_for_the_job():
    verifier = FakeVerifier(fail=True)
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS],
                               [LEAF_COLOURS]])
    result = job(generator, verifier=verifier, embedder=FakeEmbedder())
    assert verifier.calls == 1
    assert any("verifier failed" in error for error in result.errors)
    assert all(report.check(ANSWERABLE) is None for report in result.reports)
    assert len(result.passed_reports) == 4


def test_embedder_failure_compares_stems_only():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]])
    result = job(generator, embedder=FakeEmbedder(fail=True))
    assert any("embedder failed" in error for error in result.errors)
    assert all(report.check(DUPLICATE).passed for report in result.reports)


def test_generator_down_gives_an_empty_result_and_skips_repair():
    down = LLMError("can't reach the server")
    result = job(FakeGenerator([down, down]), verifier=FakeVerifier())
    assert result.reports == [] and len(result.calls) == 2
    assert all(a.report is None and "can't reach" in a.error for a in result.attempts)
    assert any("skipped" in error for error in result.errors)
    assert json.loads(json.dumps(result.to_dict()))["summary"]["n_passed"] == 0


def test_without_verifier_or_embedder_only_code_checks_run():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]])
    result = job(generator, verifier=None, embedder=None)
    names = {check.name for report in result.reports for check in report.checks}
    assert ANSWERABLE not in names and DUPLICATE in names


def test_same_seed_gives_the_same_answer_positions():
    replies = [[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]]
    first = job(FakeGenerator(replies), seed=3)
    second = job(FakeGenerator(replies), seed=3)
    assert [r.item.answer_index for r in first.reports] == [r.item.answer_index for r in second.reports]
    assert slot_rng(3, 0).random() != slot_rng(3, 1).random()
    assert slot_rng(3, 0, 0).random() != slot_rng(3, 0, 1).random()


def test_progress_reports_every_stage_with_fractions_in_range():
    seen = []
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS],
                               [LEAF_COLOURS]])
    run_job(JobRequest(text=LESSON, lesson_id="plants", n_items=4),
            generator_client=generator, verifier_client=FakeVerifier(),
            embedder_client=FakeEmbedder(),
            on_progress=lambda stage, fraction, message: seen.append((stage, fraction, message)))
    stages = [stage for stage, _, _ in seen]
    for name in ("normalize", "chunk", "plan", "generate", "check", "repair-1", "done"):
        assert name in stages
    assert all(0.0 <= fraction <= 1.0 for _, fraction, _ in seen)


def test_to_dict_is_json_ready_with_items_spans_and_trace():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS],
                               [LEAF_COLOURS]])
    result = job(generator, verifier=FakeVerifier(), embedder=FakeEmbedder())
    data = json.loads(json.dumps(result.to_dict(), ensure_ascii=False))

    assert data["request"]["text_chars"] == len(LESSON) and "text" not in data["request"]
    assert len(data["items"]) == 4 and len(data["attempts"]) == 5 and len(data["calls"]) == 3
    for entry in data["items"]:
        span = entry["evidence_span"]
        assert entry["evidence_text"] == data["text"][span["start"]:span["end"]]
        assert entry["chunk_id"].startswith("plants#")
        assert {"slot", "round", "item", "checks", "passed"} <= set(entry)
    assert [stage["name"] for stage in data["trace"]][-1] == "repair-1"
    assert data["calls"][2]["round"] == 1 and data["calls"][2]["reply"]
    assert data["trace"][3]["info"]["tokens_per_s"] == pytest.approx(100.0)


# --- validation and helpers ------------------------------------------------------------------


@pytest.mark.parametrize("overrides, message", [
    ({"text": "  "}, "empty"),
    ({"n_items": 0}, "n_items"),
    ({"style": "long"}, "style"),
    ({"repair_rounds": -1}, "repair_rounds"),
    ({"lang": "fr"}, "lang"),
    ({"topic": "roots", "embedder": None}, "embedder"),
])
def test_invalid_requests_raise_before_any_call(overrides, message):
    generator = FakeGenerator([])
    request = JobRequest(**{"text": LESSON, "lesson_id": "plants", **overrides})
    with pytest.raises(ValueError, match=message):
        run_job(request, generator_client=generator)
    assert generator.requests == []


def test_request_builds_ollama_clients_on_ipv4_with_fixed_context():
    request = JobRequest(text=LESSON, lesson_id="x")
    generator = pipeline.make_generator(request)
    verifier = REAL_MAKE_VERIFIER(request)
    assert isinstance(generator, OllamaClient) and generator.num_ctx == pipeline.GENERATOR_NUM_CTX
    assert verifier.num_ctx == pipeline.VERIFIER_NUM_CTX and verifier.model == MODEL_ALIASES["typhoon"]
    assert str(generator._http.base_url).startswith(pipeline.DEFAULT_OLLAMA_URL)
    assert REAL_MAKE_VERIFIER(JobRequest(text=LESSON, lesson_id="x", verifier=None)) is None


def test_rank_chunks_and_topic_weights():
    chunks = [Chunk("l", i, 0, 1, text, None, 10) for i, text in
              enumerate(["leaves make sugar", "roots take water", "stems carry water up"])]
    ranking = rank_chunks("water roots", chunks, FakeEmbedder())
    assert ranking[0][0] == 1 and ranking[-1][0] == 0
    weights = topic_weights(ranking, 3, n_items=2, max_per_chunk=4)
    assert sum(w > 0 for w in weights) == min(3, pipeline.TOPIC_MIN_CHUNKS)
    assert sum(w > 0 for w in topic_weights(ranking[:3], 3, n_items=12, max_per_chunk=4)) == 3
    with pytest.raises(ValueError):
        rank_chunks("  ", chunks, FakeEmbedder())


def test_check_counts_length_cue_and_generation_info():
    mcq = MCQItem(bloom="remember", difficulty="easy", evidence="e", stem="s",
                  options=["a much longer key text", "b", "c", "d"], answer_index=0, rationale="r")
    report = ItemReport(mcq, 0, [CheckResult("evidence", True, "reject"),
                                 CheckResult("length_cue", False, "reject")], Span(0, 1))
    assert check_pass_counts([report]) == {"evidence": {"passed": 1, "failed": 0},
                                           "length_cue": {"passed": 0, "failed": 1}}
    assert length_cue_rates([mcq]) == {"key_longest_share": 1.0, "key_shortest_share": 0.0}
    assert length_cue_rates([])["key_longest_share"] is None
    assert generation_info([])["schema_pass_rate"] is None
    assert Attempt(0, 0, None, "x").rank() < Attempt(0, 1, report).rank()


def test_first_heading():
    assert first_heading("intro\n\n## Section two ##\ntext") == "Section two"
    assert first_heading("no headings here") is None


# --- review fixes: duplicates, verifier drop, short-style repair, headings, model names --------


class FlakyVerifier(FakeVerifier):
    """Works for the first `works` calls, then the server goes down."""

    def __init__(self, works):
        super().__init__()
        self.works = works

    def chat(self, messages, **kwargs):
        if self.calls >= self.works:
            self.fail = True
        return super().chat(messages, **kwargs)


def test_a_rejected_item_never_makes_a_good_one_a_duplicate():
    # slot 0 repeats slot 1's stem but has a banned option: slot 1 passes, slot 0 is repaired
    generator = FakeGenerator([[LEAF_BANNED, LEAF_COLOURS], [ROOT_ABSORB, ROOT_HAIRS],
                               [LEAF_OXYGEN]])
    result = job(generator, embedder=FakeEmbedder())

    first = {a.slot_index: a for a in result.attempts if a.round == 0}
    assert first[1].passed and {c.name for c in first[0].report.failures} == {BANNED_OPTION, DUPLICATE}
    assert len(result.passed_reports) == 4 and result.summary()["n_passed"] == 4


def test_final_set_has_no_stale_duplicate_verdict():
    bad = item("Which pigment is green?", "chlorophyll", ["all of the above", "carotene", "xanthophyll"],
               "Invented sentence that is nowhere in the lesson at all.")
    generator = FakeGenerator([[LEAF_BANNED, LEAF_COLOURS], [ROOT_ABSORB, ROOT_HAIRS],
                               [LEAF_OXYGEN, bad]])
    result = job(generator)

    stems = [r.item.stem for r in result.reports]
    assert len(set(stems)) == 4 and len(result.passed_reports) == 4
    for report in result.reports:
        assert report.check(DUPLICATE).passed


def test_refresh_clears_a_duplicate_whose_partner_was_replaced():
    keep = MCQItem(bloom="remember", difficulty="easy", evidence="e" * 20, stem="Same stem?",
                   options=["a", "b", "c", "d"], answer_index=0, rationale="r")
    other = keep.model_copy(update={"stem": "Another stem?"})
    stale = ItemReport(keep, 0, [CheckResult(DUPLICATE, False, "reject", "same as item 0")], None)
    fresh = ItemReport(other, 0, [CheckResult(DUPLICATE, True, "reject", "first")], None)
    best = {0: Attempt(0, 1, fresh, kept=True), 1: Attempt(1, 0, stale, kept=True)}
    slots = [pipeline.Slot(0, 0, "remember", "easy"), pipeline.Slot(1, 0, "remember", "easy")]
    services = pipeline._Services(generator=None, verifier=None, embedder=None)

    info = pipeline._refresh_duplicates(best, slots, services, [])

    assert info == {"ran": True, "cleared": 1, "flagged": 0}
    assert stale.passed and stale.check(DUPLICATE).passed


def test_an_unverified_repair_never_overturns_the_verifier():
    # 8 calls verify round 0 (4 with the chunk, 4 closed-book); the server dies before the repair
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_WRONG_KEY],
                               [ROOT_WRONG_KEY]])
    result = job(generator, verifier=FlakyVerifier(works=8))

    repair = next(a for a in result.attempts if a.round == 1)
    assert repair.passed and not repair.verified and not repair.kept
    kept = next(a for a in result.attempts if a.slot_index == repair.slot_index and a.kept)
    assert kept.round == 0 and kept.verified and not kept.passed
    summary = result.summary()
    assert summary["n_passed"] == 3 and summary["n_unverified"] == 0
    assert any("verifier failed" in error for error in result.errors)


def test_summary_counts_items_left_without_verifier_checks():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]])
    result = job(generator, verifier=FakeVerifier(fail=True))
    assert result.summary()["n_unverified"] == 4
    assert job(FakeGenerator([[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]]),
               verifier=FakeVerifier()).summary()["n_unverified"] == 0


def test_short_style_repair_is_a_plain_resample():
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS],
                               [LEAF_COLOURS]])
    result = job(generator, style="short", seed=3)

    first_user = generator.requests[0]["messages"][-1]["content"]
    repair = generator.requests[-1]
    user = repair["messages"][-1]["content"]
    assert "Your previous attempt" not in user and "already in the set" not in user
    assert user.split("</excerpt>")[0] == first_user.split("</excerpt>")[0]
    assert repair["seed"] == 3 + pipeline.REPAIR_SEED_STRIDE
    assert next(s for s in result.trace if s.name == "repair-1").info["steered"] is False


def test_a_chunk_of_headings_only_gets_no_slot(monkeypatch):
    real_chunk_lesson = pipeline.chunk_lesson

    def with_trailing_heading(text, lesson_id, lang, **kwargs):
        chunks = real_chunk_lesson(text, lesson_id, lang, **kwargs)
        tail = "## References"
        start = len(text) + 2
        return chunks + [Chunk(lesson_id, len(chunks), start, start + len(tail), tail,
                               "References", 4)]

    monkeypatch.setattr(pipeline, "chunk_lesson", with_trailing_heading)
    generator = FakeGenerator([[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]])
    result = job(generator, n_items=6, repair_rounds=0)

    assert len(result.chunks) == 3 and 2 not in {slot.chunk_index for slot in result.slots}
    assert next(s for s in result.trace if s.name == "plan").info["chunks_without_text"] == 1


def test_a_failed_generation_still_names_its_model():
    down = LLMError("can't reach the server")
    result = job(FakeGenerator([down, down]))
    assert next(s for s in result.trace if s.name == "generate").info["model"] == "fake-gen"
    assert generation_info([], "typhoon")["model"] == "typhoon"


def test_a_slot_left_empty_after_repair_gets_extra_tries_until_it_has_an_item():
    generator = FakeGenerator([[LEAF_OXYGEN], [ROOT_ABSORB, ROOT_HAIRS], [], [LEAF_COLOURS]])
    result = job(generator, verifier=FakeVerifier(), embedder=FakeEmbedder(), repair_rounds=1)
    names = [stage.name for stage in result.trace]
    assert "repair-1" in names and "fill-1" in names
    assert len(result.reports) == 4  # the empty slot was filled


def test_no_extra_tries_when_the_job_asked_for_no_repairs():
    generator = FakeGenerator([[LEAF_OXYGEN], [ROOT_ABSORB, ROOT_HAIRS]])
    result = job(generator, verifier=FakeVerifier(), repair_rounds=0)
    assert len(result.reports) == 3 and not any(s.name.startswith("fill") for s in result.trace)
