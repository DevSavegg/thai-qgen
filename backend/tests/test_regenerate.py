"""
Tests for qgen.regenerate: regenerating one stored item (its slot, seed and round, the prompt it
gets, its checks, the replacement and the history entry) and re-checking an edited item, on a temp
library with scripted fakes for the generator, verifier and embedder. No network, no GPU.

    uv run pytest backend/tests/test_regenerate.py -q -p no:cacheprovider
"""

import dataclasses
import json
import re
import zlib

import numpy as np
import pytest

from qgen import pipeline
from qgen.checks import ANSWERABLE, BANNED_OPTION, DUPLICATE
from qgen.library import Library
from qgen.llm import LLMError, LLMResult
from qgen.rag import LESSON_SEED_STRIDE, TopicRequest, run_library_job
from qgen.regenerate import (
    REGENERATE_ROUND_BASE,
    item_context,
    planned_slot,
    recheck_item,
    regenerate_item,
)
from qgen.retrieve import VectorIndex

LESSON = (
    "# Plants\n\n"
    "## Leaves\n\n"
    "Photosynthesis takes place in the chloroplasts of leaf cells. Chlorophyll absorbs mostly red "
    "and blue light. The process releases oxygen as a by-product.\n\n"
    "## Roots\n\n"
    "Roots absorb water and minerals from the soil. Root hairs increase the surface area for "
    "absorption. Some roots store food such as starch."
)


def item(stem, key, distractors, evidence):
    return {"bloom": "remember", "difficulty": "easy", "evidence": evidence, "stem": stem,
            "correct_answer": key, "distractors": list(distractors),
            "rationale": "The excerpt says so."}


LEAF_OXYGEN = item("Which gas does the process give off?", "oxygen",
                   ["nitrogen", "hydrogen", "methane"],
                   "The process releases oxygen as a by-product.")
LEAF_BANNED = item("Which colours does chlorophyll mostly absorb?", "red and blue",
                   ["green and yellow", "all of the above", "orange and violet"],
                   "Chlorophyll absorbs mostly red and blue light.")
LEAF_COLOURS = item("Which colours does chlorophyll mostly absorb?", "red and blue",
                    ["green and yellow", "white and grey", "orange and violet"],
                    "Chlorophyll absorbs mostly red and blue light.")
LEAF_PLACE = item("In which organelles does photosynthesis happen?", "chloroplasts",
                  ["mitochondria", "ribosomes", "vacuoles"],
                  "Photosynthesis takes place in the chloroplasts of leaf cells.")
ROOT_ABSORB = item("What do roots take up from the soil?", "water and minerals",
                   ["sugar and starch", "oxygen and light", "salt and sand"],
                   "Roots absorb water and minerals from the soil.")
ROOT_HAIRS = item("What do root hairs increase?", "the surface area",
                  ["the root length", "the leaf colour", "the stem height"],
                  "Root hairs increase the surface area for absorption.")
TRUE_ANSWERS = {"oxygen", "chloroplasts", "red and blue", "water and minerals", "starch",
                "the surface area"}


class ScriptedGenerator:
    """Answers each call with the next scripted reply: a list of items, an exception or text."""

    model = "fake-gen"

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        self.requests.append({"messages": messages, "seed": seed})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps({"items": reply})
        return LLMResult(text, self.model, 100, 50, 1.0,
                         {"load_s": 0.1, "prompt_s": 0.2, "generate_s": 0.5, "total_s": 0.8})


class FakeVerifier:
    """Judges an option correct if its text is in TRUE_ANSWERS."""

    model = "fake-verifier"

    def __init__(self, fail=False):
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
        return LLMResult(json.dumps(reply), self.model, 80, 20, 0.5, {"total_s": 0.4})


class FakeEmbedder:
    """Bag-of-words vectors: identical texts get cosine 1, texts sharing no word get 0."""

    model = "fake-embed"

    def _vectors(self, texts):
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 256] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def embed_documents(self, texts):
        return self._vectors(texts)

    def embed_queries(self, texts):
        return self._vectors(texts)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def no_real_servers(monkeypatch):
    """Two chunks (Leaves, Roots), and any attempt to build a real model client fails the test."""
    monkeypatch.setattr(pipeline, "CHUNK_MAX_TOKENS", 60)
    monkeypatch.setattr(pipeline, "CHUNK_MIN_TOKENS", 20)

    def refuse(request):
        raise AssertionError("a test tried to build a real model client")

    monkeypatch.setattr(pipeline, "make_generator", refuse)
    monkeypatch.setattr(pipeline, "make_verifier",
                        lambda request: None if request.verifier is None else refuse(request))
    monkeypatch.setattr(pipeline, "make_embedder",
                        lambda request: None if request.embedder is None else refuse(request))


@pytest.fixture
def library(tmp_path):
    with Library(tmp_path / "library.sqlite") as store:
        store.add_lesson(LESSON, lesson_id="plants")
        yield store


def run_lesson_job(library, replies, **settings):
    """Runs a 4-item whole-lesson job on "plants" with scripted replies; returns the job id."""
    request = {"lesson_id": "plants", "n_items": 4, "verifier": None, "embedder": None,
               "repair_rounds": 0, "seed": 5, **settings}
    job_id = library.create_job("lesson", request)
    run_library_job(library, job_id, generator_client=ScriptedGenerator(replies),
                    verifier_client=FakeVerifier() if request["verifier"] else None,
                    embedder_client=FakeEmbedder() if request["embedder"] else None)
    return job_id


def by_evidence(library, job_id, evidence):
    return next(stored for stored in library.items(job_id) if stored.item.evidence == evidence)


def test_regenerating_a_failed_item_replaces_it_and_records_the_run(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS]])
    failed = by_evidence(library, job_id, LEAF_BANNED["evidence"])
    assert not failed.passed
    generator = ScriptedGenerator([[LEAF_COLOURS]])

    run = regenerate_item(library, failed.id, generator_client=generator)

    assert run.changed and run.passed and run.round == REGENERATE_ROUND_BASE
    lesson_chunk = library.get_chunk(failed.chunk_id)
    assert run.seed == 5 + REGENERATE_ROUND_BASE * pipeline.REPAIR_SEED_STRIDE + lesson_chunk.index
    assert generator.requests[0]["seed"] == run.seed
    stored = library.get_item(failed.id)
    assert stored.passed and not stored.edited and stored.item == stored.original
    assert stored.item.correct_answer == "red and blue" and stored.position == failed.position
    text = library.get_lesson("plants").text
    assert text[stored.evidence_start:stored.evidence_end] == LEAF_COLOURS["evidence"]
    assert {check["name"] for check in stored.checks} >= {BANNED_OPTION, DUPLICATE}

    user = generator.requests[0]["messages"][-1]["content"]
    assert "all of the above" in user                       # the failure is fed back
    assert LEAF_OXYGEN["stem"] in user and ROOT_ABSORB["stem"] in user   # the rest is avoided

    [entry] = library.item_history(item_id=failed.id)
    assert entry.kind == "regenerate" and entry.job_id == job_id
    assert entry.data["before"]["item"]["options"] == failed.item.options
    assert entry.data["call"]["reply"] and entry.data["call"]["messages"][-1]["content"] == user
    assert [stage["name"] for stage in entry.data["trace"]] == ["generate", "check"]
    assert entry.data["trace"][0]["info"]["feedback"] is True


def test_the_next_regeneration_gets_the_next_round_and_a_passing_item_avoids_its_own_stem(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]])
    good = by_evidence(library, job_id, LEAF_PLACE["evidence"])
    first = regenerate_item(library, good.id, generator_client=ScriptedGenerator([[LEAF_COLOURS]]))
    generator = ScriptedGenerator([[LEAF_PLACE]])
    second = regenerate_item(library, good.id, generator_client=generator)

    assert (first.round, second.round) == (REGENERATE_ROUND_BASE, REGENERATE_ROUND_BASE + 1)
    assert second.seed - first.seed == pipeline.REPAIR_SEED_STRIDE
    user = generator.requests[0]["messages"][-1]["content"]
    assert LEAF_COLOURS["stem"] in user and "previous attempt" not in user
    assert [entry.kind for entry in library.item_history(job_id=job_id)] == ["regenerate"] * 2
    # The key keeps the slot's planned position (the set stays balanced) and the distractors are
    # shuffled with slot_rng(job seed, slot, round), as in the pipeline.
    slot = item_context(library, good.id).slot
    assert slot.key_position is not None
    rest = list(LEAF_PLACE["distractors"])
    pipeline.slot_rng(5, slot.index, REGENERATE_ROUND_BASE + 1).shuffle(rest)
    options = rest[:slot.key_position] + [LEAF_PLACE["correct_answer"]] + rest[slot.key_position:]
    assert library.get_item(good.id).item.options == options
    assert library.get_item(good.id).item.answer_index == slot.key_position


def test_short_style_regeneration_is_a_plain_resample(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS]],
                            style="short")
    failed = by_evidence(library, job_id, LEAF_BANNED["evidence"])
    generator = ScriptedGenerator([[LEAF_COLOURS]])
    run = regenerate_item(library, failed.id, generator_client=generator)
    user = generator.requests[0]["messages"][-1]["content"]
    assert "previous attempt" not in user and "already in the set" not in user
    assert run.trace[0]["info"]["steered"] is False and run.changed


def test_a_failed_generation_leaves_the_item_and_is_still_recorded(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS]])
    failed = by_evidence(library, job_id, LEAF_BANNED["evidence"])
    run = regenerate_item(library, failed.id,
                          generator_client=ScriptedGenerator([LLMError("server is down")]))
    assert not run.changed and run.passed is None and run.after is None
    assert any("no usable item" in error for error in run.errors)
    assert library.get_item(failed.id).item == failed.item
    [entry] = library.item_history(item_id=failed.id)
    assert "server is down" in entry.data["call"]["error"]


def test_regeneration_runs_the_verifier_and_judges_duplicates_against_the_set(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]],
                            verifier="fake", embedder="fake")
    target = by_evidence(library, job_id, LEAF_PLACE["evidence"])
    verifier = FakeVerifier()
    run = regenerate_item(library, target.id, generator_client=ScriptedGenerator([[ROOT_ABSORB]]),
                          verifier_client=verifier, embedder_client=FakeEmbedder())
    checks = {check["name"]: check for check in run.checks}
    assert verifier.calls == 2 and checks[ANSWERABLE]["passed"]  # with the chunk, closed-book
    # ROOT_ABSORB's evidence is not in the Leaves chunk, and the item repeats a kept one.
    assert not checks["evidence"]["passed"] and not checks[DUPLICATE]["passed"]
    assert run.changed and not run.passed and not library.get_item(target.id).passed


def test_a_verifier_failure_keeps_the_code_checks(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_BANNED], [ROOT_ABSORB, ROOT_HAIRS]],
                            verifier="fake")
    failed = by_evidence(library, job_id, LEAF_BANNED["evidence"])
    run = regenerate_item(library, failed.id, generator_client=ScriptedGenerator([[LEAF_COLOURS]]),
                          verifier_client=FakeVerifier(fail=True))
    assert any("verifier failed" in error for error in run.errors)
    assert ANSWERABLE not in {check["name"] for check in run.checks} and run.passed


def test_recheck_stores_new_verdicts_for_an_edited_item_and_keeps_the_original(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_COLOURS], [ROOT_ABSORB, ROOT_HAIRS]])
    good = by_evidence(library, job_id, LEAF_COLOURS["evidence"])
    options = list(good.item.options)
    wrong = next(i for i in range(4) if i != good.item.answer_index)
    options[wrong] = "all of the above"
    library.edit_item(good.id, good.item.model_copy(update={"options": options}))
    assert library.get_item(good.id).passed        # the stored verdicts still describe the original

    run = recheck_item(library, good.id)

    stored = library.get_item(good.id)
    assert run.kind == "recheck" and run.changed and run.call is None
    assert not stored.passed and stored.edited and stored.original == good.original
    assert next(c for c in stored.checks if c["name"] == BANNED_OPTION)["passed"] is False
    assert [entry.kind for entry in library.item_history(item_id=good.id)] == ["recheck"]


def test_a_recheck_never_writes_back_over_a_newer_edit(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_COLOURS], [ROOT_ABSORB, ROOT_HAIRS]],
                            verifier="fake")
    good = by_evidence(library, job_id, LEAF_COLOURS["evidence"])
    first = good.item.model_copy(update={"rationale": "First edit."})
    second = good.item.model_copy(update={"rationale": "Second edit."})
    library.edit_item(good.id, first)

    class EditsMidway(FakeVerifier):
        """Saves the second edit while the first one is being checked."""

        def chat(self, messages, **kwargs):
            if self.calls == 0:
                library.edit_item(good.id, second)
            return super().chat(messages, **kwargs)

    run = recheck_item(library, good.id, verifier_client=EditsMidway())
    assert not run.changed and run.after is None
    assert any("edited again" in error for error in run.errors)
    stored = library.get_item(good.id)
    assert stored.item.rationale == "Second edit." and stored.checks == good.checks


def test_topic_job_items_find_their_lesson_jobs_slot_and_seed(tmp_path):
    soil = ("# Soil\n\n## Water in soil\n\nRoots absorb water and minerals from the soil. Soil "
            "holds water between its grains. Clay soil keeps more water than sandy soil does.\n\n"
            "## Life in soil\n\nEarthworms mix the soil and dig long tunnels. Fungi break down "
            "dead leaves into humus. Ants carry seeds into their nests.")
    with Library(tmp_path / "topic.sqlite") as store:
        store.add_lesson(LESSON, lesson_id="plants")
        store.add_lesson(soil, lesson_id="soil")
        request = TopicRequest(topic="roots absorb water from the soil", n_items=2, seed=3,
                               verifier=None, embedder="fake", repair_rounds=0)
        job_id = store.create_job("topic", request.to_dict())
        index = VectorIndex(":memory:")
        try:
            sentences = {"plants": ROOT_ABSORB, "soil": item(
                "What does clay soil keep more of than sandy soil?", "water",
                ["sand", "air", "salt"], "Clay soil keeps more water than sandy soil does.")}

            class ByLesson(ScriptedGenerator):
                def chat(self, messages, **kwargs):
                    lesson = "soil" if "Clay soil" in messages[-1]["content"] else "plants"
                    self.replies = [[sentences[lesson]]]
                    return super().chat(messages, **kwargs)

            run_library_job(store, job_id, index=index, generator_client=ByLesson([]),
                            embedder_client=FakeEmbedder())
        finally:
            index.close()
        job = store.get_job(job_id)
        lessons = [lesson["lesson_id"] for lesson in job.result["lessons"]]
        for stored in store.items(job_id):
            planned = planned_slot(job, stored)
            position = lessons.index(stored.lesson_id)
            assert planned.found and planned.seed == 3 + position * LESSON_SEED_STRIDE
        second = store.items(job_id)[1]
        run = regenerate_item(store, second.id, generator_client=ByLesson([]),
                              embedder_client=FakeEmbedder())
        position = lessons.index(second.lesson_id)
        chunk_index = store.get_chunk(second.chunk_id).index
        assert run.seed == (3 + position * LESSON_SEED_STRIDE
                            + REGENERATE_ROUND_BASE * pipeline.REPAIR_SEED_STRIDE + chunk_index)


def test_items_that_cannot_be_regenerated_raise(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]])
    stored = library.items(job_id)[0]
    with pytest.raises(ValueError, match="unknown item"):
        regenerate_item(library, 9999, generator_client=ScriptedGenerator([]))
    library.delete_lesson("plants")
    with pytest.raises(ValueError, match="no longer in the library"):
        regenerate_item(library, stored.id, generator_client=ScriptedGenerator([]))
    with pytest.raises(ValueError, match="no longer in the library"):
        recheck_item(library, stored.id)


def test_planned_slot_falls_back_to_the_stored_item_without_a_result(library):
    job_id = run_lesson_job(library, [[LEAF_OXYGEN, LEAF_PLACE], [ROOT_ABSORB, ROOT_HAIRS]])
    job, stored = library.get_job(job_id), library.items(job_id)[2]
    planned = planned_slot(job, stored)
    assert planned.found and planned.seed == 5
    assert planned.index == job.result["items"][2]["slot"]
    bare = planned_slot(dataclasses.replace(job, result=None), stored)
    assert not bare.found and bare.index == stored.position and bare.seed == 5
    assert bare.bloom == stored.original.bloom
