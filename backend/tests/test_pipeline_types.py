"""
Tests for whole jobs with every question type and with question forms (qgen.pipeline), with a
fake generator that answers per type and a fake verifier that judges per type. No servers.
"""

from __future__ import annotations

import json
import re

import pytest

from qgen import pipeline
from qgen.checks import FORM, WARN
from qgen.forms import classify
from qgen.llm import LLMResult
from qgen.pipeline import JobRequest, check_request_shape, run_job
from qgen.schema import QuestionType

LESSON = (
    "# Plants\n\n"
    "## Leaves\n\n"
    "Photosynthesis takes place in the chloroplasts of leaf cells. Chlorophyll absorbs mostly red "
    "and blue light. The process releases oxygen as a by-product.\n\n"
    "## Roots\n\n"
    "Roots absorb water and minerals from the soil. Root hairs increase the surface area for "
    "absorption. Some roots store food such as starch."
)

SINGLE = {
    "leaves": [("Which gas does the process give off?", "oxygen", ["nitrogen", "hydrogen", "methane"],
                "The process releases oxygen as a by-product."),
               ("In which organelles does photosynthesis happen?", "chloroplasts",
                ["mitochondria", "ribosomes", "vacuoles"],
                "Photosynthesis takes place in the chloroplasts of leaf cells.")],
    "roots": [("What do roots take up from the soil?", "water and minerals",
               ["sugar and starch", "oxygen and light", "salt and sand"],
               "Roots absorb water and minerals from the soil."),
              ("What food do some roots keep?", "starch", ["chlorophyll", "seawater", "nitrogen"],
               "Some roots store food such as starch.")],
}
MULTI = {
    "leaves": ("Which colours does chlorophyll mostly absorb? (Select all that apply.)",
               ["red", "blue"], ["green", "yellow"], "Chlorophyll absorbs mostly red and blue light."),
    "roots": ("What do roots absorb from the soil? (Select all that apply.)",
              ["water", "minerals"], ["sugar", "light"], "Roots absorb water and minerals from the soil."),
}
STATEMENTS = {
    "leaves": {True: ("Leaf cells carry out photosynthesis inside their chloroplasts.",
                      "Photosynthesis takes place in the chloroplasts of leaf cells."),
               False: ("Chlorophyll absorbs mostly green light.",
                       "Chlorophyll absorbs mostly red and blue light.")},
    "roots": {True: ("Root hairs give a root more surface for absorption.",
                     "Root hairs increase the surface area for absorption."),
              False: ("Roots take up sugar from the soil.",
                      "Roots absorb water and minerals from the soil.")},
}
RIGHT = {"oxygen", "chloroplasts", "water and minerals", "starch", "red", "blue", "water", "minerals"}
TRUE_STATEMENTS = {STATEMENTS[p][True][0] for p in STATEMENTS}


class TypedGenerator:
    """Writes good items of the requested type for the chunk in the request; single stems in
    the form `stem_for(asked_form, i)` gives (default: the pool's own stems)."""

    model = "fake-gen"

    def __init__(self, stem_for=None):
        self.requests = []
        self.stem_for = stem_for

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        self.requests.append(messages)
        system, user = messages[0]["content"], messages[-1]["content"]
        part = "leaves" if "chloroplasts" in user.split("</excerpt>")[0] else "roots"
        n = len(re.findall(r"^\d+\. bloom: ", user, re.MULTILINE))
        lines = re.findall(r"^\d+\. bloom: (\w+) \([^)]*\), difficulty: (\w+)(.*)$", user, re.MULTILINE)
        items = []
        for i, (bloom, difficulty, rest) in enumerate(lines[:n]):
            base = {"bloom": bloom, "difficulty": difficulty, "rationale": "The excerpt says so."}
            if system.startswith("You write true/false"):
                truth = "a false statement" not in rest
                text, evidence = STATEMENTS[part][truth]
                items.append(base | {"evidence": evidence, "statement": text, "is_true": truth})
            elif system.startswith('You write "select all'):
                stem, keys, wrong, evidence = MULTI[part]
                items.append(base | {"evidence": evidence, "stem": stem, "correct_answers": keys,
                                     "distractors": wrong})
            else:
                stem, key, wrong, evidence = SINGLE[part][i % 2]
                form = re.search(r"form: (\w+)", rest)
                if self.stem_for and form:
                    stem = self.stem_for(form.group(1), i, part)
                items.append(base | {"form": form.group(1) if form else None, "evidence": evidence,
                                     "stem": stem, "correct_answer": key, "distractors": wrong})
        return LLMResult(json.dumps({"items": items}), self.model, 100, 50, 1.0,
                         {"load_s": 0.1, "prompt_s": 0.2, "generate_s": 0.5, "total_s": 0.8})


class TypedVerifier:
    """Judges by the known right answers and true statements; every item stands alone."""

    model = "fake-verifier"

    def chat(self, messages, *, schema=None, temperature=0.0, max_tokens=None, seed=None):
        props = schema["properties"]
        text = messages[-1]["content"]
        options = dict(re.findall(r"^([A-F])\. (.+)$", text, re.MULTILINE))
        right = [label for label, option in options.items() if option in RIGHT]
        reply = {"reasoning": "checked"}
        if "verdict" in props:
            said = re.search(r"Statement: (.+)", text).group(1).strip()
            reply["verdict"] = "true" if said in TRUE_STATEMENTS else "false"
        if "supported" in props:
            reply["supported"] = {label: label in right for label in props["supported"]["required"]}
        if "best_option" in props:
            reply["best_option"] = right[0] if right else "A"
        if "confidence" in props:
            reply["confidence"] = "low"
        if "self_contained" in props:
            reply |= {"context_reason": "", "self_contained": True, "example_trivia": False}
        return LLMResult(json.dumps(reply), self.model, 80, 20, 0.5, {"total_s": 0.4})


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    monkeypatch.setattr(pipeline, "CHUNK_MAX_TOKENS", 60)
    monkeypatch.setattr(pipeline, "CHUNK_MIN_TOKENS", 20)
    monkeypatch.setattr(pipeline, "make_embedder", lambda request: None)


def job(generator, **fields):
    request = JobRequest(text=LESSON, lesson_id="plants", lang="en", verifier="fake", embedder=None,
                         **fields)
    return run_job(request, generator_client=generator, verifier_client=TypedVerifier())


def test_a_job_mixes_every_type_with_balanced_keys():
    result = job(TypedGenerator(), n_items=6, types=["single", "multi", "true_false"])
    summary = result.summary()
    assert set(summary["by_type"]) == {"single", "multi", "true_false"}
    assert sum(t["planned"] for t in summary["by_type"].values()) == 6
    items = [a.report.item for a in result.kept_attempts]
    by_type = {item.type for item in items}
    assert by_type == set(QuestionType)
    for item in items:
        if item.type is QuestionType.TRUE_FALSE:
            assert item.options == ["True", "False"]
        if item.type is QuestionType.MULTI:
            assert item.answer_index is None and len(item.correct_answers) == 2
    assert summary["key_positions"]
    data = result.to_dict()
    assert {slot["type"] for slot in data["slots"]} == {"single", "multi", "true_false"}
    json.dumps(data)


def test_one_call_never_mixes_types():
    generator = TypedGenerator()
    job(generator, n_items=6, types=["single", "true_false"])
    for messages in generator.requests:
        system = messages[0]["content"]
        assert system.startswith(("You write multiple-choice", "You write true/false"))


def test_a_stem_off_its_form_is_repaired_and_only_warned_on_the_last_round():
    def always_what(form, i, part):
        return SINGLE[part][i % 2][0] if form in ("what", "which") else (
            "What is given off by the process?" if part == "leaves" else "What do roots take up?")

    generator = TypedGenerator(stem_for=always_what)
    result = job(generator, n_items=4, forms=True, bloom_mix={"understand": 1.0})
    planned = [slot.form for slot in result.slots]
    assert all(form is not None for form in planned)
    mismatched = [a for a in result.attempts
                  if a.round == 0 and a.report and any(c.name == FORM for c in a.report.failures)]
    if mismatched:  # the allocation gave a deeper form somewhere: it must be repaired
        repair_prompts = [m[-1]["content"] for m in generator.requests[1:]]
        assert any("Ask it as a" in text for text in repair_prompts)
    for attempt in result.kept_attempts:
        form = attempt.report.check(FORM)
        if form is not None and not form.passed:
            assert form.severity == WARN  # never dropped for its form alone
            assert classify(attempt.report.item.stem)[1] != attempt.report.item.form.value
    summary = result.summary()
    assert "form_mix" in summary and "form_follow_rate" in summary


@pytest.mark.parametrize("kwargs, message", [
    ({"n_items": 51}, "between 1 and 50"),
    ({"n_items": 0}, "between 1 and 50"),
    ({"types": ["single", "essay"]}, "unknown question type"),
    ({"n_options": 7}, "option"),
    ({"max_per_chunk": 0}, "max_per_chunk"),
])
def test_bad_request_shapes_raise_a_plain_error(kwargs, message):
    shape = {"n_items": 6, "types": None, "n_options": 4, "max_per_chunk": 4} | kwargs
    with pytest.raises(ValueError, match=message):
        check_request_shape(**shape)


def test_a_lesson_too_small_for_the_request_says_so():
    result = job(TypedGenerator(), n_items=40, max_per_chunk=2)
    note = result.summary()["note"]
    assert note and note.startswith("This lesson supports about") and "making" in note
