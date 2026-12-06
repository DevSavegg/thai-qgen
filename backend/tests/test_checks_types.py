"""
Tests for the checks of every question type (qgen.checks): length cue with k options, the
true/false form, multi stem echo, the true/false copy rule, cross-type duplicates, the verifier
schema and verdicts per type, and the stand-alone check of the closed-book call (synthetic slide
examples: a hotel-booking flow and a colour convention). Fake verifier and embedder: offline.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from qgen.checks import (
    BANNED_OPTION,
    DUPLICATE,
    LENGTH_CUE,
    NEEDS_LESSON,
    REJECT,
    STANDALONE,
    STEM_ECHO,
    TRUE_FALSE_VERDICTS,
    ItemReport,
    check_banned_options,
    check_duplicates,
    check_length_cue,
    check_stem_echo,
    parse_verdict,
    repair_feedback,
    verifier_schema,
    verify_without_lesson,
)
from qgen.llm import LLMResult
from qgen.schema import MCQItem, QuestionType


def single(stem, options, key=0, evidence="e", form=None):
    return MCQItem(type=QuestionType.SINGLE, form=form, bloom="understand", difficulty="medium",
                   evidence=evidence, stem=stem, options=options, answer_indices=[key],
                   rationale="r")


def multi(stem, options, keys, evidence="e"):
    return MCQItem(type=QuestionType.MULTI, bloom="understand", difficulty="medium",
                   evidence=evidence, stem=stem, options=options, answer_indices=keys,
                   rationale="r")


def statement(text, true=True, evidence="e", options=("True", "False")):
    return MCQItem(type=QuestionType.TRUE_FALSE, bloom="remember", difficulty="easy",
                   evidence=evidence, stem=text, options=list(options),
                   answer_indices=[0 if true else 1], rationale="r")


# --- code checks per type --------------------------------------------------------------------


def test_the_length_cue_works_with_five_options():
    cued = single("What do plants release?",
                  ["oxygen released as a by-product of light", "sugar", "salt", "iron", "wax"])
    fair = single("What do plants release?", ["oxygen", "sugar", "salt", "iron", "wax"])
    assert not check_length_cue(cued).passed
    assert check_length_cue(fair).passed and check_length_cue(fair).name == LENGTH_CUE


def test_the_length_cue_of_multi_compares_every_key_with_the_wrong_options():
    cued = multi("Which are products of photosynthesis? (Select all that apply.)",
                 ["oxygen gas released into the air", "glucose made in the leaves", "salt", "iron"],
                 [0, 1])
    fair = multi("Which are products of photosynthesis? (Select all that apply.)",
                 ["oxygen", "glucose", "salt", "iron"], [0, 1])
    assert not check_length_cue(cued).passed and check_length_cue(fair).passed


def test_a_true_false_item_has_no_length_cue():
    assert check_length_cue(statement("Plants release oxygen.")).passed


def test_true_false_needs_the_fixed_pair_of_its_language_and_a_claim():
    assert check_banned_options(statement("Plants release oxygen."), "en").passed
    thai = statement("พืชปล่อยออกซิเจน", options=("ถูก", "ผิด"))
    assert check_banned_options(thai, "th").passed
    wrong_language = statement("พืชปล่อยออกซิเจน")
    result = check_banned_options(wrong_language, "th")
    assert result.name == BANNED_OPTION and not result.passed
    question = statement("Do plants release oxygen?")
    assert not check_banned_options(question, "en").passed


def test_multi_stem_echo_fires_when_only_keys_repeat_the_stem():
    echo = multi("Which gases do leaves release during photosynthesis?",
                 ["leaves release oxygen gas", "leaves release water vapour", "salt", "iron"],
                 [0, 1])
    result = check_stem_echo(echo, "en")
    assert result.name == STEM_ECHO and not result.passed
    fair = multi("Which gases do leaves release during photosynthesis?",
                 ["oxygen", "water vapour", "nitrogen", "argon"], [0, 1])
    assert check_stem_echo(fair, "en").passed


def test_a_statement_copied_from_its_evidence_is_too_easy():
    evidence = "The Calvin cycle happens in the stroma and fixes carbon dioxide into sugar."
    copied = statement(evidence, evidence=evidence)
    paraphrase = statement("Sugar is made from carbon dioxide in the stroma.", evidence=evidence)
    assert not check_stem_echo(copied, "en").passed
    assert check_stem_echo(paraphrase, "en").passed


class KeywordEmbedder:
    """Embeds a text as a one-hot vector of the first keyword it contains."""

    words = ("chlorophyll", "stroma", "oxygen")

    def embed_documents(self, texts):
        rows = []
        for text in texts:
            row = np.zeros(len(self.words) + 1)
            hit = next((i for i, w in enumerate(self.words) if w in text.lower()), len(self.words))
            row[hit] = 1.0
            rows.append(row)
        return np.array(rows)


def test_a_statement_that_gives_a_question_away_is_a_duplicate_across_types():
    question = single("Which pigment absorbs red and blue light?",
                      ["Chlorophyll", "Carotene", "Melanin", "Haemoglobin"])
    gives_away = statement("Chlorophyll is the pigment that absorbs red and blue light.")
    other = statement("The Calvin cycle happens in the stroma.")
    results = check_duplicates([question, gives_away, other], KeywordEmbedder())
    assert [r.passed for r in results] == [True, False, True]
    assert results[1].name == DUPLICATE and results[1].severity == REJECT


# --- verifier per type -----------------------------------------------------------------------


def test_the_verifier_schema_fits_each_type():
    multi_schema = verifier_schema(closed_book=False, question_type="multi", n_options=5)
    assert multi_schema["properties"]["supported"]["required"] == list("ABCDE")
    assert "best_option" not in multi_schema["properties"]
    tf = verifier_schema(closed_book=False, question_type="true_false", n_options=2)
    assert tf["properties"]["verdict"]["enum"] == list(TRUE_FALSE_VERDICTS)
    tf_closed = verifier_schema(closed_book=True, question_type="true_false", n_options=2)
    assert tf_closed["properties"]["verdict"]["enum"] == ["true", "false"]
    assert {"confidence", "context_reason", "self_contained", "example_trivia"} <= set(
        tf_closed["properties"])
    single_closed = verifier_schema(closed_book=True, question_type="single", n_options=6)
    assert single_closed["properties"]["best_option"]["enum"] == list("ABCDEF")


def test_verdicts_parse_for_multi_and_true_false():
    reply = {"reasoning": "r", "supported": {"a": True, "B": False, "C": True}}
    verdict = parse_verdict(json.dumps(reply), question_type="multi", n_options=3)
    assert verdict.correct == {0, 2}
    reply = {"reasoning": "r", "verdict": "Not in excerpt"}
    assert parse_verdict(json.dumps(reply), question_type="true_false",
                         n_options=2).truth == "not_in_excerpt"
    with pytest.raises(ValueError):
        parse_verdict(json.dumps({"reasoning": "r", "verdict": "maybe"}),
                      question_type="true_false", n_options=2)


# --- stand-alone (closed-book call) ----------------------------------------------------------


class ClosedBookVerifier:
    """Answers every closed-book call with the given stand-alone judgement."""

    model = "fake-checker"

    def __init__(self, self_contained=True, example_trivia=False, reason="", fields=True):
        self.reply = {"reasoning": "r", "best_option": "B", "confidence": "low"}
        if fields:
            self.reply.update(context_reason=reason, self_contained=self_contained,
                              example_trivia=example_trivia)
        self.calls = []

    def chat(self, messages, *, schema=None, temperature=0.0, max_tokens=None, seed=None):
        self.calls.append((messages, schema))
        reply = dict(self.reply)
        if "verdict" in schema["properties"]:
            reply.pop("best_option")
            reply["verdict"] = "false"
        return LLMResult(json.dumps(reply), self.model, 10, 10, 0.1, {})


HOTEL = single("What path is followed when booking a room fails?",
               ["The alternative flow", "The main flow", "The exit flow", "The login flow"])
COLOUR = single("Which colour does the suggested convention use for error messages?",
                ["Red", "Blue", "Green", "Grey"])
CONCEPT = single("Why does a user flow show alternative paths?",
                 ["To show what happens when a step fails", "To show the screen colours",
                  "To list the developers", "To count the screens"])


def standalone_of(results):
    return next(r for r in results if r.name == STANDALONE)


def test_a_question_about_a_slides_running_example_is_rejected():
    verifier = ClosedBookVerifier(self_contained=False,
                                  reason="It depends on a booking flow shown on the slide.")
    result = standalone_of(verify_without_lesson(verifier, HOTEL, "en"))
    assert not result.passed and result.severity == REJECT
    assert "only makes sense with the lesson's page open" in result.detail
    assert "booking flow" in result.detail
    schema = verifier.calls[0][1]
    assert {"context_reason", "self_contained", "example_trivia"} <= set(schema["properties"])


def test_example_trivia_is_rejected_even_when_self_contained():
    verifier = ClosedBookVerifier(self_contained=True, example_trivia=True,
                                  reason="Asks which colour a sample picked.")
    result = standalone_of(verify_without_lesson(verifier, COLOUR, "en"))
    assert not result.passed
    assert "incidental detail of an example" in result.detail


def test_a_concept_question_stands_alone_and_needs_lesson_still_runs():
    results = verify_without_lesson(ClosedBookVerifier(), CONCEPT, "en")
    assert standalone_of(results).passed
    assert any(r.name == NEEDS_LESSON for r in results)


def test_a_reply_without_the_standalone_fields_gives_no_judgement():
    results = verify_without_lesson(ClosedBookVerifier(fields=False), CONCEPT, "en")
    assert [r.name for r in results] == [NEEDS_LESSON]


def test_true_false_statements_get_the_standalone_check_too():
    item = statement("In this scenario the second step is skipped.", true=False)
    results = verify_without_lesson(ClosedBookVerifier(self_contained=False), item, "en")
    result = standalone_of(results)
    assert not result.passed and "the statement only makes sense" in result.detail


def test_standalone_feedback_says_to_state_the_scenario_or_ask_the_concept():
    result = standalone_of(verify_without_lesson(ClosedBookVerifier(self_contained=False), HOTEL, "en"))
    text = repair_feedback(ItemReport(HOTEL, 0, [result], None), "en")
    assert "State the scenario in the question, or ask about the concept the example" in text
    tf = statement("In this scenario the second step is skipped.", true=False)
    result = standalone_of(verify_without_lesson(ClosedBookVerifier(self_contained=False), tf, "en"))
    assert "State the scenario in the statement" in repair_feedback(ItemReport(tf, 0, [result], None), "en")
