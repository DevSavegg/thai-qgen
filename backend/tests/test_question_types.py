"""
Contract tests for the question types in backend/qgen/schema.py: the generated models of single (2-6
options), multi (3-6) and true/false, the stored MCQItem with its backward-compatible answer_index,
key placement, and the round trips between the generated and the stored forms.

    uv run pytest backend/tests/test_question_types.py -q -p no:cacheprovider
"""

import json
import random
from collections import Counter

import pytest
from pydantic import ValidationError

from qgen.schema import (
    GeneratedMCQ,
    GeneratedMulti,
    GeneratedSet,
    GeneratedTrueFalse,
    MCQItem,
    OPTION_LIMITS,
    QuestionType,
    TRUE_FALSE_OPTIONS,
    as_written,
    check_option_count,
    generated_item_model,
    generated_set_model,
    generated_set_schema,
    parse_generated,
    to_generated,
    to_mcq_item,
)


def single(n_options=4, **overrides):
    data = {"bloom": "remember", "difficulty": "easy",
            "evidence": "Chlorophyll absorbs mostly red and blue light.",
            "stem": "Which colours does chlorophyll absorb most?", "correct_answer": "red and blue",
            "distractors": ["green and yellow", "orange and violet", "white and grey",
                            "black and brown", "pink and cyan"][: n_options - 1],
            "rationale": "The excerpt says so."}
    data.update(overrides)
    return data


def multi(keys=("oxygen", "glucose"), wrong=("nitrogen", "methane"), **overrides):
    data = {"bloom": "understand", "difficulty": "medium",
            "evidence": "Photosynthesis makes glucose and releases oxygen.",
            "stem": "Which of the following does photosynthesis produce? (Select all that apply.)",
            "correct_answers": list(keys), "distractors": list(wrong),
            "rationale": "The excerpt names glucose and oxygen as its products."}
    data.update(overrides)
    return data


def true_false(is_true=False, **overrides):
    data = {"bloom": "remember", "difficulty": "easy",
            "evidence": "Photosynthesis takes place in the chloroplasts of leaf cells.",
            "statement": "Leaf cells carry out photosynthesis in their mitochondria.",
            "is_true": is_true, "rationale": "The excerpt says chloroplasts, not mitochondria."}
    data.update(overrides)
    return data


# --- generated models -----------------------------------------------------------------------


def test_field_order_is_generation_order_for_every_type():
    assert list(generated_item_model("single", 5).model_fields) == [
        "form", "bloom", "difficulty", "evidence", "stem", "correct_answer", "distractors",
        "rationale"]
    assert list(generated_item_model("multi", 4).model_fields) == [
        "bloom", "difficulty", "evidence", "stem", "correct_answers", "distractors", "rationale"]
    assert list(GeneratedTrueFalse.model_fields) == [
        "bloom", "difficulty", "evidence", "statement", "is_true", "rationale"]


@pytest.mark.parametrize("n_options", [2, 3, 4, 5, 6])
def test_single_fixes_the_distractor_count(n_options):
    model = generated_item_model("single", n_options)
    assert model.model_validate(single(n_options)).n_options == n_options
    with pytest.raises(ValidationError):
        model.model_validate(single(n_options, distractors=single(n_options)["distractors"][:-1]))
    assert generated_item_model("single", 4) is GeneratedMCQ
    assert generated_set_model("single", 4) is GeneratedSet


@pytest.mark.parametrize("keys, wrong, ok", [
    (["oxygen"], ["nitrogen", "methane", "argon"], True),
    (["oxygen", "glucose", "water"], ["nitrogen"], True),
    (["oxygen", "glucose"], ["nitrogen"], False),                 # 3 options for a 4-option call
    (["oxygen", "glucose", "water", "starch"], [], False),        # no wrong option
    (["oxygen", "Oxygen"], ["nitrogen", "methane"], False),        # a repeated option
])
def test_multi_needs_its_option_count_with_a_key_and_a_wrong_option(keys, wrong, ok):
    model = generated_item_model("multi", 4)
    if ok:
        assert model.model_validate(multi(keys, wrong)).n_options == 4
    else:
        with pytest.raises(ValidationError):
            model.model_validate(multi(keys, wrong))


def test_true_false_has_a_statement_and_a_truth():
    item = GeneratedTrueFalse.model_validate(true_false())
    assert item.n_options == 2 and item.question_type is QuestionType.TRUE_FALSE
    with pytest.raises(ValidationError):
        GeneratedTrueFalse.model_validate(true_false(statement="  "))


@pytest.mark.parametrize("qtype, n_options", [("single", 1), ("single", 7), ("multi", 2),
                                               ("multi", 7), ("true_false", 4), ("essay", 4)])
def test_option_counts_outside_the_limits_raise(qtype, n_options):
    with pytest.raises(ValueError):
        check_option_count(qtype, n_options)
    assert OPTION_LIMITS[QuestionType.MULTI] == (3, 6)


@pytest.mark.parametrize("qtype, n_options", [("single", 2), ("single", 6), ("multi", 3),
                                               ("multi", 6), ("true_false", 2)])
def test_schemas_fix_the_item_count_and_are_plain_json(qtype, n_options):
    schema = generated_set_schema(3, qtype, n_options)
    assert schema["properties"]["items"]["minItems"] == schema["properties"]["items"]["maxItems"] == 3
    json.dumps(schema)


def test_parse_generated_finds_the_type_from_the_fields():
    assert isinstance(parse_generated(single(6)), GeneratedMCQ)
    assert parse_generated(single(6)).n_options == 6
    assert isinstance(parse_generated(multi()), GeneratedMulti)
    assert isinstance(parse_generated(true_false()), GeneratedTrueFalse)
    with pytest.raises(ValueError):
        parse_generated(single(4, distractors=[]))


# --- the stored item ------------------------------------------------------------------------


def test_old_stored_items_still_load_and_dump_their_answer_index():
    old = {"bloom": "remember", "difficulty": "easy", "evidence": "e", "stem": "s",
           "options": ["a", "b", "c", "d"], "answer_index": 2, "rationale": "r"}
    item = MCQItem.model_validate_json(json.dumps(old))
    assert item.type is QuestionType.SINGLE and item.answer_index == 2
    assert item.correct_answer == "c" and item.distractors == ["a", "b", "d"]
    dumped = item.model_dump(mode="json")
    assert dumped["answer_index"] == 2 and dumped["answer_indices"] == [2]
    assert MCQItem.model_validate(dumped) == item


def test_the_app_edit_flow_moves_the_key_with_answer_index():
    item = MCQItem(bloom="remember", difficulty="easy", evidence="e", stem="s",
                   options=["a", "b", "c", "d"], answer_index=0, rationale="r")
    edited = MCQItem.model_validate({**item.model_dump(), "answer_index": 3, "stem": "t"})
    assert edited.answer_indices == [3] and edited.correct_answer == "d"


def test_multi_items_keep_several_keys_and_no_answer_index():
    item = MCQItem(type="multi", bloom="remember", difficulty="easy", evidence="e", stem="s",
                   options=["a", "b", "c", "d"], answer_indices=[3, 1], rationale="r")
    assert item.answer_indices == [1, 3] and item.answer_index is None
    assert item.correct_answers == ["b", "d"] and item.distractors == ["a", "c"]
    assert "answer_index" not in item.model_dump()
    with pytest.raises(ValueError):
        item.correct_answer
    with pytest.raises(ValidationError):
        MCQItem.model_validate({**item.model_dump(), "answer_indices": [0, 1, 2, 3]})
    with pytest.raises(ValidationError):
        MCQItem.model_validate({**item.model_dump(), "answer_index": 1})
    assert MCQItem.model_validate_json(item.model_dump_json()) == item


def test_true_false_items_have_the_fixed_localized_options():
    item = to_mcq_item(GeneratedTrueFalse.model_validate(true_false(True)), random.Random(0),
                       lang="th")
    assert item.options == list(TRUE_FALSE_OPTIONS["th"]) and item.is_true is True
    assert item.correct_answer == "ถูก" and item.stem.startswith("Leaf cells")
    with pytest.raises(ValidationError):
        MCQItem.model_validate({**item.model_dump(), "options": ["Yes", "No"]})
    english = to_mcq_item(GeneratedTrueFalse.model_validate(true_false()), random.Random(0))
    assert english.options == ["True", "False"] and english.answer_index == 1


# --- placing the key --------------------------------------------------------------------------


@pytest.mark.parametrize("n_options", [2, 3, 5, 6])
def test_the_key_goes_to_the_planned_position(n_options):
    gen = generated_item_model("single", n_options).model_validate(single(n_options))
    for position in range(n_options):
        item = to_mcq_item(gen, random.Random(position), key_position=position)
        assert item.answer_index == position and item.correct_answer == gen.correct_answer
        assert sorted(item.options) == sorted([gen.correct_answer, *gen.distractors])
    with pytest.raises(ValueError):
        to_mcq_item(gen, random.Random(0), key_position=n_options)


def test_without_a_planned_position_the_shuffle_is_the_old_one():
    gen = GeneratedMCQ.model_validate(single())
    options = [gen.correct_answer, *gen.distractors]
    random.Random(7).shuffle(options)
    assert to_mcq_item(gen, random.Random(7)).options == options


def test_a_multi_items_first_key_goes_to_the_planned_position():
    gen = generated_item_model("multi", 4).model_validate(multi())
    item = to_mcq_item(gen, random.Random(3), key_position=2)
    assert item.options[2] == "oxygen" and set(item.correct_answers) == {"oxygen", "glucose"}
    spread = Counter(i for seed in range(200)
                     for i in to_mcq_item(gen, random.Random(seed)).answer_indices)
    assert set(spread) == {0, 1, 2, 3}


def test_round_trips_between_generated_and_stored_forms():
    for gen in (generated_item_model("single", 3).model_validate(single(3)),
                generated_item_model("multi", 4).model_validate(multi()),
                GeneratedTrueFalse.model_validate(true_false(True))):
        stored = to_mcq_item(gen, random.Random(1), key_position=1)
        back = to_generated(stored)
        assert type(back) is type(gen) and back.n_options == gen.n_options
        assert to_generated(stored, evidence="exact copy").evidence == "exact copy"
        written = as_written(gen)
        assert written.type is gen.question_type and written.n_options == gen.n_options
        assert parse_generated(back.model_dump(mode="json")).model_dump() == back.model_dump()
