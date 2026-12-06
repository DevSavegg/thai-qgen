"""
Contract tests for backend/qgen/schema.py, the format every later stage depends on.

    uv run pytest backend/tests/test_schema.py -v

Change the schema and these tests together, never the tests alone.
"""

import json
import random
from collections import Counter

import pytest
from pydantic import ValidationError

from qgen.schema import (
    Bloom,
    Difficulty,
    GeneratedMCQ,
    GeneratedSet,
    MCQItem,
    generated_set_schema,
    to_mcq_item,
)

# The echoed question form first (qgen.forms; optional, so items without one stay valid).
FIELD_ORDER = ["form", "bloom", "difficulty", "evidence", "stem", "correct_answer", "distractors",
               "rationale"]


def thai_mcq(**overrides) -> dict:
    data = {
        "bloom": "remember",
        "difficulty": "easy",
        "evidence": "กระบวนการนี้เกิดขึ้นในคลอโรพลาสต์ ซึ่งมีคลอโรฟิลล์ทำหน้าที่ดูดกลืนแสง",
        "stem": "การสังเคราะห์ด้วยแสงเกิดขึ้นที่ส่วนใดของเซลล์พืช",
        "correct_answer": "คลอโรพลาสต์",
        "distractors": ["ไมโทคอนเดรีย", "นิวเคลียส", "ไรโบโซม"],
        "rationale": "บทเรียนระบุว่ากระบวนการนี้เกิดขึ้นในคลอโรพลาสต์",
    }
    data.update(overrides)
    return data


def english_mcq(**overrides) -> dict:
    data = {
        "bloom": "understand",
        "difficulty": "medium",
        "evidence": "Chlorophyll absorbs mainly red and blue light and reflects green light.",
        "stem": "Why do most leaves look green?",
        "correct_answer": "Chlorophyll reflects green light",
        "distractors": [
            "Chlorophyll absorbs green light",
            "Leaves contain green water",
            "Stomata release green gas",
        ],
        "rationale": "The lesson says chlorophyll reflects green light, so that light reaches our eyes.",
    }
    data.update(overrides)
    return data


def resolve(schema: dict, node: dict) -> dict:
    """Follow local references such as {"$ref": "#/$defs/Bloom"} to the definition."""
    while True:
        if "$ref" in node:
            node = schema["$defs"][node["$ref"].split("/")[-1]]
        elif len(node.get("allOf", [])) == 1:
            node = node["allOf"][0]
        else:
            return node


# Enums


def test_bloom_has_six_levels_lowest_first():
    assert [b.value for b in Bloom] == ["remember", "understand", "apply", "analyze", "evaluate", "create"]


def test_difficulty_levels():
    assert [d.value for d in Difficulty] == ["easy", "medium", "hard"]


# GeneratedMCQ: what the decoder must produce


def test_field_order_is_generation_order():
    assert list(GeneratedMCQ.model_fields) == FIELD_ORDER


@pytest.mark.parametrize("make", [thai_mcq, english_mcq])
def test_valid_items_parse(make):
    item = GeneratedMCQ.model_validate(make())
    assert item.bloom == Bloom(make()["bloom"])
    assert item.difficulty == Difficulty(make()["difficulty"])
    assert item.distractors == make()["distractors"]


def test_strings_are_stripped():
    item = GeneratedMCQ.model_validate(thai_mcq(stem="  ข้อใดถูกต้อง  ", correct_answer=" คลอโรพลาสต์\n"))
    assert item.stem == "ข้อใดถูกต้อง"
    assert item.correct_answer == "คลอโรพลาสต์"


@pytest.mark.parametrize("field", ["evidence", "stem", "correct_answer", "rationale"])
def test_blank_strings_rejected(field):
    with pytest.raises(ValidationError):
        GeneratedMCQ.model_validate(thai_mcq(**{field: "   "}))


@pytest.mark.parametrize("distractors", [[], ["ก", "ข"], ["ก", "ข", "ค", "ง"]])
def test_exactly_three_distractors(distractors):
    with pytest.raises(ValidationError):
        GeneratedMCQ.model_validate(thai_mcq(distractors=distractors))


def test_blank_distractor_rejected():
    with pytest.raises(ValidationError):
        GeneratedMCQ.model_validate(thai_mcq(distractors=["ไมโทคอนเดรีย", "  ", "ไรโบโซม"]))


def test_answer_repeated_as_distractor_rejected():
    with pytest.raises(ValidationError):
        GeneratedMCQ.model_validate(thai_mcq(distractors=[" คลอโรพลาสต์ ", "นิวเคลียส", "ไรโบโซม"]))


def test_duplicate_distractors_rejected_ignoring_case():
    with pytest.raises(ValidationError):
        GeneratedMCQ.model_validate(
            english_mcq(distractors=["Leaves contain green water", "leaves contain  green water", "Stomata"])
        )


def test_unknown_bloom_level_rejected():
    with pytest.raises(ValidationError):
        GeneratedMCQ.model_validate(thai_mcq(bloom="memorize"))


def test_extra_keys_rejected():
    with pytest.raises(ValidationError):
        GeneratedMCQ.model_validate(thai_mcq(answer_index=0))


def test_set_needs_at_least_one_item():
    with pytest.raises(ValidationError):
        GeneratedSet.model_validate({"items": []})
    assert len(GeneratedSet.model_validate({"items": [thai_mcq(), english_mcq()]}).items) == 2


# The JSON schema we hand to the decoder


def test_schema_fixes_item_count():
    items = generated_set_schema(5)["properties"]["items"]
    assert items["minItems"] == 5
    assert items["maxItems"] == 5


def test_schema_calls_are_independent():
    three = generated_set_schema(3)
    five = generated_set_schema(5)
    assert three["properties"]["items"]["maxItems"] == 3
    assert five["properties"]["items"]["maxItems"] == 5


def test_schema_rejects_zero_items():
    with pytest.raises(ValueError):
        generated_set_schema(0)


def test_schema_describes_one_question_fully():
    schema = generated_set_schema(2)
    item = resolve(schema, schema["properties"]["items"]["items"])
    assert list(item["properties"]) == FIELD_ORDER
    assert set(item["required"]) == set(FIELD_ORDER) - {"form"}
    with_form = generated_set_schema(2, with_form=True)
    assert "form" in resolve(with_form, with_form["properties"]["items"]["items"])["required"]
    assert item["additionalProperties"] is False
    assert schema["additionalProperties"] is False

    distractors = item["properties"]["distractors"]
    assert distractors["minItems"] == 3
    assert distractors["maxItems"] == 3
    assert resolve(schema, item["properties"]["bloom"])["enum"] == [b.value for b in Bloom]
    assert resolve(schema, item["properties"]["difficulty"])["enum"] == [d.value for d in Difficulty]


def test_schema_is_plain_json():
    json.dumps(generated_set_schema(1))


# MCQItem and shuffling


def test_shuffle_keeps_answer_and_distractors():
    gen = GeneratedMCQ.model_validate(thai_mcq())
    item = to_mcq_item(gen, random.Random(42))
    assert item.options[item.answer_index] == gen.correct_answer
    assert sorted(item.options) == sorted([gen.correct_answer, *gen.distractors])
    for field in ("bloom", "difficulty", "evidence", "stem", "rationale"):
        assert getattr(item, field) == getattr(gen, field)


def test_shuffle_is_deterministic_per_seed():
    gen = GeneratedMCQ.model_validate(thai_mcq())
    assert to_mcq_item(gen, random.Random(7)) == to_mcq_item(gen, random.Random(7))


def test_answer_positions_are_balanced():
    gen = GeneratedMCQ.model_validate(english_mcq())
    positions = Counter(to_mcq_item(gen, random.Random(seed)).answer_index for seed in range(400))
    assert set(positions) == {0, 1, 2, 3}
    assert min(positions.values()) >= 60  # about 100 each if the shuffle is fair


def test_mcq_item_needs_two_to_six_options_and_a_valid_index():
    data = to_mcq_item(GeneratedMCQ.model_validate(thai_mcq()), random.Random(0)).model_dump()
    key = data["answer_index"]
    with pytest.raises(ValidationError):
        MCQItem.model_validate({**data, "options": [data["options"][key]], "answer_index": 0})
    with pytest.raises(ValidationError):
        MCQItem.model_validate({**data, "options": [*data["options"], "e", "f", "g"]})
    with pytest.raises(ValidationError):
        MCQItem.model_validate({**data, "answer_index": 4})
    with pytest.raises(ValidationError):
        MCQItem.model_validate({**data, "answer_index": -1})
    three = [data["options"][key], *[o for i, o in enumerate(data["options"]) if i != key][:2]]
    assert MCQItem.model_validate({**data, "options": three, "answer_index": 0}).n_options == 3


def test_mcq_item_json_round_trip():
    item = to_mcq_item(GeneratedMCQ.model_validate(english_mcq()), random.Random(1))
    assert MCQItem.model_validate_json(item.model_dump_json()) == item


def test_options_end_alike_so_a_full_stop_gives_nothing_away():
    from qgen.schema import even_option_endings
    assert even_option_endings(["task flow", "user flow.", "decision flow", "site map"]) == [
        "task flow", "user flow", "decision flow", "site map"]
    sentences = ["The plant grows toward the light.", "The leaves turn pale without water.",
                 "The roots stop taking up minerals.", "The stem bends away from the window."]
    assert even_option_endings(sentences) == sentences
    assert even_option_endings(["Chlorophyll.", "Starch.", "Oxygen.", "Water."]) == [
        "Chlorophyll", "Starch", "Oxygen", "Water"]
    assert even_option_endings(["คลอโรฟิลล์.", "แป้ง", "ออกซิเจน", "น้ำ"]) == [
        "คลอโรฟิลล์", "แป้ง", "ออกซิเจน", "น้ำ"]
    assert even_option_endings(["pens, paper, etc.", "the U.S.", "a map", "wait..."]) == [
        "pens, paper, etc.", "the U.S.", "a map", "wait..."]


def test_generated_items_even_out_their_option_endings():
    from qgen.schema import generated_item_model
    single = generated_item_model("single", 4).model_validate({
        "bloom": "remember", "difficulty": "easy", "evidence": "x", "stem": "Which flow?",
        "correct_answer": "task flow", "distractors": ["user flow.", "decision flow", "site map"],
        "rationale": "r"})
    assert single.distractors == ["user flow", "decision flow", "site map"]
    multi = generated_item_model("multi", 4).model_validate({
        "bloom": "remember", "difficulty": "easy", "evidence": "x", "stem": "Which apply?",
        "correct_answers": ["task flow.", "user flow"], "distractors": ["site map", "logo."],
        "rationale": "r"})
    assert multi.correct_answers == ["task flow", "user flow"] and multi.distractors == ["site map", "logo"]


def test_a_select_all_question_with_too_many_options_is_trimmed_not_lost():
    from qgen.schema import generated_item_model
    multi = generated_item_model("multi", 4).model_validate({
        "bloom": "remember", "difficulty": "easy", "evidence": "x", "stem": "Which apply?",
        "correct_answers": ["a", "b", "c"], "distractors": ["d", "e", "f"], "rationale": "r"})
    assert multi.correct_answers == ["a", "b", "c"] and multi.distractors == ["d"]
    too_few = {"bloom": "remember", "difficulty": "easy", "evidence": "x", "stem": "Which apply?",
               "correct_answers": ["a"], "distractors": ["d"], "rationale": "r"}
    with pytest.raises(Exception):
        generated_item_model("multi", 4).model_validate(too_few)
