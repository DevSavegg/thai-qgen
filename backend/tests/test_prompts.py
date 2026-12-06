"""
Tests for qgen.prompts: the full and short styles, field order, the cacheable prefix, avoid and
feedback sections, and PROMPT_VERSION. No models.

    uv run pytest backend/tests/test_prompts.py -q -p no:cacheprovider
"""

import re

import pytest

import qgen.prompts as prompts
from qgen.planner import Slot
from qgen.prompts import (
    BLOOM_DEFINITIONS,
    BLOOM_HINTS,
    DIFFICULTY_DEFINITIONS,
    FIELD_GUIDE,
    FIELD_ORDER,
    FULL_SYSTEM_PROMPT,
    PROMPT_VERSION,
    SHORT_SYSTEM_PROMPT,
    generation_messages,
    prompt_digest,
)
from qgen.schema import Bloom, Difficulty, GeneratedMCQ
from qgen.text import Chunk

TH_TEXT = (
    "## ปัจจัยที่เกี่ยวข้อง\n\nถ้ามีความเข้มของแสงมาก อัตราการสังเคราะห์ด้วยแสงจะเพิ่มขึ้นเรื่อย ๆ "
    "การทำงานของเอนไซม์ขึ้นอยู่กับอุณหภูมิ"
)
EN_TEXT = "## Factors\n\nLight intensity raises the rate of photosynthesis up to a point."

TH_CHUNK = Chunk("th-photo", 1, 100, 100 + len(TH_TEXT), TH_TEXT, "ปัจจัยที่เกี่ยวข้อง", 60)
EN_CHUNK = Chunk("en-photo", 1, 100, 100 + len(EN_TEXT), EN_TEXT, "Factors", 20)

SLOTS = [
    Slot(0, 1, Bloom.REMEMBER, Difficulty.EASY),
    Slot(1, 1, Bloom.APPLY, Difficulty.MEDIUM),
    Slot(2, 1, Bloom.ANALYZE, Difficulty.HARD),
]


def user_text(messages):
    assert [m["role"] for m in messages] == ["system", "user"]
    return messages[1]["content"]


# --- full style ------------------------------------------------------------------------------


def test_full_system_prompt_carries_the_item_writing_rules():
    rules = FULL_SYSTEM_PROMPT
    for phrase in [
        "stated in the excerpt or follows directly from it",
        "copied character for character",
        "under about 200 characters",
        "Thai text has no full stops",
        "answer before reading the options",
        "must not contain or hint at the answer",
        "avoid \"not\", \"except\"",
        "half-understands the lesson",
        "false as an answer to the stem, according to the excerpt",
        "can never be a distractor",
        "changing what makes it right",
        "reverse a direction",
        "no \"...\"",
        "the same kind of answer",
        "about the same number of words",
        "must never be the longest",
        "a short phrase of a few words",
        "under 30 words",
        "plan it",
        "the question itself comes last",
        "all of the above",
        "none of the above",
        "both A and B",
        "ถูกทุกข้อ",
        "ไม่มีข้อใดถูก",
        "Each question tests a different point",
        "language of the excerpt",
        "English word in parentheses",
    ]:
        assert phrase in rules, phrase


def test_full_system_prompt_defines_every_level_and_difficulty_with_examples():
    for bloom, definition in BLOOM_DEFINITIONS.items():
        assert f"- {bloom.value}: {definition}" in FULL_SYSTEM_PROMPT
        assert "Example:" in definition
    for difficulty, definition in DIFFICULTY_DEFINITIONS.items():
        assert f"- {difficulty.value}: {definition}" in FULL_SYSTEM_PROMPT
    assert set(BLOOM_DEFINITIONS) == set(Bloom)
    assert set(DIFFICULTY_DEFINITIONS) == set(Difficulty)


def test_field_order_is_the_order_ollama_writes_and_both_prompts_follow_it():
    assert sorted(FIELD_ORDER) == sorted(GeneratedMCQ.model_fields)
    assert FIELD_ORDER == tuple(sorted(GeneratedMCQ.model_fields))
    assert FIELD_ORDER.index("correct_answer") < FIELD_ORDER.index("distractors")
    assert set(FIELD_GUIDE) == set(FIELD_ORDER)
    for prompt in (FULL_SYSTEM_PROMPT, SHORT_SYSTEM_PROMPT):
        positions = [prompt.index(f'"{name}"') for name in FIELD_ORDER]
        assert positions == sorted(positions)
    for name in FIELD_ORDER:
        assert f'- "{name}": {FIELD_GUIDE[name]}' in FULL_SYSTEM_PROMPT


def test_every_level_has_a_short_hint():
    assert set(BLOOM_HINTS) == set(Bloom)
    assert all(len(hint) < len(BLOOM_DEFINITIONS[b]) for b, hint in BLOOM_HINTS.items())


def test_full_thai_message_puts_title_heading_excerpt_first_and_request_last():
    messages = generation_messages(TH_CHUNK, SLOTS, "th", lesson_title="การสังเคราะห์ด้วยแสง")
    assert messages[0]["content"] == FULL_SYSTEM_PROMPT
    text = user_text(messages)
    assert text.startswith("Lesson: การสังเคราะห์ด้วยแสง\nSection: ปัจจัยที่เกี่ยวข้อง\n<excerpt>\n")
    assert f"<excerpt>\n{TH_TEXT}\n</excerpt>" in text
    excerpt_end = text.index("</excerpt>")
    request = text[excerpt_end:]
    assert "Write 3 questions about this excerpt" in request
    assert f"1. bloom: remember ({BLOOM_HINTS[Bloom.REMEMBER]}), difficulty: easy" in request
    assert f"2. bloom: apply ({BLOOM_HINTS[Bloom.APPLY]}), difficulty: medium" in request
    assert f"3. bloom: analyze ({BLOOM_HINTS[Bloom.ANALYZE]}), difficulty: hard" in request
    assert request.index("1. bloom") < request.index("2. bloom") < request.index("3. bloom")
    assert "Write every field in Thai" in request
    assert "word for word" in request
    assert "about as many words as the correct answer" in request
    assert "the excerpt shows it is false" in request
    assert "one unbroken span" in request
    assert "the stem, written last" in request


def test_full_english_message_asks_for_english():
    text = user_text(generation_messages(EN_CHUNK, SLOTS[:1], "en", lesson_title="Photosynthesis"))
    assert text.startswith("Lesson: Photosynthesis\nSection: Factors\n<excerpt>\n")
    assert "Write 1 question about this excerpt" in text
    assert "Write every field in English" in text
    assert "Thai" not in text


def test_title_and_heading_are_optional_and_not_repeated():
    text = user_text(generation_messages(EN_CHUNK, SLOTS, "en"))
    assert text.startswith("Section: Factors\n<excerpt>")
    no_heading = Chunk("en-photo", 0, 0, len(EN_TEXT), EN_TEXT, None, 20)
    assert user_text(generation_messages(no_heading, SLOTS, "en")).startswith("<excerpt>\n")
    title_chunk = Chunk("en-photo", 0, 0, len(EN_TEXT), EN_TEXT, "Photosynthesis", 20)
    text = user_text(generation_messages(title_chunk, SLOTS, "en", lesson_title="Photosynthesis"))
    assert text.startswith("Lesson: Photosynthesis\n<excerpt>")


# --- short style -----------------------------------------------------------------------------


@pytest.mark.parametrize(("lang", "chunk", "language"), [("th", TH_CHUNK, "Thai"), ("en", EN_CHUNK, "English")])
def test_short_style_is_the_excerpt_then_the_item_list(lang, chunk, language):
    messages = generation_messages(chunk, SLOTS, lang, style="short", lesson_title="T")
    assert messages[0]["content"] == SHORT_SYSTEM_PROMPT
    text = user_text(messages)
    assert text == (
        f"Lesson: T\nSection: {chunk.heading}\n<excerpt>\n{chunk.text}\n</excerpt>\n\n"
        f"Write 3 questions in {language}:\n"
        "1. remember, easy\n2. apply, medium\n3. analyze, hard"
    )


def test_short_system_prompt_names_every_output_field_and_is_much_shorter():
    for name in ["items", "bloom", "difficulty", "evidence", "stem", "correct_answer",
                 "distractors", "rationale"]:
        assert f'"{name}"' in SHORT_SYSTEM_PROMPT
    # Revision 5 added the short stand-alone rule; the short prompt is still a fraction of the full one.
    assert len(SHORT_SYSTEM_PROMPT) * 8 < len(FULL_SYSTEM_PROMPT)


# --- per-call tail and prefix caching ---------------------------------------------------------


@pytest.mark.parametrize("style", ["full", "short"])
def test_avoid_stems_and_feedback_come_last_in_that_order(style):
    messages = generation_messages(
        TH_CHUNK, SLOTS, "th", style=style,
        avoid_stems=["  อะไรคือ\nคลอโรฟิลล์?", "", "What limits the rate?"],
        feedback="Item 2: the key is longer than every distractor.",
    )
    text = user_text(messages)
    avoid = text.index("These questions are already in the set")
    feedback = text.index("Your previous attempt had these problems")
    assert text.index("</excerpt>") < text.index("1. ") < avoid < feedback
    assert "- อะไรคือ คลอโรฟิลล์?\n- What limits the rate?" in text
    assert text.endswith("Item 2: the key is longer than every distractor.")
    assert "\n- \n" not in text


def test_empty_avoid_stems_and_feedback_add_nothing():
    plain = generation_messages(EN_CHUNK, SLOTS, "en")
    assert generation_messages(EN_CHUNK, SLOTS, "en", avoid_stems=["  "], feedback=" \n") == plain


@pytest.mark.parametrize("style", ["full", "short"])
def test_calls_on_one_chunk_share_everything_up_to_the_end_of_the_excerpt(style):
    first = generation_messages(TH_CHUNK, SLOTS, "th", style=style, lesson_title="T")
    repair = generation_messages(
        TH_CHUNK, SLOTS[1:], "th", style=style, lesson_title="T",
        avoid_stems=["x"], feedback="fix it",
    )
    assert first[0] == repair[0]
    a, b = user_text(first), user_text(repair)
    shared = a.index("</excerpt>") + len("</excerpt>\n\n")
    assert a[:shared] == b[:shared]


def test_calls_on_different_chunks_and_languages_share_the_system_message():
    th = generation_messages(TH_CHUNK, SLOTS, "th")
    en = generation_messages(EN_CHUNK, SLOTS[:2], "en")
    assert th[0] == en[0]


# --- version and errors ----------------------------------------------------------------------


def test_prompt_version_tracks_the_template_text():
    assert PROMPT_VERSION == f"r{prompts.PROMPT_REVISION}-{prompt_digest(prompts._ALL_TEXT)}"
    assert len(prompt_digest(prompts._ALL_TEXT)) == 8
    edited = [*prompts._ALL_TEXT]
    edited[0] = edited[0].replace("exam", "test")
    assert prompt_digest(edited) != prompt_digest(prompts._ALL_TEXT)


def test_every_prompt_text_constant_is_covered_by_the_version():
    covered = "\x00".join(prompts._ALL_TEXT)
    checked = 0
    for name, value in vars(prompts).items():
        if not re.fullmatch(r"_?[A-Z][A-Z_]*", name) or name == "PROMPT_VERSION":
            continue
        texts = list(value.values()) if isinstance(value, dict) else [value]
        for text in texts:
            if isinstance(text, str):
                assert text in covered, name
                checked += 1
    assert checked >= 20


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        ((TH_CHUNK, SLOTS, "fr"), {}),
        ((TH_CHUNK, SLOTS, "th"), {"style": "long"}),
        ((TH_CHUNK, [], "th"), {}),
    ],
)
def test_bad_arguments_raise(args, kwargs):
    with pytest.raises(ValueError):
        generation_messages(*args, **kwargs)
