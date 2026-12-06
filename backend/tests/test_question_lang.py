"""
Tests for the question language (JobRequest.question_lang): questions in Thai or English whatever
the lesson's language. Prompts, the language and stem_echo checks in both directions, the request,
and the composer field and the note in the set view (GET /api/jobs/{id}/view). All offline.
"""

import pytest

from qgen_api.presets import QUESTION_LANGUAGES, parse_job_spec
from qgen_api.views import question_language_note
from qgen import prompts
from qgen.checks import LANGUAGE, STEM_ECHO, check_language, check_stem_echo, run_checks
from qgen.pipeline import JobRequest, _validate
from qgen.planner import Slot
from qgen.prompts import (
    CROSS_LANGUAGE_RULE,
    SAME_LANGUAGE_RULE,
    generation_messages,
    question_language,
    scenario_messages,
    scenario_question_messages,
)
from qgen.schema import Bloom, Difficulty, MCQItem, QuestionForm, QuestionType
from qgen.text import Chunk, estimate_tokens

TH_TEXT = ("วัฏจักรคัลวินเกิดขึ้นที่สโตรมาและตรึงคาร์บอนไดออกไซด์ให้เป็นน้ำตาล "
           "เพราะคลอโรพลาสต์มีคลอโรฟิลล์ทำหน้าที่ดูดกลืนแสง")
EN_TEXT = ("The Calvin cycle happens in the stroma and fixes carbon dioxide into sugar, because "
           "the chlorophyll in chloroplasts absorbs light.")
TH_CHUNK = Chunk("th", 0, 0, len(TH_TEXT), TH_TEXT, None, estimate_tokens(TH_TEXT, "th"))
EN_CHUNK = Chunk("en", 0, 0, len(EN_TEXT), EN_TEXT, None, estimate_tokens(EN_TEXT, "en"))


def slot(qtype=QuestionType.SINGLE, form=QuestionForm.WHY):
    """
    @param qtype the slot's question type
    @param form its question form (single answer only)
    @return one planned slot on chunk 0
    """
    n_options = 2 if qtype is QuestionType.TRUE_FALSE else 4
    return Slot(0, 0, Bloom.UNDERSTAND, Difficulty.MEDIUM, qtype, n_options, 0,
                form if qtype is QuestionType.SINGLE else None)


def item(stem, options, evidence, rationale, answer=0):
    """
    @return a single-answer item with the given text
    """
    return MCQItem(bloom="remember", difficulty="easy", evidence=evidence, stem=stem,
                   options=options, answer_index=answer, rationale=rationale)


EN_ITEM_FROM_TH = item(
    "Where does the Calvin cycle take place?",
    ["In the stroma", "In the thylakoid membranes", "In the nucleus", "In the cell wall"],
    "วัฏจักรคัลวินเกิดขึ้นที่สโตรมาและตรึงคาร์บอนไดออกไซด์ให้เป็นน้ำตาล",
    "The lesson says the Calvin cycle happens in the stroma.")
TH_ITEM_FROM_EN = item(
    "วัฏจักรคัลวินเกิดขึ้นที่ส่วนใดของคลอโรพลาสต์",
    ["สโตรมา", "เยื่อไทลาคอยด์", "นิวเคลียส", "ผนังเซลล์"],
    "The Calvin cycle happens in the stroma and fixes carbon dioxide into sugar",
    "บทเรียนระบุว่าวัฏจักรคัลวินเกิดขึ้นที่สโตรมา (stroma)")


# --- prompts ----------------------------------------------------------------------------------


@pytest.mark.parametrize("style", ["full", "short"])
@pytest.mark.parametrize("lang,chunk", [("th", TH_CHUNK), ("en", EN_CHUNK)])
@pytest.mark.parametrize("qtype", list(QuestionType))
def test_the_lesson_language_gives_the_same_prompt_as_before(style, lang, chunk, qtype):
    plain = generation_messages(chunk, [slot(qtype)], lang, style=style)
    assert generation_messages(chunk, [slot(qtype)], lang, style=style, question_lang=lang) == plain
    assert generation_messages(chunk, [slot(qtype)], lang, style=style, question_lang=None) == plain
    if style == "full":
        assert SAME_LANGUAGE_RULE in plain[0]["content"]
        assert CROSS_LANGUAGE_RULE not in plain[0]["content"]


def test_the_revision_is_bumped_for_the_question_language():
    assert prompts.PROMPT_REVISION == 7
    assert prompts.PROMPT_VERSION.startswith("r7-")


def test_thai_lesson_english_questions_full_prompt():
    system, user = (m["content"] for m in generation_messages(TH_CHUNK, [slot()], "th",
                                                                question_lang="en"))
    assert CROSS_LANGUAGE_RULE in system and SAME_LANGUAGE_RULE not in system
    assert "in English, translated from the Thai excerpt" in user
    assert 'only "evidence" stays in Thai, copied word for word from the excerpt' in user
    assert 'start the question with "Why"' in user and "เพราะเหตุใด" not in user  # the English question words
    assert "Write every field in" not in user


def test_english_lesson_thai_questions_full_prompt():
    system, user = (m["content"] for m in generation_messages(EN_CHUNK, [slot()], "en",
                                                                question_lang="th"))
    assert CROSS_LANGUAGE_RULE in system
    assert "in Thai, translated from the English excerpt" in user
    assert 'only "evidence" stays in English' in user and "capital letters included" in user
    assert 'in Thai, put "เพราะเหตุใด" or "ทำไม" in the question' in user  # the Thai question words


@pytest.mark.parametrize("qtype", [QuestionType.MULTI, QuestionType.TRUE_FALSE])
def test_other_types_get_the_cross_language_reminder(qtype):
    _, user = (m["content"] for m in generation_messages(TH_CHUNK, [slot(qtype)], "th",
                                                           question_lang="en"))
    fields = "the statement and the rationale" if qtype is QuestionType.TRUE_FALSE else "the stem"
    assert f"Write {fields}" in user and "stays in Thai" in user


def test_short_prompt_names_the_question_language():
    system, user = (m["content"] for m in generation_messages(TH_CHUNK, [slot()], "th",
                                                                style="short", question_lang="en"))
    assert "Write 1 question in English:" in user
    assert system == prompts.system_prompt(QuestionType.SINGLE, 4, "short")


def test_shared_prefix_layout_swaps_every_language_rule():
    system = generation_messages(TH_CHUNK, [slot()], "th", layout="shared_prefix",
                                 question_lang="en")[0]["content"]
    assert system.count(CROSS_LANGUAGE_RULE) == 3 and SAME_LANGUAGE_RULE not in system


def test_cross_language_texts_have_no_ellipsis_or_slash_patterns():
    for direction in (("th", "en"), ("en", "th")):
        lang, qlang = direction
        chunk = TH_CHUNK if lang == "th" else EN_CHUNK
        texts = [generation_messages(chunk, [slot(qtype)], lang, question_lang=qlang)[1]["content"]
                 for qtype in QuestionType]
        texts += [scenario_messages([chunk], lang, "new", question_lang=qlang)[1]["content"]]
        texts += prompts.QUESTION_LANGUAGE_TEXTS
        for text in texts:
            request = text.split("</excerpt>")[-1]
            assert "…" not in request and "..." not in request
            assert " / " not in request.replace("increases / decreases", "")


def test_cross_language_scenarios():
    system, user = (m["content"] for m in scenario_messages([TH_CHUNK], "th", "new",
                                                              question_lang="en"))
    assert CROSS_LANGUAGE_RULE in system
    assert "in English, 80 to 220 words" in user
    assert "copy each lesson_evidence quote word for word from the excerpt, in Thai" in user
    with pytest.raises(ValueError, match="lesson's language"):
        scenario_messages([TH_CHUNK], "th", "lesson", question_lang="en")
    system, user = (m["content"] for m in scenario_question_messages(
        [EN_CHUNK], "Mali's farm", "Mali grows rice.", [slot()], "en", question_lang="th"))
    assert CROSS_LANGUAGE_RULE in system
    assert "evidence_lesson stays in English" in user and "ทำไม" in user


def test_question_language_resolves_and_rejects_unknown_languages():
    assert question_language("th") == "th" and question_language("th", "en") == "en"
    with pytest.raises(ValueError):
        question_language("th", "fr")
    with pytest.raises(ValueError):
        generation_messages(TH_CHUNK, [slot()], "th", question_lang="fr")


# --- checks -----------------------------------------------------------------------------------


def test_language_check_english_questions_from_a_thai_lesson():
    assert not check_language(EN_ITEM_FROM_TH, "th").passed  # the old expectation
    result = check_language(EN_ITEM_FROM_TH, "en", "th")
    assert result.name == LANGUAGE and result.passed
    assert "quoted in Thai" in result.detail


def test_language_check_thai_questions_from_an_english_lesson():
    assert not check_language(TH_ITEM_FROM_EN, "en").passed
    assert check_language(TH_ITEM_FROM_EN, "th", "en").passed


def test_language_check_rejects_translated_evidence():
    translated = EN_ITEM_FROM_TH.model_copy(
        update={"evidence": "The Calvin cycle happens in the stroma"})
    result = check_language(translated, "en", "th")
    assert not result.passed and "not translated" in result.detail
    thai_quote = TH_ITEM_FROM_EN.model_copy(update={"evidence": "วัฏจักรคัลวินเกิดขึ้นที่สโตรมา"})
    assert not check_language(thai_quote, "th", "en").passed


def test_language_check_still_fails_the_wrong_question_language():
    assert not check_language(TH_ITEM_FROM_EN, "en", "th").passed
    assert check_language(EN_ITEM_FROM_TH, "en", "en").passed  # same language: evidence not counted


def test_stem_echo_true_false_across_languages_never_counts_a_copy():
    statement = MCQItem(type=QuestionType.TRUE_FALSE, bloom="remember", difficulty="easy",
                        evidence="DNA", stem="DNA", options=["True", "False"],
                        answer_indices=[0], rationale="r")
    assert not check_stem_echo(statement, "en").passed  # a copy in one language
    result = check_stem_echo(statement, "en", "th")
    assert result.name == STEM_ECHO and result.passed


def test_stem_echo_compares_stem_and_keys_in_the_question_language():
    assert check_stem_echo(EN_ITEM_FROM_TH, "en", "th").passed


@pytest.mark.parametrize("lang,chunk,good,qlang", [("th", TH_CHUNK, EN_ITEM_FROM_TH, "en"),
                                                    ("en", EN_CHUNK, TH_ITEM_FROM_EN, "th")])
def test_run_checks_matches_evidence_in_the_lesson_and_wording_in_the_question_language(
        lang, chunk, good, qlang):
    [report] = run_checks([good], [0], [chunk], lang, duplicates=False, question_lang=qlang)
    assert report.check("evidence").passed
    assert report.check(LANGUAGE).passed
    [same] = run_checks([good], [0], [chunk], lang, duplicates=False)
    assert not same.check(LANGUAGE).passed


# --- request, CLI and app ---------------------------------------------------------------------


def test_job_request_defaults_to_the_lesson_language_and_validates():
    request = JobRequest(text="x", lesson_id="l")
    assert request.question_lang is None and request.question_language("th") == "th"
    assert request.to_dict()["question_lang"] is None
    assert JobRequest(text="x", lesson_id="l", question_lang="en").question_language("th") == "en"
    with pytest.raises(ValueError, match="question_lang"):
        _validate(JobRequest(text="x", lesson_id="l", question_lang="fr"), None, None)


def test_cli_has_question_lang():
    from qgen.cli import parse_args

    args = parse_args(["generate", "lesson.md", "--question-lang", "en"])
    assert args.question_lang == "en"


def test_composer_passes_the_question_language():
    assert list(QUESTION_LANGUAGES) == ["", "th", "en"]
    base = {"mode": "lesson", "lesson_id": "l1", "n_items": "5"}
    assert "question_lang" not in parse_job_spec(base, ["l1"]).request()
    spec = parse_job_spec({**base, "question_lang": "en"}, ["l1"])
    assert spec.request()["question_lang"] == "en"
    with pytest.raises(ValueError, match="question language"):
        parse_job_spec({**base, "question_lang": "fr"}, ["l1"])
    # the fine-tune (short prompt) never saw cross-language rows: steered to the full prompt
    with pytest.raises(ValueError, match="full prompt"):
        parse_job_spec({**base, "question_lang": "en", "preset": "sft-short"}, ["l1"])
    assert parse_job_spec({**base, "preset": "sft-short"}, ["l1"]).request()


def test_set_page_note_only_when_the_languages_differ():
    assert question_language_note({}, "th") is None
    assert question_language_note({"question_lang": "th"}, "th") is None
    note = question_language_note({"question_lang": "en"}, "th")
    assert "English" in note and "stays in Thai" in note
