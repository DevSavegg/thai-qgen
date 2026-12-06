"""
Tests for qgen.forms (question forms: the classifier, the excerpt cues, the allocation) and for
the form check and its feedback in qgen.checks. Offline: Thai cues use pythainlp's newmm only.
"""

from __future__ import annotations

from collections import Counter

import pytest

from qgen.checks import FORM, REJECT, WARN, ItemReport, check_form, repair_feedback
from qgen.forms import (
    ALWAYS,
    BLOOM_FORMS,
    FORM_ORDER,
    SHALLOW_CAP,
    SHALLOW_FORMS,
    TARGET_SHARES,
    allocate_forms,
    classify,
    form_instruction,
    form_name,
    stem_form,
    supported_forms,
)
from qgen.schema import Bloom, MCQItem, QuestionForm, QuestionType

F = QuestionForm


# --- classify --------------------------------------------------------------------------------


@pytest.mark.parametrize("stem, form", [
    ("What is photosynthesis?", "what"),
    ("Which of the following best describes a delta?", "which"),
    ("Which organelle makes ATP?", "which"),
    ("Why do plants need light?", "why"),
    ("How does a river build a delta?", "how"),
    ("When does the river drop its sand?", "when"),
    ("Where does photosynthesis take place?", "where"),
    ("Who proposed the theory of evolution?", "who"),
    ("Whose idea was the printing press?", "who"),
    ("How many chromosomes does a human cell have?", "how_much"),
    ("How long does the light reaction take?", "how_much"),
    ("What happens if the light is switched off?", "what_if"),
    ("If the river were dammed, what would happen to the delta?", "what_if"),
    ("A river slows down near the sea. Why does it drop its sand there?", "why"),
    ("Is the delta made of sand?", "yes_no"),
    ("The river drops its sand at the ___.", "completion"),
    ("Rivers carry sand.", "other"),
])
def test_english_stems_are_classified_by_their_question_word(stem, form):
    assert classify(stem) == ("en", form)


@pytest.mark.parametrize("stem, form", [
    ("การสังเคราะห์ด้วยแสงคืออะไร", "what"),
    ("ข้อใดอธิบายสามเหลี่ยมปากแม่น้ำได้ดีที่สุด", "which"),
    ("พืชต้องการแสงเพราะเหตุใด", "why"),
    ("ทำไมพืชจึงต้องการแสง", "why"),
    ("แม่น้ำสร้างสามเหลี่ยมปากแม่น้ำได้อย่างไร", "how"),
    ("แม่น้ำทิ้งตะกอนเมื่อใด", "when"),
    ("การสังเคราะห์ด้วยแสงเกิดขึ้นที่ใด", "where"),
    ("ใครเป็นผู้เสนอทฤษฎีวิวัฒนาการ", "who"),
    ("เซลล์มนุษย์มีโครโมโซมกี่แท่ง", "how_much"),
    ("น้ำหนักของวัตถุเท่าใด", "how_much"),
    ("ถ้าปิดไฟ พืชจะเกิดอะไรขึ้น", "what_if"),
    ("สามเหลี่ยมปากแม่น้ำเกิดจากตะกอนใช่ไหม", "yes_no"),
])
def test_thai_stems_are_classified_by_their_question_word(stem, form):
    assert classify(stem) == ("th", form)


def test_thai_how_much_is_not_fooled_by_kiao():
    # "เกี่ยว" holds "กี่"; it is not a quantity question.
    assert classify("ข้อใดเกี่ยวข้องกับการหายใจ") == ("th", "which")


def test_stem_form_gives_a_form_or_none():
    assert stem_form("Why do plants need light?") is F.WHY
    assert stem_form("Is the delta made of sand?") is None
    assert stem_form("Rivers carry sand.") is None


# --- cues ------------------------------------------------------------------------------------


def test_english_cues_are_conservative():
    plain = "Photosynthesis is the making of sugar in plants."
    assert set(supported_forms(plain, "en")) == {F.WHAT, F.WHICH}
    rich = ("In 1905 the scientist found that light causes the reaction, so plants grow in the "
            "upper layer of the soil when it is warm. The process has three steps.")
    found = supported_forms(rich, "en")
    assert found[F.WHAT] == ALWAYS and found[F.WHICH] == ALWAYS
    assert {F.WHY, F.HOW, F.WHEN, F.WHERE, F.WHO, F.HOW_MUCH, F.WHAT_IF} <= set(found)
    assert found[F.HOW_MUCH] == "1" and found[F.WHY] == "causes"
    assert list(found) == [f for f in FORM_ORDER if f in found]


def test_thai_cues_match_whole_words():
    text = "เมื่ออุณหภูมิสูง พืชจึงคายน้ำมากขึ้น เพราะปากใบเปิด นักวิทยาศาสตร์วัดได้ 30 เปอร์เซ็นต์"
    found = supported_forms(text, "th")
    assert {F.WHEN, F.WHY, F.WHO, F.HOW_MUCH, F.WHAT_IF} <= set(found)
    assert found[F.HOW_MUCH] == "3"
    # "นัก" inside "น้ำหนัก" is not a person.
    assert F.WHO not in supported_forms("น้ำหนักของวัตถุ", "th")


# --- allocation ------------------------------------------------------------------------------


def every_form() -> dict:
    return {form: ALWAYS if form in SHALLOW_FORMS else "cue" for form in FORM_ORDER}


def test_allocation_reaches_the_target_shares_when_every_form_fits():
    slots = [(bloom, every_form()) for bloom in
             [Bloom.REMEMBER] * 30 + [Bloom.UNDERSTAND] * 30 + [Bloom.APPLY] * 20 + [Bloom.ANALYZE] * 20]
    picks = allocate_forms(slots)
    counts = Counter(form for form, _ in picks)
    assert sum(counts.values()) == 100
    for form, share in TARGET_SHARES.items():
        assert abs(counts[form] / 100 - share) <= 0.06, form
    assert (counts[F.WHAT] + counts[F.WHICH]) / 100 <= SHALLOW_CAP
    for (bloom, _), (form, cue) in zip(slots, picks, strict=True):
        assert form in BLOOM_FORMS[bloom]
        assert cue == (ALWAYS if form in SHALLOW_FORMS else "cue")


def test_a_cue_less_chunk_falls_back_to_what_or_which():
    picks = allocate_forms([(Bloom.APPLY, {F.WHAT: ALWAYS, F.WHICH: ALWAYS})] * 3)
    assert {form for form, _ in picks} == {F.WHICH}  # apply allows which, not what
    picks = allocate_forms([(Bloom.REMEMBER, {F.WHAT: ALWAYS, F.WHICH: ALWAYS})] * 4)
    assert {form for form, _ in picks} <= SHALLOW_FORMS


def test_the_shallow_cap_holds_while_a_deeper_form_fits():
    shallow_only = {F.WHAT: ALWAYS, F.WHICH: ALWAYS}
    with_why = {F.WHAT: ALWAYS, F.WHICH: ALWAYS, F.WHY: "because"}
    slots = [(Bloom.UNDERSTAND, shallow_only)] * 4 + [(Bloom.UNDERSTAND, with_why)] * 6
    picks = allocate_forms(slots)
    shallow = sum(form in SHALLOW_FORMS for form, _ in picks)
    assert shallow <= SHALLOW_CAP * len(slots)
    assert all(form in SHALLOW_FORMS for form, _ in picks[:4])


def test_allocation_is_deterministic_and_varies_forms_within_a_chunk():
    slots = [(Bloom.UNDERSTAND, every_form(), "chunk-a") for _ in range(3)]
    picks = allocate_forms(slots)
    assert picks == allocate_forms(slots)
    assert len({form for form, _ in picks}) == 3


# --- prompts' instruction and the form check -------------------------------------------------


def test_the_instruction_is_in_the_lessons_language():
    assert 'in Thai, put "เพราะเหตุใด" or "ทำไม" in the question' in form_instruction(F.WHY, "th")
    assert form_instruction(F.WHY, "en") == (
        'ask for a cause, reason or purpose that the excerpt states; start the question with "Why"; '
        'the options are answers, never question words')


def test_no_instruction_shows_a_pattern_a_model_could_copy():
    for form in F:
        for lang in ("th", "en"):
            text = form_instruction(form, lang)
            assert "…" not in text and "/" not in text and "..." not in text, (form, lang)
    assert form_name(F.HOW_MUCH) == "How much" and form_name(F.WHAT_IF) == "What if"


def item(stem: str, form: QuestionForm | None, qtype: QuestionType = QuestionType.SINGLE) -> MCQItem:
    if qtype is QuestionType.TRUE_FALSE:
        return MCQItem(type=qtype, bloom="remember", difficulty="easy", evidence="e", stem=stem,
                       options=["True", "False"], answer_indices=[0], rationale="r")
    return MCQItem(type=qtype, form=form, bloom="remember", difficulty="easy", evidence="e",
                   stem=stem, options=["a", "b", "c", "d"], answer_indices=[0], rationale="r")


def test_the_form_check_rejects_before_the_last_round_and_warns_on_it():
    wrong = item("What is a delta?", F.WHY)
    early = check_form(wrong, "en", final=False)
    last = check_form(wrong, "en", final=True)
    assert early.name == FORM and not early.passed and early.severity == REJECT
    assert not last.passed and last.severity == WARN
    assert check_form(item("Why do deltas form?", F.WHY), "en").passed


def test_the_form_check_skips_items_without_a_form_and_other_types():
    assert check_form(item("What is a delta?", None), "en") is None
    tf = item("Deltas form at river mouths.", None, QuestionType.TRUE_FALSE)
    assert check_form(tf, "en") is None


def test_form_feedback_names_the_form_and_its_pattern():
    wrong = item("What is a delta?", F.WHY)
    result = check_form(wrong, "en", final=False)
    text = repair_feedback(ItemReport(wrong, 0, [result], None), "en")
    assert "Ask it as a Why question" in text and 'start the question with "Why"' in text


def test_options_that_are_only_question_words_are_rejected():
    from qgen.checks import check_banned_options, is_question_word_option
    for word in ("เพราะเหตุใด", "ข้อใดถูกต้อง", "กี่ครั้ง", "ทำไม", "Why?", "how many"):
        assert is_question_word_option(word), word
    for answer in ("เพราะเหตุผลด้านความปลอดภัย", "ข้าวเหนียว", "Because heat is trapped", "Who's Who"):
        assert not is_question_word_option(answer), answer
    bad = item("ทำไมชุมชนจึงตั้งศูนย์แปรรูป", F.WHY)
    bad.options = ["เพราะเหตุใด", "เพราะเหตุผล", "ทำไม", "เพราะอะไร"]
    result = check_banned_options(bad, "th")
    assert not result.passed and "question word" in result.detail


def test_a_select_all_stem_that_asks_for_one_answer_is_rejected():
    from qgen.checks import check_form
    multi = item("ข้อใดอธิบายบทบาทของเพลงกล่อมเด็กได้ดีที่สุด (เลือกคำตอบเดียว)", None, QuestionType.MULTI)
    result = check_form(multi, "th", final=True)
    assert result is not None and not result.passed and result.severity == "reject"
    fine = item("ข้อใดบ้างเป็นภูมิปัญญาท้องถิ่น", None, QuestionType.MULTI)
    assert check_form(fine, "th") is None


def test_options_that_are_questions_or_share_an_opening_are_rejected():
    from qgen.checks import check_banned_options
    asks = item("What should a designer do before choosing a UML symbol?", F.WHAT)
    asks.options = ["Why is this component needed?", "What is its responsibility?",
                    "What happens when it changes?", "What does it depend on?"]
    assert "question" in check_banned_options(asks, "en").detail
    shared = item("What does the system boundary define?", F.WHAT)
    shared.options = ["The system boundary defines what is inside",
                      "The system boundary defines what talks to it",
                      "The system boundary defines what is outside",
                      "The system boundary defines who uses it"]
    result = check_banned_options(shared, "en")
    assert not result.passed and "same words" in result.detail
    fine = item("How can a team keep a component focused?", F.HOW)
    fine.options = ["By separating concerns", "By keeping data public", "By adding a cache",
                    "By merging modules"]
    assert check_banned_options(fine, "en").passed


def test_select_all_stems_lose_their_own_select_all_note():
    from qgen.schema import without_select_all_note
    assert without_select_all_note("Which are parts of a use case? (Select all that apply.)") == (
        "Which are parts of a use case?")
    assert without_select_all_note("ข้อใดบ้างเป็นภูมิปัญญาท้องถิ่น (เลือกได้มากกว่า 1 ข้อ)") == (
        "ข้อใดบ้างเป็นภูมิปัญญาท้องถิ่น")
    assert without_select_all_note("Which tools (such as hammers) help?") == (
        "Which tools (such as hammers) help?")
