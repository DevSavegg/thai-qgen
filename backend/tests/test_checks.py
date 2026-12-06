"""Tests for qgen.checks: every check firing and passing, verifier parsing, run_checks order."""

import json

import httpx
import numpy as np
import pytest

from qgen import checks
from qgen.checks import (
    ANSWERABLE,
    BANNED_OPTION,
    CHECK_NAMES,
    DUPLICATE,
    EVIDENCE,
    EVIDENCE_LENGTH,
    LANGUAGE,
    LENGTH_CUE,
    NEEDS_LESSON,
    REJECT,
    SINGLE_ANSWER,
    STEM_ECHO,
    WARN,
    CheckResult,
    CheckStats,
    ItemReport,
    banned_option_reason,
    check_banned_options,
    check_duplicates,
    check_evidence,
    check_evidence_length,
    check_language,
    check_length_cue,
    check_stem_echo,
    check_surface,
    content_words,
    duplicate_text,
    parse_verdict,
    repair_feedback,
    run_checks,
    verifier_messages,
    verifier_schema,
    verify_closed_book,
    verify_with_chunk,
)
from qgen.embed import Embedder
from qgen.ground import EvidenceMatch, locate_evidence
from qgen.llm import LLMError, OllamaClient
from qgen.schema import MCQItem
from qgen.text import Chunk, Span, estimate_tokens, normalize

EN_LESSON = normalize(
    "# Photosynthesis\n\n"
    "Photosynthesis is the process by which green plants, algae and some bacteria turn light "
    "energy into chemical energy. It takes place in the chloroplasts, where the pigment "
    "chlorophyll absorbs mostly red and blue light. The process uses carbon dioxide and water "
    "and releases oxygen as a by-product.\n\n"
    "## Stages\n\n"
    "The light-dependent reactions happen in the thylakoid membranes. The Calvin cycle happens "
    "in the stroma and fixes carbon dioxide into sugar. The rate of photosynthesis depends on "
    "light intensity, carbon dioxide concentration and temperature."
)

TH_LESSON = normalize(
    "# การสังเคราะห์ด้วยแสง\n\n"
    "การสังเคราะห์ด้วยแสงเป็นกระบวนการที่พืชสีเขียว สาหร่าย และแบคทีเรียบางชนิดเปลี่ยนพลังงานแสง"
    "ให้เป็นพลังงานเคมี กระบวนการนี้เกิดขึ้นในคลอโรพลาสต์ ซึ่งมีคลอโรฟิลล์ทำหน้าที่ดูดกลืนแสง\n\n"
    "## ขั้นตอน\n\n"
    "ปฏิกิริยาที่ต้องใช้แสงเกิดขึ้นที่เยื่อไทลาคอยด์ วัฏจักรคัลวินเกิดขึ้นที่สโตรมาและตรึง"
    "คาร์บอนไดออกไซด์ให้เป็นน้ำตาล อัตราการสังเคราะห์ด้วยแสงขึ้นอยู่กับความเข้มของแสง "
    "ความเข้มข้นของคาร์บอนไดออกไซด์ และอุณหภูมิ"
)


def split_chunks(lesson: str, heading_line: str, lang: str) -> list[Chunk]:
    """
    @param lesson a normalized lesson
    @param heading_line the heading where the second chunk starts
    @param lang "th" or "en"
    @return two chunks with exact absolute offsets
    """
    cut = lesson.index(heading_line)
    first, second = lesson[:cut].rstrip(), lesson[cut:]
    return [
        Chunk("lesson", 0, 0, len(first), first, None, estimate_tokens(first, lang)),
        Chunk("lesson", 1, cut, len(lesson), second, None, estimate_tokens(second, lang)),
    ]


EN_CHUNKS = split_chunks(EN_LESSON, "## Stages", "en")
TH_CHUNKS = split_chunks(TH_LESSON, "## ขั้นตอน", "th")


def make_item(stem, options, answer_index=0, evidence="x", rationale="Because the lesson says so."):
    """
    @return an MCQItem with defaults for the fields a test doesn't care about
    """
    return MCQItem(
        bloom="remember",
        difficulty="easy",
        evidence=evidence,
        stem=stem,
        options=options,
        answer_index=answer_index,
        rationale=rationale,
    )


EN_GOOD = make_item(
    "Where does the Calvin cycle take place?",
    ["In the stroma", "In the thylakoid membranes", "In the nucleus", "In the cell wall"],
    0,
    evidence="The Calvin cycle happens in the stroma and fixes carbon dioxide into sugar.",
    rationale="The lesson says the Calvin cycle happens in the stroma.",
)

TH_GOOD = make_item(
    "วัฏจักรคัลวินเกิดขึ้นที่ส่วนใดของคลอโรพลาสต์",
    ["เยื่อไทลาคอยด์", "สโตรมา", "นิวเคลียส", "ผนังเซลล์"],
    1,
    evidence="วัฏจักรคัลวินเกิดขึ้นที่สโตรมาและตรึงคาร์บอนไดออกไซด์ให้เป็นน้ำตาล",
    rationale="บทเรียนระบุว่าวัฏจักรคัลวินเกิดขึ้นที่สโตรมา",
)


# --- evidence --------------------------------------------------------------------------------


@pytest.mark.parametrize("item, chunks, lang", [(EN_GOOD, EN_CHUNKS, "en"), (TH_GOOD, TH_CHUNKS, "th")])
def test_evidence_passes_and_returns_the_absolute_sentence_span(item, chunks, lang):
    result, span = check_evidence(item, chunks[1], lang)
    lesson = EN_LESSON if lang == "en" else TH_LESSON
    assert result.name == EVIDENCE and result.passed and result.severity == REJECT
    assert result.score == 1.0
    assert span is not None and span.start >= chunks[1].start
    cited = lesson[span.start : span.end]
    assert match_text(item.evidence) in match_text(cited)


def match_text(text: str) -> str:
    return "".join(text.split()).rstrip(".")


@pytest.mark.parametrize(
    "evidence, chunks, lang",
    [
        ("Mitochondria release energy from glucose during respiration.", EN_CHUNKS, "en"),
        ("ไมโทคอนเดรียสลายกลูโคสเพื่อปลดปล่อยพลังงานในการหายใจระดับเซลล์", TH_CHUNKS, "th"),
    ],
)
def test_evidence_fails_when_not_in_the_chunk(evidence, chunks, lang):
    item = EN_GOOD.model_copy(update={"evidence": evidence})
    result, span = check_evidence(item, chunks[1], lang)
    assert not result.passed and span is None
    assert "not found in the excerpt" in result.detail
    assert result.score < 0.85


def test_evidence_from_the_wrong_chunk_fails():
    result, span = check_evidence(EN_GOOD, EN_CHUNKS[0], "en")
    assert not result.passed and span is None


def test_short_evidence_fails_with_its_own_reason():
    item = EN_GOOD.model_copy(update={"evidence": "stroma"})
    result, _ = check_evidence(item, EN_CHUNKS[1], "en")
    assert not result.passed and "too short" in result.detail


def test_evidence_length_warns_on_a_long_citation():
    long_match = EvidenceMatch(1.0, Span(0, 900), Span(0, 900), 5, 800)
    short_match = locate_evidence(EN_GOOD.evidence, EN_CHUNKS[1], "en")
    warned, fine = check_evidence_length(long_match), check_evidence_length(short_match)
    assert warned.name == EVIDENCE_LENGTH and warned.severity == WARN and not warned.passed
    assert "900 characters in 5 sentence(s)" in warned.detail and warned.score == 900
    assert fine.passed
    assert check_evidence_length(None).passed


# --- language --------------------------------------------------------------------------------


def test_language_passes_for_thai_with_english_terms():
    item = TH_GOOD.model_copy(update={"options": ["เยื่อไทลาคอยด์ (thylakoid)", "สโตรมา (stroma)", "นิวเคลียส", "ผนังเซลล์"]})
    result = check_language(item, "th")
    assert result.passed and result.score > 0.5


def test_language_fails_for_an_english_item_in_a_thai_lesson():
    result = check_language(EN_GOOD, "th")
    assert not result.passed and "not in Thai" in result.detail


def test_language_fails_for_a_thai_stem_in_an_otherwise_thai_heavy_item():
    item = TH_GOOD.model_copy(update={"stem": "Where does the Calvin cycle happen in the chloroplast?"})
    assert not check_language(item, "th").passed


def test_language_passes_for_english_and_fails_for_thai_in_an_english_lesson():
    assert check_language(EN_GOOD, "en").passed
    result = check_language(TH_GOOD, "en")
    assert not result.passed and "not in English" in result.detail


def test_language_fails_on_chinese_characters_in_thai_text():
    item = TH_GOOD.model_copy(update={"rationale": "บทเรียนระบุว่าวัฏจักรคัลวิน发生ที่สโตรมา"})
    result = check_language(item, "th")
    assert not result.passed and "another script" in result.detail


def test_language_allows_greek_symbols():
    item = EN_GOOD.model_copy(update={"stem": "Which light, of wavelength λ near 680 nm, does chlorophyll absorb?"})
    assert check_language(item, "en").passed


# --- banned options --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "option",
    [
        "All of the above",
        "None of the above.",
        "Both A and B",
        "A, B and C",
        "(A) and (C)",
        "Neither A nor B",
        "All of these",
        "None of the options",
        "ถูกทุกข้อ",
        "ไม่มีข้อใดถูก",
        "ไม่มีข้อใดกล่าวถูก",
        "ถูกทั้ง ก และ ข",
        "ข้อ ก และ ข้อ ค",
        "ทั้งข้อ 1 และ 2",
        "ทุกข้อที่กล่าวมา",
        "ถูก ทุก ข้อ",
    ],
)
def test_banned_options_are_caught(option):
    assert banned_option_reason(option) is not None
    item = make_item("Q?", ["First thing", option, "Third thing", "Fourth thing"], 0)
    result = check_banned_options(item)
    assert not result.passed and "B " in result.detail and "(a distractor)" in result.detail


@pytest.mark.parametrize(
    "option",
    ["Vitamin A and B", "None", "Light above the canopy", "เด็ก และ ขนม", "ข้อมูล และ ข่าว", "ปี 1 และ 2", "สโตรมา"],
)
def test_ordinary_options_are_not_banned(option):
    assert banned_option_reason(option) is None


def test_a_banned_key_is_reported_as_the_key():
    item = make_item("Q?", ["All of the above", "b thing", "c thing", "d thing"], 0)
    assert "(the key)" in check_banned_options(item).detail


def test_clean_item_passes_banned_option():
    assert check_banned_options(EN_GOOD).passed and check_banned_options(TH_GOOD).passed


# --- length cue ------------------------------------------------------------------------------


def test_length_cue_fires_for_a_much_longer_key():
    item = make_item(
        "Where does the Calvin cycle take place?",
        ["In the stroma, the fluid that surrounds the thylakoids inside the chloroplast",
         "In the nucleus", "In the cell wall", "In the vacuole"],
        0,
    )
    result = check_length_cue(item)
    assert not result.passed and result.score >= checks.LENGTH_CUE_RATIO
    assert "longest distractor" in result.detail


def test_length_cue_fires_for_a_much_shorter_key():
    item = make_item(
        "Which gas is released?",
        ["Oxygen", "Carbon dioxide taken from the air", "Nitrogen fixed by soil bacteria",
         "Water vapour lost through the stomata"],
        0,
    )
    result = check_length_cue(item)
    assert not result.passed and "shortest distractor" in result.detail


def test_length_cue_ignores_short_single_word_options():
    item = make_item("Which organelle?", ["Golgi apparatus", "Nucleus", "Ribosome", "Vacuole"], 0)
    assert check_length_cue(item).passed


def test_length_cue_needs_the_ratio_as_well_as_the_gap():
    # 12 characters longer than the longest distractor, but only 1.33x as long
    key = "In the stroma of the chloroplast, around grana"
    longest = "In the thylakoid membrane stacks"
    item = make_item("Where?", [key, longest, "In the cell nucleus", "In the cell wall"], 0)
    assert len(key) - len(longest) >= checks.LENGTH_CUE_MIN_DIFF
    assert len(key) / len(longest) < checks.LENGTH_CUE_RATIO
    assert check_length_cue(item).passed


def test_length_cue_passes_when_the_key_sits_inside_the_range():
    assert check_length_cue(EN_GOOD).passed


def test_length_cue_counts_thai_by_visible_length():
    # 12 visible characters but 18 code points; the distractors have 8 visible characters each
    key = "น้ำที่ไหลผ่านลำธาร"
    item = make_item("ข้อใด", [key, "ดินและหิน", "ลมแรงมาก", "ฝนตกหนัก"], 0)
    assert len(key) - 8 >= checks.LENGTH_CUE_MIN_DIFF
    assert check_length_cue(item).passed


# --- stem echo -------------------------------------------------------------------------------


def test_stem_echo_fires_when_only_the_key_repeats_stem_words():
    item = make_item(
        "Which pigment absorbs red and blue light during photosynthesis?",
        ["The photosynthesis pigment chlorophyll", "Carotene", "Melanin", "Haemoglobin"],
        0,
    )
    result = check_stem_echo(item, "en")
    assert not result.passed and "photosynthesis" in result.detail and "pigment" in result.detail


def test_stem_echo_matches_plurals_and_verb_forms():
    item = make_item(
        "What do chloroplasts produce?",
        ["Sugar produced in the chloroplast", "Proteins", "Nucleic acids", "Fats"],
        0,
    )
    assert not check_stem_echo(item, "en").passed


def test_stem_echo_passes_when_a_distractor_repeats_stem_words_too():
    item = make_item(
        "Which pigment absorbs red and blue light during photosynthesis?",
        ["The photosynthesis pigment chlorophyll", "A photosynthesis enzyme", "Melanin", "Haemoglobin"],
        0,
    )
    assert check_stem_echo(item, "en").passed


def test_stem_echo_ignores_stop_words_and_exam_words():
    item = make_item(
        "Which of the following is true about the stroma?",
        ["It is the place of the Calvin cycle", "Nucleus", "Cell wall", "Vacuole"],
        0,
    )
    assert check_stem_echo(item, "en").passed


def test_stem_echo_in_thai():
    echo = make_item(
        "วัฏจักรคัลวินเกิดขึ้นที่ส่วนใด",
        ["บริเวณที่วัฏจักรคัลวินเกิดขึ้นคือสโตรมา", "นิวเคลียส", "ผนังเซลล์", "แวคิวโอล"],
        0,
    )
    result = check_stem_echo(echo, "th")
    assert not result.passed and "วัฏจักร" in result.detail
    assert check_stem_echo(TH_GOOD, "th").passed
    assert "ข้อ" not in content_words("ข้อใดต่อไปนี้ถูกต้อง", "th")


def test_check_surface_returns_the_four_checks_in_order():
    results = check_surface(EN_GOOD, "en")
    assert [r.name for r in results] == [LANGUAGE, BANNED_OPTION, LENGTH_CUE, STEM_ECHO]
    assert all(r.passed for r in results)
    assert all(r.passed for r in check_surface(TH_GOOD, "th"))


def test_surface_checks_reject_an_unknown_language():
    with pytest.raises(ValueError):
        check_surface(EN_GOOD, "fr")


# --- duplicates ------------------------------------------------------------------------------


class FakeEmbedder:
    """Returns preset vectors by text (an unseen text gets its own orthogonal one), logs calls."""

    DIM = 16

    def __init__(self, vectors: dict[str, list[float]], log: list | None = None):
        self.vectors = {t: v + [0.0] * (self.DIM - len(v)) for t, v in vectors.items()}
        self.calls: list[list[str]] = []
        self.log = log
        self._next_free_axis = self.DIM - 1  # preset vectors use the first few axes

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        if self.log is not None:
            self.log.append(("embed", len(texts)))
        for text in texts:
            if text not in self.vectors:
                self.vectors[text] = [float(i == self._next_free_axis) for i in range(self.DIM)]
                self._next_free_axis -= 1
        rows = np.array([self.vectors[t] for t in texts], dtype=np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def three_items():
    a = make_item("What is in the stroma?", ["The Calvin cycle", "b1", "c1", "d1"], 0)
    b = make_item("Which reactions occur in the stroma?", ["The Calvin cycle", "b2", "c2", "d2"], 0)
    c = make_item("What absorbs light?", ["Chlorophyll", "b3", "c3", "d3"], 0)
    return [a, b, c]


def test_near_duplicate_fails_the_later_item_only():
    a, b, c = three_items()
    embedder = FakeEmbedder({
        duplicate_text(a): [1.0, 0.0, 0.0],
        duplicate_text(b): [0.99, 0.141, 0.0],
        duplicate_text(c): [0.0, 1.0, 0.0],
    })
    results = check_duplicates([a, b, c], embedder, threshold=0.95)
    assert [r.passed for r in results] == [True, False, True]
    assert results[1].name == DUPLICATE and results[1].score == pytest.approx(0.99, abs=1e-3)
    assert "item 0" in results[1].detail and "keys 1.000" in results[1].detail
    # one call: the stem + key texts, then the keys (a and b share the key "The Calvin cycle")
    assert embedder.calls == [
        [duplicate_text(a), duplicate_text(b), duplicate_text(c)] + [a.options[0], b.options[0], c.options[0]]
    ]


def test_similar_questions_with_different_keys_are_not_duplicates():
    a, _, _ = three_items()
    mirror = make_item("What is not in the stroma?", ["Thylakoid membranes", "b", "c", "d"], 0)
    embedder = FakeEmbedder({duplicate_text(a): [1.0, 0.0, 0.0], duplicate_text(mirror): [0.97, 0.243, 0.0]})
    results = check_duplicates([a, mirror], embedder, threshold=0.9, key_threshold=0.85)
    assert results[1].passed and "keys 0.000" in results[1].detail
    stem_and_key_only = check_duplicates([a, mirror], embedder, threshold=0.9, key_threshold=0.0)
    assert not stem_and_key_only[1].passed


def test_similarity_under_the_threshold_passes():
    a, b, c = three_items()
    embedder = FakeEmbedder({duplicate_text(a): [1.0, 0.0, 0.0], duplicate_text(b): [0.8, 0.6, 0.0]})
    results = check_duplicates([a, b], embedder, threshold=0.92)
    assert all(r.passed for r in results)
    assert results[1].score == pytest.approx(0.8, abs=1e-3)


def test_same_stem_fails_even_without_an_embedder():
    a, _, _ = three_items()
    again = make_item("what is in the STROMA ?", ["Sugar", "b", "c", "d"], 0)
    results = check_duplicates([a, again], None)
    assert [r.passed for r in results] == [True, False]
    assert "same as item 0" in results[1].detail


def test_duplicates_with_the_real_embedder_over_mock_transport():
    a, b, c = three_items()
    vectors = {
        duplicate_text(a): [3.0, 0.0], duplicate_text(b): [2.9, 0.1], duplicate_text(c): [0.0, 5.0],
        "The Calvin cycle": [1.0, 0.0], "Chlorophyll": [0.0, 1.0],
    }
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body["input"])
        return httpx.Response(200, json={"embeddings": [vectors[t] for t in body["input"]]})

    embedder = Embedder("bge-m3", transport=httpx.MockTransport(handler))
    embedder._dimension = 2  # the fake vectors are 2-D
    results = check_duplicates([a, b, c], embedder)
    assert [r.passed for r in results] == [True, False, True]
    assert len(requests) == 1 and len(requests[0]) == 5  # the repeated key is sent once


def test_no_items_gives_no_results():
    assert check_duplicates([], FakeEmbedder({})) == []


# --- verifier --------------------------------------------------------------------------------


def ollama_reply(content, completion_tokens=40):
    return httpx.Response(
        200,
        json={
            "model": "gemma3:4b",
            "message": {"role": "assistant", "content": content},
            "prompt_eval_count": 500,
            "eval_count": completion_tokens,
            "load_duration": 0,
            "eval_duration": 400_000_000,
            "total_duration": 600_000_000,
        },
    )


def scripted_verifier(replies, log=None, seen=None):
    """
    Builds an OllamaClient whose replies come from replies[(stem, "chunk" | "closed")].

    @param replies maps (stem, kind) to a dict (sent as JSON) or a raw string
    @param log if given, gets ("verify" | "closed_book", stem) per call
    @param seen if given, gets each request body
    """

    def handler(request):
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        closed = body["messages"][0]["content"] == checks.CLOSED_BOOK_SYSTEM_PROMPT
        user = body["messages"][-1]["content"]
        stem = user.split("Question: ", 1)[1].split("\n", 1)[0]
        kind = "closed" if closed else "chunk"
        if log is not None:
            log.append(("closed_book" if closed else "verify", stem))
        reply = replies[(stem, kind)]
        if isinstance(reply, httpx.Response):
            return reply
        return ollama_reply(reply if isinstance(reply, str) else json.dumps(reply))

    return OllamaClient("gemma", transport=httpx.MockTransport(handler))


ALL_FALSE = {"A": False, "B": False, "C": False, "D": False}


def verdict(best, correct, reasoning="The excerpt says so."):
    """
    @param best the best option's letter
    @param correct the letters judged correct
    @return a verify-v2 reply: reasoning, a true/false verdict per option, best option
    """
    supported = {letter: letter in correct for letter in "ABCD"}
    return {"reasoning": reasoning, "supported": supported, "best_option": best}


def test_verifier_request_has_the_chunk_the_labelled_options_and_a_reasoning_first_schema():
    seen = []
    verifier = scripted_verifier({(EN_GOOD.stem, "chunk"): verdict("A", ["A"])}, seen=seen)
    verify_with_chunk(verifier, EN_GOOD, EN_CHUNKS[1], "en")
    body = seen[0]
    assert list(body["format"]["properties"]) == ["reasoning", "supported", "best_option"]
    assert body["format"]["properties"]["supported"]["required"] == ["A", "B", "C", "D"]
    assert body["format"]["properties"]["best_option"]["enum"] == ["A", "B", "C", "D"]
    assert body["options"]["temperature"] == checks.VERIFIER_TEMPERATURE
    assert body["options"]["num_predict"] == checks.VERIFIER_MAX_TOKENS
    user = body["messages"][1]["content"]
    assert EN_CHUNKS[1].text in user
    assert "A. In the stroma\nB. In the thylakoid membranes\nC. In the nucleus\nD. In the cell wall" in user
    assert user.index(EN_CHUNKS[1].text) < user.index("Question:")


@pytest.mark.parametrize("item, chunk, lang", [(EN_GOOD, EN_CHUNKS[1], "en"), (TH_GOOD, TH_CHUNKS[1], "th")])
def test_verifier_agreeing_with_the_key_passes_both_checks(item, chunk, lang):
    key = "ABCD"[item.answer_index]
    verifier = scripted_verifier({(item.stem, "chunk"): verdict(key, [key])})
    answerable, single = verify_with_chunk(verifier, item, chunk, lang)
    assert (answerable.name, single.name) == (ANSWERABLE, SINGLE_ANSWER)
    assert answerable.passed and single.passed


def test_wrong_key_fails_answerable_and_names_the_chosen_option():
    verifier = scripted_verifier(
        {(EN_GOOD.stem, "chunk"): verdict("B", ["B"], "The excerpt puts it in the thylakoids.")}
    )
    answerable, single = verify_with_chunk(verifier, EN_GOOD, EN_CHUNKS[1], "en")
    assert not answerable.passed
    assert 'chose B "In the thylakoid membranes", not the key A "In the stroma"' in answerable.detail
    assert "thylakoids" in answerable.detail
    assert not single.passed and "not the key" in single.detail


def test_two_correct_options_fail_single_answer_only():
    verifier = scripted_verifier({(TH_GOOD.stem, "chunk"): verdict("B", ["B", "A"])})
    answerable, single = verify_with_chunk(verifier, TH_GOOD, TH_CHUNKS[1], "th")
    assert answerable.passed
    assert not single.passed and single.score == 2.0
    assert 'A "เยื่อไทลาคอยด์"' in single.detail and "as well as the key" in single.detail


def test_best_option_counts_as_correct_even_if_marked_false():
    verifier = scripted_verifier({(EN_GOOD.stem, "chunk"): verdict("A", [])})
    answerable, single = verify_with_chunk(verifier, EN_GOOD, EN_CHUNKS[1], "en")
    assert answerable.passed and single.passed


@pytest.mark.parametrize(
    "reply, reason",
    [
        ("The answer is A.", "not valid JSON"),
        ('{"reasoning": "ok", "supported": {"A": true, "B": fal', "not valid JSON"),
        ({"reasoning": "ok", "supported": ALL_FALSE}, "best_option is missing"),
        ({"reasoning": "ok", "supported": ALL_FALSE, "best_option": "E"}, "best_option has 'E'"),
        ({"reasoning": "ok", "supported": ["A"], "best_option": "A"}, "not an object"),
        ({"reasoning": "ok", "supported": {**ALL_FALSE, "A": "yes"}, "best_option": "A"}, "not true or false"),
        ({"reasoning": "ok", "supported": {"A": True, "B": False}, "best_option": "A"}, "no verdict for C, D"),
        ({"reasoning": "ok", "supported": {**ALL_FALSE, "E": True}, "best_option": "A"}, "supported has 'E'"),
        (["A"], "expected a JSON object"),
    ],
)
def test_malformed_verifier_reply_fails_both_checks_with_a_clear_detail(reply, reason):
    verifier = scripted_verifier({(EN_GOOD.stem, "chunk"): reply})
    answerable, single = verify_with_chunk(verifier, EN_GOOD, EN_CHUNKS[1], "en")
    for result in (answerable, single):
        assert not result.passed and result.score is None
        assert result.detail.startswith("Verifier reply unusable") and reason in result.detail


def test_a_reply_cut_off_by_the_token_cap_says_so():
    cut = ollama_reply('{"reasoning": "The excerpt says the Calvin', checks.VERIFIER_MAX_TOKENS)
    verifier = scripted_verifier({(EN_GOOD.stem, "chunk"): cut})
    answerable, _ = verify_with_chunk(verifier, EN_GOOD, EN_CHUNKS[1], "en")
    assert "VERIFIER_MAX_TOKENS" in answerable.detail


def test_parse_verdict_accepts_loose_labels():
    reply = {"reasoning": " r ", "supported": {"a": False, "(B)": True, "C": False, "d.": True}, "best_option": "b"}
    parsed = parse_verdict(json.dumps(reply))
    assert parsed.best == 1 and parsed.correct == {1, 3} and parsed.reasoning == "r"


def test_parse_verdict_closed_book_needs_a_confidence():
    parsed = parse_verdict('{"reasoning": "r", "best_option": "C", "confidence": "High"}', closed_book=True)
    assert parsed.best == 2 and parsed.confidence == "high"
    with pytest.raises(ValueError, match="confidence"):
        parse_verdict('{"reasoning": "r", "best_option": "C", "confidence": "sure"}', closed_book=True)


def test_schemas_put_reasoning_first():
    assert list(verifier_schema()["properties"])[0] == "reasoning"
    closed = verifier_schema(closed_book=True)
    assert list(closed["properties"]) == ["reasoning", "best_option", "confidence",
                                          "context_reason", "self_contained", "example_trivia"]


def test_server_errors_raise_instead_of_failing_the_item():
    verifier = scripted_verifier({(EN_GOOD.stem, "chunk"): httpx.Response(500, json={"error": "model not found"})})
    with pytest.raises(LLMError, match="model not found"):
        verify_with_chunk(verifier, EN_GOOD, EN_CHUNKS[1], "en")


def test_timeouts_raise_llm_error():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    verifier = OllamaClient("gemma", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError, match="ReadTimeout"):
        verify_with_chunk(verifier, EN_GOOD, EN_CHUNKS[1], "en")


# --- closed book -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "best, confidence, passed",
    [("A", "high", False), ("A", "medium", True), ("B", "high", True), ("A", "low", True)],
)
def test_needs_lesson_warns_only_when_the_key_is_picked_confidently(best, confidence, passed):
    reply = {"reasoning": "General knowledge.", "best_option": best, "confidence": confidence}
    verifier = scripted_verifier({(EN_GOOD.stem, "closed"): reply})
    result = verify_closed_book(verifier, EN_GOOD, "en")
    assert result.name == NEEDS_LESSON and result.severity == WARN
    assert result.passed is passed


def test_closed_book_prompt_has_no_lesson():
    seen = []
    reply = {"reasoning": "r", "best_option": "A", "confidence": "low"}
    verifier = scripted_verifier({(EN_GOOD.stem, "closed"): reply}, seen=seen)
    verify_closed_book(verifier, EN_GOOD, "en")
    assert EN_CHUNKS[1].text not in json.dumps(seen[0]["messages"])
    assert list(seen[0]["format"]["properties"]) == ["reasoning", "best_option", "confidence",
                                                     "context_reason", "self_contained",
                                                     "example_trivia"]


def test_malformed_closed_book_reply_fails_the_warning_with_a_clear_detail():
    verifier = scripted_verifier({(EN_GOOD.stem, "closed"): "{}"})
    result = verify_closed_book(verifier, EN_GOOD, "en")
    assert not result.passed and result.detail.startswith("Verifier reply unusable")


# --- run_checks ------------------------------------------------------------------------------


def en_items():
    second = make_item(
        "What does the Calvin cycle fix into sugar?",
        ["Carbon dioxide", "Oxygen", "Nitrogen", "Water vapour"],
        0,
        evidence="The Calvin cycle happens in the stroma and fixes carbon dioxide into sugar.",
    )
    first_chunk = make_item(
        "Which pigment absorbs mostly red and blue light?",
        ["Carotene", "Chlorophyll", "Melanin", "Haemoglobin"],
        1,
        evidence="where the pigment chlorophyll absorbs mostly red and blue light",
    )
    return [EN_GOOD, second, first_chunk]


def test_run_checks_order_of_phases_and_results():
    items = en_items()
    log = []
    replies = {}
    for item in items:
        key = "ABCD"[item.answer_index]
        replies[(item.stem, "chunk")] = verdict(key, [key])
        replies[(item.stem, "closed")] = {"reasoning": "r", "best_option": key, "confidence": "low"}
    verifier = scripted_verifier(replies, log=log)
    embedder = FakeEmbedder({}, log=log)
    progress = []
    stats = CheckStats()

    reports = run_checks(
        items, [1, 1, 0], EN_CHUNKS, "en", verifier=verifier, embedder=embedder,
        on_progress=lambda *args: progress.append(args), stats=stats,
    )

    # with-chunk calls in chunk order (item 2 is on chunk 0), then closed-book, then one embed batch
    assert [entry[0] for entry in log] == ["verify"] * 3 + ["closed_book"] * 3 + ["embed"]
    assert [entry[1] for entry in log[:3]] == [items[2].stem, items[0].stem, items[1].stem]
    assert log[-1] == ("embed", 6)

    assert [r.item for r in reports] == items and [r.chunk_index for r in reports] == [1, 1, 0]
    for report in reports:
        assert [c.name for c in report.checks] == list(CHECK_NAMES)
        assert report.passed, [c for c in report.checks if not c.passed]
        assert report.evidence_span is not None
    span = reports[2].evidence_span
    assert "chlorophyll absorbs mostly red and blue light" in EN_LESSON[span.start : span.end]

    assert progress[0] == ("code", 1, 3) and ("verify", 3, 3) in progress
    assert ("closed_book", 3, 3) in progress and progress[-1] == ("duplicate", 3, 3)
    assert set(stats.seconds) == {"evidence", "surface", "verify", "closed_book", "duplicate"}
    assert stats.verifier_calls == 6 and stats.verifier_prompt_tokens == 3000
    assert stats.unusable_replies == 0


def test_run_checks_without_verifier_or_embedder_runs_code_checks_and_stem_duplicates():
    reports = run_checks([EN_GOOD, EN_GOOD], [1, 1], EN_CHUNKS, "en")
    names = [c.name for c in reports[0].checks]
    assert ANSWERABLE not in names and NEEDS_LESSON not in names and names[-1] == DUPLICATE
    assert reports[0].passed and not reports[1].passed
    assert reports[1].failures[0].name == DUPLICATE


def test_run_checks_without_closed_book_skips_needs_lesson():
    replies = {(EN_GOOD.stem, "chunk"): verdict("A", ["A"])}
    reports = run_checks([EN_GOOD], [1], EN_CHUNKS, "en", verifier=scripted_verifier(replies), closed_book=False)
    names = [c.name for c in reports[0].checks]
    assert ANSWERABLE in names and SINGLE_ANSWER in names and NEEDS_LESSON not in names


def test_run_checks_validates_its_arguments():
    with pytest.raises(ValueError, match="chunk indexes"):
        run_checks([EN_GOOD], [1, 1], EN_CHUNKS, "en")
    with pytest.raises(ValueError, match="out of range"):
        run_checks([EN_GOOD], [5], EN_CHUNKS, "en")
    with pytest.raises(ValueError):
        run_checks([EN_GOOD], [1], EN_CHUNKS, "xx")
    assert run_checks([], [], EN_CHUNKS, "en") == []


def test_a_warning_does_not_fail_the_item():
    replies = {
        (EN_GOOD.stem, "chunk"): verdict("A", ["A"]),
        (EN_GOOD.stem, "closed"): {"reasoning": "known", "best_option": "A", "confidence": "high"},
    }
    report = run_checks([EN_GOOD], [1], EN_CHUNKS, "en", verifier=scripted_verifier(replies))[0]
    assert report.passed and [w.name for w in report.warnings] == [NEEDS_LESSON]


def test_run_checks_counts_unusable_replies():
    replies = {
        (EN_GOOD.stem, "chunk"): "not json",
        (EN_GOOD.stem, "closed"): {"reasoning": "r", "best_option": "B", "confidence": "low"},
    }
    stats = CheckStats()
    report = run_checks([EN_GOOD], [1], EN_CHUNKS, "en", verifier=scripted_verifier(replies), stats=stats)[0]
    assert stats.unusable_replies == 1
    assert {f.name for f in report.failures} == {ANSWERABLE, SINGLE_ANSWER}


# --- reports and repair feedback -------------------------------------------------------------


def failing_report(lang="en"):
    item = make_item(
        "Which pigment absorbs red and blue light?",
        ["The pigment chlorophyll, found in chloroplasts of plant cells", "Carotene", "All of the above", "Melanin"],
        0,
    )
    return ItemReport(
        item,
        0,
        [
            CheckResult(EVIDENCE, True, REJECT, "Found"),
            check_banned_options(item),
            check_length_cue(item),
            CheckResult(NEEDS_LESSON, False, WARN, "Answerable without the lesson"),
            CheckResult(ANSWERABLE, False, REJECT, 'A checker reading the excerpt chose B "Carotene", not the key A'),
        ],
        None,
    )


def test_report_properties_and_to_dict():
    report = failing_report()
    assert not report.passed
    assert [f.name for f in report.failures] == [BANNED_OPTION, LENGTH_CUE, ANSWERABLE]
    assert [w.name for w in report.warnings] == [NEEDS_LESSON]
    assert report.check(EVIDENCE).passed and report.check(DUPLICATE) is None
    data = json.loads(json.dumps(report.to_dict(), ensure_ascii=False))
    assert data["passed"] is False and data["evidence_span"] is None
    assert data["checks"][1]["name"] == BANNED_OPTION


def test_repair_feedback_lists_each_failure_with_an_instruction():
    feedback = repair_feedback(failing_report(), "en")
    lines = feedback.split("\n")
    assert lines[0].startswith("A check rejected this question:")
    assert len(lines) == 4  # header + three reject failures; the warning is left out
    assert 'C "All of the above"' in lines[1] and "None of the above" in lines[1]
    assert "same length" in lines[2]
    assert "excerpt supports" in lines[3]
    assert "Answerable without the lesson" not in feedback


def test_repair_feedback_uses_thai_examples_and_rules_for_thai_lessons():
    report = failing_report()
    report.checks.append(CheckResult(LANGUAGE, False, REJECT, "The item is not in Thai: 0% of the letters are Thai"))
    feedback = repair_feedback(report, "th")
    assert "ถูกทุกข้อ" in feedback and "in Thai (English technical terms are fine)" in feedback


def test_repair_feedback_is_empty_for_a_passing_item():
    report = ItemReport(EN_GOOD, 1, [CheckResult(EVIDENCE, True, REJECT)], None)
    assert repair_feedback(report, "en") == ""


def test_verifier_messages_name_the_lesson_language():
    assert "(Thai)" in verifier_messages(TH_GOOD, TH_CHUNKS[1], "th")[1]["content"]


# --- review fixes: Thai label lists, repeated options, English terms, duplicates off ---------


@pytest.mark.parametrize(
    "option", ["วิตามิน A และ D", "หมู่เลือด A และ B", "เซลล์ชนิด A หรือ B", "ระหว่างจุด C กับ D",
               "Sol b และ Sol c", "Vitamins A and D"])
def test_a_label_list_inside_a_real_thai_option_is_allowed(option):
    assert banned_option_reason(option) is None


@pytest.mark.parametrize("option", ["ก และ ข", "ตัวเลือก ก และ ค", "ข้อ 1 และ 2 ถูกต้อง", "a และ b"])
def test_a_whole_thai_label_list_is_banned(option):
    assert banned_option_reason(option) is not None


@pytest.mark.parametrize("options", [
    ["Oxygen.", "nitrogen", "oxygen", "methane"],
    ["k", "k​", "b", "c"],
    ["a", "b​", "b", "c"],
])
def test_options_that_say_the_same_thing_are_rejected(options):
    result = check_banned_options(make_item("Which gas?", options, 0))
    assert not result.passed and "repeats option" in result.detail and result.score == 1.0


def test_thai_item_with_english_term_options_passes_language():
    item = make_item("ออร์แกเนลล์ใดสร้าง ATP", ["Mitochondria", "Golgi apparatus", "Ribosome", "Lysosome"],
                     0, rationale="ไมโทคอนเดรียสร้าง ATP")
    assert check_language(item, "th").passed
    expanded = make_item("DNA ย่อมาจากอะไร", ["Deoxyribonucleic acid", "Ribonucleic acid",
                                               "Deoxyribose nucleotide", "Dinucleic acid"], 0,
                         rationale="DNA ย่อมาจาก Deoxyribonucleic acid")
    assert check_language(expanded, "th").passed
    english = make_item("ออร์แกเนลล์ใดสร้าง ATP", [
        "The mitochondria makes all of it", "The Golgi apparatus packs proteins",
        "Ribosomes make the proteins", "Lysosomes digest waste"], 0,
        rationale="The mitochondria produce ATP through respiration in cells.")
    assert not check_language(english, "th").passed


def test_thai_item_with_an_english_rationale_fails_language():
    # From a live run: Thai stem and options, English rationale. It passed on the pooled share.
    item = TH_GOOD.model_copy(update={
        "rationale": "excerpt explicitly states 'ออกซิเจน' as one of the components in the air."})
    result = check_language(item, "th")
    assert not result.passed and "in the rationale" in result.detail
    term_only = TH_GOOD.model_copy(update={"rationale": "Calvin cycle"})
    assert check_language(term_only, "th").passed


def test_run_checks_can_leave_duplicates_to_the_caller():
    reports = run_checks([EN_GOOD, EN_GOOD], [1, 1], EN_CHUNKS, "en", duplicates=False)
    assert all(report.check("duplicate") is None for report in reports)
    assert all(report.passed for report in reports)


def test_stem_echo_lets_false_statements_stay_close_to_their_evidence():
    from qgen.checks import check_stem_echo
    from qgen.schema import MCQItem, QuestionType
    evidence = "A dry run checks each step of the plan under normal conditions."
    def statement(text, is_true):
        return MCQItem(type=QuestionType.TRUE_FALSE, bloom="remember", difficulty="easy",
                       evidence=evidence, stem=text, options=["True", "False"],
                       answer_indices=[0 if is_true else 1], rationale="r")
    changed = statement("A dry run checks each step of the plan under unusual conditions.",
                        False)
    assert check_stem_echo(changed, "en").passed
    copied = statement(evidence, True)
    assert not check_stem_echo(copied, "en").passed


def test_stem_echo_needs_two_shared_words_before_the_key_counts_as_a_giveaway():
    from qgen.checks import check_stem_echo
    from qgen.schema import MCQItem, QuestionType
    def single(stem, key, distractors):
        return MCQItem(type=QuestionType.SINGLE, bloom="remember", difficulty="easy", evidence="e",
                       stem=stem, options=[key, *distractors], answer_indices=[0], rationale="r")
    one_word = single("Which step comes right before checking the availability of the selected room?",
                      "view available rooms", ["log in", "pay the fee", "print a receipt"])
    assert check_stem_echo(one_word, "en").passed
    two_words = single("Which layer stores customer orders in the order database?",
                       "the order database layer", ["the user interface", "the cache", "the API"])
    assert not check_stem_echo(two_words, "en").passed
