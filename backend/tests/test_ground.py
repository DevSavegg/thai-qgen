"""Tests for qgen.ground: evidence matching and sentence citations (no network, no GPU)."""

import pytest

from qgen import ground
from qgen.ground import (
    EvidenceMatch,
    chunk_sentences,
    locate_evidence,
    match_key,
    sentences_covering,
)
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


def section_chunk(lesson: str, heading_line: str, lang: str, index: int = 1) -> Chunk:
    """
    @param lesson a normalized lesson
    @param heading_line the heading line where the chunk starts
    @param lang "th" or "en"
    @param index the chunk's index
    @return a chunk from that heading to the end of the lesson, with absolute offsets
    """
    start = lesson.index(heading_line)
    text = lesson[start:]
    return Chunk("lesson", index, start, len(lesson), text, heading_line.lstrip("# "),
                 estimate_tokens(text, lang))


EN_CHUNK = section_chunk(EN_LESSON, "## Stages", "en")
TH_CHUNK = section_chunk(TH_LESSON, "## ขั้นตอน", "th")


def lesson_sentence(lesson: str, text: str) -> Span:
    """
    @param lesson the lesson text
    @param text a sentence copied from it
    @return its absolute span
    """
    start = lesson.index(text)
    return Span(start, start + len(text))


# --- match_key -----------------------------------------------------------------------------


def test_match_key_drops_case_spacing_punctuation_and_symbols():
    assert match_key("The Calvin  cycle, in the STROMA!") == "thecalvincycleinthestroma"
    assert match_key("CO₂ + H₂O → sugar") == match_key("CO₂ H₂O sugar")
    assert match_key("# Heading") == "heading"


def test_match_key_normalizes_before_matching():
    # zero-width space, NBSP and a tone mark typed before its vowel (common in Thai PDFs)
    messy = "ก่ี​คน มา"
    assert match_key(messy) == match_key("กี่คน มา")


def test_match_key_of_punctuation_only_is_empty():
    assert match_key(" .,;!? -- ") == ""


# --- locate_evidence: English ----------------------------------------------------------------


def test_exact_english_sentence_cites_exactly_that_sentence():
    sentence = "The Calvin cycle happens in the stroma and fixes carbon dioxide into sugar."
    match = locate_evidence(sentence, EN_CHUNK, "en")
    assert match.score == 1.0 and match.found
    assert match.span == lesson_sentence(EN_LESSON, sentence)
    assert match.n_sentences == 1
    assert EN_LESSON[match.matched.start : match.matched.end] == sentence[:-1]  # no final period


def test_case_spacing_and_punctuation_changes_still_match():
    copied = "the calvin cycle happens in the stroma, and fixes carbon-dioxide into sugar"
    match = locate_evidence(copied, EN_CHUNK, "en")
    assert match.score == 1.0
    assert match.span == lesson_sentence(
        EN_LESSON, "The Calvin cycle happens in the stroma and fixes carbon dioxide into sugar."
    )


def test_one_dropped_word_is_still_found():
    copied = "The Calvin cycle happens in the stroma and fixes carbon dioxide into sugar."
    copied = copied.replace(" and fixes", " fixes")
    match = locate_evidence(copied, EN_CHUNK, "en")
    assert ground.EVIDENCE_MIN_SCORE <= match.score < 1.0
    assert match.found


def test_sentence_from_another_chunk_is_not_found():
    other_section = "It takes place in the chloroplasts, where the pigment chlorophyll absorbs mostly red and blue light."
    match = locate_evidence(other_section, EN_CHUNK, "en")
    assert match.score < ground.EVIDENCE_MIN_SCORE
    assert not match.found


def test_invented_evidence_is_not_found():
    match = locate_evidence(
        "Mitochondria release energy from glucose during cellular respiration.", EN_CHUNK, "en"
    )
    assert not match.found


def test_evidence_across_two_sentences_cites_both():
    copied = (
        "The light-dependent reactions happen in the thylakoid membranes. "
        "The Calvin cycle happens in the stroma"
    )
    match = locate_evidence(copied, EN_CHUNK, "en")
    assert match.found and match.n_sentences == 2
    first = lesson_sentence(EN_LESSON, "The light-dependent reactions happen in the thylakoid membranes.")
    second = lesson_sentence(
        EN_LESSON, "The Calvin cycle happens in the stroma and fixes carbon dioxide into sugar."
    )
    assert match.span == Span(first.start, second.end)


def test_short_evidence_is_located_but_not_found():
    match = locate_evidence("stroma", EN_CHUNK, "en")
    assert match.score == 1.0
    assert match.evidence_chars == 6 < ground.EVIDENCE_MIN_CHARS
    assert not match.found


def test_evidence_without_letters_gives_none():
    assert locate_evidence("...", EN_CHUNK, "en") is None


def test_evidence_longer_than_the_chunk_still_maps_inside_the_chunk():
    tiny_text = EN_LESSON[EN_LESSON.index("The rate of") :]
    start = EN_LESSON.index(tiny_text)
    tiny = Chunk("lesson", 2, start, len(EN_LESSON), tiny_text, None, 30)
    match = locate_evidence("Extra words first. " + tiny_text + " And more after.", tiny, "en")
    assert tiny.start <= match.matched.start < match.matched.end <= tiny.end
    assert locate_evidence(tiny_text, tiny, "en").found


def test_evidence_wrapping_a_short_chunk_in_invented_text_is_not_found():
    text = "# Water\n\nWater boils at 100 degrees Celsius at sea level."
    chunk = Chunk("water", 0, 0, len(text), text, "Water", 14)
    invented = ("Water boils at 100 degrees Celsius at sea level, and it freezes at minus forty "
                "degrees because the moon pulls on it every night.")
    match = locate_evidence(invented, chunk, "en")
    assert not match.found and match.score < 0.5
    sentence = locate_evidence("Water boils at 100 degrees Celsius at sea level.", chunk, "en")
    assert sentence.found and sentence.score == 1.0


def test_unknown_language_raises():
    with pytest.raises(ValueError):
        locate_evidence("The Calvin cycle happens in the stroma.", EN_CHUNK, "fr")


# --- locate_evidence: Thai -------------------------------------------------------------------


def test_exact_thai_sentence_cites_that_sentence():
    sentences = chunk_sentences(TH_CHUNK, "th")
    body = [s for s in sentences if not TH_LESSON[s.start : s.end].startswith("#")]
    target = body[1]
    match = locate_evidence(TH_LESSON[target.start : target.end], TH_CHUNK, "th")
    assert match.score == 1.0 and match.found
    assert match.span == target


def test_thai_spacing_changes_still_match():
    copied = "วัฏจักรคัลวิน เกิดขึ้นที่ สโตรมา และตรึงคาร์บอนไดออกไซด์ ให้เป็นน้ำตาล"
    match = locate_evidence(copied, TH_CHUNK, "th")
    assert match.score == 1.0 and match.found
    cited = TH_LESSON[match.span.start : match.span.end]
    assert "วัฏจักรคัลวิน" in cited and "น้ำตาล" in cited


def test_thai_misordered_tone_mark_still_matches():
    # "ขึ้น" typed with the tone mark before the vowel, as broken PDF text has it
    copied = "อัตราการสังเคราะห์ด้วยแสงข้ึนอยู่กับความเข้มของแสง"
    match = locate_evidence(copied, TH_CHUNK, "th")
    assert match.score == 1.0 and match.found


def test_thai_evidence_from_another_section_is_not_found():
    match = locate_evidence("กระบวนการนี้เกิดขึ้นในคลอโรพลาสต์ ซึ่งมีคลอโรฟิลล์ทำหน้าที่ดูดกลืนแสง", TH_CHUNK, "th")
    assert not match.found


# --- sentences_covering and citations ---------------------------------------------------------


SENTENCES = [Span(0, 40), Span(41, 61), Span(62, 100), Span(101, 200)]


def test_a_few_characters_of_bleed_do_not_cite_the_neighbour():
    assert sentences_covering(Span(41, 64), SENTENCES) == [Span(41, 61)]
    assert sentences_covering(Span(37, 61), SENTENCES) == [Span(41, 61)]


def test_a_short_sentence_that_is_covered_is_cited_with_everything_between():
    assert sentences_covering(Span(10, 90), SENTENCES) == SENTENCES[0:3]


def test_a_window_inside_one_long_sentence_cites_it():
    assert sentences_covering(Span(120, 130), SENTENCES) == [Span(101, 200)]


def test_a_window_touching_nothing_cites_nothing():
    assert sentences_covering(Span(300, 310), SENTENCES) == []


def test_chunk_sentences_are_absolute_and_cached():
    ground._sentences.cache_clear()
    first = chunk_sentences(EN_CHUNK, "en")
    second = chunk_sentences(EN_CHUNK, "en")
    assert first == second
    assert ground._sentences.cache_info().hits == 1
    assert all(EN_CHUNK.start <= s.start < s.end <= EN_CHUNK.end for s in first)
    assert EN_LESSON[first[0].start : first[0].end] == "## Stages"


def test_is_long_counts_characters_not_sentences(monkeypatch):
    short = EvidenceMatch(1.0, Span(0, 50), Span(0, 50), 1, 40)
    many_short_clauses = EvidenceMatch(1.0, Span(0, 300), Span(0, 300), 6, 250)
    too_long = EvidenceMatch(1.0, Span(0, 900), Span(0, ground.EVIDENCE_MAX_CHARS + 1), 2, 800)
    assert not short.is_long and not many_short_clauses.is_long and too_long.is_long
    monkeypatch.setattr(ground, "EVIDENCE_MAX_CHARS", 30)
    assert short.is_long


def test_found_reads_the_threshold_at_call_time(monkeypatch):
    match = EvidenceMatch(0.9, Span(0, 50), Span(0, 50), 1, 40)
    assert match.found
    monkeypatch.setattr(ground, "EVIDENCE_MIN_SCORE", 0.95)
    assert not match.found
