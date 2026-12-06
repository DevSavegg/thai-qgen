"""
Tests for qgen.text: normalization, language detection, words, sentences, token estimates and
chunking. The chunk and sentence invariants run over all 40 frozen test lessons.
"""

from __future__ import annotations

import functools
import json
import math
import random
import re
import unicodedata
from pathlib import Path

import pytest

from qgen import text as qtext
from qgen.text import (
    CHARS_PER_TOKEN,
    Chunk,
    Span,
    chunk_lesson,
    detect_language,
    estimate_tokens,
    normalize,
    sentence_spans,
    visible_length,
    words,
)

LESSON_DIR = Path(__file__).resolve().parents[2] / "data" / "test" / "lessons"
LESSON_PATHS = sorted(LESSON_DIR.glob("*.json"))
HEADING_LINE = re.compile(r"#{1,6}[ \t]+\S.*")


@functools.cache
def lesson(path: Path) -> tuple[str, str, str]:
    """
    @param path a test lesson file
    @return (lesson id, language, normalized text)
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["id"], data["lang"], normalize(data["text"])


@functools.cache
def lesson_spans(path: Path) -> list[Span]:
    """
    @param path a test lesson file
    @return the lesson's sentence spans
    """
    _, lang, text = lesson(path)
    return sentence_spans(text, lang)


def assert_partition(text: str, ranges: list[tuple[int, int]]) -> None:
    """
    Checks that ranges are trimmed, ordered, disjoint, and cover every non-whitespace character.

    @param text the text the ranges index into
    @param ranges (start, end) pairs
    @throws AssertionError if any property fails
    """
    previous_end = 0
    for start, end in ranges:
        assert previous_end <= start < end <= len(text)
        assert not text[start].isspace() and not text[end - 1].isspace()
        assert text[previous_end:start].strip() == ""
        previous_end = end
    assert text[previous_end:].strip() == ""


def test_lesson_files_are_present():
    assert len(LESSON_PATHS) == 40


# --- normalize -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("école", "école"),  # NFC composes
        ("﻿ab​c‌d‍e⁠f­", "abcdef"),  # BOM, zero-width, soft hyphen
        ("a b c", "a b c"),  # NBSP and thin space
        ("a \t  b   \t", "a b"),  # spaces and tabs collapse, trailing ones go
        ("a\r\nb\rc", "a\nb\nc"),  # line endings
        ("a\n\n\n\n \n\nb", "a\n\nb"),  # at most one blank line
        ("\n\n  # Title  \n\n\n##   Section ##\ntext\n\n", "# Title\n\n## Section ##\ntext"),
        ("เเปลก", "แปลก"),  # SARA E x2 -> SARA AE
        ("ทํา", "ทำ"),  # NIKHAHIT + SARA AA -> SARA AM
        ("นํ้า", "น้ำ"),  # with a tone mark in between
        ("น้ํา", "น้ำ"),  # tone mark first
        ("นำ้", "น้ำ"),  # tone mark typed after SARA AM
        ("ก่ี", "กี่"),  # tone mark before upper vowel
        ("กุ่", "กุ่"),  # tone mark before lower vowel
        ("พ ุ่ม", "พุ่ม"),  # space inside a cluster
        ("ก", "ก่"),  # PUA low MAI EK
        ("ป", "ป่"),  # PUA left MAI EK
        ("ส", "สิ"),  # PUA left SARA I
        ("", "ฐญ"),  # PUA tail-less THO THAN, YO YING
        ("ป", "ปุ"),  # PUA low SARA U
    ],
)
def test_normalize_cases(raw, expected):
    assert normalize(raw) == expected


def test_normalize_keeps_clean_thai_and_markdown():
    clean = "# ดีเอ็นเอ\n\nน้ำแข็งที่ปั่นแล้ว กำลังละลาย\n\n## โครงสร้าง\nกรดนิวคลีอิก"
    assert normalize(clean) == clean


def test_normalize_maps_every_pua_glyph_to_thai():
    assert set(qtext.THAI_PUA_TO_STANDARD) == {chr(c) for c in range(0xF700, 0xF71B)}
    for glyph, standard in qtext.THAI_PUA_TO_STANDARD.items():
        assert "ก" <= standard <= "๎"
        assert not any("" <= ch <= "" for ch in normalize("ก" + glyph))


@pytest.mark.parametrize("path", LESSON_PATHS, ids=lambda p: p.stem)
def test_normalize_is_idempotent_on_lessons(path):
    _, _, text = lesson(path)
    assert normalize(text) == text


def test_normalize_is_idempotent_on_random_messy_text():
    alphabet = (
        "กขนพทปสอ"  # consonants
        "เแะาำ"  # lead and trailing vowels
        "ัิีุู็ํ"  # upper and lower vowels, NIKHAHIT
        "่้๊๋์"  # tone marks, THANTHAKHAT
        ""  # PUA glyphs
        "  \t\n\r ​﻿#ab."
    )
    rng = random.Random(7)
    for _ in range(3000):
        raw = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        once = normalize(raw)
        assert normalize(once) == once, repr(raw)


# --- detect_language -----------------------------------------------------------------------------


@pytest.mark.parametrize("path", LESSON_PATHS, ids=lambda p: p.stem)
def test_detect_language_on_lessons(path):
    _, lang, text = lesson(path)
    assert detect_language(text) == lang


def test_detect_language_mixed_and_edge_cases():
    thai_with_english_terms = "การใช้ Python และ NumPy ใน machine learning สำหรับ data science"
    assert detect_language(thai_with_english_terms) == "th"
    assert detect_language("The Sukhothai Kingdom (สุโขทัย) was founded in 1238.") == "en"
    assert detect_language("") == "en"
    assert detect_language("12345 !!!") == "en"


# --- words ---------------------------------------------------------------------------------------


def test_words_english():
    tokens = words("Newton's 2nd law: F = ma, e.g. 3.4 N; COVID-19 (U.S.)!", "en")
    assert tokens == [
        "newton's", "2nd", "law", "f", "ma", "e", "g", "3.4", "n", "covid-19", "u", "s"
    ]


def test_words_thai():
    tokens = words("ดีเอ็นเอเป็นกรดนิวคลีอิก ที่มีคำสั่งพันธุกรรม", "th")
    assert "ดีเอ็นเอ" in tokens and "พันธุกรรม" in tokens
    assert "".join(tokens) == "ดีเอ็นเอเป็นกรดนิวคลีอิกที่มีคำสั่งพันธุกรรม"
    assert all(t.strip() == t and t for t in tokens)


def test_words_drop_punctuation_and_lowercase_english_inside_thai():
    tokens = words("ดีเอ็นเอ (DNA) ต่าง ๆ ฯลฯ, 2.5 นาโนเมตร.", "th")
    assert "dna" in tokens and "2.5" in tokens
    assert not any(t in {"(", ")", ",", ".", "ๆ", "ฯ"} for t in tokens)
    assert all(t == t.lower() for t in tokens)


def test_words_rejects_unknown_language():
    with pytest.raises(ValueError):
        words("hello", "de")


# --- sentence_spans ------------------------------------------------------------------------------


def span_texts(text: str, lang: str) -> list[str]:
    """
    @param text any text
    @param lang "th" or "en"
    @return the text of each sentence span
    """
    return [text[s.start : s.end] for s in sentence_spans(text, lang)]


def test_english_sentences_respect_abbreviations_and_decimals():
    text = (
        "Dr. Smith met James D. Watson in the U.S. in 1953. The helix is 3.4 nm long, e.g. very "
        "small.  Is it? Yes!  \"It is.\" Prof. Lee agreed (see Fig. 2). Bases pair etc. The end"
    )
    assert span_texts(text, "en") == [
        "Dr. Smith met James D. Watson in the U.S. in 1953.",
        "The helix is 3.4 nm long, e.g. very small.",
        "Is it?",
        "Yes!",
        "\"It is.\"",
        "Prof. Lee agreed (see Fig. 2).",
        "Bases pair etc.",
        "The end",
    ]


def test_newlines_and_headings_end_sentences():
    text = "# DNA\n\nIt is a polymer\nwith two strands. It coils.\n## Properties\nLong chains"
    assert span_texts(text, "en") == [
        "# DNA",
        "It is a polymer",
        "with two strands.",
        "It coils.",
        "## Properties",
        "Long chains",
    ]


def test_thai_sentences_map_back_to_exact_offsets():
    text = (
        "# ดีเอ็นเอ\n\n"
        "ดีเอ็นเอเป็นกรดนิวคลีอิกที่มีคำสั่งพันธุกรรม "
        "ส่วนของดีเอ็นเอที่บรรจุข้อมูลพันธุกรรมเรียกว่ายีน "
        "  โครโมโซมถูกคัดลอกระหว่างการแบ่งเซลล์\n"
        "Watson and Crick found the structure. It was 1953."
    )
    spans = sentence_spans(text, "th")
    texts = [text[s.start : s.end] for s in spans]
    assert texts[0] == "# ดีเอ็นเอ"
    assert len(texts) >= 4
    assert texts[-2:] == ["Watson and Crick found the structure.", "It was 1953."]
    assert_partition(text, [(s.start, s.end) for s in spans])


@pytest.mark.parametrize("path", LESSON_PATHS, ids=lambda p: p.stem)
def test_sentence_spans_partition_every_lesson(path):
    _, _, text = lesson(path)
    spans = lesson_spans(path)
    assert spans
    assert_partition(text, [(s.start, s.end) for s in spans])
    for s in spans:
        assert "\n" not in text[s.start : s.end]
    heading_starts = {m.start() for m in re.finditer(r"(?m)^#{1,6} \S.*$", text)}
    headings = [s for s in spans if s.start in heading_starts]
    assert len(headings) == len(heading_starts)
    for s in headings:
        assert HEADING_LINE.fullmatch(text[s.start : s.end])


def test_sentence_spans_rejects_unknown_language():
    with pytest.raises(ValueError):
        sentence_spans("Hello.", "fr")


# --- estimate_tokens and visible_length ----------------------------------------------------------


def test_estimate_tokens_uses_the_calibrated_ratio():
    assert estimate_tokens("", "th") == 0
    assert estimate_tokens("a" * 100, "en") == math.ceil(100 / CHARS_PER_TOKEN["en"])
    assert estimate_tokens("ก" * 100, "th") == math.ceil(100 / CHARS_PER_TOKEN["th"])
    assert estimate_tokens("ก" * 100, "th") > estimate_tokens("ก" * 100, "en")
    with pytest.raises(ValueError):
        estimate_tokens("x", "jp")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("น้ำ", 2),  # MAI THO is Mn; SARA AM is not
        ("ที่นี่", 2),  # SARA II and MAI EK are Mn
        ("สวัสดี", 4),  # MAI HAN-AKAT and SARA II are Mn
        ("พุ่ม", 2),  # SARA U and MAI EK are Mn
        ("เด็ก", 3),  # MAITAIKHU is Mn
        ("ก​ข﻿", 2),  # zero-width space and BOM don't count
        ("DNA 3.4", 7),
        ("", 0),
    ],
)
def test_visible_length(text, expected):
    assert visible_length(text) == expected


# --- chunk_lesson --------------------------------------------------------------------------------


def nearest_heading(text: str, offset: int) -> str | None:
    """
    @param text a lesson text
    @param offset a chunk's start offset
    @return the text of the last heading line starting at or before offset, without # marks
    """
    found = None
    for match in re.finditer(r"(?m)^#{1,6}[ \t]+(\S.*)$", text):
        if match.start() > offset:
            break
        found = re.sub(r"[ \t]+#+$", "", match.group(1))
    return found


def assert_chunk_invariants(
    text: str, lang: str, chunks: list[Chunk], spans: list[Span], max_tokens: int, min_tokens: int
) -> None:
    """
    Checks every chunk_lesson guarantee on one lesson.

    @param text the normalized lesson text
    @param lang "th" or "en"
    @param chunks chunk_lesson's output
    @param spans sentence_spans(text, lang)
    @param max_tokens the max_tokens the chunks were made with
    @param min_tokens the min_tokens the chunks were made with
    @throws AssertionError on the first broken guarantee
    """
    assert chunks
    assert_partition(text, [(c.start, c.end) for c in chunks])
    for i, chunk in enumerate(chunks):
        assert chunk.index == i
        assert chunk.id == f"{chunk.lesson_id}#{i}"
        assert chunk.text == text[chunk.start : chunk.end]
        assert chunk.n_tokens == estimate_tokens(chunk.text, lang)
        assert chunk.n_tokens <= max_tokens
        assert chunk.heading == nearest_heading(text, chunk.start)
        last_line = chunk.text.rsplit("\n", 1)[-1]
        if i < len(chunks) - 1:
            assert not HEADING_LINE.fullmatch(last_line), "a heading was left at a chunk's end"
    starts = [c.start for c in chunks]
    for span in spans:
        if estimate_tokens(text[span.start : span.end], lang) > max_tokens:
            continue
        owner = chunks[max(0, _bisect_right(starts, span.start) - 1)]
        assert owner.start <= span.start and span.end <= owner.end, "a sentence was cut"
    if len(chunks) >= 2 and chunks[-1].n_tokens < min_tokens:
        merged = estimate_tokens(text[chunks[-2].start : chunks[-1].end], lang)
        assert merged > max_tokens, "a tiny final chunk could have merged"


def _bisect_right(values: list[int], value: int) -> int:
    """
    @param values sorted integers
    @param value the value to place
    @return the insertion index to the right of equal values
    """
    import bisect

    return bisect.bisect_right(values, value)


@pytest.mark.parametrize(("max_tokens", "min_tokens"), [(1200, 300), (400, 100)])
@pytest.mark.parametrize("path", LESSON_PATHS, ids=lambda p: p.stem)
def test_chunk_invariants_on_every_lesson(path, max_tokens, min_tokens):
    lesson_id, lang, text = lesson(path)
    chunks = chunk_lesson(text, lesson_id, lang, max_tokens=max_tokens, min_tokens=min_tokens)
    assert_chunk_invariants(text, lang, chunks, lesson_spans(path), max_tokens, min_tokens)


def test_chunk_lesson_empty_text():
    assert chunk_lesson("", "x", "en") == []
    assert chunk_lesson("  \n\n ", "x", "th") == []


def test_chunk_lesson_rejects_bad_arguments():
    with pytest.raises(ValueError):
        chunk_lesson("Hello.", "x", "de")
    with pytest.raises(ValueError):
        chunk_lesson("Hello.", "x", "en", max_tokens=0)
    with pytest.raises(ValueError):
        chunk_lesson("Hello.", "x", "en", max_tokens=100, min_tokens=200)


def english_section(name: str, sentences: int) -> str:
    """
    @param name a section name, used in every sentence
    @param sentences how many sentences to write
    @return a Markdown section with a heading and one paragraph
    """
    body = " ".join(f"Sentence {i:03d} of {name} talks about cells." for i in range(sentences))
    return f"## {name}\n\n{body}"


def test_headings_start_chunks_once_min_tokens_is_reached():
    sentence_tokens = estimate_tokens("Sentence 000 of Alpha talks about cells.", "en")
    per_section = 120 // sentence_tokens  # about 120 tokens per section
    text = "# Lesson\n\n" + "\n\n".join(
        english_section(name, per_section) for name in ["Alpha", "Beta", "Gamma", "Delta"]
    )
    chunks = chunk_lesson(text, "x", "en", max_tokens=1000, min_tokens=200)
    assert [c.text.split("\n", 1)[0] for c in chunks] == ["# Lesson", "## Gamma"]
    assert [c.heading for c in chunks] == ["Lesson", "Gamma"]
    single = chunk_lesson(text, "x", "en", max_tokens=1000, min_tokens=1000)
    assert len(single) == 1


def test_heading_moves_to_the_next_chunk_with_its_section():
    alpha = english_section("Alpha", 22)
    beta_body = " ".join(["Beta sentence about membranes and cells."] * 8)
    text = f"{alpha}\n\n## Beta\n\n{beta_body}"
    max_tokens = estimate_tokens(alpha, "en") + 5  # the Beta heading fits, its body doesn't
    chunks = chunk_lesson(text, "x", "en", max_tokens=max_tokens, min_tokens=max_tokens)
    assert [c.text.split("\n", 1)[0] for c in chunks] == ["## Alpha", "## Beta"]
    assert [c.heading for c in chunks] == ["Alpha", "Beta"]


def test_tiny_final_section_merges_into_previous_chunk():
    text = english_section("Alpha", 60) + "\n\n" + english_section("Omega", 2)
    big = chunk_lesson(text, "x", "en", max_tokens=1200, min_tokens=100)
    assert len(big) == 1
    assert big[0].heading == "Alpha"


def test_size_overflow_tail_is_rebalanced():
    text = english_section("Alpha", 130)
    total = estimate_tokens(text, "en")
    max_tokens = int(total * 0.9)
    chunks = chunk_lesson(text, "x", "en", max_tokens=max_tokens, min_tokens=max_tokens // 4)
    assert len(chunks) == 2
    assert all(c.n_tokens >= max_tokens // 4 for c in chunks)
    assert abs(chunks[0].n_tokens - chunks[1].n_tokens) < total * 0.1
    assert chunks[1].heading == "Alpha"


def test_oversized_english_sentence_splits_at_spaces():
    sentence = " ".join(f"word{i}" for i in range(2000)) + "."
    chunks = chunk_lesson(sentence, "x", "en", max_tokens=100, min_tokens=10)
    assert len(chunks) > 1
    assert_partition(sentence, [(c.start, c.end) for c in chunks])
    for chunk in chunks:
        assert chunk.n_tokens <= 100
        assert chunk.start == 0 or sentence[chunk.start - 1] == " "


def test_oversized_thai_sentence_splits_at_word_boundaries():
    from pythainlp.tokenize import word_tokenize

    sentence = "ดีเอ็นเอเป็นกรดนิวคลีอิกที่มีคำสั่งพันธุกรรม" * 60
    boundaries, offset = {0, len(sentence)}, 0
    for token in word_tokenize(sentence, engine="newmm", keep_whitespace=True):
        offset += len(token)
        boundaries.add(offset)
    chunks = chunk_lesson(sentence, "x", "th", max_tokens=150, min_tokens=10)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.n_tokens <= 150
        assert chunk.start in boundaries and chunk.end in boundaries


def test_a_word_longer_than_max_tokens_is_cut_between_characters_not_marks():
    word = "กิ่" * 400  # no spaces, so the English rules find no word boundary
    chunks = chunk_lesson(word, "x", "en", max_tokens=50, min_tokens=0)
    assert len(chunks) > 1
    assert "".join(c.text for c in chunks) == word
    for chunk in chunks:
        assert chunk.n_tokens <= 50
        assert not unicodedata.category(chunk.text[0]).startswith("M")


def test_a_heading_shares_its_chunk_with_the_first_piece_of_an_oversized_sentence():
    sentence = "Atoms are made of protons, neutrons and electrons around a dense nucleus. "
    lesson = normalize("# Chemistry\n\n" + sentence * 60 + "\n\n## List of elements\n\n"
                       + ", ".join(["hydrogen helium lithium"] * 300) + ".\n\n## Summary\n\n"
                       + sentence * 20)
    chunks = chunk_lesson(lesson, "chem", "en")

    assert all(qtext.has_body_text(chunk.text) for chunk in chunks)
    listing = next(chunk for chunk in chunks if chunk.text.startswith("## List of elements"))
    assert listing.n_tokens <= 1200 and "hydrogen" in listing.text
    assert not any(HEADING_LINE.fullmatch(chunk.text.split("\n")[-1]) for chunk in chunks[:-1])


def test_has_body_text():
    assert qtext.has_body_text("## Heading\n\nSome text.")
    assert not qtext.has_body_text("## References\n\n### Notes")
    assert not qtext.has_body_text("   ")
