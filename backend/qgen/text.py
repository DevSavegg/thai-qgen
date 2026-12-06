"""
Normalization, segmentation and chunking for Thai and English lesson text.

Every later stage works on character offsets into the text that normalize() returns:

1. normalize() runs once, when a lesson enters the library.
2. sentence_spans() and chunk_lesson() return half-open [start, end) offsets into that text, and
   Chunk.text is always exactly text[start:end], so evidence found in a chunk maps straight back
   to the lesson.

The upper-case module constants are the tuning knobs. Where to look when something is wrong:

- Lesson detected as the wrong language: THAI_SHARE_THRESHOLD.
- Thai words split badly: THAI_WORD_ENGINE (pythainlp engine) or its custom dictionary.
- Thai sentences split badly: THAI_SENTENCE_ENGINE. English: EN_ABBREVIATIONS.
- Chunks overflow the generator's context: CHARS_PER_TOKEN (measured in evaluation/reports/token_ratio.md).
- Chunks too big, too small or mixing sections: chunk_lesson's max_tokens and min_tokens.
- Garbled Thai from PDFs: THAI_PUA_TO_STANDARD and the _THAI_FIXES rules.
"""

from __future__ import annotations

import bisect
import math
import re
import unicodedata
from dataclasses import dataclass

from pythainlp.tokenize import sent_tokenize, word_tokenize

LANGUAGES = ("th", "en")

THAI_SHARE_THRESHOLD = 0.2
"""
Smallest share of Thai characters among all letters for a text to count as Thai.

Our 20 Thai test lessons score 0.93 to 1.00 and the 20 English ones 0.00 to 0.02. A Thai sentence
full of English terms ("การใช้ Python และ NumPy ใน machine learning สำหรับ data science") scores
about 0.3, so the threshold sits below that. Erring towards "th" is the cheaper mistake: Thai rules
on English text only make chunks smaller, while English rules on Thai text undercount tokens.
"""

CHARS_PER_TOKEN: dict[str, float] = {"th": 1.65, "en": 4.35}
"""
Characters per generator token, per language, used by estimate_tokens().

Measured with the Typhoon 2.5 Qwen3 4B tokenizer on the 40 normalized test lessons by
evaluation/measure_tokens.py (method and numbers in evaluation/reports/token_ratio.md): pooled 1.77 for Thai and
4.61 for English. Each value is the measured ratio minus a 5% safety margin, rounded down, so
estimates err towards too many tokens. English varies more between lessons (3.8 to 5.5: romanized
Thai names cost more tokens), so an English chunk can still run over its estimate. Re-run the
script after changing the generator model.
"""

THAI_WORD_ENGINE = "newmm"
"""pythainlp word_tokenize engine for Thai-script runs (dictionary-based maximal matching)."""

THAI_SENTENCE_ENGINE = "crfcut"
"""pythainlp sent_tokenize engine for Thai lines (a CRF trained on Thai sentence boundaries)."""

EN_ABBREVIATIONS = frozenset(
    {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "ft", "gen", "gov", "lt", "col",
        "capt", "sgt", "rev", "hon", "vs", "cf", "fig", "figs", "eq", "eqs", "no", "nos", "vol",
        "vols", "ch", "sec", "pp", "approx", "ca", "al", "jan", "feb", "apr", "jun", "jul", "aug",
        "sep", "sept", "oct", "nov", "dec", "inc", "ltd", "corp", "dept", "univ", "est",
    }
)
"""
Words that end in a period without ending the sentence (compared in lower case, without the
period). "etc." is left out on purpose: it ends a sentence more often than not. Dotted acronyms
(U.S., e.g., i.e., a.m.) and single capital initials (James D. Watson) are recognized by shape.
"""

THAI_PUA_TO_STANDARD: dict[str, str] = {
    "\uf700": "\u0e10",  # THO THAN without its lower tail
    "\uf701": "\u0e34",  # SARA I, shifted left
    "\uf702": "\u0e35",  # SARA II, shifted left
    "\uf703": "\u0e36",  # SARA UE, shifted left
    "\uf704": "\u0e37",  # SARA UEE, shifted left
    "\uf705": "\u0e48",  # MAI EK, low and shifted left
    "\uf706": "\u0e49",  # MAI THO, low and shifted left
    "\uf707": "\u0e4a",  # MAI TRI, low and shifted left
    "\uf708": "\u0e4b",  # MAI CHATTAWA, low and shifted left
    "\uf709": "\u0e4c",  # THANTHAKHAT, low and shifted left
    "\uf70a": "\u0e48",  # MAI EK, low
    "\uf70b": "\u0e49",  # MAI THO, low
    "\uf70c": "\u0e4a",  # MAI TRI, low
    "\uf70d": "\u0e4b",  # MAI CHATTAWA, low
    "\uf70e": "\u0e4c",  # THANTHAKHAT, low
    "\uf70f": "\u0e0d",  # YO YING without its lower tail
    "\uf710": "\u0e31",  # MAI HAN-AKAT, shifted left
    "\uf711": "\u0e4d",  # NIKHAHIT, shifted left
    "\uf712": "\u0e47",  # MAITAIKHU, shifted left
    "\uf713": "\u0e48",  # MAI EK, shifted left
    "\uf714": "\u0e49",  # MAI THO, shifted left
    "\uf715": "\u0e4a",  # MAI TRI, shifted left
    "\uf716": "\u0e4b",  # MAI CHATTAWA, shifted left
    "\uf717": "\u0e4c",  # THANTHAKHAT, shifted left
    "\uf718": "\u0e38",  # SARA U, low
    "\uf719": "\u0e39",  # SARA UU, low
    "\uf71a": "\u0e3a",  # PHINTHU, low
}
"""
Private-use glyph variants that Windows and Mac Thai fonts put into PDFs (U+F700 to U+F71A), mapped
back to the standard Thai code points they are drawn from.
"""

_THAI_TONE_MARKS = "\u0e48-\u0e4b"
_THAI_UPPER_LOWER_VOWELS = "\u0e31\u0e34-\u0e3a\u0e47"  # MAI HAN-AKAT, SARA I to PHINTHU, MAITAIKHU
_THAI_TRAILING_VOWELS = "\u0e30\u0e32\u0e33"  # SARA A, SARA AA, SARA AM
_THAI_COMBINING = "\u0e31\u0e34-\u0e3a\u0e47-\u0e4e"

_THAI_FIXES: list[tuple[re.Pattern[str], str]] = [
    # Two SARA E typed for SARA AE.
    (re.compile("\u0e40\u0e40"), "\u0e41"),
    # A space before a combining mark or SARA AM: PDF extraction splits the cluster.
    (re.compile(f"(?<=[\u0e01-\u0e4e]) +(?=[{_THAI_COMBINING}\u0e33])"), ""),
    # Tone mark or THANTHAKHAT before an upper/lower vowel: the vowel comes first.
    (re.compile(f"([{_THAI_TONE_MARKS}\u0e4c]+)([{_THAI_UPPER_LOWER_VOWELS}]+)"), r"\2\1"),
    # NIKHAHIT (+ tone mark) + SARA AA: the two halves of SARA AM.
    (re.compile(f"\u0e4d([{_THAI_TONE_MARKS}]*)\u0e32"), "\\1\u0e33"),
    # Trailing vowel before a tone mark: the tone mark belongs to the consonant before the vowel.
    (re.compile(f"([{_THAI_TRAILING_VOWELS}])([{_THAI_TONE_MARKS}]+)"), r"\2\1"),
]

_PUA_TABLE = str.maketrans(THAI_PUA_TO_STANDARD)
_LINE_BREAKS = re.compile("\r\n|[\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")
_SPACE_RUN = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_THAI_CHAR = re.compile("[\u0e01-\u0e5b]")
_THAI_RUN = re.compile("[\u0e00-\u0e7f]+")
# PAIYANNOI, MAIYAMOK, FONGMAN, ANGKHANKHU, KHOMUT: Unicode letters, but punctuation to a reader.
_THAI_PUNCTUATION = set("\u0e2f\u0e46\u0e4f\u0e5a\u0e5b")
_EN_WORD = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:[-'\u2019][^\W_]+)*")
_HEADING = re.compile(r"(#{1,6})[ \t]+(\S.*)")
_CLOSING_HASHES = re.compile(r"[ \t]+#+$")
_LINE = re.compile(r"[^\n]+")
_EN_SENTENCE_END = re.compile("[.!?\u2026]+[\"'\u201d\u2019)\\]]*(?=\\s)")
_DOTTED_ACRONYM = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]")
_LAST_WORD = re.compile(r"\S*$")
_OPENING_PUNCTUATION = "\"'([{\u201c\u2018"


@dataclass(frozen=True)
class Span:
    """
    A half-open range [start, end) of character offsets into a normalized lesson text.

    @param start offset of the first character
    @param end offset just past the last character
    """

    start: int
    end: int


@dataclass(frozen=True)
class Chunk:
    """
    A run of whole sentences from one lesson, the unit that gets embedded and asked about.

    @param lesson_id the lesson this chunk comes from
    @param index 0-based position of the chunk in the lesson
    @param start offset of the chunk's first character in the normalized lesson text
    @param end offset just past the chunk's last character
    @param text exactly lesson_text[start:end]
    @param heading nearest Markdown heading above or at the start of the chunk, without the # marks
    @param n_tokens estimate_tokens(text, lang)
    """

    lesson_id: str
    index: int
    start: int
    end: int
    text: str
    heading: str | None
    n_tokens: int

    @property
    def id(self) -> str:
        """
        @return a lesson-unique chunk id, "<lesson_id>#<index>"
        """
        return f"{self.lesson_id}#{self.index}"


def detect_language(text: str) -> str:
    """
    Decides whether a text is Thai or English from its share of Thai characters.

    Thai characters are U+0E01 to U+0E5B (letters, vowel signs, tone marks, Thai digits); the share
    is taken among those plus every other alphabetic character. Text with no letters is English.

    @param text any text
    @return "th" if the Thai share is at least THAI_SHARE_THRESHOLD, else "en"
    """
    thai = len(_THAI_CHAR.findall(text))
    other_letters = sum(map(str.isalpha, _THAI_CHAR.sub("", text)))
    if thai + other_letters == 0:
        return "en"
    return "th" if thai / (thai + other_letters) >= THAI_SHARE_THRESHOLD else "en"


def normalize(text: str) -> str:
    """
    Cleans lesson text into the canonical form that every offset refers to.

    Steps, in order:

    1. Line breaks (CRLF, CR, form feed, Unicode line/paragraph separators) become "\\n".
    2. Format characters (Unicode Cf: zero-width space/joiners, BOM, soft hyphen, bidi marks) and
       other control characters are removed.
    3. Thai private-use glyphs from PDF fonts map back to standard code points
       (THAI_PUA_TO_STANDARD), then Unicode NFC.
    4. Tabs and every Unicode space separator (NBSP, thin space, ...) become a plain space.
    5. Thai fixes, repeated until nothing changes: SARA E + SARA E to SARA AE, no space before a
       combining mark, upper/lower vowel before the tone mark, NIKHAHIT + SARA AA to SARA AM, tone
       mark before a trailing vowel; then NFC again.
    6. Inside each line, runs of spaces collapse to one and the line is stripped; at most one blank
       line separates paragraphs; leading and trailing blank lines are dropped. Markdown headings
       ("## Title") keep their marks.

    We don't call pythainlp.util.normalize: in pythainlp 5.4 it also joins every paragraph into
    single newlines, deletes repeated vowels and drops marks after spaces.

    normalize(normalize(x)) == normalize(x) for every x.

    @param text raw text from a file or a web page
    @return the normalized text
    """
    text = _LINE_BREAKS.sub("\n", text)
    text = "".join(ch for ch in text if not _is_removable_control(ch))
    text = unicodedata.normalize("NFC", text.translate(_PUA_TABLE))
    text = "".join(" " if ch == "\t" or unicodedata.category(ch) == "Zs" else ch for ch in text)
    text = _fix_thai_marks(text)
    lines = [_SPACE_RUN.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip("\n")


def _is_removable_control(ch: str) -> bool:
    """
    @param ch one character
    @return true for format characters, and for control characters other than newline and tab
            (a tab becomes a space in the next step)
    """
    category = unicodedata.category(ch)
    return category == "Cf" or (category == "Cc" and ch not in "\n\t")


def _fix_thai_marks(text: str) -> str:
    """
    Applies the _THAI_FIXES rules and NFC until the text stops changing.

    @param text text after NFC, with plain spaces only
    @return the text with Thai vowels and tone marks in canonical order
    """
    for _ in range(8):
        fixed = text
        for pattern, replacement in _THAI_FIXES:
            fixed = pattern.sub(replacement, fixed)
        fixed = unicodedata.normalize("NFC", fixed)
        if fixed == text:
            break
        text = fixed
    return text


def words(text: str, lang: str) -> list[str]:
    """
    Splits text into lower-case word tokens, without spaces or punctuation.

    Thai-script runs go through pythainlp word_tokenize (THAI_WORD_ENGINE, keep_whitespace=False);
    everything else goes through an English rule: letters and digits, keeping decimals ("3.4"),
    hyphenated words ("COVID-19") and apostrophes ("Newton's") inside one token. Routing by script
    means English terms inside a Thai lesson give the same tokens as in an English lesson.
    Tokens made only of punctuation, including Thai PAIYANNOI and MAIYAMOK, are dropped.

    @param text any text
    @param lang "th" or "en"
    @return the tokens, in text order
    @throws ValueError if lang is not "th" or "en"
    """
    _require_language(lang)
    tokens: list[str] = []
    position = 0
    for thai_run in _THAI_RUN.finditer(text):
        tokens.extend(_english_words(text[position : thai_run.start()]))
        thai_words = word_tokenize(thai_run.group(), engine=THAI_WORD_ENGINE, keep_whitespace=False)
        tokens.extend(word.lower() for word in thai_words if _has_word_character(word))
        position = thai_run.end()
    tokens.extend(_english_words(text[position:]))
    return tokens


def _english_words(text: str) -> list[str]:
    """
    @param text text without Thai script
    @return its lower-case word tokens
    """
    return [match.group().lower() for match in _EN_WORD.finditer(text)]


def _has_word_character(token: str) -> bool:
    """
    @param token one tokenizer output
    @return true if the token has a letter, digit or combining mark that isn't Thai punctuation
    """
    return any(
        ch not in _THAI_PUNCTUATION and unicodedata.category(ch)[0] in "LMN" for ch in token
    )


def sentence_spans(text: str, lang: str) -> list[Span]:
    """
    Splits text into sentences and returns where each one is.

    A newline always ends a sentence, and a Markdown heading line is a sentence of its own. In
    Thai mode, lines with Thai script go through pythainlp sent_tokenize (THAI_SENTENCE_ENGINE)
    and its output is mapped back to exact offsets; other lines use the English rules: a sentence
    ends at . ! ? or an ellipsis (plus closing quotes and brackets) followed by whitespace, unless
    the next word starts in lower case or the period ends an abbreviation (EN_ABBREVIATIONS, a
    dotted acronym such as U.S. or e.g., or a single capital initial). Decimals never split
    because no whitespace follows their point.

    The spans are trimmed of whitespace, in text order, never overlap, and together cover every
    non-whitespace character exactly once.

    @param text a normalized lesson text
    @param lang "th" or "en"
    @return the sentence spans, as offsets into text
    @throws ValueError if lang is not "th" or "en"
    """
    _require_language(lang)
    spans: list[Span] = []
    for line in _LINE.finditer(text):
        content = line.group()
        first = len(content) - len(content.lstrip())
        last = len(content.rstrip())
        if first >= last:
            continue
        if _HEADING.fullmatch(content[first:last]):
            pieces = [(first, last)]
        elif lang == "th" and _THAI_CHAR.search(content):
            pieces = _thai_sentences(content)
        else:
            pieces = _english_sentences(content)
        spans.extend(Span(line.start() + start, line.start() + end) for start, end in pieces)
    return spans


def _thai_sentences(line: str) -> list[tuple[int, int]]:
    """
    Runs the Thai sentence splitter on one line and maps its sentences back to offsets.

    The splitter may re-space its output, so sentences are matched to the line by their
    non-whitespace characters. If it ever changes a character, the rest of the line becomes one
    sentence, which keeps the coverage guarantee.

    @param line one line of text, without newlines
    @return trimmed (start, end) offsets into the line
    """
    positions = [i for i, ch in enumerate(line) if not ch.isspace()]
    pieces: list[tuple[int, int]] = []
    matched = 0
    for sentence in sent_tokenize(line, engine=THAI_SENTENCE_ENGINE):
        characters = "".join(sentence.split())
        if not characters:
            continue
        expected = "".join(line[p] for p in positions[matched : matched + len(characters)])
        if characters != expected:
            break
        pieces.append((positions[matched], positions[matched + len(characters) - 1] + 1))
        matched += len(characters)
    if matched < len(positions):
        pieces.append((positions[matched], positions[-1] + 1))
    return pieces


def _english_sentences(line: str) -> list[tuple[int, int]]:
    """
    Splits one line with the English punctuation rules.

    @param line one line of text, without newlines
    @return trimmed (start, end) offsets into the line
    """
    start = len(line) - len(line.lstrip())
    last = len(line.rstrip())
    pieces: list[tuple[int, int]] = []
    for match in _EN_SENTENCE_END.finditer(line, start, last):
        next_start = _skip_spaces(line, match.end())
        if next_start >= last or not _is_english_boundary(line, match, next_start):
            continue
        pieces.append((start, match.end()))
        start = next_start
    pieces.append((start, last))
    return pieces


def _is_english_boundary(line: str, end_match: re.Match[str], next_start: int) -> bool:
    """
    Decides whether sentence-final punctuation really ends a sentence.

    @param line the line being split
    @param end_match the punctuation run, followed by whitespace
    @param next_start offset of the next non-whitespace character
    @return false before a lower-case word or after an abbreviation, else true
    """
    if line[next_start].islower():
        return False
    if end_match.group().rstrip("\"'\u201d\u2019)]") != ".":
        return True
    word = _LAST_WORD.search(line, 0, end_match.start()).group().lstrip(_OPENING_PUNCTUATION)
    if word.lower() in EN_ABBREVIATIONS or _DOTTED_ACRONYM.fullmatch(word):
        return False
    return not (len(word) == 1 and word.isupper())


def estimate_tokens(text: str, lang: str) -> int:
    """
    Estimates how many generator tokens a text takes, without loading a tokenizer.

    @param text any text
    @param lang "th" or "en", which picks the CHARS_PER_TOKEN ratio
    @return ceil(len(text) / CHARS_PER_TOKEN[lang]), 0 for empty text
    @throws ValueError if lang is not "th" or "en"
    """
    _require_language(lang)
    return math.ceil(len(text) / CHARS_PER_TOKEN[lang])


def visible_length(text: str) -> int:
    """
    Counts characters as a reader sees them.

    Combining marks (Unicode Mn and Me: Thai upper/lower vowels and tone marks) and format
    characters (Cf: zero-width spaces, BOM) take no column of their own, so they don't count.
    SARA AM and the other spacing vowels do.

    @param text any text
    @return the number of characters that are not Mn, Me or Cf
    """
    return sum(1 for ch in text if unicodedata.category(ch) not in ("Mn", "Me", "Cf"))


def has_body_text(text: str) -> bool:
    """
    Tells whether a chunk has anything to ask about besides headings.

    @param text a chunk's text
    @return true if some non-blank line is not a Markdown heading
    """
    return any(line.strip() and not _HEADING.fullmatch(line.strip()) for line in text.split("\n"))


@dataclass(frozen=True)
class _Unit:
    """
    One packing unit: a sentence, a heading line, or a piece of an oversized sentence.

    @param start offset of the first character
    @param end offset just past the last character
    @param heading the heading text without # marks if this unit is a heading line, else None
    """

    start: int
    end: int
    heading: str | None = None


def chunk_lesson(
    text: str, lesson_id: str, lang: str, *, max_tokens: int = 1200, min_tokens: int = 300
) -> list[Chunk]:
    """
    Packs a lesson's sentences into chunks for embedding and generation.

    Chunks are sentence-aligned: a sentence is only cut when it alone is over max_tokens, and then
    at word boundaries (newmm words in Thai, whitespace in English). They are heading-aware: a
    Markdown heading starts a new chunk once the current chunk has min_tokens, and a heading is
    never left at the end of a chunk without its section. A final chunk under min_tokens merges
    into the previous one if the result fits in max_tokens; if it doesn't fit and the final chunk
    is a size overflow rather than its own section, sentences move from the previous chunk to it
    until the two are about even.

    Chunks never overlap, follow text order, and together cover every non-whitespace character.

    @param text the normalized lesson text (offsets refer to it, so normalize first)
    @param lesson_id the lesson's id, copied into each chunk
    @param lang "th" or "en"
    @param max_tokens largest estimate_tokens() a chunk may have
    @param min_tokens smallest chunk a heading may close; also the "tiny final chunk" threshold
    @return the chunks, in text order; empty for blank text
    @throws ValueError if lang is unknown, max_tokens < 1, or min_tokens is not in [0, max_tokens]
    """
    _require_language(lang)
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    if not 0 <= min_tokens <= max_tokens:
        raise ValueError("min_tokens must be between 0 and max_tokens")

    def tokens_between(start: int, end: int) -> int:
        return estimate_tokens(text[start:end], lang)

    units = _packing_units(text, lang, max_tokens)
    groups = _pack_units(units, tokens_between, max_tokens, min_tokens)
    groups = _settle_final_group(groups, tokens_between, max_tokens, min_tokens)

    chunks: list[Chunk] = []
    heading_above: str | None = None
    for group in groups:
        heading = group[0].heading or heading_above
        start, end = group[0].start, group[-1].end
        chunks.append(
            Chunk(
                lesson_id=lesson_id,
                index=len(chunks),
                start=start,
                end=end,
                text=text[start:end],
                heading=heading,
                n_tokens=tokens_between(start, end),
            )
        )
        for unit in group:
            heading_above = unit.heading or heading_above
    return chunks


def _packing_units(text: str, lang: str, max_tokens: int) -> list[_Unit]:
    """
    Turns sentence spans into packing units, splitting sentences that are over max_tokens.

    @param text the normalized lesson text
    @param lang "th" or "en"
    @param max_tokens the chunk size limit
    @return the units, in text order
    """
    units: list[_Unit] = []
    for span in sentence_spans(text, lang):
        sentence = text[span.start : span.end]
        if estimate_tokens(sentence, lang) > max_tokens:
            headings_above = len(units)
            while headings_above and units[headings_above - 1].heading is not None:
                headings_above -= 1
            # The first piece leaves room for the headings right above it, so they can share its
            # chunk instead of ending up as a chunk of their own.
            first_piece_from = units[headings_above].start if headings_above < len(units) else None
            units.extend(_split_oversized(text, span, lang, max_tokens, first_piece_from))
            continue
        heading = _HEADING.fullmatch(sentence)
        units.append(_Unit(span.start, span.end, _heading_title(heading) if heading else None))
    return units


def _heading_title(heading: re.Match[str]) -> str:
    """
    @param heading a full match of _HEADING on a heading line
    @return the heading text without the opening or optional closing # marks
    """
    return _CLOSING_HASHES.sub("", heading.group(2)) or heading.group(2)


def _split_oversized(
    text: str, span: Span, lang: str, max_tokens: int, first_piece_from: int | None = None
) -> list[_Unit]:
    """
    Cuts one over-long sentence into pieces of at most max_tokens, at word boundaries.

    A single word longer than max_tokens is cut between characters, never in front of a combining
    mark, so a Thai vowel or tone mark stays with its consonant.

    @param text the normalized lesson text
    @param span the sentence to cut
    @param lang "th" or "en"
    @param max_tokens the chunk size limit
    @param first_piece_from where the headings directly above the sentence start, or None: the
           first piece is then cut so that text[first_piece_from:piece end] fits in max_tokens,
           unless not even one word fits after the headings
    @return trimmed pieces covering the sentence's non-whitespace characters, in order
    """
    sentence = text[span.start : span.end]
    word_starts = _word_starts(sentence, lang)
    pieces: list[_Unit] = []
    start = 0
    while start < len(sentence):
        fits = _piece_fits(sentence, start, lang, max_tokens)
        candidates = word_starts[bisect.bisect_right(word_starts, start) :] + [len(sentence)]
        cut = None
        if start == 0 and first_piece_from is not None:
            prefix = text[first_piece_from : span.start]
            cut = _last_true(candidates, lambda c: estimate_tokens(
                prefix + sentence[:c].rstrip(), lang) <= max_tokens)
        cut = cut or _last_true(candidates, fits)
        if cut is None:
            character_cuts = [
                c for c in range(start + 1, len(sentence)) if not _is_combining(sentence[c])
            ]
            character_cuts.append(len(sentence))
            cut = _last_true(character_cuts, fits) or character_cuts[0]
        pieces.append(_Unit(span.start + start, span.start + len(sentence[:cut].rstrip())))
        start = _skip_spaces(sentence, cut)
    return pieces


def _piece_fits(sentence: str, start: int, lang: str, max_tokens: int):
    """
    @param sentence the sentence being cut
    @param start offset where the current piece starts
    @param lang "th" or "en"
    @param max_tokens the chunk size limit
    @return a predicate: cut offset -> whether sentence[start:cut], trimmed, fits in max_tokens
    """
    return lambda cut: estimate_tokens(sentence[start:cut].rstrip(), lang) <= max_tokens


def _skip_spaces(text: str, position: int) -> int:
    """
    @param text any text
    @param position an offset into text
    @return the offset of the first non-whitespace character at or after position, or len(text)
    """
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _word_starts(sentence: str, lang: str) -> list[int]:
    """
    @param sentence one sentence
    @param lang "th" (newmm word boundaries) or "en" (whitespace boundaries)
    @return sorted offsets where a word starts, excluding 0
    """
    if lang == "th":
        starts, offset = [], 0
        for token in word_tokenize(sentence, engine=THAI_WORD_ENGINE, keep_whitespace=True):
            if offset and not token.isspace():
                starts.append(offset)
            offset += len(token)
        return starts
    return [match.start() for match in re.finditer(r"\S+", sentence) if match.start()]


def _last_true(sorted_candidates: list[int], predicate) -> int | None:
    """
    Binary search for the last candidate that satisfies a monotone predicate.

    @param sorted_candidates candidates in increasing order
    @param predicate true for a prefix of the candidates, false after
    @return the last candidate where predicate is true, or None if it is false for all
    """
    low, high = 0, len(sorted_candidates)
    while low < high:
        middle = (low + high) // 2
        if predicate(sorted_candidates[middle]):
            low = middle + 1
        else:
            high = middle
    return sorted_candidates[low - 1] if low else None


def _is_combining(ch: str) -> bool:
    """
    @param ch one character
    @return true for a combining mark (Unicode category M*)
    """
    return unicodedata.category(ch).startswith("M")


def _pack_units(units: list[_Unit], tokens_between, max_tokens: int, min_tokens: int):
    """
    Greedily packs units into groups of at most max_tokens, breaking at headings.

    @param units sentences, headings and sentence pieces, in text order
    @param tokens_between function (start, end) -> estimated tokens of text[start:end]
    @param max_tokens the chunk size limit
    @param min_tokens a heading starts a new group once the current one has this many tokens
    @return the groups, each a non-empty list of units
    """
    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    for unit in units:
        if not current:
            current = [unit]
            continue
        fits = tokens_between(current[0].start, unit.end) <= max_tokens
        section_break = (
            unit.heading is not None
            and tokens_between(current[0].start, current[-1].end) >= min_tokens
        )
        if fits and not section_break:
            current.append(unit)
            continue
        # Trailing headings move with the new group so a heading always sits above its text.
        keep = len(current)
        while keep and current[keep - 1].heading is not None:
            keep -= 1
        if keep == 0:
            if fits:  # nothing but headings so far: keep them with the first text below them
                current.append(unit)
                continue
            closing, carried = current, []
        else:
            closing, carried = current[:keep], current[keep:]
            if carried and tokens_between(carried[0].start, unit.end) > max_tokens:
                closing, carried = current, []
        groups.append(closing)
        current = carried + [unit]
    if current:
        groups.append(current)
    return groups


def _settle_final_group(groups, tokens_between, max_tokens: int, min_tokens: int):
    """
    Folds a tiny final group into the previous one, or evens the two out.

    @param groups the packed groups
    @param tokens_between function (start, end) -> estimated tokens of text[start:end]
    @param max_tokens the chunk size limit
    @param min_tokens a final group under this many tokens counts as tiny
    @return the groups with the last one settled
    """
    if len(groups) < 2:
        return groups
    previous, final = groups[-2], groups[-1]
    if tokens_between(final[0].start, final[-1].end) >= min_tokens:
        return groups
    if tokens_between(previous[0].start, final[-1].end) <= max_tokens:
        return groups[:-2] + [previous + final]
    if final[0].heading is not None:
        return groups
    previous, final = list(previous), list(final)
    while len(previous) > 1:
        moved_final = tokens_between(previous[-1].start, final[-1].end)
        moved_previous = tokens_between(previous[0].start, previous[-2].end)
        current_larger = max(
            tokens_between(previous[0].start, previous[-1].end),
            tokens_between(final[0].start, final[-1].end),
        )
        if moved_final > max_tokens or max(moved_final, moved_previous) >= current_larger:
            break
        final.insert(0, previous.pop())
    while len(previous) > 1 and previous[-1].heading is not None:
        if tokens_between(previous[-1].start, final[-1].end) > max_tokens:
            break
        final.insert(0, previous.pop())
    return groups[:-2] + [previous, final]


def _require_language(lang: str) -> None:
    """
    @param lang a language code
    @throws ValueError if lang is not "th" or "en"
    """
    if lang not in LANGUAGES:
        raise ValueError(f"lang must be 'th' or 'en', got {lang!r}")
