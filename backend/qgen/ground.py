"""
Source-sentence grounding: find an item's evidence in its chunk and map it to lesson sentences.

The generator copies a lesson sentence into each item's `evidence` field. Models rarely copy
perfectly (a dropped word, changed spacing or punctuation, a re-ordered Thai tone mark), so the
match is fuzzy:

1. Both texts are reduced to a match key (match_key): qgen.text.normalize, then case folding, and
   every space, punctuation mark and symbol removed. Each key character remembers its offset in
   the original text, so a match maps back to exact offsets.
2. rapidfuzz partial_ratio_alignment finds the window of the chunk that best matches the whole
   evidence, with its score (0 to 1 here, rapidfuzz's 0 to 100 divided by 100). Evidence longer
   than the whole chunk can match at most the chunk's share of it, so its score is scaled by
   len(chunk key) / len(evidence key).
3. The window is widened to the lesson sentence(s) it falls in (qgen.text.sentence_spans), giving
   absolute offsets into the normalized lesson text: the citation shown with the item.

Where to tune (docs/architecture.md, stage 9):
- evidence rejected although the model copied it: EVIDENCE_MIN_SCORE (lower) or the match key;
- invented evidence accepted: EVIDENCE_MIN_SCORE (higher), EVIDENCE_MIN_CHARS;
- citation too wide or too narrow: SENTENCE_MIN_OVERLAP_SHARE, and the sentence splitter in
  qgen.text; the long-citation warning: EVIDENCE_MAX_CHARS;
- slow: SENTENCE_CACHE_SIZE (Thai sentence splitting is the only slow step; matching one item
  takes well under a millisecond).
"""

from __future__ import annotations

import functools
import unicodedata
from dataclasses import dataclass

from rapidfuzz import fuzz

from qgen.text import Chunk, Span, normalize, sentence_spans

EVIDENCE_MIN_SCORE = 0.85
"""
Smallest fuzzy-match score (rapidfuzz partial ratio / 100) for evidence to count as found.

Calibrated on the 40 test lessons (`uv run python evaluation/try_checks.py --calibrate`), 300
sentences per language, share accepted at 0.85 for Thai / English:

- exact copy: 100% / 100%;
- one word dropped: 94% / 99% (5th percentile 0.85 / 0.89);
- three words dropped: 68% / 72%; two words replaced: 70% / 85% (medians 0.89 to 0.91);
- first half real, second half invented: 5% / 2% (median 0.64 / 0.68);
- a sentence from another chunk of the lesson: 0% / 1% (95th percentile 0.51 / 0.60);
  the 1% are sentences that really do repeat in two chunks.

So 0.85 accepts small copying slips, treats heavier rewording as a coin toss, and rejects
invented or misplaced evidence.
"""

EVIDENCE_MIN_CHARS = 12
"""
Fewest match-key characters (letters, digits and combining marks) evidence must have.

A few characters match somewhere in almost any chunk, so very short evidence proves nothing.
12 key characters is about two English words or three to four Thai words.
"""

SENTENCE_MIN_OVERLAP_SHARE = 0.3
"""
How much of a sentence the matched window must cover for that sentence to join the citation.

A sentence joins when the overlap is at least this share of the shorter of the sentence and the
window. Fuzzy windows often bleed a few characters into the next sentence; this keeps those
neighbours out, while a short sentence that the window really covers stays in. The sentence with
the largest overlap is always cited.
"""

EVIDENCE_MAX_CHARS = 500
"""
A citation longer than this many characters gets the evidence_length warning.

Measured on the 40 test lessons: the 95th-percentile sentence is 249 characters in English and
218 in Thai, so 500 is about two long sentences. We count characters, not sentences, because
pythainlp's crfcut splits Thai into short clauses (median 67 characters, many under 20): one
ordinary Thai sentence is often three or four crfcut pieces. A single crfcut piece can still
exceed the limit (the longest is 654 characters); that warning is fair, since such a citation is
too coarse to point a student at.
"""

SENTENCE_CACHE_SIZE = 256
"""Chunks whose sentence spans stay cached; every item on a chunk reuses one split."""

COPY_SNAP_MAX_CHARS = 20
"""
How far copied_evidence widens a fuzzy match, on each side, to reach a space between words.

The matched window can start or end inside a word when the model changed a word at the edge.
English words are under 20 characters; a Thai run without a space can be much longer, and then
the window edge is kept as it is rather than pulling in a whole clause.
"""


@dataclass(frozen=True)
class EvidenceMatch:
    """
    Where an item's evidence best matches its chunk.

    @param score fuzzy-match score from 0 to 1 (rapidfuzz partial ratio / 100)
    @param matched absolute offsets in the lesson text of the best-matching window
    @param span absolute offsets of the cited sentence(s): from the first sentence the window
        covers to the last
    @param n_sentences how many sentences the citation spans
    @param evidence_chars match-key characters in the evidence
    """

    score: float
    matched: Span
    span: Span
    n_sentences: int
    evidence_chars: int

    @property
    def found(self) -> bool:
        """
        @return true if the score reaches EVIDENCE_MIN_SCORE and the evidence has at least
            EVIDENCE_MIN_CHARS key characters
        """
        return self.score >= EVIDENCE_MIN_SCORE and self.evidence_chars >= EVIDENCE_MIN_CHARS

    @property
    def is_long(self) -> bool:
        """
        @return true if the citation is longer than EVIDENCE_MAX_CHARS characters
        """
        return self.span.end - self.span.start > EVIDENCE_MAX_CHARS


def match_key(text: str) -> str:
    """
    Reduces text to the form used for fuzzy evidence matching and exact stem comparison.

    @param text any text
    @return normalize(text), case-folded, without whitespace, punctuation, symbols, separators or
        control and format characters
    """
    return _keyed(normalize(text))[0]


def _keyed(text: str) -> tuple[str, list[int]]:
    """
    Builds the match key of text and remembers where each key character came from.

    @param text an already normalized text
    @return the key, and for each key character its offset in text
    """
    characters: list[str] = []
    offsets: list[int] = []
    for offset, ch in enumerate(text):
        if ch.isspace() or unicodedata.category(ch)[0] in "PSZC":
            continue
        # casefold can expand one character (German sharp s gives "ss"); all map to one offset.
        for folded in ch.casefold():
            characters.append(folded)
            offsets.append(offset)
    return "".join(characters), offsets


def chunk_sentences(chunk: Chunk, lang: str) -> list[Span]:
    """
    Splits a chunk into sentences, with offsets into the whole lesson.

    Results are cached per chunk text (SENTENCE_CACHE_SIZE), because Thai sentence splitting is
    the slowest step in grounding and every item on a chunk needs the same split.

    @param chunk a chunk of a normalized lesson
    @param lang "th" or "en"
    @return the sentence spans, as absolute offsets into the lesson text
    @throws ValueError if lang is not "th" or "en"
    """
    return [Span(chunk.start + s.start, chunk.start + s.end) for s in _sentences(chunk.text, lang)]


@functools.lru_cache(maxsize=SENTENCE_CACHE_SIZE)
def _sentences(text: str, lang: str) -> tuple[Span, ...]:
    """
    @param text a chunk's text
    @param lang "th" or "en"
    @return sentence_spans(text, lang), as an immutable tuple for the cache
    """
    return tuple(sentence_spans(text, lang))


def sentences_covering(matched: Span, sentences: list[Span]) -> list[Span]:
    """
    Picks the sentences a matched window falls in.

    A sentence counts if the window covers at least SENTENCE_MIN_OVERLAP_SHARE of the shorter of
    the two; the sentence with the largest overlap always counts. Every sentence between the
    first and last counted one is included too, so the citation is one contiguous run.

    @param matched the matched window
    @param sentences sentence spans in text order, in the same offsets as matched
    @return the covered sentences in order; empty if the window touches none
    """
    overlaps = [
        max(0, min(matched.end, s.end) - max(matched.start, s.start)) for s in sentences
    ]
    if not any(overlaps):
        return []
    best = max(range(len(sentences)), key=overlaps.__getitem__)
    window = matched.end - matched.start
    counted = [
        i
        for i, (sentence, overlap) in enumerate(zip(sentences, overlaps))
        if i == best
        or (
            overlap > 0
            and overlap
            >= SENTENCE_MIN_OVERLAP_SHARE * min(sentence.end - sentence.start, window)
        )
    ]
    return sentences[counted[0] : counted[-1] + 1]


def locate_evidence(evidence: str, chunk: Chunk, lang: str) -> EvidenceMatch | None:
    """
    Finds an item's evidence in its chunk and cites the lesson sentence(s) it comes from.

    The result is returned whatever the score; EvidenceMatch.found says whether it is good
    enough to count.

    @param evidence the item's evidence text, as the model wrote it
    @param chunk the chunk the item was generated from
    @param lang "th" or "en"
    @return the best match, or None if the evidence or the chunk has no letters or digits at all
    @throws ValueError if lang is not "th" or "en"
    """
    evidence_key, _ = _keyed(normalize(evidence))
    chunk_key, chunk_offsets = _keyed(chunk.text)
    if not evidence_key or not chunk_key:
        return None
    alignment = fuzz.partial_ratio_alignment(evidence_key, chunk_key)
    first = min(alignment.dest_start, len(chunk_offsets) - 1)
    last = min(max(alignment.dest_end, first + 1), len(chunk_offsets)) - 1
    matched = Span(chunk.start + chunk_offsets[first], chunk.start + chunk_offsets[last] + 1)
    score = alignment.score / 100.0
    if len(evidence_key) > len(chunk_key):
        # partial_ratio then aligns the whole chunk inside the evidence, so evidence that wraps a
        # short chunk in invented text would score near 1; only the chunk's share can match.
        score *= len(chunk_key) / len(evidence_key)

    cited = sentences_covering(matched, chunk_sentences(chunk, lang))
    span = Span(cited[0].start, cited[-1].end) if cited else matched
    return EvidenceMatch(
        score=score,
        matched=matched,
        span=span,
        n_sentences=len(cited) or 1,
        evidence_chars=len(evidence_key),
    )


def copied_evidence(evidence: str, chunk: Chunk, lang: str) -> str | None:
    """
    Turns an item's evidence into an exact copy of the chunk text it matches.

    Training targets must teach copying word for word, but the evidence check accepts small
    slips (a dropped word, a stray hyphen inside a Thai word). Evidence that is already an exact
    substring of the chunk (after qgen.text.normalize) comes back unchanged; otherwise the matched
    window is widened to the nearest spaces (at most COPY_SNAP_MAX_CHARS on each side) and that
    chunk text is returned.

    @param evidence the item's evidence, as the model wrote it
    @param chunk the chunk the item was generated from
    @param lang "th" or "en"
    @return the exact chunk text, or None if the evidence is not found (EvidenceMatch.found)
    @throws ValueError if lang is not "th" or "en"
    """
    written = normalize(evidence).strip()
    if written and written in chunk.text:
        return written
    match = locate_evidence(evidence, chunk, lang)
    if match is None or not match.found:
        return None
    text = chunk.text
    start, end = match.matched.start - chunk.start, match.matched.end - chunk.start
    left = next((i for i in range(start, max(start - COPY_SNAP_MAX_CHARS, 0) - 1, -1)
                 if i == 0 or text[i - 1].isspace()), start)
    right = next((i for i in range(end, min(end + COPY_SNAP_MAX_CHARS, len(text)) + 1)
                  if i == len(text) or text[i].isspace()), end)
    return text[left:right].strip()
