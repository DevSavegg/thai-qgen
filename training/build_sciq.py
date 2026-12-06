"""
Builds English training items from SciQ (allenai/sciq, train split) in our source item format.

    uv run python training/build_sciq.py --label heuristic              # full build, rule labels
    uv run python training/build_sciq.py --label llm                    # full build, Gemma labels
    uv run python training/build_sciq.py --label llm --limit 30         # live check on 30 items

Set HF_HOME (e.g. a cache directory on a large drive) to choose where Hugging Face caches the download. --parquet reads
a local copy instead, so the build also runs offline.

Each SciQ row becomes one GeneratedMCQ: the question is the stem, SciQ's three distractors are
the distractors, and the evidence is the support sentence that contains the correct answer
(exact match first, then a rapidfuzz partial-ratio match) and repeats the most question words.
Evidence that states the key without supporting the question (EVIDENCE_MIN_OVERLAP) is widened
to the neighbouring sentence that does, or the row is skipped. The rationale is one sentence of
at most RATIONALE_MAX_WORDS words built from the evidence. Bloom's level and difficulty come from
question-pattern rules (--label heuristic) or from the verifier model through Ollama (--label
llm), whose answers are cached under data/sft/cache/ so a long labelling run can stop and resume.

Output: data/sft/items/sciq.jsonl, one source item record per passage (docs/design/design.md, "Training
data"). Rows that share a support paragraph share one record. A run with --limit writes under
runs/build_sciq/ instead, so a live check never overwrites the full build. Every run also writes
a stats JSON (counts per skip reason, label distributions, timings) and prints it; the full
build's goes to data/sft/items/sciq.stats.json, where training/build_sft.py reads its skip counts.

Licence: SciQ is CC BY-NC 3.0 Unported (dataset card), recorded on every record. Its support
paragraphs come from science textbooks, some of them OpenStax books, whose pages forbid training
LLMs on them (docs/design/decisions.md). Passages that carry OpenStax-style page markers (figure,
table and example numbers, "(credit:", "By the end of this section") are therefore dropped by default;
--keep-openstax-like keeps them. The marker filter cannot see every OpenStax paragraph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from pydantic import ValidationError
from rapidfuzz import fuzz

from qgen.llm import LLMClient, LLMError, make_client
from qgen.pipeline import DEFAULT_OLLAMA_URL, VERIFIER_NUM_CTX
from qgen.schema import Bloom, Difficulty, GeneratedMCQ, normalize_option

ROOT = Path(__file__).resolve().parents[1]

SCIQ_REPO = "allenai/sciq"
"""Hugging Face dataset id."""
SCIQ_REVISION = "2c94ad3e1aafab77146f384e23536f97a4849815"
"""Pinned dataset commit, so every build reads the same rows."""
SCIQ_TRAIN_FILE = "data/train-00000-of-00001.parquet"
"""Train split file inside the dataset repo. Only the train split is used."""
SCIQ_LICENSE = "CC BY-NC 3.0"
"""Licence from the dataset card: Creative Commons Attribution-NonCommercial 3.0 Unported."""
SOURCE_NAME = "sciq"
"""The `source` of every record this script writes."""

OUTPUT_PATH = ROOT / "data" / "sft" / "items" / "sciq.jsonl"
"""Where the full build writes its source item records (training/build_sft.py reads them)."""
CACHE_DIR = ROOT / "data" / "sft" / "cache"
"""Folder of the build's caches (git-ignored)."""
LABEL_CACHE_PATH = CACHE_DIR / "sciq_labels.jsonl"
"""Append-only cache of LLM labels; one JSON line per labelled item, keyed by LabelCache.key()."""
RUNS_DIR = ROOT / "runs" / "build_sciq"
"""Where --limit runs and the stats JSON go, so a live check never overwrites the full build."""

DEFAULT_MAX_ITEMS = 3000
"""How many items the build keeps: a seeded random subset of all usable rows."""
DEFAULT_SEED = 0
"""Seed of the subset and of the rationale frames; the same seed always gives the same build."""

FUZZY_MIN_SCORE = 85.0
"""
Lowest rapidfuzz partial ratio (0-100) at which a sentence counts as containing the answer.
Raise it if evidence sentences don't really state the key; lower it to keep more rows.
"""
MIN_EVIDENCE_WORDS = 4
"""Shorter segments are headings or fragments ("Fertilization"), never evidence."""
EVIDENCE_MIN_OVERLAP = 0.3
"""
Smallest question_overlap at which the sentence holding the key counts as supporting the question.

A sentence that merely mentions the key teaches the model that evidence is any sentence with the
answer in it. In the first build, 168 of 3,000 items had evidence under 0.3 while another sentence
covered at least 30 points more of the stem, and 53 had none of the stem's words at all
("Primates include monkeys, apes and humans." for a question answered by the next sentence).
"""
ADJACENT_MIN_OVERLAP = 0.5
"""
When the key's sentence is under EVIDENCE_MIN_OVERLAP, a neighbouring sentence with at least this
overlap joins it, and the two contiguous sentences become the evidence; without one the row is
skipped (weak_evidence).
"""
MAX_EVIDENCE_CHARS = 600
"""Longer "sentences" are splitter failures (lists without punctuation); such rows are skipped."""

RATIONALE_MAX_WORDS = 30
"""
Longest rationale, in words (FIELD_GUIDE asks for one short sentence under 30 words). Evidence
longer than the frame allows is cut to the clause holding the answer, then to the words around it.
"""

LABEL_MODEL = "gemma"
"""Verifier model alias (qgen.llm.MODEL_ALIASES) used by --label llm."""
LABEL_PROMPT_VERSION = "sciq-label-v1"
"""Part of every cache key: change it whenever the labelling prompt changes."""
LABEL_TEMPERATURE = 0.0
"""0 so the labels are repeatable; raise it only to sample label variety."""
LABEL_NUM_CTX = VERIFIER_NUM_CTX
"""Ollama context for the labelling calls: the verifier's fixed num_ctx (qgen.pipeline), so a
labelling run never makes Ollama reload the verifier with another context size."""
LABEL_MAX_TOKENS = 40
"""The reply is two enum values; the cap stops a runaway reply early."""
LABEL_KEEP_ALIVE = "5m"
"""The GPU is shared, so the verifier is unloaded soon after a labelling run."""

RECALL_OVERLAP = 0.8
"""
A question repeating at least this share of its words from the evidence is a recall question
(remember), whatever cue words it has: "Because of X, Y is a cloud of what?" copies a sentence.
"""

# Heuristic difficulty: score = Bloom rank + lexical-overlap term + close-distractor term.
EASY_OVERLAP = 0.7
"""At or above this share of question words found in the evidence, the item reads as easy."""
HARD_OVERLAP = 0.35
"""Below this share, the student has to match a paraphrase, which reads as harder."""
CLOSE_DISTRACTOR_SCORE = 75.0
"""
A distractor this similar to the key makes the item harder. Measured with rapidfuzz ratio on
the words where they differ, so "anaerobic"/"aerobic" counts as close and "valence
electrons"/"force electrons" does not.
"""
EASY_MAX_SCORE = -1.0
"""Difficulty score at or below this is easy: a recall question worded like its evidence."""
HARD_MIN_SCORE = 2.0
"""Difficulty score at or above this is hard; anything between is medium."""

_ABBREVIATIONS = frozenset(
    {"e.g", "i.e", "vs", "dr", "mr", "mrs", "ms", "st", "fig", "figs", "approx", "ca", "no",
     "vol", "al", "cf", "jr", "sr", "prof", "inc", "ltd", "eq", "eqs", "ch", "sec", "pp", "mt",
     "u.s", "u.k", "ph.d"}
)
# "(" after a full stop opens a figure credit or panel caption: "(credit: ...)", "(a) ...".
_SENTENCE_END = re.compile(r"[.!?]+[\"'\u201d\u2019)\]]*(?=\s+(?:\(|[\"'\u201c\u2018\[]?[A-Z0-9]))")
_FIGURE_LABEL = re.compile(r"^(?:Figure|Fig\.|Table)\s+\d+(?:\.\d+)*[a-z]?\s+")
_BULLET = re.compile(r"[\u2022\u25cf\u25aa\u25e6]")
# A sentence never starts "Word Word The ...", so that shape is a heading glued to a sentence.
_GLUED_HEADING = re.compile(
    r"^(?:(?:[A-Z0-9][\w'\u2019.:-]*|\|)\s+){1,6}?"
    r"(?=(?:The|An|In|This|These|Those|When|Most|All|Some|There|It|If|Many|Each|Every|For|"
    r"What|How|Why|As|Like|Unlike|Because|During|After|Before|Although|While|By|Scientists|"
    r"Recall|Imagine|Have|Do|Did|You|We)\s)"
)
_WORD = re.compile(r"[A-Za-z0-9]+(?:['\u2019.-][A-Za-z0-9]+)*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_STOPWORDS = frozenset(
    "a an the of to in on at by for from with and or but is are was were be been being as that "
    "this these those it its what which who whom whose when where why how do does did can could "
    "will would should may might must has have had not no than then there their they them into "
    "about called known most more some many any all each other such also only very one".split()
)
_BANNED_OPTION = re.compile(
    r"\b(?:all|none|both|neither) of (?:the )?(?:above|these|those|them|options|choices)\b", re.I
)
_LEADING_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.I)
_OPENSTAX_MARKER = re.compile(
    r"By the end of this section|^\d+\.\d+ \||\b(?:Figure|Fig\.|Table|Example)\s+\d+\.\d+|"
    r"\(credit:|Check Your Understanding|Learning Objectives|OpenStax|Link to Learning|"
    r"(?:Career|Everyday) Connection|Making Connections",
    re.I,
)
# A sentence that lists options ("a. Mollusks have ... b. ...") is an exercise, not evidence.
_OPTION_LIST = re.compile(r"(?:^|\s)\(?[a-d][.)]\s+\S.*\s\(?[b-e][.)]\s+\S")
# Cues are the task the question sets the student, not topic words: "a close relationship
# between two species" or "distinguishing features" name a fact to recall, so they don't count.
_BLOOM_RULES: list[tuple[Bloom, re.Pattern[str]]] = [
    (Bloom.ANALYZE, re.compile(
        r"\bcompare\b|\bcontrast\b|\bhow (?:do|does|are|is)\b.*\bdiffer\b|\bdifference between\b|"
        r"\bdistinguish between\b|\bwhat would happen\b|\bmost likely\b|\binfer\b", re.I)),
    (Bloom.APPLY, re.compile(
        r"\bcalculat|\bcompute|\bpredict|\bif\b.*\b(?:what|how)\b.*\b(?:will|would)\b", re.I)),
    (Bloom.UNDERSTAND, re.compile(
        r"\bwhy\b|\bexplain|\bbest describes?\b|\bexample of\b|\bfunction of\b|"
        r"\bmain function\b|\bpurpose\b|\brole of\b|\bhow (?:does|do|is|are|can)\b|"
        r"\bwhat happens\b|\bresults? (?:in|from)\b|\bcaus(?:e|es|ed|ing)\b|\bbecause\b|"
        r"\bleads? to\b|\bdue to\b|\bin order to\b|\bclassif", re.I)),
]
_BLOOM_RANK = {Bloom.REMEMBER: 0, Bloom.UNDERSTAND: 1, Bloom.APPLY: 2, Bloom.ANALYZE: 2,
               Bloom.EVALUATE: 3, Bloom.CREATE: 3}
# Sentence openers that are safe to lower-case when a rationale frame goes in front of them.
_COMMON_OPENERS = frozenset(
    "the a an this these those that when most all some there it if many each every for in on "
    "at as during after before although while by like unlike because both one two three "
    "several few no only without within under over between among".split()
)


@dataclass(frozen=True)
class EvidenceMatch:
    """
    The support sentence chosen as an item's evidence.

    @param text the sentence, exactly passage[start:end]
    @param start offset of the sentence in the passage
    @param end end offset (exclusive) of the sentence in the passage
    @param method "exact" (word-bounded match of the answer), "exact_no_article" (match after
        dropping a leading a/an/the from the answer) or "fuzzy" (rapidfuzz partial ratio), with
        "+adjacent" when a neighbouring sentence that supports the question was joined to it
    @param score match score, 100 for exact matches
    """

    text: str
    start: int
    end: int
    method: str
    score: float


@dataclass
class Candidate:
    """
    One usable SciQ row, before labelling.

    @param row_index position of the row in the train split
    @param passage_id id of the record the item goes into; rows with the same support share it
    @param passage the support paragraph with whitespace collapsed
    @param stem the question
    @param correct_answer the key
    @param distractors SciQ's three distractors, in dataset order
    @param evidence the support sentence that states the key
    """

    row_index: int
    passage_id: str
    passage: str
    stem: str
    correct_answer: str
    distractors: list[str]
    evidence: EvidenceMatch


@dataclass
class PreparedRows:
    """
    The result of filtering the train split.

    @param candidates usable rows in dataset order
    @param skipped number of skipped rows per reason
    @param evidence_methods number of candidates per evidence match method
    @param total_rows rows read from the split
    """

    candidates: list[Candidate]
    skipped: Counter = field(default_factory=Counter)
    evidence_methods: Counter = field(default_factory=Counter)
    total_rows: int = 0


def collapse_whitespace(text: str) -> str:
    """
    Joins all runs of whitespace into single spaces.

    @param text any text
    @return the text with whitespace collapsed and the ends trimmed
    """
    return " ".join(text.split())


def split_sentences(text: str) -> list[tuple[int, int]]:
    """
    Splits English text into sentences with punctuation rules.

    Ends a sentence at . ! or ? followed by whitespace and a capital letter, a digit or "(",
    except after a known abbreviation or a single-letter initial. Bullets also end a sentence,
    and a heading or figure label glued to the next sentence ("Cranial Nerves The nerves ...",
    "Figure 23.30 Virtually all ...") becomes its own segment.

    @param text the text to split
    @return half-open (start, end) offsets of each sentence, trimmed of whitespace, in order
    """
    cuts = {0, len(text)}
    for match in _SENTENCE_END.finditer(text):
        before = re.search(r"([A-Za-z.]+)$", text[: match.start()])
        token = before.group(1).lower().rstrip(".") if before else ""
        if token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
            continue
        cuts.add(match.end())
    for match in _BULLET.finditer(text):
        cuts.update((match.start(), match.end()))

    spans: list[tuple[int, int]] = []
    ordered = sorted(cuts)
    for start, end in zip(ordered, ordered[1:]):
        for piece_start, piece_end in _split_glued_heading(text, start, end):
            piece = text[piece_start:piece_end]
            if _BULLET.fullmatch(piece.strip() or "x"):
                continue
            trimmed_start = piece_start + (len(piece) - len(piece.lstrip()))
            trimmed_end = piece_end - (len(piece) - len(piece.rstrip()))
            if trimmed_end > trimmed_start:
                spans.append((trimmed_start, trimmed_end))
    return spans


def _split_glued_heading(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """
    Separates a heading glued to the front of a sentence.

    @param text the whole text
    @param start start of the segment
    @param end end of the segment
    @return (start, end) pieces covering the segment, headings first
    """
    pieces: list[tuple[int, int]] = []
    # A heading can hold a subtitle ("Kidneys: The Main Organ The kidneys ..."), so keep peeling.
    for _ in range(3):
        segment = text[start:end]
        leading = len(segment) - len(segment.lstrip())
        match = (_FIGURE_LABEL.match(segment[leading:])
                 or _GLUED_HEADING.match(segment[leading:]))
        if not match or match.end() == 0:
            break
        cut = start + leading + match.end()
        pieces.append((start, cut))
        start = cut
    pieces.append((start, end))
    return pieces


def content_words(text: str) -> list[str]:
    """
    Lists the lower-cased words of a text without common function words.

    @param text English text
    @return content words in order of appearance
    """
    return [w for w in (m.group(0).lower() for m in _WORD.finditer(text)) if w not in _STOPWORDS]


def question_overlap(question: str, sentence: str) -> float:
    """
    Measures how many of the question's content words a sentence repeats.

    A word counts when the sentence holds it or a word sharing its first five letters, so
    "proportional" matches "proportionally".

    @param question the question
    @param sentence a candidate evidence sentence
    @return the share of distinct question content words found, 0.0 to 1.0
    """
    question_words = set(content_words(question))
    if not question_words:
        return 0.0
    sentence_words = set(content_words(sentence))
    sentence_stems = {w[:5] for w in sentence_words}
    found = sum(1 for w in question_words if w in sentence_words or w[:5] in sentence_stems)
    return found / len(question_words)


def _answer_pattern(answer: str) -> re.Pattern[str]:
    """
    Builds a case-insensitive, word-bounded pattern for an answer.

    @param answer the answer text, whitespace collapsed
    @return a pattern matching the answer as whole words, with any whitespace between words
    """
    words = [re.escape(w) for w in answer.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", re.I)


def _numbers_agree(answer: str, sentence: str) -> bool:
    """
    Checks that every number in the answer also appears in the sentence.

    Stops a fuzzy match from pairing "3.5 m/s" with a sentence that says "3.0 m/s".

    @param answer the answer text
    @param sentence a candidate sentence
    @return True if the sentence contains each number the answer contains
    """
    sentence_numbers = set(_NUMBER.findall(sentence))
    return all(n in sentence_numbers for n in _NUMBER.findall(answer))


def _fuzzy_score(answer: str, sentence: str) -> float:
    """
    Scores how well the answer appears inside a sentence, allowing small spelling changes.

    The best-matching window must start at the beginning of a word, so "ion" does not match
    inside "fusion" while "crest" still matches "crests".

    @param answer the answer text
    @param sentence a candidate sentence
    @return the rapidfuzz partial ratio (0-100), or 0.0 if the alignment starts mid-word or the
        numbers disagree
    """
    if not _numbers_agree(answer, sentence):
        return 0.0
    alignment = fuzz.partial_ratio_alignment(answer.lower(), sentence.lower())
    if alignment is None:
        return 0.0
    start = alignment.dest_start
    if start > 0 and sentence[start - 1].isalnum() and sentence[start].isalnum():
        return 0.0
    return alignment.score


def find_evidence(
    passage: str, answer: str, question: str, *, min_score: float = FUZZY_MIN_SCORE
) -> EvidenceMatch | None:
    """
    Picks the passage sentence that states the answer.

    Tries a word-bounded exact match of the answer, then the answer without a leading article,
    then a rapidfuzz partial-ratio match. When several sentences match, the one repeating the
    most question words wins, then the earliest. Questions ("...?") and option lists are never
    evidence. If the winner repeats under EVIDENCE_MIN_OVERLAP of the question's words, the
    sentence before or after it that repeats at least ADJACENT_MIN_OVERLAP joins it; if neither
    does, the row has no supporting evidence.

    @param passage the support paragraph, whitespace collapsed
    @param answer the correct answer
    @param question the question, used to rank the sentences
    @param min_score lowest partial ratio accepted by the fuzzy step
    @return the chosen sentence (or two contiguous sentences), or None if no sentence supports
        the answer
    """
    answer = collapse_whitespace(answer)
    segments = split_sentences(passage)
    sentences = [
        (start, end) for start, end in segments
        if len(passage[start:end].split()) >= MIN_EVIDENCE_WORDS
        and not passage[start:end].rstrip("\"'\u201d\u2019)] ").endswith("?")
        and not _OPTION_LIST.search(passage[start:end])
    ]
    if not answer or not sentences:
        return None

    def best(scored: list[tuple[float, int, int]], method: str) -> EvidenceMatch | None:
        if not scored:
            return None
        score, start, end = max(
            scored,
            key=lambda s: (s[0], question_overlap(question, passage[s[1]:s[2]]), -s[1]),
        )
        if question_overlap(question, passage[start:end]) >= EVIDENCE_MIN_OVERLAP:
            return EvidenceMatch(passage[start:end], start, end, method, score)
        position = sentences.index((start, end))
        neighbours = [sentences[i] for i in (position - 1, position + 1)
                      if 0 <= i < len(sentences) and _contiguous(passage, sentences, position, i)]
        support = [(question_overlap(question, passage[s:e]), s, e) for s, e in neighbours]
        support = [entry for entry in support if entry[0] >= ADJACENT_MIN_OVERLAP]
        if not support:
            return None
        _, other_start, other_end = max(support)
        start, end = min(start, other_start), max(end, other_end)
        return EvidenceMatch(passage[start:end], start, end, f"{method}+adjacent", score)

    exact_forms = [("exact", answer)]
    without_article = _LEADING_ARTICLE.sub("", answer)
    if without_article != answer and without_article:
        exact_forms.append(("exact_no_article", without_article))
    for method, form in exact_forms:
        pattern = _answer_pattern(form)
        hits = [(100.0, s, e) for s, e in sentences if pattern.search(passage[s:e])]
        match = best(hits, method)
        if match:
            return match

    fuzzy_hits = []
    for start, end in sentences:
        score = _fuzzy_score(answer, passage[start:end])
        if score >= min_score:
            # Round so near-equal scores fall back to question overlap as the tie-break.
            fuzzy_hits.append((round(score / 5) * 5, start, end))
    return best(fuzzy_hits, "fuzzy")


def _contiguous(passage: str, sentences: list[tuple[int, int]], i: int, j: int) -> bool:
    """
    @param passage the support paragraph
    @param sentences the candidate sentence spans, in order
    @param i one sentence's position in sentences
    @param j an adjacent position
    @return true if nothing but whitespace lies between the two sentences in the passage
    """
    first, second = sorted((sentences[i], sentences[j]))
    return not passage[first[1]:second[0]].strip()


def _starts_with_common_opener(text: str) -> bool:
    """
    Tells whether a sentence's first word can be lower-cased without harming a proper noun.

    @param text a sentence
    @return True if the first word is a common opener such as "The" or "Most"
    """
    first = text.split(maxsplit=1)[0] if text.split() else ""
    return first.istitle() and first.lower() in _COMMON_OPENERS


def _lower_first(text: str) -> str:
    """
    @param text a sentence starting with a common opener
    @return the sentence with its first letter lower-cased
    """
    return text[:1].lower() + text[1:]


def _rationale_core(evidence: str, answer: str) -> str:
    """
    Shortens long evidence to the clause that holds the answer.

    @param evidence the evidence sentence
    @param answer the correct answer
    @return the evidence, or its clause containing the answer, without final punctuation
    """
    core = evidence
    if len(core.split()) > RATIONALE_MAX_WORDS:
        clauses = [c.strip() for c in re.split(r";\s+|:\s+|\s+[\u2014\u2013]\s+|\s+-\s+", core)]
        pattern = _answer_pattern(_LEADING_ARTICLE.sub("", answer) or answer)
        holding = [c for c in clauses if pattern.search(c) and len(c.split()) >= MIN_EVIDENCE_WORDS]
        if holding:
            core = min(holding, key=len)
    core = core.strip().rstrip(".!?;:,").strip()
    if core and core[0].islower():
        core = core[0].upper() + core[1:]
    return core


def _within_words(core: str, answer: str, limit: int) -> str:
    """
    Cuts a rationale core to at most limit words, keeping the words around the answer.

    @param core the clause the rationale quotes
    @param answer the correct answer
    @param limit most words to keep
    @return the core, or a window of it that holds the answer (else its first words)
    """
    words = core.split()
    if len(words) <= limit:
        return core
    found = _answer_pattern(_LEADING_ARTICLE.sub("", answer) or answer).search(core)
    first = len(core[: found.start()].split()) if found else 0
    start = max(0, min(first - limit // 3, len(words) - limit))
    return " ".join(words[start : start + limit]).rstrip(".!?;:,")


def build_rationale(evidence: str, answer: str, rng: random.Random) -> str:
    """
    Writes a one-sentence explanation of why the key is right, from the evidence.

    The wording varies between several frames, chosen at random, so no fixed phrase runs
    through every item and the fine-tuned model does not learn one stock opener. The whole
    sentence stays within RATIONALE_MAX_WORDS words: the evidence part is cut to the words around
    the answer when needed.

    @param evidence the evidence sentence
    @param answer the correct answer
    @param rng the only source of randomness, so a seed always gives the same rationale
    @return one sentence ending in a full stop
    """
    # The longest frame adds about eight words of its own plus the answer.
    room = max(RATIONALE_MAX_WORDS - 8 - len(answer.split()), MIN_EVIDENCE_WORDS)
    core = _within_words(_rationale_core(evidence, answer), answer, room)
    key_stated = bool(_answer_pattern(_LEADING_ARTICLE.sub("", answer) or answer).search(core))
    # The key is quoted where it is the subject, so "crater lakes" reads as one option name
    # and "\"Crater lakes\" is correct" stays grammatical.
    frames: list[Callable[[], str]] = [
        lambda: f"{core}, so the answer is {answer}.",
        lambda: f"{core}, which is why \"{answer}\" is correct.",
        lambda: f"{core}; that makes \"{answer}\" the right choice.",
        lambda: f"{core}, so \"{answer}\" is the option that fits.",
    ]
    if key_stated:
        frames.append(lambda: f"{core}, as the passage explains.")
    if _starts_with_common_opener(core):
        lowered = _lower_first(core)
        frames += [
            lambda: f"The passage states that {lowered}.",
            lambda: f"Because {lowered}, the answer is {answer}.",
            lambda: f"According to the passage, {lowered}.",
        ]
    first_word = answer.split()[0]
    if first_word.isalpha() and first_word.islower():
        capitalized = answer[0].upper() + answer[1:]
        frames.append(lambda: f"\"{capitalized}\" is correct because the passage says: {core}.")
    return rng.choice(frames)()


def heuristic_bloom(question: str, evidence: str | None = None) -> Bloom:
    """
    Guesses the Bloom's level of a question from its wording.

    Comparison and inference cues mean analyze; calculation and prediction mean apply;
    explanation, function and cause-effect cues mean understand; everything else is
    remember, which fits most SciQ "what is ... called" questions. A question that copies its
    evidence (RECALL_OVERLAP) is remember unless it asks for a calculation.

    @param question the question
    @param evidence the evidence sentence, or None to judge the wording alone
    @return the guessed level
    """
    level = Bloom.REMEMBER
    for rule_level, pattern in _BLOOM_RULES:
        if pattern.search(question):
            level = rule_level
            break
    else:
        if _NUMBER.search(question) and re.search(
            r"\bhow (?:much|many|far|fast|long)\b|\bwhat is the\b", question, re.I
        ):
            level = Bloom.APPLY
    copies_evidence = evidence is not None and question_overlap(question, evidence) >= RECALL_OVERLAP
    if level != Bloom.APPLY and copies_evidence:
        return Bloom.REMEMBER
    return level


def distractor_closeness(answer: str, distractor: str) -> float:
    """
    Measures how easily a distractor can be mistaken for the key.

    Words the two options share are dropped first, so a shared head noun ("... electrons")
    does not make two different terms look alike.

    @param answer the correct answer
    @param distractor one distractor
    @return rapidfuzz ratio (0-100) of the words where the options differ
    """
    answer_words, distractor_words = answer.lower().split(), distractor.lower().split()
    shared = set(answer_words) & set(distractor_words)
    answer_rest = " ".join(w for w in answer_words if w not in shared)
    distractor_rest = " ".join(w for w in distractor_words if w not in shared)
    if not answer_rest or not distractor_rest:
        return fuzz.ratio(answer.lower(), distractor.lower())
    return fuzz.ratio(answer_rest, distractor_rest)


def heuristic_difficulty(
    question: str, answer: str, distractors: list[str], evidence: EvidenceMatch, bloom: Bloom
) -> Difficulty:
    """
    Scores how hard an item is from how directly the evidence answers it.

    score = Bloom rank (remember 0, understand 1, apply/analyze 2)
            - 1 if the question repeats at least EASY_OVERLAP of its words from the evidence
            + 1 if it repeats less than HARD_OVERLAP (a paraphrase)
            + 1 if a distractor is at least CLOSE_DISTRACTOR_SCORE similar to the key
            + 0.5 if the evidence only matched the answer fuzzily

    @param question the question
    @param answer the correct answer
    @param distractors the three distractors
    @param evidence the evidence match
    @param bloom the item's Bloom's level
    @return easy at score <= EASY_MAX_SCORE, hard at score >= HARD_MIN_SCORE, else medium
    """
    score = float(_BLOOM_RANK[bloom])
    overlap = question_overlap(question, evidence.text)
    if overlap >= EASY_OVERLAP:
        score -= 1
    elif overlap < HARD_OVERLAP:
        score += 1
    closest = max(distractor_closeness(answer, d) for d in distractors)
    if closest >= CLOSE_DISTRACTOR_SCORE:
        score += 1
    if evidence.method.startswith("fuzzy"):
        score += 0.5
    if score <= EASY_MAX_SCORE:
        return Difficulty.EASY
    if score >= HARD_MIN_SCORE:
        return Difficulty.HARD
    return Difficulty.MEDIUM


def heuristic_labels(candidate: Candidate) -> tuple[Bloom, Difficulty]:
    """
    Labels an item with the question-pattern rules.

    @param candidate the item to label
    @return its Bloom's level and difficulty
    """
    bloom = heuristic_bloom(candidate.stem, candidate.evidence.text)
    difficulty = heuristic_difficulty(
        candidate.stem, candidate.correct_answer, candidate.distractors, candidate.evidence, bloom
    )
    return bloom, difficulty


LABEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "bloom": {"type": "string", "enum": [b.value for b in Bloom]},
        "difficulty": {"type": "string", "enum": [d.value for d in Difficulty]},
    },
    "required": ["bloom", "difficulty"],
}
"""JSON schema the verifier's reply must follow."""

LABEL_SYSTEM_PROMPT = """You label multiple-choice science questions for a question-writing dataset.

Bloom's level (revised taxonomy), by what a student must do to answer:
- remember: recall a fact, term or definition the text states.
- understand: explain an idea, give or recognise an example, classify, or restate in other words.
- apply: use a rule, formula or procedure on a given case, such as a calculation.
- analyze: compare or contrast, find a cause, or relate several parts to each other.
- evaluate: judge or justify a choice against criteria.
- create: combine ideas into a new design, plan or explanation.

Difficulty, for a high-school student who has just read the evidence:
- easy: the question reuses the evidence's words and the answer is stated directly.
- medium: the student must match a paraphrase or tell apart options that look alike.
- hard: several steps, a calculation, or distractors that are close to the answer.

Reply with JSON only: {"bloom": ..., "difficulty": ...}."""
"""System prompt of the --label llm calls; change LABEL_PROMPT_VERSION with it."""


def label_messages(candidate: Candidate) -> list[dict[str, str]]:
    """
    Builds the chat request that asks the verifier for an item's labels.

    The fixed system prompt comes first, so Ollama reuses its cached prefix across items.

    @param candidate the item to label
    @return the chat messages
    """
    options = "\n".join(f"- {o}" for o in [candidate.correct_answer, *candidate.distractors])
    user = (
        f"Evidence: {candidate.evidence.text}\n"
        f"Question: {candidate.stem}\n"
        f"Options:\n{options}\n"
        f"Correct answer: {candidate.correct_answer}"
    )
    return [{"role": "system", "content": LABEL_SYSTEM_PROMPT}, {"role": "user", "content": user}]


class LabelCache:
    """
    Append-only JSONL cache of LLM labels, so a long labelling run can stop and resume.

    @param path the cache file; created on the first write
    """

    def __init__(self, path: Path):
        self.path = path
        self._entries: dict[str, dict[str, Any]] = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a run killed mid-write leaves at most one broken line
                    self._entries[entry["key"]] = entry

    @staticmethod
    def key(candidate: Candidate, model: str) -> str:
        """
        Builds the cache key for one item.

        @param candidate the item
        @param model the model name, so different verifiers never share answers
        @return a hex digest of the model, prompt version and item content
        """
        content = json.dumps(
            [model, LABEL_PROMPT_VERSION, candidate.stem, candidate.correct_answer,
             candidate.distractors, candidate.evidence.text],
            ensure_ascii=False,
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:24]

    def get(self, key: str) -> dict[str, Any] | None:
        """
        @param key a key from LabelCache.key()
        @return the cached entry, or None
        """
        return self._entries.get(key)

    def put(self, key: str, entry: dict[str, Any]) -> None:
        """
        Stores an entry in memory and appends it to the file at once.

        @param key a key from LabelCache.key()
        @param entry the JSON-serializable entry; "key" is added to it
        """
        entry = {"key": key, **entry}
        self._entries[key] = entry
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A run killed mid-write leaves a torn last line; start on a new line, not glued to it.
        torn = self.path.exists() and self.path.stat().st_size and not self._ends_in_newline()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(("\n" if torn else "") + json.dumps(entry, ensure_ascii=False) + "\n")

    def _ends_in_newline(self) -> bool:
        """
        @return true if the cache file's last byte is a newline
        """
        with self.path.open("rb") as f:
            f.seek(-1, 2)
            return f.read(1) == b"\n"

    def __len__(self) -> int:
        """
        @return how many items have cached labels
        """
        return len(self._entries)


@dataclass
class LabelOutcome:
    """
    The labels for one item and where they came from.

    @param bloom the Bloom's level, or None if labelling failed
    @param difficulty the difficulty, or None if labelling failed
    @param cached True if the labels came from the cache
    @param seconds wall-clock seconds of the model call; for a cache hit, those the cache
        recorded when the item was first labelled
    @param error why labelling failed, or None
    """

    bloom: Bloom | None
    difficulty: Difficulty | None
    cached: bool = False
    seconds: float = 0.0
    error: str | None = None


class LLMLabeler:
    """
    Labels items with the verifier model, reading and filling a LabelCache.

    @param client the chat client, e.g. make_client("gemma")
    @param cache where answers are stored between runs
    """

    def __init__(self, client: LLMClient, cache: LabelCache):
        self.client = client
        self.cache = cache

    def label(self, candidate: Candidate) -> LabelOutcome:
        """
        Labels one item, from the cache when possible.

        A failed call is not cached, so the next run tries the item again.

        @param candidate the item to label
        @return the labels, or an outcome with an error
        """
        key = LabelCache.key(candidate, self.client.model)
        hit = self.cache.get(key)
        if hit is not None:
            return LabelOutcome(Bloom(hit["bloom"]), Difficulty(hit["difficulty"]), cached=True,
                                seconds=float(hit.get("seconds", 0.0)))
        try:
            result = self.client.chat(
                label_messages(candidate), schema=LABEL_SCHEMA, temperature=LABEL_TEMPERATURE,
                max_tokens=LABEL_MAX_TOKENS, seed=0,
            )
        except LLMError as e:
            return LabelOutcome(None, None, error=f"llm_error: {e}")
        try:
            reply = result.json()
            bloom, difficulty = Bloom(reply["bloom"]), Difficulty(reply["difficulty"])
        except (ValueError, KeyError, TypeError) as e:
            return LabelOutcome(None, None, seconds=result.wall_s, error=f"bad_reply: {e}")
        self.cache.put(key, {
            "passage_id": candidate.passage_id, "row_index": candidate.row_index,
            "model": self.client.model, "prompt_version": LABEL_PROMPT_VERSION,
            "bloom": bloom.value, "difficulty": difficulty.value,
            "seconds": round(result.wall_s, 3), "load_s": round(result.timings.get("load_s", 0.0), 3),
        })
        return LabelOutcome(bloom, difficulty, seconds=result.wall_s)


def prepare_candidates(
    rows: Iterable[dict[str, str]], *, drop_openstax_like: bool = True
) -> PreparedRows:
    """
    Filters SciQ rows down to usable items and finds each one's evidence.

    A row is skipped, under the first reason that applies, for: an empty support paragraph
    (empty_support), a passage with OpenStax page markers when asked (openstax_like), options
    GeneratedMCQ rejects, e.g. duplicates (invalid_item), an "all/none of the above" option
    (banned_option), a question and key already seen (duplicate_question), no support sentence
    stating the key and supporting the question (no_evidence; see find_evidence) or an evidence
    "sentence" too long to be one (evidence_too_long).

    @param rows SciQ rows in split order, with question, correct_answer, distractor1-3, support
    @param drop_openstax_like whether to skip passages with OpenStax page markers (the default:
        the project excludes OpenStax, docs/design/decisions.md)
    @return the candidates and the skip counts
    """
    prepared = PreparedRows(candidates=[])
    first_row_of_passage: dict[str, int] = {}
    seen_questions: set[tuple[str, str]] = set()
    for row_index, row in enumerate(rows):
        prepared.total_rows += 1
        passage = collapse_whitespace(row.get("support") or "")
        if not passage:
            prepared.skipped["empty_support"] += 1
            continue
        if drop_openstax_like and _OPENSTAX_MARKER.search(passage):
            prepared.skipped["openstax_like"] += 1
            continue
        stem = collapse_whitespace(row["question"])
        answer = collapse_whitespace(row["correct_answer"])
        distractors = [collapse_whitespace(row[f"distractor{i}"]) for i in (1, 2, 3)]
        try:
            GeneratedMCQ(bloom=Bloom.REMEMBER, difficulty=Difficulty.EASY, evidence=passage,
                         stem=stem, correct_answer=answer, distractors=distractors, rationale="-")
        except ValidationError:
            prepared.skipped["invalid_item"] += 1
            continue
        if any(_BANNED_OPTION.search(o) for o in [answer, *distractors]):
            prepared.skipped["banned_option"] += 1
            continue
        question_key = (normalize_option(stem), normalize_option(answer))
        if question_key in seen_questions:
            prepared.skipped["duplicate_question"] += 1
            continue
        evidence = find_evidence(passage, answer, stem)
        if evidence is None:
            prepared.skipped["no_evidence"] += 1
            continue
        if len(evidence.text) > MAX_EVIDENCE_CHARS:
            prepared.skipped["evidence_too_long"] += 1
            continue
        seen_questions.add(question_key)
        first_row = first_row_of_passage.setdefault(passage, row_index)
        prepared.evidence_methods[evidence.method] += 1
        prepared.candidates.append(Candidate(
            row_index=row_index, passage_id=f"sciq-train-{first_row}", passage=passage,
            stem=stem, correct_answer=answer, distractors=distractors, evidence=evidence,
        ))
    return prepared


def select_subset(candidates: list[Candidate], max_items: int, seed: int) -> list[Candidate]:
    """
    Picks a seeded random subset, in random order so --limit takes a random sample of it.

    Each row's place in the order comes from a hash of the seed and its row index alone, so
    changing a filter only adds or removes the rows it affects: the rest of the subset, and
    the LLM labels cached for it, stay the same.

    @param candidates all usable items
    @param max_items how many to keep
    @param seed random seed; the same seed always picks the same items
    @return at most max_items candidates, in seeded random order
    """
    def order(candidate: Candidate) -> str:
        return hashlib.sha256(f"{seed}:{candidate.row_index}".encode()).hexdigest()

    return sorted(candidates, key=order)[:max_items]


def to_item(candidate: Candidate, bloom: Bloom, difficulty: Difficulty, seed: int) -> GeneratedMCQ:
    """
    Builds the final GeneratedMCQ, with a rationale seeded by the row so it never depends on
    processing order.

    @param candidate the item
    @param bloom its Bloom's level
    @param difficulty its difficulty
    @param seed the build seed
    @return the validated item
    @throws pydantic.ValidationError if the item breaks the output contract
    """
    rng = random.Random(f"{seed}:{candidate.row_index}")
    return GeneratedMCQ(
        bloom=bloom,
        difficulty=difficulty,
        evidence=candidate.evidence.text,
        stem=candidate.stem,
        correct_answer=candidate.correct_answer,
        distractors=candidate.distractors,
        rationale=build_rationale(candidate.evidence.text, candidate.correct_answer, rng),
    )


def to_records(labelled: list[tuple[Candidate, GeneratedMCQ]]) -> list[dict[str, Any]]:
    """
    Groups items into source item records, one per passage, ordered by passage id.

    @param labelled each candidate with its finished item
    @return records in the docs/design/design.md "Training data" format
    """
    records: dict[str, dict[str, Any]] = {}
    for candidate, item in sorted(labelled, key=lambda pair: pair[0].row_index):
        record = records.setdefault(candidate.passage_id, {
            "source": SOURCE_NAME, "passage_id": candidate.passage_id, "lang": "en",
            "title": None, "heading": None, "passage": candidate.passage, "items": [],
            "license": SCIQ_LICENSE,
        })
        record["items"].append(item.model_dump(mode="json"))
    return sorted(records.values(), key=lambda r: int(r["passage_id"].rsplit("-", 1)[1]))


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """
    Writes records as JSON lines, replacing the file only once the whole write succeeded.

    @param path the output file
    @param records JSON-serializable records
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_sciq_rows(parquet: Path | None = None, revision: str = SCIQ_REVISION) -> list[dict[str, str]]:
    """
    Reads the SciQ train split, downloading it from Hugging Face unless a local file is given.

    @param parquet a local copy of the train parquet file, or None to download
    @param revision the dataset commit to download
    @return the rows in split order
    @throws huggingface_hub.errors.HfHubHTTPError if the download fails
    """
    import pyarrow.parquet as pq

    if parquet is None:
        from huggingface_hub import hf_hub_download

        parquet = Path(hf_hub_download(SCIQ_REPO, SCIQ_TRAIN_FILE, repo_type="dataset",
                                       revision=revision))
    return pq.read_table(parquet).to_pylist()


def distribution(values: Iterable[str]) -> dict[str, int]:
    """
    @param values label values
    @return a count per value, most common first
    """
    return dict(Counter(values).most_common())


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """
    Measures agreement between two labellers beyond chance.

    @param a labels from the first labeller
    @param b labels from the second, aligned with a
    @return Cohen's kappa, or None if it is undefined (no items, or chance agreement is 1)
    """
    if not a or len(a) != len(b):
        return None
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[k] * count_b[k] for k in count_a) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def rationale_phrase_share(rationales: list[str], n: int = 4) -> tuple[str, float]:
    """
    Finds the word n-gram that appears in the most rationales.

    @param rationales the rationales
    @param n the n-gram length
    @return the most widespread n-gram and the share of rationales containing it
    """
    counts: Counter = Counter()
    for text in rationales:
        tokens = text.lower().split()
        counts.update({" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)})
    if not counts:
        return "", 0.0
    phrase, count = counts.most_common(1)[0]
    return phrase, count / len(rationales)


def key_length_rates(items: list[GeneratedMCQ]) -> dict[str, float]:
    """
    Measures the length cue: how often the key is the longest or the shortest option.

    @param items the items
    @return shares of items whose key is strictly longest and strictly shortest (1/4 each = no cue)
    """
    if not items:
        return {"key_longest": 0.0, "key_shortest": 0.0}
    longest = sum(len(i.correct_answer) > max(len(d) for d in i.distractors) for i in items)
    shortest = sum(len(i.correct_answer) < min(len(d) for d in i.distractors) for i in items)
    return {"key_longest": longest / len(items), "key_shortest": shortest / len(items)}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed options
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", choices=["llm", "heuristic"], default="heuristic",
                        help="how Bloom's level and difficulty are assigned")
    parser.add_argument("--max-items", type=int, default=DEFAULT_MAX_ITEMS,
                        help="size of the seeded random subset to keep")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None,
                        help="label only the first N items of the subset (a live check); "
                             "output then goes under runs/build_sciq/ unless --out is given")
    parser.add_argument("--out", type=Path, default=None, help="output JSONL path")
    parser.add_argument("--stats", type=Path, default=None, help="stats JSON path")
    parser.add_argument("--parquet", type=Path, default=None,
                        help="local SciQ train parquet instead of downloading")
    parser.add_argument("--revision", default=SCIQ_REVISION, help="dataset commit to download")
    parser.add_argument("--model", default=LABEL_MODEL, help="verifier model for --label llm")
    parser.add_argument("--cache", type=Path, default=LABEL_CACHE_PATH, help="LLM label cache")
    parser.add_argument("--keep-openstax-like", action="store_true",
                        help="keep passages that carry OpenStax page markers (dropped by default)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Runs the build from the command line.

    @param argv command-line arguments, or None for sys.argv
    @return the process exit code
    """
    args = parse_args(argv)
    suffix = f"_limit{args.limit}" if args.limit is not None else ""
    out_path = args.out or (RUNS_DIR / f"sciq_{args.label}{suffix}.jsonl" if args.limit is not None
                            else OUTPUT_PATH)
    # The full build's stats sit next to its items, where training/build_sft.py reads its skip counts.
    stats_path = args.stats or (RUNS_DIR / f"stats_{args.label}{suffix}.json" if args.limit is not None
                                else OUTPUT_PATH.with_suffix(".stats.json"))

    started = time.perf_counter()
    rows = load_sciq_rows(args.parquet, args.revision)
    prepared = prepare_candidates(rows, drop_openstax_like=not args.keep_openstax_like)
    selected = select_subset(prepared.candidates, args.max_items, args.seed)
    if args.limit is not None:
        selected = selected[: args.limit]
    prepare_s = time.perf_counter() - started
    print(f"{prepared.total_rows} rows -> {len(prepared.candidates)} usable -> "
          f"{len(selected)} selected ({prepare_s:.1f} s)", file=sys.stderr)

    labeller = None
    if args.label == "llm":
        labeller = LLMLabeler(make_client(args.model, "ollama", DEFAULT_OLLAMA_URL,
                                          num_ctx=LABEL_NUM_CTX, keep_alive=LABEL_KEEP_ALIVE),
                              LabelCache(args.cache))

    labelled: list[tuple[Candidate, GeneratedMCQ]] = []
    heuristic_pairs: list[tuple[tuple[str, str], tuple[str, str]]] = []
    label_errors: Counter = Counter()
    call_seconds: list[float] = []
    cached_seconds: list[float] = []
    label_started = time.perf_counter()
    for done, candidate in enumerate(selected, 1):
        rule_bloom, rule_difficulty = heuristic_labels(candidate)
        if labeller is None:
            bloom, difficulty = rule_bloom, rule_difficulty
        else:
            outcome = labeller.label(candidate)
            if outcome.error:
                label_errors[outcome.error.split(":", 1)[0]] += 1
                continue
            (cached_seconds if outcome.cached else call_seconds).append(outcome.seconds)
            bloom, difficulty = outcome.bloom, outcome.difficulty
            heuristic_pairs.append(((bloom.value, difficulty.value),
                                    (rule_bloom.value, rule_difficulty.value)))
            if done % 25 == 0 or done == len(selected):
                print(f"  labelled {done}/{len(selected)}", file=sys.stderr)
        labelled.append((candidate, to_item(candidate, bloom, difficulty, args.seed)))
    label_s = time.perf_counter() - label_started

    records = to_records(labelled)
    write_jsonl(out_path, records)

    items = [item for _, item in labelled]
    phrase, phrase_share = rationale_phrase_share([i.rationale for i in items])
    stats: dict[str, Any] = {
        "label": args.label,
        "dataset": {"repo": SCIQ_REPO, "revision": args.revision, "split": "train",
                    "license": SCIQ_LICENSE},
        "rows": prepared.total_rows,
        "usable": len(prepared.candidates),
        "skipped": dict(prepared.skipped.most_common()),
        "evidence_methods": dict(prepared.evidence_methods.most_common()),
        "openstax_marked_usable": sum(bool(_OPENSTAX_MARKER.search(c.passage))
                                      for c in prepared.candidates),
        "rationale_max_words": max((len(i.rationale.split()) for i in items), default=0),
        "selected": len(selected),
        "label_errors": dict(label_errors),
        "kept_items": len(items),
        "records": len(records),
        "bloom": distribution(i.bloom.value for i in items),
        "difficulty": distribution(i.difficulty.value for i in items),
        "length_cue": key_length_rates(items),
        "top_rationale_4gram": {"phrase": phrase, "share": round(phrase_share, 3)},
        "seconds": {"prepare": round(prepare_s, 2), "label": round(label_s, 2)},
        "output": str(out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path),
    }
    if labeller is not None:
        llm_labels = [pair[0] for pair in heuristic_pairs]
        rule_labels = [pair[1] for pair in heuristic_pairs]
        per_call = _mean(call_seconds)
        per_warm_call = _mean(call_seconds[1:] or call_seconds)
        per_cached = _mean(cached_seconds)
        per_item_for_projection = per_warm_call or per_cached
        stats["llm"] = {
            "model": labeller.client.model,
            "prompt_version": LABEL_PROMPT_VERSION,
            "calls": len(call_seconds),
            "cache_hits": len(cached_seconds),
            "seconds_per_item": _round(per_call),
            "seconds_per_item_warm": _round(per_warm_call),
            "first_call_seconds": round(call_seconds[0], 3) if call_seconds else None,
            "cached_items_seconds_per_item_when_labelled": _round(per_cached),
            "projected_minutes_for_max_items": (
                round(per_item_for_projection * args.max_items / 60, 1)
                if per_item_for_projection else None),
            "heuristic_on_same_items": {
                "bloom": distribution(b for b, _ in rule_labels),
                "difficulty": distribution(d for _, d in rule_labels),
            },
            "agreement_with_heuristic": {
                "bloom": round(sum(a[0] == b[0] for a, b in heuristic_pairs) / len(heuristic_pairs), 3)
                if heuristic_pairs else None,
                "difficulty": round(sum(a[1] == b[1] for a, b in heuristic_pairs) / len(heuristic_pairs), 3)
                if heuristic_pairs else None,
                "bloom_kappa": _round(cohen_kappa([a[0] for a in llm_labels], [b[0] for b in rule_labels])),
                "difficulty_kappa": _round(cohen_kappa([a[1] for a in llm_labels], [b[1] for b in rule_labels])),
                "bloom_pairs_llm_vs_rule": distribution(f"{a[0]}/{b[0]}" for a, b in heuristic_pairs),
                "difficulty_pairs_llm_vs_rule": distribution(f"{a[1]}/{b[1]}" for a, b in heuristic_pairs),
            },
        }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def _mean(values: list[float]) -> float | None:
    """
    @param values numbers
    @return their mean, or None if there are none
    """
    return sum(values) / len(values) if values else None


def _round(value: float | None) -> float | None:
    """
    @param value a number or None
    @return the number rounded to 3 places, or None
    """
    return None if value is None else round(value, 3)


if __name__ == "__main__":
    sys.exit(main())
