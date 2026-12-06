"""
Automatic checks on generated items, and the feedback that drives one repair round.

Each item gets a list of CheckResults. A failed "reject" check removes the item (or sends it to
repair); a failed "warn" check is a badge and a metric. The checks, cheapest first, with what each
one means per question type (qgen.schema.QuestionType):

| check           | severity | single (2-6 options)              | multi (select all, 3-6)            | true_false                          |
|-----------------|----------|-----------------------------------|------------------------------------|-------------------------------------|
| evidence        | reject   | evidence fuzzy-matched in the chunk (qgen.ground), every type                                                |
| evidence_length | warn     | the cited sentences are very long, every type                                                                |
| language        | reject   | share of Thai letters; letters from other scripts (true/false: statement and rationale)                      |
| banned_option   | reject   | "all/none of the above", "both A and B", Thai forms; repeats      | as single              | options not the fixed True/False pair; a question, not a statement |
| length_cue      | reject   | the key is clearly longer or shorter than every distractor | every key longer (shorter) than every wrong option | no options to compare: passes |
| stem_echo       | reject   | only the key repeats the stem's content words | only keys repeat them         | the statement copies the evidence   |
| form            | reject (warn on the last attempt) | the stem's question word is not the planned form (qgen.forms) | skipped | skipped |
| answerable      | reject   | the verifier picks the key        | the verifier confirms every key    | the verifier's verdict is the key   |
| single_answer   | reject   | the key is the only option judged right | no wrong option judged right | the excerpt decides it one way    |
| needs_lesson    | warn     | closed-book call confidently picks the key | confidently picks exactly the keys | confidently judges it right |
| standalone      | reject   | the same closed-book call: the question needs the slide to make sense, or asks about an example's incidental detail (every type) |
| duplicate       | reject   | cosine of stem + key and of keys vs earlier items; same stem; true/false statements by one cosine, across types |

run_checks runs the code checks first, then every verifier call, then every embedding, so Ollama
swaps models as rarely as possible on a shared GPU. Verifier calls go in chunk order and all
with-chunk calls come before all closed-book calls, so consecutive prompts share their prefix
and Ollama has the chance to reuse its prompt cache (the reported prompt-token counts in
evaluation/try_checks.py do not yet show a clear saving).

Where to tune (docs/architecture.md, stage 8): every threshold is an upper-case module constant below, with the
measurement that set it. A wrong verdict from the verifier: VERIFIER_SYSTEM_PROMPT, the verifier
model, VERIFIER_TEMPERATURE. Slow: VERIFIER_MAX_TOKENS and VERIFIER_REASONING_MAX_CHARS (the
reply is most of a call's time), closed_book=False (halves the verifier calls, but drops the
standalone reject check with needs_lesson: qgen.pipeline.CLOSED_BOOK_DEFAULT), the verifier's
num_ctx (keep it fixed: a change makes Ollama reload the model). CheckStats records where the
time went.

Errors: a verifier reply that isn't usable (not JSON, wrong fields, an unknown option label,
cut off) becomes a failed check whose detail starts with "Verifier reply unusable". A server or
transport failure (unreachable, HTTP error, timeout) raises LLMError instead, because it says
nothing about the item, and rejecting every item would only trigger a pointless repair round.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx
from pythainlp.corpus import thai_stopwords
from rapidfuzz import fuzz

from qgen import forms, ground
from qgen.embed import cosine_matrix
from qgen.llm import LLMClient, LLMError, LLMResult, Message
from qgen.schema import (
    DEFAULT_OPTIONS,
    OPTION_LETTERS,
    TRUE_FALSE_OPTIONS,
    MCQItem,
    QuestionType,
)
from qgen.text import LANGUAGES, Chunk, Span, normalize, visible_length, words

REJECT = "reject"
WARN = "warn"

EVIDENCE = "evidence"
EVIDENCE_LENGTH = "evidence_length"
LANGUAGE = "language"
BANNED_OPTION = "banned_option"
LENGTH_CUE = "length_cue"
STEM_ECHO = "stem_echo"
FORM = "form"
ANSWERABLE = "answerable"
SINGLE_ANSWER = "single_answer"
NEEDS_LESSON = "needs_lesson"
STANDALONE = "standalone"
USES_SCENARIO = "uses_scenario"
SCENARIO_LEAK = "scenario_leak"
DUPLICATE = "duplicate"

CHECK_NAMES = (
    EVIDENCE,
    EVIDENCE_LENGTH,
    LANGUAGE,
    BANNED_OPTION,
    LENGTH_CUE,
    STEM_ECHO,
    ANSWERABLE,
    SINGLE_ANSWER,
    NEEDS_LESSON,
    DUPLICATE,
)
"""
The check names the web app's inspector has tuning hints for (qgen_api.inspector.WHERE_TO_TUNE, whose
test asserts it covers this tuple). STANDALONE and FORM are not in it yet: they join once the app
adds their hints. CHECK_ORDER has every check.
"""

CHECK_ORDER = (
    EVIDENCE,
    EVIDENCE_LENGTH,
    LANGUAGE,
    BANNED_OPTION,
    LENGTH_CUE,
    STEM_ECHO,
    FORM,
    ANSWERABLE,
    SINGLE_ANSWER,
    NEEDS_LESSON,
    STANDALONE,
    USES_SCENARIO,
    SCENARIO_LEAK,
    DUPLICATE,
)
"""
Every check name, in the order run_checks reports them. USES_SCENARIO and SCENARIO_LEAK run only on
the questions of a scenario set (qgen.scenario_checks); the scenario's own checks have their own
order (qgen.scenario_checks.SCENARIO_CHECK_ORDER).
"""

OPTION_LABELS = OPTION_LETTERS
"""
Labels the verifier sees for the options, in display order (MCQItem.options order); an item with k
options uses the first k (a four-option item: A-D, as before question types existed).
"""

LANGUAGE_MIN_THAI_SHARE = 0.5
"""
Smallest share of Thai letters, among all letters, in a Thai lesson's item.

Checked on the stem alone and on stem + options + rationale with the English technical terms left
out of the options and the rationale (LANGUAGE_TERM_MAX_WORDS). Generated Thai items in runs/ score
0.89 to 1.00; an item written in English scores near 0. Before the terms were left out, a Thai item
whose options were English terms was wrongly rejected, although the prompt allows English technical
terms: "ออร์แกเนลล์ใดสร้าง ATP" with options Mitochondria / Golgi apparatus / Ribosome / Lysosome
and a short Thai rationale scored 0.38, and "DNA ย่อมาจากอะไร" with English expansions 0.12. They
now score 0.91 and 0.86, while the same Thai stem with English-sentence options and rationale
still fails at 0.10.
"""

LANGUAGE_TERM_MAX_WORDS = 3
"""
Longest run of Latin words that counts as an English technical term ("Golgi apparatus", "ATP",
"Deoxyribonucleic acid") and is left out of a Thai item's options and rationale when its language
is measured. Longer English runs (whole English sentences) still count against the item.
"""

LANGUAGE_MAX_THAI_SHARE_EN = 0.05
"""
Largest share of Thai letters in an English lesson's item (stem + options + rationale).

English test lessons score 0.00 to 0.02; a little room is left for a Thai name quoted in Thai
script, as English Wikipedia articles on Thai topics do.
"""

OTHER_SCRIPT_MAX_LETTERS = 0
"""
Most letters allowed from scripts other than Thai, Latin and Greek.

Qwen-based generators sometimes slip Chinese characters into Thai text; one is enough to reject.
Greek is allowed for science symbols (alpha, beta, lambda).
"""

LENGTH_CUE_RATIO = 1.5
"""
How many times longer than the longest distractor (or shorter than the shortest) the key must be,
by visible_length, to count as a length cue. Used together with LENGTH_CUE_MIN_DIFF.
"""

LENGTH_CUE_MIN_DIFF = 10
"""
Smallest visible-length gap, in characters, between the key and the nearest distractor for a
length cue. Keeps one-word options from triggering it ("Golgi apparatus" against "Nucleus" is
2.1x, but only 8 characters longer). About two English words or three Thai words.
"""

STEM_ECHO_MIN_WORD_CHARS = {"th": 2, "en": 3}
"""
Shortest content word, in visible characters, that stem_echo counts, by the word's script.

Thai content words can be two visible characters (หิน, ดิน: the vowel marks don't count);
English words under three letters are almost all function words.
"""

STEM_ECHO_MIN_SHARED = 2
"""
How many stem content words the key must repeat, while no distractor repeats any, to fail. One
shared word failed questions whose key simply named the lesson's subject ("room" in a room-booking
question), so a single word no longer counts as a giveaway.
"""

EN_STOP_WORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before
    being below between both but by can could did do does doing down during each either few for
    from further had has have having he her here hers him his how i if in into is it its itself
    just may me might more most must my neither no nor not of off on once only or other our ours
    out over own same shall she should so some such than that the their theirs them then there
    these they this those through to too under until up upon very was we were what when where
    whether which while who whom whose why will with would yet you your
    """.split()
)
"""English function words that never count as stem content words."""

EXAM_STOP_WORDS = frozenset(
    """
    following best describes describe described statement statements true false correct
    incorrect according lesson passage text excerpt option options answer answers question
    choose select likely main primary example examples called known term terms function role
    type types kind kinds purpose characteristic characteristics
    ข้อ ใด ข้อใด ต่อไปนี้ ข้อความ ตัวเลือก คำตอบ เหตุใด สิ่งใด อันใด ผู้ใด ใดบ้าง อย่างใด
    บทเรียน เนื้อหา เรียกว่า หน้าที่ ทำหน้าที่ ลักษณะ ประเภท ชนิด ตัวอย่าง จึง บ้าง
    """.split()
)
"""Words that frame exam questions in either language; they never count as content words."""

DUPLICATE_THRESHOLD = 0.85
"""
Cosine similarity of stem + key at or above which a later item may be a near-duplicate; the key
must also pass DUPLICATE_KEY_THRESHOLD.

Measured with BGE-M3 in evaluation/try_checks.py, six items on one chunk per language. A reworded
duplicate scored 0.908 (Thai) and 0.869 (English), so the design's 0.92 missed both. Distinct
items scored at most 0.600 in English, but up to 0.909 in Thai (two questions on the same
relationship, opposite conditions): Thai items on one chunk share most of their words, so stem +
key alone cannot separate them. Hence the second condition on the key.
"""

DUPLICATE_KEY_THRESHOLD = 0.85
"""
Cosine similarity of the keys alone that a near-duplicate must also reach.

In the same run, the reworded duplicates' keys scored 0.931 (Thai) and 1.000 (English); among
distinct items the highest key similarity was 0.726 (Thai) and 0.371 (English). Two questions
about the same answer from different angles are therefore not flagged. Set it to 0 to use stem +
key alone.
"""

DUPLICATE_STATEMENT_THRESHOLD = 0.85
"""
Cosine similarity at or above which a true/false statement and an earlier item (another statement,
or the stem + key of a single or multi question) count as the same question, so one item gives the
other away. One condition only: a statement has no short key to compare.

The single-answer rule needs two conditions because distinct Thai items on one chunk reached 0.909
on stem + key; a statement has no key, so this one threshold carries the decision. Only half
calibrated: with BGE-M3 on the kept items of the DeepSeek pilot, the 13 pairs of
distinct items with a statement on one passage (all Thai, statement against statement) scored 0.55
median and 0.69 at most, so 0.85 sits above every distinct pair seen; there were no reworded
duplicates yet to measure the other side. Revisit once a batch has some (its summary counts the
duplicates dropped).
"""

TRUE_FALSE_COPY_MIN_SCORE = 0.9
"""
Fuzzy score (rapidfuzz partial ratio / 100 of the statement inside its evidence, on
qgen.ground.match_key text) at or above which a true/false statement counts as copied from the
evidence, which makes it too easy: the student only has to recognise the sentence (stem_echo).

An exact copy scores 1.0, a copy with one word dropped about 0.95, and a copy with one 5-character
word swapped in a 60-character statement about 0.91, so 0.9 rejects copies with a token edit while
a paraphrase (new word order, other words) scores well under it.
"""

TRUE_FALSE_QUESTION_ENDINGS = ("?", "？", "หรือไม่", "ใช่ไหม", "ไหม", "หรือเปล่า", "มั้ย")
"""How a "statement" that is really a question ends; a true/false item must state a claim."""

VERIFIER_TEMPERATURE = 0.0
"""Sampling temperature for verifier calls; 0 makes verdicts repeatable."""

VERIFIER_SEED = 0
"""Sampling seed for verifier calls."""

VERIFIER_MAX_TOKENS = 512
"""
Cap on tokens the verifier may generate per call. Generation is most of a call's time. With
verify-v1, gemma3:4b used 71 to 75 tokens per reply on average (evaluation/try_checks.py); it
sometimes quotes the Thai excerpt, which costs about 1.8 characters per token. A reply cut off
by the cap is unusable and fails the check, with the cap named in the detail.
"""

VERIFIER_REASONING_MAX_CHARS = 600
"""
maxLength of the reasoning string in the verifier's JSON schema, so replies stay short; room
for a few words on each of the four options (VERIFIER_REASONING_CHARS_PER_OPTION each for more).
"""

VERIFIER_REASONING_CHARS_PER_OPTION = 150
"""Reasoning room per option for items with more than four options (6 options: 900 characters)."""

CONFIDENCE_LEVELS = ("low", "medium", "high")
"""Confidence values the closed-book verifier may give."""

CLOSED_BOOK_CONFIDENT = frozenset({"high"})
"""Closed-book confidence levels that, with the key picked, raise the needs_lesson warning."""

TRUE_FALSE_VERDICTS = ("true", "false", "partly_true", "not_in_excerpt")
"""
What the with-chunk verifier may say of a true/false statement. Only "true" and "false" decide it;
"not_in_excerpt" is how a false statement that is merely unmentioned is caught.
"""

VERIFIER_PROMPT_VERSION = "verify-v3"
"""
Changes whenever a verifier prompt changes. verify-v3 adds the multi and true/false prompts and
option letters past D; the single-answer prompts for four options are verify-v2 word for word.
"""

VERIFIER_SYSTEM_TEMPLATE = (
    "You check multiple-choice exam questions against a lesson excerpt. Judge only by what the "
    "excerpt says, not by outside knowledge. The excerpt and the question may be in Thai or "
    "English. A question can be badly written and have more than one correct option, or none.\n"
    "For the question and its options A to {last}:\n"
    "1. In `reasoning`, check each option against the excerpt in a few English words, e.g. "
    "\"A: false, the excerpt says ...; B: correct ...\". Do not copy long passages.\n"
    "2. In `supported`, give each letter true if the excerpt shows that option is a correct "
    "answer to the question (also when it says the same thing as another option in other "
    "words), and false if the option is false, not in the excerpt, or only partly true.\n"
    "3. In `best_option`, give the letter of the option the excerpt supports best.\n"
    "Reply with JSON only."
)
"""The with-chunk verifier prompt for single-answer items, the last option letter a placeholder."""

VERIFIER_SYSTEM_PROMPT = VERIFIER_SYSTEM_TEMPLATE.format(last="D")
"""
System prompt for the with-chunk verifier call (answerable and single_answer) on a four-option
single-answer item.

verify-v2 asks for a true/false verdict per option. verify-v1 asked for a list of correct
options; in evaluation/try_checks.py gemma3:4b then named a single option for both planted
two-correct items (missing the Thai one), so single_answer depended on luck.
"""

MULTI_VERIFIER_TEMPLATE = (
    "You check \"select all that apply\" exam questions against a lesson excerpt. Judge only by "
    "what the excerpt says, not by outside knowledge. The excerpt and the question may be in Thai "
    "or English. Each option is either a right answer to the question or a wrong one.\n"
    "For the question and its options A to {last}:\n"
    "1. In `reasoning`, check each option against the excerpt in a few English words, e.g. "
    "\"A: right, the excerpt says ...; B: wrong ...\". Do not copy long passages.\n"
    "2. In `supported`, give each letter true if the excerpt shows that option is a right "
    "answer to the question, and false if the option is wrong, not in the excerpt, or only "
    "partly true.\n"
    "Reply with JSON only."
)
"""System prompt for the with-chunk verifier call on a "select all that apply" item."""

TRUE_FALSE_VERIFIER_PROMPT = (
    "You check true/false exam statements against a lesson excerpt. Judge only by what the "
    "excerpt says, not by outside knowledge. The excerpt and the statement may be in Thai or "
    "English.\n"
    "1. In `reasoning`, say in one or two short English sentences what the excerpt says about "
    "the statement. Do not copy long passages.\n"
    "2. In `verdict`, give \"true\" if the excerpt states it or it follows directly from the "
    "excerpt, \"false\" if the excerpt clearly contradicts it, \"partly_true\" if part of it is "
    "true and part false or it can be read both ways, and \"not_in_excerpt\" if the excerpt "
    "neither states nor contradicts it.\n"
    "Reply with JSON only."
)
"""System prompt for the with-chunk verifier call on a true/false statement."""

STANDALONE_VERIFIER_STEPS = (
    "4. In `context_reason`, say in a few English words whether a student who studied the lesson, "
    "but does not have its page in front of them, can understand the {question}, and whether it "
    "tests something the lesson teaches or an incidental detail of one of its examples.\n"
    "5. In `self_contained`, give false if the {question} only makes sense with the lesson's page "
    "open: it mentions \"the example\", \"this scenario\", \"the suggested convention\", \"the "
    "above\", \"the table\", or a step, path or option name without saying what it belongs to, or "
    "it assumes a scenario it never states. Otherwise give true.\n"
    "6. In `example_trivia`, give true if the {question} is about an incidental detail of an "
    "example, case study or sample scenario (which room was booked, what time, which colour was "
    "picked, the wording of a sample task) instead of a concept the lesson teaches. Otherwise "
    "give false.\n"
)
"""
The stand-alone judgement every closed-book prompt ends with ({question}: "question" or
"statement"). This call sees the question without the excerpt, so it is where a question that
leans on the slide shows (the with-chunk call reads the excerpt and misses it).
"""

CLOSED_BOOK_SYSTEM_PROMPT = (
    "Answer a multiple-choice exam question from your own general knowledge; there is no lesson "
    "to read. The question may be in Thai or English.\n"
    "1. In `reasoning`, explain in at most two short English sentences why you chose your answer.\n"
    "2. In `best_option`, give the letter of the option you think is correct.\n"
    "3. In `confidence`, say \"high\" only if you are sure without any lesson, \"medium\" if you "
    "think so but are not sure, and \"low\" if you are guessing.\n"
    + STANDALONE_VERIFIER_STEPS.format(question="question")
    + "Reply with JSON only."
)
"""System prompt for the closed-book verifier call (needs_lesson, standalone) on a single-answer item."""

MULTI_CLOSED_BOOK_PROMPT = (
    "Answer a \"select all that apply\" exam question from your own general knowledge; there is "
    "no lesson to read. The question may be in Thai or English.\n"
    "1. In `reasoning`, explain in at most two short English sentences why you chose your "
    "answers.\n"
    "2. In `supported`, give each letter true if you think that option is a right answer.\n"
    "3. In `confidence`, say \"high\" only if you are sure without any lesson, \"medium\" if you "
    "think so but are not sure, and \"low\" if you are guessing.\n"
    + STANDALONE_VERIFIER_STEPS.format(question="question")
    + "Reply with JSON only."
)
"""System prompt for the closed-book verifier call on a "select all that apply" item."""

TRUE_FALSE_CLOSED_BOOK_PROMPT = (
    "Judge a true/false exam statement from your own general knowledge; there is no lesson to "
    "read. The statement may be in Thai or English.\n"
    "1. In `reasoning`, explain in at most two short English sentences why you judge it so.\n"
    "2. In `verdict`, give \"true\" or \"false\".\n"
    "3. In `confidence`, say \"high\" only if you are sure without any lesson, \"medium\" if you "
    "think so but are not sure, and \"low\" if you are guessing.\n"
    + STANDALONE_VERIFIER_STEPS.format(question="statement")
    + "Reply with JSON only."
)
"""System prompt for the closed-book verifier call on a true/false statement."""

CONTEXT_REASON_MAX_CHARS = 300
"""maxLength of context_reason in the closed-book schema: a few words, the reasoning comes first."""

LANGUAGE_NAMES = {"th": "Thai", "en": "English"}
"""How the verifier prompt names each lesson language."""

BANNED_OPTION_EXAMPLES = {
    "th": '"ถูกทุกข้อ", "ไม่มีข้อใดถูก" or "ถูกทั้ง ก และ ข"',
    "en": '"All of the above", "None of the above" or "Both A and B"',
}
"""Examples quoted in repair feedback for a banned option, per lesson language."""

LANGUAGE_RULES = {
    "th": "in Thai (English technical terms are fine)",
    "en": "in English only",
}
"""How repair feedback states the language rule, per lesson language."""

REPAIR_INSTRUCTIONS = {
    EVIDENCE: "Copy the evidence word for word from one sentence of the excerpt, then ask about "
    "that sentence.",
    LANGUAGE: "Write the stem, all {n_options} options and the rationale {language_rule}.",
    BANNED_OPTION: "Replace that option with a different plausible wrong answer; every option "
    "must be an answer to the question, never a question or a question word; move words that "
    "every option repeats into the stem; never repeat another option, and never use options "
    "such as {banned_examples}.",
    LENGTH_CUE: "Rewrite the options so that all {n_options} have about the same length and form.",
    STEM_ECHO: "Reword the correct answer so it doesn't repeat the question's words, or use those "
    "words in the distractors too.",
    ANSWERABLE: "Make sure the correct answer is the option the excerpt supports, and that the "
    "question can be answered from the excerpt alone.",
    SINGLE_ANSWER: "Change the distractors so each one is clearly wrong according to the excerpt.",
    STANDALONE: "State the scenario in the question, or ask about the concept the example "
    "illustrates; never refer to \"the example\", \"this scenario\", a convention, a table or a "
    "step that the question does not describe.",
    USES_SCENARIO: "Ask about the scenario's own people, things or events, so that it can't be "
    "answered without reading the scenario; don't retell the scenario's details in the question.",
    SCENARIO_LEAK: "Ask for something the student must work out by applying the lesson to the "
    "scenario, not a fact the scenario already states.",
    DUPLICATE: "Ask about a different fact from the excerpt.",
}
"""
One instruction per reject check for a single-answer item, appended to the check's detail in
repair_feedback. This is the "repair prompt" tuning knob; {language_rule}, {banned_examples} and
{n_options} (the option count in words, "four") are filled per item.
"""

MULTI_REPAIR_INSTRUCTIONS = {
    **REPAIR_INSTRUCTIONS,
    FORM: "This is a select-all question: ask for every option that applies, never for one or "
    "the best answer, and keep at least one right and one wrong option.",
    LENGTH_CUE: "Rewrite the options so that the right and the wrong ones have about the same "
    "length and form.",
    STEM_ECHO: "Reword the right answers so they don't repeat the question's words, or use those "
    "words in the wrong options too.",
    ANSWERABLE: "Make sure every option in correct_answers is right according to the excerpt, and "
    "that the question can be answered from the excerpt alone.",
    SINGLE_ANSWER: "Make each wrong option clearly wrong according to the excerpt, or move it into "
    "correct_answers if the excerpt shows it is right.",
}
"""The repair instructions of a "select all that apply" item, where they differ from single."""

TRUE_FALSE_REPAIR_INSTRUCTIONS = {
    **REPAIR_INSTRUCTIONS,
    EVIDENCE: "Copy the evidence word for word from one sentence of the excerpt, then make the "
    "statement about that sentence.",
    LANGUAGE: "Write the statement and the rationale {language_rule}.",
    BANNED_OPTION: "Write the statement as one plain sentence that states a claim, not a "
    "question; the options are always {true_false}.",
    STEM_ECHO: "Say the statement in your own words instead of copying the excerpt's sentence.",
    ANSWERABLE: "Make the statement match is_true: a true statement says what the excerpt says, "
    "and a false one is clearly contradicted by the excerpt, not just unmentioned.",
    SINGLE_ANSWER: "Make the statement one clear claim that the excerpt decides: entirely true or "
    "entirely false.",
    STANDALONE: "State the scenario in the statement, or state a fact about the concept the "
    "example illustrates; never refer to \"the example\", \"this scenario\", a convention, a "
    "table or a step that the statement does not describe.",
    DUPLICATE: "State a different fact from the excerpt.",
}
"""The repair instructions of a true/false item, where they differ from single."""

_THAI_LETTER = re.compile("[\u0e01-\u0e5b]")
_LATIN_OR_GREEK_LETTER = re.compile(
    "[A-Za-z\u00aa\u00b5\u00ba\u00c0-\u02ff\u0370-\u03ff\u1d00-\u1dbf\u1e00-\u1fff"
    "\u2070-\u209f\u2100-\u214f\u2c60-\u2c7f\ua720-\ua7ff]"
)
_LATIN_TOKEN = re.compile("[a-z0-9'\u2019-]+")
_LATIN_RUN = re.compile(r"[A-Za-z][\w'\u2019().,/+-]*(?:[ \t]+[A-Za-z0-9][\w'\u2019().,/+-]*)*")

_EN_BANNED_SEARCH = [
    re.compile(
        r"\b(?:all|none|both|neither|any|each)\s+(?:of\s+)?(?:the\s+)?"
        r"(?:above|aforementioned|preceding|foregoing)\b"
    ),
    re.compile(
        r"\b(?:all|none|both|neither)\s+(?:of\s+)?(?:the\s+)?(?:other\s+)?"
        r"(?:options|choices|answers|statements|responses)\b"
    ),
]
_EN_LABEL = r"\(?[a-d]\)?"
_EN_BANNED_FULL = [
    re.compile(r"(?:all|none|both|neither)\s+of\s+(?:these|them|those)(?:\s+\w+){0,2}"),
    re.compile(r"(?:all|none|both|neither)\s+(?:are|is)\s+(?:correct|true|right|false|wrong)"),
    re.compile(
        rf"(?:both\s+|only\s+|either\s+|neither\s+)?(?:(?:options?|choices?|answers?)\s+)?"
        rf"{_EN_LABEL}(?:\s*,\s*{_EN_LABEL})*\s*,?\s*(?:and|or|nor|&)\s*{_EN_LABEL}"
        r"(?:\s+(?:only|(?:are|is)\s+(?:correct|true|right)))?"
    ),
]
_TH_BANNED_COMPACT = re.compile(
    "ถูกทุกข้อ|ผิดทุกข้อ|ถูกต้องทุกข้อ|ถูกทั้งหมด|ผิดทั้งหมด|ถูกต้องทั้งหมด"
    "|ทุกข้อ(?:ที่กล่าวมา|ข้างต้น)|ทั้งหมด(?:ที่กล่าวมา|ข้างต้น)"
    "|ไม่มีข้อ(?:ใด|ไหน)?(?:ที่)?(?:กล่าว)?(?:ถูก|ผิด)|ไม่มีคำตอบ(?:ใด)?(?:ที่)?ถูก"
    "|ไม่มีข้อใด(?:ข้างต้น|ที่กล่าวมา)"
)
# A Thai option label (ก ข ค ง, a b c d, or ข้อ 1-4) standing alone, not inside a word.
_TH_LABEL = (
    r"(?:ข้อ\s*(?:[กขคงa-d]|[1-4])|(?<![\u0e00-\u0e7fa-z])[กขคงa-d])"
    r"(?![\u0e00-\u0e7fa-z0-9])"
)
# The whole option must be the label list, as in the English rules: "วิตามิน A และ D" or
# "หมู่เลือด A และ B" name real things and stay allowed; "ถูกทั้ง ก และ ข" does not.
_TH_BANNED_LABELS = re.compile(
    r"(?:(?:ถูก(?:ต้อง)?|ผิด)\s*)?(?:(?:ทั้ง|เฉพาะ)\s*)?(?:(?:ตัวเลือก|คำตอบ)\s*)?"
    rf"(?:{_TH_LABEL}(?:\s*,\s*{_TH_LABEL})*\s*(?:และ|หรือ|กับ)\s*{_TH_LABEL}"
    # "ข้อ 1 และ 2": after a numbered label, the next numbers need no ข้อ of their own.
    r"|ข้อ\s*[1-4](?:\s*,\s*(?:ข้อ\s*)?[1-4])*\s*(?:และ|หรือ|กับ)\s*(?:ข้อ\s*)?[1-4](?![0-9]))"
    r"(?:\s*(?:ถูก(?:ต้อง)?|ผิด|เท่านั้น)(?:ทั้ง(?:สอง|สาม|หมด)(?:\s*ข้อ)?)?)?"
)


@dataclass
class CheckResult:
    """
    The outcome of one check on one item.

    @param name which check: one of CHECK_ORDER
    @param passed true if the item passed this check
    @param severity "reject" (a failure removes or repairs the item) or "warn" (a badge only)
    @param detail what was measured, in one or two sentences; for a failure, it is written so it
        can go straight into repair feedback
    @param score the measured number, where there is one: evidence match 0-1, Thai or English
        share 0-1, length ratio, echoed word count, cosine similarity, option count
    """

    name: str
    passed: bool
    severity: str
    detail: str = ""
    score: float | None = None


@dataclass
class ItemReport:
    """
    Every check result for one item.

    @param item the checked item
    @param chunk_index position of the item's chunk in the chunk list given to run_checks
    @param checks the results, in CHECK_ORDER order (checks that didn't run are absent)
    @param evidence_span absolute offsets in the lesson text of the cited sentence(s), or None if
        the evidence wasn't found
    """

    item: MCQItem
    chunk_index: int
    checks: list[CheckResult]
    evidence_span: Span | None

    @property
    def passed(self) -> bool:
        """
        @return true if no "reject" check failed
        """
        return not self.failures

    @property
    def failures(self) -> list[CheckResult]:
        """
        @return the failed "reject" checks
        """
        return [c for c in self.checks if not c.passed and c.severity == REJECT]

    @property
    def warnings(self) -> list[CheckResult]:
        """
        @return the failed "warn" checks
        """
        return [c for c in self.checks if not c.passed and c.severity == WARN]

    def check(self, name: str) -> CheckResult | None:
        """
        @param name a check name
        @return that check's result, or None if it didn't run
        """
        return next((c for c in self.checks if c.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        """
        @return a JSON-ready dict with the item, the results, the span and the pass flag
        """
        span = self.evidence_span
        return {
            "item": self.item.model_dump(mode="json"),
            "chunk_index": self.chunk_index,
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
            "evidence_span": None if span is None else {"start": span.start, "end": span.end},
        }


@dataclass
class CheckStats:
    """
    Where run_checks spent its time, for the stage trace and the speed table.

    @param seconds wall seconds per phase: "evidence", "surface", "verify", "closed_book",
        "duplicate"
    @param verifier_calls chat calls sent to the verifier
    @param verifier_prompt_tokens prompt tokens the server evaluated for those calls (Ollama
        leaves out a prefix it reused from its prompt cache)
    @param verifier_completion_tokens generated tokens the server reported
    @param verifier_wall_s seconds spent waiting for verifier replies
    @param verifier_server_s of those, seconds the server reports for its own work (load, prompt
        and generation); the rest is queueing behind other requests and HTTP overhead
    @param verifier_load_s of the server time, seconds spent loading the model
    @param verifier_generate_s of the server time, seconds spent generating the replies
    @param unusable_replies verifier replies that couldn't be parsed
    @param embedded_texts texts sent to the embedder (cache hits included)
    """

    seconds: dict[str, float] = field(default_factory=dict)
    verifier_calls: int = 0
    verifier_prompt_tokens: int = 0
    verifier_completion_tokens: int = 0
    verifier_wall_s: float = 0.0
    verifier_server_s: float = 0.0
    verifier_load_s: float = 0.0
    verifier_generate_s: float = 0.0
    unusable_replies: int = 0
    embedded_texts: int = 0

    def add_seconds(self, phase: str, seconds: float) -> None:
        """
        @param phase the phase name
        @param seconds seconds to add to it
        """
        self.seconds[phase] = self.seconds.get(phase, 0.0) + seconds

    def add_call(self, result: LLMResult | None, unusable: bool) -> None:
        """
        @param result the verifier's reply, with its token counts and timings
        @param unusable true if the reply couldn't be parsed
        """
        self.verifier_calls += 1
        self.unusable_replies += int(unusable)
        if result is not None:
            self.verifier_prompt_tokens += result.prompt_tokens or 0
            self.verifier_completion_tokens += result.completion_tokens or 0
            self.verifier_wall_s += result.wall_s
            self.verifier_server_s += result.timings.get("total_s", 0.0)
            self.verifier_load_s += result.timings.get("load_s", 0.0)
            self.verifier_generate_s += result.timings.get("generate_s", 0.0)


@dataclass(frozen=True)
class Verdict:
    """
    A parsed verifier reply.

    @param reasoning the verifier's short explanation
    @param best index (display order) of the option it picked; None for multi and true/false
           replies, which pick no single best option
    @param correct indexes of every option it judged correct, always including best (empty for a
           true/false reply)
    @param confidence "low", "medium" or "high" for a closed-book reply; None otherwise
    @param truth for a true/false reply, one of TRUE_FALSE_VERDICTS ("true" or "false" closed-book)
    @param self_contained closed-book: whether the question makes sense without the lesson's page;
           None when the reply has no such field (a verifier that ignores the schema)
    @param example_trivia closed-book: whether it asks about an incidental detail of an example
    @param context_reason closed-book: the checker's few words on both
    """

    reasoning: str
    best: int | None
    correct: frozenset[int]
    confidence: str | None = None
    truth: str | None = None
    self_contained: bool | None = None
    example_trivia: bool | None = None
    context_reason: str = ""


# ---------------------------------------------------------------------------------------------
# Evidence


def check_evidence(item: MCQItem, chunk: Chunk, lang: str) -> tuple[CheckResult, Span | None]:
    """
    Checks that the item's evidence is copied from its chunk, and cites its lesson sentence(s).

    @param item the item
    @param chunk the chunk the item was generated from
    @param lang "th" or "en"
    @return the evidence result, and the cited span (absolute lesson offsets) if it was found
    @throws ValueError if lang is not "th" or "en"
    """
    require_language(lang)
    match = ground.locate_evidence(item.evidence, chunk, lang)
    return _evidence_result(match), (match.span if match and match.found else None)


def check_evidence_length(match: ground.EvidenceMatch | None) -> CheckResult:
    """
    Warns when the evidence cites more text than one focused question needs.

    @param match the grounding of the item's evidence, from ground.locate_evidence
    @return the evidence_length warning; it passes when the evidence wasn't found at all, since
        the evidence check already fails then
    """
    if match is None or not match.found:
        return CheckResult(EVIDENCE_LENGTH, True, WARN, "No located evidence to measure")
    length = match.span.end - match.span.start
    detail = f"The evidence cites {length} characters in {match.n_sentences} sentence(s)"
    if match.is_long:
        detail += f", over the limit of {ground.EVIDENCE_MAX_CHARS}"
    return CheckResult(EVIDENCE_LENGTH, not match.is_long, WARN, detail, float(length))


def _evidence_result(match: ground.EvidenceMatch | None) -> CheckResult:
    """
    @param match the grounding of the item's evidence, or None if nothing could be matched
    @return the evidence check result
    """
    if match is None:
        return CheckResult(EVIDENCE, False, REJECT, "The evidence has no letters or digits", 0.0)
    if match.evidence_chars < ground.EVIDENCE_MIN_CHARS:
        return CheckResult(
            EVIDENCE,
            False,
            REJECT,
            f"The evidence is too short to locate ({match.evidence_chars} letters, "
            f"at least {ground.EVIDENCE_MIN_CHARS} needed)",
            match.score,
        )
    if match.score < ground.EVIDENCE_MIN_SCORE:
        return CheckResult(
            EVIDENCE,
            False,
            REJECT,
            f"The evidence was not found in the excerpt (best match {match.score:.0%}, "
            f"at least {ground.EVIDENCE_MIN_SCORE:.0%} needed)",
            match.score,
        )
    return CheckResult(
        EVIDENCE,
        True,
        REJECT,
        f"Found in the excerpt ({match.score:.0%} match), citing {match.n_sentences} sentence(s)",
        match.score,
    )


# ---------------------------------------------------------------------------------------------
# Surface checks


def check_surface(item: MCQItem, lang: str, evidence_lang: str | None = None) -> list[CheckResult]:
    """
    Runs the code-only checks on the item's wording.

    @param item the item
    @param lang the item's language, "th" or "en": the question language, which is the lesson's
           unless the request asked for another (JobRequest.question_lang)
    @param evidence_lang the lesson's language, which the evidence is quoted in; None when it is
           lang
    @return the language, banned_option, length_cue and stem_echo results, in that order
    @throws ValueError if lang or evidence_lang is not "th" or "en"
    """
    require_language(lang)
    return [
        check_language(item, lang, evidence_lang),
        check_banned_options(item, lang),
        check_length_cue(item),
        check_stem_echo(item, lang, evidence_lang),
    ]


def check_language(item: MCQItem, lang: str, evidence_lang: str | None = None) -> CheckResult:
    """
    Checks that the item is written in its question language (the lesson's, unless the request
    asked for another), and that a cross-language item's evidence is still in the lesson's.

    Letters are counted in the stem, the options and the rationale (the evidence is copied from
    the lesson, so it proves nothing). A Thai item needs LANGUAGE_MIN_THAI_SHARE Thai letters in
    its stem, in its rationale and overall, where the rationale and "overall" leave out English
    technical terms (runs of at most LANGUAGE_TERM_MAX_WORDS Latin words), which the prompt allows.
    The rationale is checked on its own because a long Thai stem and options can outweigh an
    English rationale: "excerpt explicitly states 'ออกซิเจน' as one of the components in the air."
    passed on the overall share in a live run, and the fine-tune learns from the items we keep. An English
    item may have at most LANGUAGE_MAX_THAI_SHARE_EN. Either fails with more than
    OTHER_SCRIPT_MAX_LETTERS letters from another script (e.g. Chinese), counted everywhere.

    A true/false item's options are the fixed True/False words of its language, not model text, so
    only its statement (the stem) and rationale are counted.

    Cross-language (evidence_lang differs from lang): the stem, options and rationale are counted as
    above for lang, and the evidence must be in evidence_lang by the same shares (a Thai quote
    LANGUAGE_MIN_THAI_SHARE Thai letters, an English one at most LANGUAGE_MAX_THAI_SHARE_EN), so a
    translated quote is named for what it is rather than only failing the evidence check.

    @param item the item
    @param lang the item's language, "th" or "en"
    @param evidence_lang the lesson's language, which the evidence is quoted in; None (or lang)
           leaves the evidence out, as before question languages existed
    @return the language result; score is the share of letters in the item's language
    @throws ValueError if lang or evidence_lang is not "th" or "en"
    """
    require_language(lang)
    if evidence_lang is not None and evidence_lang != lang:
        require_language(evidence_lang)
        result = check_language(item, lang)
        thai, latin, other = letter_counts(item.evidence)
        letters = thai + latin + len(other)
        if not result.passed or not letters:
            return result
        share = thai / letters
        quoted = (share >= LANGUAGE_MIN_THAI_SHARE if evidence_lang == "th"
                  else share <= LANGUAGE_MAX_THAI_SHARE_EN)
        if quoted:
            return CheckResult(LANGUAGE, True, REJECT, f"{result.detail}; the evidence is quoted in "
                               f"{LANGUAGE_NAMES[evidence_lang]}, as the lesson is", result.score)
        return CheckResult(LANGUAGE, False, REJECT,
                           f"The evidence is not in {LANGUAGE_NAMES[evidence_lang]}, the lesson's "
                           f"language ({share:.0%} of its letters are Thai): it must be copied from "
                           f"the lesson, not translated", result.score)
    options = [] if item.type is QuestionType.TRUE_FALSE else list(item.options)
    _, _, other = letter_counts("\n".join([item.stem, *options, item.rationale]))
    if lang == "en":
        counted = [item.stem, *options, item.rationale]
    else:
        counted = [item.stem, *(without_terms(text) for text in [*options, item.rationale])]
    thai, latin, _ = letter_counts("\n".join(counted))
    if len(other) > OTHER_SCRIPT_MAX_LETTERS:
        sample = "".join(dict.fromkeys(other))[:5]
        return CheckResult(
            LANGUAGE,
            False,
            REJECT,
            f"The item has {len(other)} letter(s) from another script ({sample})",
            None,
        )
    letters = thai + latin + len(other)
    thai_share = thai / letters if letters else (1.0 if lang == "th" else 0.0)
    if lang == "en":
        passed = thai_share <= LANGUAGE_MAX_THAI_SHARE_EN
        detail = f"{thai_share:.0%} of the letters are Thai"
        if not passed:
            detail = f"The item is not in English: {detail}"
        return CheckResult(LANGUAGE, passed, REJECT, detail, 1.0 - thai_share)

    stem_share = _thai_share(item.stem)
    rationale_share = _thai_share(without_terms(item.rationale))
    passed = min(thai_share, stem_share, rationale_share) >= LANGUAGE_MIN_THAI_SHARE
    detail = (
        f"{thai_share:.0%} of the letters are Thai ({stem_share:.0%} in the stem, "
        f"{rationale_share:.0%} in the rationale)"
    )
    if not passed:
        detail = f"The item is not in Thai: {detail}"
    return CheckResult(LANGUAGE, passed, REJECT, detail, thai_share)


def _thai_share(text: str) -> float:
    """
    Share of Thai letters among all letters of one field.

    @param text a stem, or a rationale with its English terms already left out
    @return the Thai share, or 1.0 for a field with no letters left
    """
    thai, latin, other = letter_counts(text)
    letters = thai + latin + len(other)
    return thai / letters if letters else 1.0


def without_terms(text: str) -> str:
    """
    Drops the English technical terms from an option or the rationale of a Thai item.

    @param text an option or the rationale
    @return "" for a field with no Thai letters and at most LANGUAGE_TERM_MAX_WORDS words (an
        English term such as "Golgi apparatus"); otherwise the text without its runs of at most
        LANGUAGE_TERM_MAX_WORDS Latin words ("DNA ย่อมาจาก Deoxyribonucleic acid" keeps only its
        Thai). A field written in English sentences keeps its English and counts against the item.
    """
    if not _THAI_LETTER.search(text):
        return "" if len(text.split()) <= LANGUAGE_TERM_MAX_WORDS else text
    return _LATIN_RUN.sub(
        lambda run: "" if len(run.group().split()) <= LANGUAGE_TERM_MAX_WORDS else run.group(), text
    )


def letter_counts(text: str) -> tuple[int, int, list[str]]:
    """
    @param text any text
    @return the number of Thai letters, the number of Latin or Greek letters, and the letters
        from any other script
    """
    thai = latin = 0
    other: list[str] = []
    for ch in text:
        if not ch.isalpha():
            continue
        if _THAI_LETTER.match(ch):
            thai += 1
        elif _LATIN_OR_GREEK_LETTER.match(ch):
            latin += 1
        else:
            other.append(ch)
    return thai, latin, other


_QUESTION_WORD_OPTION = re.compile(
    r"^(?:ข้อใด(?:ถูกต้อง|เหมาะสม|ดีกว่า|ดีที่สุด|ถูก|ผิด)?|ข้อไหน|เพราะเหตุใด|เพราะเหตุผล(?:ใด)?"
    r"|เพราะอะไร|ทำไม|อะไร|คืออะไร|หมายถึงอะไร|อย่างไร|เมื่อใด|เมื่อไร|เมื่อไหร่|ในกรณีใด|ที่ใด"
    r"|ที่ไหน|ส่วนใด|ใคร|ผู้ใด|เท่าใด|เท่าไร|เท่าไหร่|กี่(?:คน|ครั้ง|ปี|วัน|ชนิด|ประเภท|อย่าง|ข้อ)?"
    r"|what|which|why|how|how many|how much|when|where|who|whom|whose)$")
"""Whole options that are only a question word (exact words: Thai has no spaces between words)."""


def is_question_word_option(option: str) -> bool:
    """
    Tells whether an option is only a question word ("เพราะเหตุใด", "ข้อใดถูกต้อง", "กี่ครั้ง",
    "Why"), not an answer. Typhoon wrote such options for 4 of 5 questions of one scenario set,
    and the verifier passed two of them, so code catches them.

    @param option one option's text
    @return true if the whole option is a question word, ignoring case, spacing and a final "?"
    """
    text = " ".join(normalize(option).casefold().split()).rstrip("?").strip()
    return bool(_QUESTION_WORD_OPTION.match(text))


SHARED_OPENING_MIN_WORDS = 3
"""English words every option must share at its start before they count as belonging in the stem."""

SHARED_OPENING_MIN_THAI_CHARS = 10
"""The same for Thai, in characters (Thai has no spaces between words)."""


def shared_option_opening(options: Sequence[str]) -> str | None:
    """
    Finds words that every option opens with ("The system boundary defines what ..." four times):
    item-writing guides put such words in the stem, so the options differ only in
    what is being tested.

    @param options one question's options (three or more)
    @return the shared opening if it is at least SHARED_OPENING_MIN_WORDS English words (or
            SHARED_OPENING_MIN_THAI_CHARS Thai characters) and at least 40% of the shortest
            option, else None
    """
    if len(options) < 3:
        return None
    texts = [" ".join(normalize(o).split()) for o in options]
    if any("฀" <= ch <= "๿" for ch in texts[0]):
        prefix = texts[0]
        for text in texts[1:]:
            while not text.startswith(prefix):
                prefix = prefix[:-1]
        shortest = min(len(t) for t in texts)
        long_enough = len(prefix) >= SHARED_OPENING_MIN_THAI_CHARS and len(prefix) >= 0.4 * shortest
        return prefix.strip() if long_enough else None
    words = [t.casefold().split() for t in texts]
    n = 0
    while all(len(w) > n for w in words) and len({w[n] for w in words}) == 1:
        n += 1
    shortest = min(len(w) for w in words)
    if n >= SHARED_OPENING_MIN_WORDS and n >= 0.4 * shortest:
        return " ".join(texts[0].split()[:n])
    return None


def banned_option_reason(option: str) -> str | None:
    """
    Decides whether an option is a catch-all that refers to the other options.

    Caught: "all/none of the above" and its variants, "both A and B", "A, B and C", and the Thai
    equivalents (ถูกทุกข้อ, ไม่มีข้อใดถูก, ทุกข้อที่กล่าวมา, ถูกทั้ง ก และ ข, ข้อ 1 และ 2). Label lists
    ("A and B", "ก และ ข") count only when they are the whole option, so "Vitamins A and D" and
    "วิตามิน A และ D" stay allowed.

    @param option one option's text
    @return the matched phrase, or None if the option is fine
    """
    spaced = " ".join(normalize(option).casefold().split())
    english = spaced.strip(" .!?;:")
    for pattern in _EN_BANNED_SEARCH:
        found = pattern.search(english)
        if found:
            return found.group()
    for pattern in _EN_BANNED_FULL:
        if pattern.fullmatch(english):
            return english
    found = _TH_BANNED_COMPACT.search("".join(spaced.split()))
    if found:
        return found.group()
    return english if _TH_BANNED_LABELS.fullmatch(english) else None


def check_banned_options(item: MCQItem, lang: str | None = None) -> CheckResult:
    """
    Rejects items with an "all of the above" style option, in English or Thai, or with an option
    that repeats another one (single and multi); and true/false items whose options are not the
    fixed True/False pair of the lesson language, or whose "statement" is a question.

    Two options repeat each other when their qgen.ground.match_key is the same: case, spacing,
    punctuation and zero-width characters ignored ("Oxygen." and "oxygen"). The schema only folds
    case and spacing, so without this check such an item would reach the set with two right
    answers whenever no verifier runs. In a "select all that apply" item a catch-all is worse
    still: "all of the above" would be one more option to tick next to the others.

    @param item the item
    @param lang the lesson's language; for a true/false item the options must be its pair (None
           accepts either language's pair)
    @return the banned_option result; the detail names every banned or repeated option; score is
        how many options are banned or repeated
    """
    if item.type is QuestionType.TRUE_FALSE:
        return _check_true_false_form(item, lang)
    keys = set(item.answer_indices)
    banned, question_words = [], []
    for index, option in enumerate(item.options):
        role = ("the key" if item.type is QuestionType.SINGLE else "a key") if index in keys \
            else "a distractor"
        if is_question_word_option(option) or option.rstrip().endswith(("?", "？")):
            question_words.append(f"{OPTION_LABELS[index]} {quote_text(option)} ({role})")
            continue
        reason = banned_option_reason(option)
        if reason is not None:
            banned.append(f"{OPTION_LABELS[index]} {quote_text(option)} ({role})")
    repeated = []
    first_with_key: dict[str, int] = {}
    for index, option in enumerate(item.options):
        key = ground.match_key(option)
        if key in first_with_key:
            earlier = first_with_key[key]
            repeated.append(f"{OPTION_LABELS[index]} {quote_text(option)} repeats option "
                            f"{OPTION_LABELS[earlier]} {quote_text(item.options[earlier])}")
        else:
            first_with_key[key] = index
    shared = shared_option_opening(item.options)
    if not banned and not repeated and not question_words and not shared:
        return CheckResult(BANNED_OPTION, True, REJECT, "No catch-all or repeated option")
    problems = []
    if question_words:
        problems.append(f"Option {', '.join(question_words)} is a question or a question word, "
                        "not an answer")
    if shared:
        problems.append(f"Every option opens with the same words ({quote_text(shared)}); they belong "
                        "in the stem")
    if banned:
        problems.append(f"Option {', '.join(banned)} refers to the other options")
    if repeated:
        problems.append(f"Option {'; '.join(repeated)}")
    return CheckResult(
        BANNED_OPTION,
        False,
        REJECT,
        ". ".join(problems),
        float(len(banned) + len(repeated)),
    )


def _check_true_false_form(item: MCQItem, lang: str | None) -> CheckResult:
    """
    The banned_option check of a true/false item: fixed options and a stated claim.

    @param item a true/false item
    @param lang the lesson's language, or None to accept either language's True/False pair
    @return the banned_option result; score is how many problems were found
    """
    problems = []
    allowed = [TRUE_FALSE_OPTIONS[lang]] if lang in TRUE_FALSE_OPTIONS else list(TRUE_FALSE_OPTIONS.values())
    if tuple(item.options) not in allowed:
        problems.append(f"The options {item.options} are not {list(allowed[0])}")
    statement = " ".join(item.stem.split())
    ending = next((end for end in TRUE_FALSE_QUESTION_ENDINGS if statement.endswith(end)), None)
    if ending is not None:
        problems.append(f"The statement ends like a question ({quote_text(ending)}): "
                        f"{quote_text(statement)}")
    if not problems:
        return CheckResult(BANNED_OPTION, True, REJECT, "The fixed True/False options and a "
                           "stated claim")
    return CheckResult(BANNED_OPTION, False, REJECT, ". ".join(problems), float(len(problems)))


def check_length_cue(item: MCQItem) -> CheckResult:
    """
    Rejects items whose keys stand out by length.

    Single answer: the key fails if it is at least LENGTH_CUE_RATIO times as long as the longest
    distractor and LENGTH_CUE_MIN_DIFF characters longer, or the mirror image against the
    shortest distractor. Multi: the same with the shortest key against the longest wrong option
    (every key longer than every wrong option), or the longest key against the shortest wrong
    option. With k options and no cue, the key is the longest option about 1 time in k
    (qgen.pipeline.length_cue_rates). A true/false item has no answer options and passes. Lengths
    are visible_length (Thai vowel and tone marks take no width).

    @param item the item
    @return the length_cue result; score is the keys' length ratio to the nearest wrong option
        on their side (1.0 when they sit within the wrong options' range)
    """
    if item.type is QuestionType.TRUE_FALSE:
        return CheckResult(LENGTH_CUE, True, REJECT,
                           "A true/false item has no answer options to compare", 1.0)
    keys = [visible_length(o) for o in item.correct_answers]
    others = [visible_length(d) for d in item.distractors]
    longest, shortest = max(others), min(others)
    single = item.type is QuestionType.SINGLE
    key_name = "The key" if single else ("The key" if len(keys) == 1 else "Every key")
    wrong = "distractor" if single else "wrong option"
    if min(keys) > longest:
        key = min(keys)
        ratio = key / max(longest, 1)
        failed = ratio >= LENGTH_CUE_RATIO and key - longest >= LENGTH_CUE_MIN_DIFF
        detail = (
            f"{key_name} ({key} characters{' or more' if len(keys) > 1 else ''}) is {ratio:.1f}x "
            f"as long as the longest {wrong} ({longest} characters)"
        )
    elif max(keys) < shortest:
        key = max(keys)
        ratio = shortest / max(key, 1)
        failed = ratio >= LENGTH_CUE_RATIO and shortest - key >= LENGTH_CUE_MIN_DIFF
        detail = (
            f"{key_name} ({key} characters{' or fewer' if len(keys) > 1 else ''}) is "
            f"{ratio:.1f}x shorter than the shortest {wrong} ({shortest} characters)"
        )
    else:
        ratio, failed = 1.0, False
        shown = keys[0] if len(keys) == 1 else f"{min(keys)}-{max(keys)}"
        owner = "The key" if len(keys) == 1 else "The keys"
        detail = (f"{owner} ({shown} characters) {'is' if len(keys) == 1 else 'are'} within the "
                  f"{wrong}s' range ({shortest}-{longest})")
    return CheckResult(LENGTH_CUE, not failed, REJECT, detail, ratio)


def content_words(text: str, lang: str) -> set[str]:
    """
    Picks out the words that carry a text's content, for stem_echo.

    Tokens come from qgen.text.words. Stop words (pythainlp's Thai list, EN_STOP_WORDS and
    EXAM_STOP_WORDS) and words shorter than STEM_ECHO_MIN_WORD_CHARS are dropped. English words
    are reduced to a crude stem ("cells" and "cell", "produced" and "produces" match), since we
    have no stemmer.

    @param text any text
    @param lang "th" or "en"
    @return the content words as comparison keys (lower case; English words stemmed)
    @throws ValueError if lang is not "th" or "en"
    """
    return set(_content_word_forms(text, lang))


def _content_word_forms(text: str, lang: str) -> dict[str, str]:
    """
    @param text any text
    @param lang "th" or "en"
    @return each content word's comparison key, mapped to its first form in the text
    """
    stop_words = _stop_words()
    forms: dict[str, str] = {}
    for word in words(text, lang):
        if word in stop_words:
            continue
        script = "th" if _THAI_LETTER.search(word) else "en"
        if visible_length(word) < STEM_ECHO_MIN_WORD_CHARS[script]:
            continue
        forms.setdefault(_english_stem(word) if script == "en" else word, word)
    return forms


def _stop_words() -> frozenset[str]:
    """
    @return pythainlp's Thai stop words plus EN_STOP_WORDS and EXAM_STOP_WORDS
    """
    global _STOP_WORDS
    if _STOP_WORDS is None:
        _STOP_WORDS = frozenset(thai_stopwords()) | EN_STOP_WORDS | EXAM_STOP_WORDS
    return _STOP_WORDS


_STOP_WORDS: frozenset[str] | None = None


def _english_stem(word: str) -> str:
    """
    Strips one inflection from an English word, then a final silent "e", so the forms of one word
    compare equal (molecule/molecules, produce/produced/producing, study/studies).

    @param word a lower-case English token
    @return the comparison key; tokens with other characters come back unchanged
    """
    if not _LATIN_TOKEN.fullmatch(word):
        return word
    word = re.sub("['\u2019]s$", "", word)
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith(("sses", "ches", "shes", "xes", "zes")) and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        word = word[:-1]
    elif word.endswith("ing") and len(word) > 6:
        word = word[:-3]
    elif word.endswith("ed") and len(word) > 5:
        word = word[:-2]
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def check_stem_echo(item: MCQItem, lang: str, evidence_lang: str | None = None) -> CheckResult:
    """
    Rejects items where only the keys repeat the stem's content words (single and multi), or a
    true/false statement copied from its evidence.

    Multi: the item fails when a key repeats stem words and no wrong option repeats any, since a
    student would tick exactly the echoing options. True/false: a statement that is the evidence
    word for word (TRUE_FALSE_COPY_MIN_SCORE) only asks the student to recognise a sentence.

    Cross-language (evidence_lang differs from lang), the stem and the keys are compared in the
    item's language as usual, but a true/false statement in another language than its evidence
    cannot be a copy of it, so it passes without a fuzzy match across scripts.

    @param item the item
    @param lang the item's language, "th" or "en"
    @param evidence_lang the lesson's language, which the evidence is quoted in; None when it is
           lang
    @return the stem_echo result; score is how many stem words the keys repeat (true/false: the
        copy score, 0-1)
    @throws ValueError if lang is not "th" or "en"
    """
    if item.type is QuestionType.TRUE_FALSE:
        if evidence_lang is not None and evidence_lang != lang:
            return CheckResult(STEM_ECHO, True, REJECT, "The statement is in another language than "
                               "its evidence, so it is not a copy of it", 0.0)
        if item.answer_indices == [1]:
            # A false statement is made by changing its evidence ("expected" -> "unexpected"), so
            # a near copy is how it should look; only a true statement copied word for word just
            # asks the student to recognise a sentence (observed on rejected false statements).
            return CheckResult(STEM_ECHO, True, REJECT, "A false statement: changing its evidence "
                               "is how it is made, so a near copy is fine", 0.0)
        return _check_statement_copy(item)
    stem_forms = _content_word_forms(item.stem, lang)
    stem = set(stem_forms)
    key_shared = sorted(set().union(*(stem & content_words(key, lang) for key in item.correct_answers)))
    distractor_shared = [stem & content_words(d, lang) for d in item.distractors]
    echoed = len(key_shared) >= STEM_ECHO_MIN_SHARED and not any(distractor_shared)
    shown = ", ".join(stem_forms[word] for word in key_shared)
    single = item.type is QuestionType.SINGLE
    if echoed:
        detail = (f"Only the key repeats the question's words ({shown})" if single
                  else f"Only keys repeat the question's words ({shown})")
    elif key_shared:
        detail = (f"The key repeats {shown}, and so does a distractor" if single
                  else f"Keys repeat {shown}, and so does a wrong option")
    else:
        detail = ("The key repeats no content word of the question" if single
                  else "No key repeats a content word of the question")
    return CheckResult(STEM_ECHO, not echoed, REJECT, detail, float(len(key_shared)))


def check_form(item: MCQItem, lang: str, *, final: bool = True) -> CheckResult | None:
    """
    Checks that a single-answer item's stem asks in its planned question form (qgen.forms.classify
    reads its question word: "Why ...?", "... เพราะเหตุใด").

    A mismatch rejects the item while a repair round can still fix it (the feedback says which form
    to ask in), and only warns on the last attempt: a good question is never dropped for its form
    alone.

    @param item the item; its `form` is the form the planner asked for
    @param lang the item's language (not used: the stem's own script decides)
    @param final true on the last attempt (no repair follows): a mismatch only warns
    @return the form result, or None for multi and true/false items and items without a form
    """
    if item.type is QuestionType.MULTI:
        return _check_select_all_stem(item)
    if item.type is not QuestionType.SINGLE or item.form is None:
        return None
    _, produced = forms.classify(item.stem)
    passed = produced == item.form.value
    severity = WARN if final else REJECT
    if passed:
        detail = f"The stem asks a {forms.form_name(item.form)} question, as planned"
    elif produced in {form.value for form in forms.QuestionForm}:
        detail = (f"The stem asks a {forms.form_name(forms.QuestionForm(produced))} question, not "
                  f"the planned {forms.form_name(item.form)} one")
    else:
        detail = (f"The stem has no question word of the planned {forms.form_name(item.form)} form "
                  f"(it reads as {produced.replace('_', '/')})")
    return CheckResult(FORM, passed, severity, detail, 1.0 if passed else 0.0)


SINGLE_ANSWER_MARKERS = ("เลือกคำตอบเดียว", "เลือกเพียงข้อเดียว", "เพียงข้อเดียว", "คำตอบเดียว",
                         "ที่สุด", "choose one", "select one", "one answer", "only one", "the best",
                         "best describes", "most likely")
"""Stem phrases that ask for one answer, which a select-all question must not do."""


def _check_select_all_stem(item: MCQItem) -> CheckResult | None:
    """
    Rejects a select-all item whose stem asks for a single answer ("(เลือกคำตอบเดียว)", "ได้ดีที่สุด",
    "the best"): Typhoon wrote all three select-all questions of one scenario set that way, which
    tells students to do the opposite of the task. Always a reject, since unlike a
    form mismatch it makes the question wrong.

    @param item a select-all item
    @return a failing form result, or None when the stem doesn't ask for one answer
    """
    stem = " ".join(item.stem.casefold().split())
    marker = next((m for m in SINGLE_ANSWER_MARKERS if m in stem), None)
    if marker is None:
        return None
    return CheckResult(FORM, False, REJECT,
                       f"A select-all question whose stem asks for one answer ({quote_text(marker)})", 0.0)


def statement_copy_score(statement: str, evidence: str) -> float:
    """
    How much a true/false statement is a copy of its evidence.

    @param statement the statement
    @param evidence the evidence it cites
    @return rapidfuzz partial ratio / 100 of the two qgen.ground.match_key texts (the shorter one
            aligned inside the longer), 0.0 if either has no letters or digits
    """
    statement_key, evidence_key = ground.match_key(statement), ground.match_key(evidence)
    if not statement_key or not evidence_key:
        return 0.0
    return fuzz.partial_ratio(statement_key, evidence_key) / 100.0


def _check_statement_copy(item: MCQItem) -> CheckResult:
    """
    The stem_echo check of a true/false item: the statement must be a paraphrase.

    @param item a true/false item
    @return the stem_echo result; score is statement_copy_score
    """
    score = statement_copy_score(item.stem, item.evidence)
    copied = score >= TRUE_FALSE_COPY_MIN_SCORE
    if copied:
        detail = (f"The statement copies its evidence word for word ({score:.0%} match, "
                  f"{TRUE_FALSE_COPY_MIN_SCORE:.0%} counts as a copy)")
    else:
        detail = f"The statement is a paraphrase of its evidence ({score:.0%} match)"
    return CheckResult(STEM_ECHO, not copied, REJECT, detail, score)


# ---------------------------------------------------------------------------------------------
# Duplicates


def _duplicate_parts(item) -> tuple[QuestionType, str, str]:
    """
    @param item an MCQItem, or an item in generated form (qgen.schema.GeneratedMCQ, GeneratedMulti
           or GeneratedTrueFalse: training/distill.py compares new items with kept ones in that form)
    @return its question type, its stem (a true/false item's statement) and its key text (the key,
            the keys joined with "; ", or the statement)
    """
    qtype = getattr(item, "type", None) or item.question_type
    if qtype is QuestionType.TRUE_FALSE:
        statement = getattr(item, "statement", None) or item.stem
        return qtype, statement, statement
    keys = getattr(item, "correct_answers", None)
    if keys is None:
        keys = [item.correct_answer]
    return qtype, item.stem, "; ".join(keys)


def duplicate_text(item) -> str:
    """
    @param item an item (MCQItem or generated form)
    @return the text embedded for the duplicate check: the stem, a newline, the key (a multi
            item's keys joined with "; "); a true/false item's statement alone, which states
            the fact it tests
    """
    qtype, stem, key = _duplicate_parts(item)
    return stem if qtype is QuestionType.TRUE_FALSE else f"{stem}\n{key}"


def duplicate_key_text(item) -> str:
    """
    @param item an item (MCQItem or generated form)
    @return the key text embedded for the duplicate check's second condition: the key, a multi
            item's keys joined with "; ", or a true/false item's statement
    """
    return _duplicate_parts(item)[2]


def check_duplicates(
    items: Sequence[MCQItem],
    embedder,
    *,
    threshold: float = DUPLICATE_THRESHOLD,
    key_threshold: float = DUPLICATE_KEY_THRESHOLD,
    earlier: int = 0,
) -> list[CheckResult]:
    """
    Rejects each item that repeats an earlier one in the list; the earlier one passes.

    An item is a duplicate if its stem has the same match key as an earlier stem (case, spacing
    and punctuation ignored), or if, against one earlier item, the cosine similarity of stem +
    key reaches threshold and that of the keys alone reaches key_threshold. A pair with a
    true/false statement (against another statement, or across types against a question's stem
    + key) has no short key to compare, so its cosine alone decides, at
    DUPLICATE_STATEMENT_THRESHOLD: a statement that states the answer of a question in the set
    gives that question away. All texts go to embed_documents in one call (stem + key texts, then
    keys).

    @param items the items, in job order
    @param embedder a qgen.embed.Embedder, or None to compare stems only
    @param threshold stem + key cosine similarity at or above which an item may be a duplicate
    @param key_threshold key cosine similarity the same earlier item must also reach
    @param earlier how many items at the front are questions earlier sets already asked (the
           question bank, qgen.pipeline.JobRequest.avoid_items): a detail names one of them as
           "a question an earlier set asked" and counts the others from 0 after them
    @return one duplicate result per item, in order; score is the highest stem + key similarity
        to an earlier item (None for the first item, or without an embedder)
    @throws LLMError if the embedder fails
    """
    if not items:
        return []

    def named(j: int) -> str:
        """
        @param j an item's place in items
        @return how a detail names it: "item 3's", or "a question an earlier set asked"
        """
        return "a question an earlier set asked" if j < earlier else f"item {j - earlier}'s"
    parts = [_duplicate_parts(item) for item in items]
    stems = [stem for _, stem, _ in parts]
    stem_keys = [ground.match_key(stem) for stem in stems]
    statements = [qtype is QuestionType.TRUE_FALSE for qtype, _, _ in parts]
    similarity = key_similarity = None
    if embedder is not None:
        vectors = embedder.embed_documents(
            [duplicate_text(item) for item in items] + [duplicate_key_text(item) for item in items]
        )
        pairs, keys = vectors[: len(items)], vectors[len(items) :]
        similarity = cosine_matrix(pairs, pairs)
        key_similarity = cosine_matrix(keys, keys)

    def repeats(i: int, j: int) -> bool:
        """
        @param i a later item
        @param j an earlier item
        @return true if item i repeats item j by the embeddings
        """
        if statements[i] or statements[j]:
            return similarity[i, j] >= DUPLICATE_STATEMENT_THRESHOLD
        return similarity[i, j] >= threshold and key_similarity[i, j] >= key_threshold

    results = []
    for i, item in enumerate(items):
        same_stem = next((j for j in range(i) if stem_keys[j] == stem_keys[i]), None)
        nearest = best = None
        if similarity is not None and i > 0:
            nearest = int(similarity[i, :i].argmax())
            best = float(similarity[i, nearest])
        copied = None
        if similarity is not None:
            copies = [j for j in range(i) if repeats(i, j)]
            copied = max(copies, key=lambda j: similarity[i, j]) if copies else None
        if same_stem is not None:
            detail = (
                f"The stem is the same as {named(same_stem)}: {quote_text(stems[same_stem])}"
            )
            results.append(CheckResult(DUPLICATE, False, REJECT, detail, best))
        elif copied is not None and (statements[i] or statements[copied]):
            detail = (
                f"The item tests the same fact as {named(copied)} (cosine "
                f"{similarity[i, copied]:.3f}; limit {DUPLICATE_STATEMENT_THRESHOLD:.2f} with a "
                f"true/false statement): {quote_text(stems[copied])}"
            )
            results.append(CheckResult(DUPLICATE, False, REJECT, detail, best))
        elif copied is not None:
            detail = (
                f"The question is almost the same as {named(copied)} (cosine "
                f"{similarity[i, copied]:.3f}, keys {key_similarity[i, copied]:.3f}; limits "
                f"{threshold:.2f} and {key_threshold:.2f}): {quote_text(stems[copied])}"
            )
            results.append(CheckResult(DUPLICATE, False, REJECT, detail, best))
        elif best is not None:
            closest = nearest - earlier if nearest >= earlier else "a question an earlier set asked"
            detail = (
                f"Most similar earlier item: {closest} (cosine {best:.3f}, "
                f"keys {key_similarity[i, nearest]:.3f})"
            )
            results.append(CheckResult(DUPLICATE, True, REJECT, detail, best))
        else:
            detail = "First item" if i == 0 else "No earlier item with the same stem (stems only)"
            results.append(CheckResult(DUPLICATE, True, REJECT, detail, best))
    return results


# ---------------------------------------------------------------------------------------------
# Verifier


def verifier_schema(
    *,
    closed_book: bool = False,
    question_type: QuestionType | str = QuestionType.SINGLE,
    n_options: int = DEFAULT_OPTIONS,
) -> dict[str, Any]:
    """
    Builds the JSON schema for a verifier reply. The reasoning comes first, so the model
    explains itself before it commits to letters or a verdict.

    @param closed_book true for the closed-book call, false for the with-chunk call
    @param question_type the item's type: single (reasoning, supported: a boolean per option,
           best_option; closed-book: reasoning, best_option, confidence), multi (reasoning,
           supported; closed-book adds confidence) or true_false (reasoning, verdict, one of
           TRUE_FALSE_VERDICTS; closed-book: "true"/"false" and confidence). Every closed-book
           schema ends with context_reason, self_contained and example_trivia (standalone)
    @param n_options the item's option count (the letters A to OPTION_LABELS[n_options - 1])
    @return the JSON schema
    """
    qtype = QuestionType(question_type)
    letters = list(OPTION_LABELS[:n_options])
    room = max(VERIFIER_REASONING_MAX_CHARS, VERIFIER_REASONING_CHARS_PER_OPTION * n_options)
    properties: dict[str, Any] = {"reasoning": {"type": "string", "maxLength": room}}
    confidence = {"type": "string", "enum": list(CONFIDENCE_LEVELS)}
    supported = {
        "type": "object",
        "properties": {letter: {"type": "boolean"} for letter in letters},
        "required": letters,
        "additionalProperties": False,
    }
    if qtype is QuestionType.TRUE_FALSE:
        verdicts = ["true", "false"] if closed_book else list(TRUE_FALSE_VERDICTS)
        properties["verdict"] = {"type": "string", "enum": verdicts}
        if closed_book:
            properties["confidence"] = confidence
    elif qtype is QuestionType.MULTI:
        properties["supported"] = supported
        if closed_book:
            properties["confidence"] = confidence
    elif closed_book:
        properties["best_option"] = {"type": "string", "enum": letters}
        properties["confidence"] = confidence
    else:
        properties["supported"] = supported
        properties["best_option"] = {"type": "string", "enum": letters}
    if closed_book:
        properties["context_reason"] = {"type": "string", "maxLength": CONTEXT_REASON_MAX_CHARS}
        properties["self_contained"] = {"type": "boolean"}
        properties["example_trivia"] = {"type": "boolean"}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def format_question(item: MCQItem) -> str:
    """
    @param item an item
    @return the stem and the options labelled A, B, ... in display order, one per line ("Question
            (select all that apply): ..." for multi); a true/false item's "Statement: ..." alone
    """
    if item.type is QuestionType.TRUE_FALSE:
        return f"Statement: {item.stem}"
    head = "Question" if item.type is QuestionType.SINGLE else "Question (select all that apply)"
    lines = [f"{head}: {item.stem}"]
    lines += [f"{OPTION_LABELS[i]}. {option}" for i, option in enumerate(item.options)]
    return "\n".join(lines)


def verifier_system_prompt(item: MCQItem, *, closed_book: bool = False) -> str:
    """
    @param item an item
    @param closed_book true for the closed-book call
    @return the verifier system prompt for the item's type and option count (VERIFIER_SYSTEM_PROMPT
            and CLOSED_BOOK_SYSTEM_PROMPT for a four-option single-answer item)
    """
    last = OPTION_LABELS[item.n_options - 1]
    if item.type is QuestionType.TRUE_FALSE:
        return TRUE_FALSE_CLOSED_BOOK_PROMPT if closed_book else TRUE_FALSE_VERIFIER_PROMPT
    if item.type is QuestionType.MULTI:
        return MULTI_CLOSED_BOOK_PROMPT if closed_book else MULTI_VERIFIER_TEMPLATE.format(last=last)
    return CLOSED_BOOK_SYSTEM_PROMPT if closed_book else VERIFIER_SYSTEM_TEMPLATE.format(last=last)


def verifier_messages(item: MCQItem, chunk: Chunk, lang: str) -> list[Message]:
    """
    Builds the with-chunk verifier prompt. The fixed system prompt and the excerpt come first, so
    consecutive calls on one chunk share a prefix Ollama can reuse.

    @param item the item
    @param chunk the chunk the item was generated from
    @param lang the lesson's language, "th" or "en"
    @return the chat messages
    @throws ValueError if lang is not "th" or "en"
    """
    require_language(lang)
    user = (
        f"Lesson excerpt ({LANGUAGE_NAMES[lang]}):\n<<<\n{chunk.text}\n>>>\n\n"
        f"{format_question(item)}"
    )
    return [
        {"role": "system", "content": verifier_system_prompt(item)},
        {"role": "user", "content": user},
    ]


def closed_book_messages(item: MCQItem) -> list[Message]:
    """
    @param item the item
    @return the closed-book verifier prompt: the question and options (or the statement), no lesson
    """
    return [
        {"role": "system", "content": verifier_system_prompt(item, closed_book=True)},
        {"role": "user", "content": format_question(item)},
    ]


def parse_verdict(
    text: str,
    *,
    closed_book: bool = False,
    question_type: QuestionType | str = QuestionType.SINGLE,
    n_options: int = DEFAULT_OPTIONS,
) -> Verdict:
    """
    Parses and validates a verifier reply.

    Option letters may come in either case and with stray brackets or a period ("b", "(B)",
    "B."), in best_option and as the keys of supported. The best option always counts as judged
    correct, even if the reply marks it false in supported. A true/false verdict may come in any
    case, with spaces or hyphens for the underscore ("Not in excerpt").

    @param text the reply text
    @param closed_book true for a closed-book reply (with a confidence)
    @param question_type the item's type, which decides the fields (see verifier_schema)
    @param n_options the item's option count
    @return the verdict
    @throws ValueError with a readable reason if the reply is not JSON or a field is missing or
        invalid
    """
    qtype = QuestionType(question_type)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"not valid JSON ({e.msg} at character {e.pos})") from None
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object, got {type(data).__name__}")
    reasoning = data.get("reasoning", "")
    if not isinstance(reasoning, str):
        raise ValueError("reasoning is not a string")
    confidence = _confidence(data) if closed_book else None
    context = _standalone_fields(data) if closed_book else {}
    if qtype is QuestionType.TRUE_FALSE:
        allowed = ("true", "false") if closed_book else TRUE_FALSE_VERDICTS
        raw = data.get("verdict")
        truth = raw.strip().lower().replace(" ", "_").replace("-", "_") if isinstance(raw, str) else None
        if truth not in allowed:
            raise ValueError(f"verdict must be one of {', '.join(allowed)}, got {raw!r}")
        return Verdict(reasoning.strip(), None, frozenset(), confidence, truth, **context)
    if qtype is QuestionType.MULTI:
        correct = _supported(data, n_options)
        return Verdict(reasoning.strip(), None, frozenset(correct), confidence, **context)
    if "best_option" not in data:
        raise ValueError("best_option is missing")
    best = _option_index(data["best_option"], "best_option", n_options)
    if closed_book:
        return Verdict(reasoning.strip(), best, frozenset({best}), confidence, **context)
    correct = _supported(data, n_options)
    return Verdict(reasoning.strip(), best, frozenset(correct | {best}))


def _standalone_fields(data: dict[str, Any]) -> dict[str, Any]:
    """
    Reads the stand-alone judgement of a closed-book reply.

    The fields are required by the schema, so a schema-following verifier always sends them; a
    reply without them (a verifier, or a test fake, from before the standalone check) leaves
    the judgement out rather than failing the needs_lesson warning it still answers.

    @param data a closed-book reply
    @return self_contained, example_trivia and context_reason for Verdict (None for the booleans
            when the reply has neither)
    @throws ValueError if a field is there but has the wrong type
    """
    if "self_contained" not in data and "example_trivia" not in data:
        return {}
    fields: dict[str, Any] = {}
    for name in ("self_contained", "example_trivia"):
        value = data.get(name)
        if not isinstance(value, bool):
            raise ValueError(f"{name} is {value!r}, not true or false")
        fields[name] = value
    reason = data.get("context_reason", "")
    if not isinstance(reason, str):
        raise ValueError("context_reason is not a string")
    fields["context_reason"] = reason.strip()
    return fields


def _confidence(data: dict[str, Any]) -> str:
    """
    @param data a closed-book reply
    @return its confidence, lower case
    @throws ValueError if it is missing or not one of CONFIDENCE_LEVELS
    """
    confidence = data.get("confidence")
    if not isinstance(confidence, str) or confidence.strip().lower() not in CONFIDENCE_LEVELS:
        raise ValueError(f"confidence must be one of {', '.join(CONFIDENCE_LEVELS)}, got {confidence!r}")
    return confidence.strip().lower()


def _supported(data: dict[str, Any], n_options: int) -> set[int]:
    """
    @param data a reply with a `supported` object
    @param n_options the item's option count
    @return the indexes of the options judged right
    @throws ValueError if supported is missing, a value is not a boolean, a letter is unknown or
            an option has no verdict
    """
    supported = data.get("supported")
    if not isinstance(supported, dict):
        raise ValueError("supported is missing or not an object")
    judged: dict[int, bool] = {}
    for label, value in supported.items():
        if not isinstance(value, bool):
            raise ValueError(f"supported[{label!r}] is {value!r}, not true or false")
        judged[_option_index(label, "supported", n_options)] = value
    missing = [OPTION_LABELS[i] for i in range(n_options) if i not in judged]
    if missing:
        raise ValueError(f"supported has no verdict for {', '.join(missing)}")
    return {index for index, value in judged.items() if value}


def _option_index(label: Any, field_name: str, n_options: int = DEFAULT_OPTIONS) -> int:
    """
    @param label an option letter from the reply
    @param field_name the field it came from, for the error message
    @param n_options the item's option count
    @return its index in OPTION_LABELS
    @throws ValueError if it is not one of the item's letters (A to D for four options)
    """
    letters = OPTION_LABELS[:n_options]
    cleaned = label.strip().strip("()[].:").upper() if isinstance(label, str) else None
    if not cleaned or len(cleaned) != 1 or cleaned not in letters:
        raise ValueError(f"{field_name} has {label!r}, not one of {', '.join(letters)}")
    return letters.index(cleaned)


def verify_with_chunk(verifier: LLMClient, item: MCQItem, chunk: Chunk, lang: str) -> list[CheckResult]:
    """
    Asks the verifier, which reads the chunk, for its verdict on the item.

    Single answer: a verdict on each option and the best option; answerable passes if the best
    option is the key, single_answer if the key is the only option judged correct. Multi: a
    verdict on every option; answerable passes if every key is judged right, single_answer if no
    wrong option is. True/false: a verdict on the statement (TRUE_FALSE_VERDICTS); answerable
    passes if it is the key, single_answer if the excerpt decides the statement one way (not
    partly true, not unmentioned). An unusable reply fails both, with the reason in the detail.

    @param verifier the verifier model client (a different family from the generator)
    @param item the item
    @param chunk the chunk the item was generated from
    @param lang the lesson's language, "th" or "en"
    @return the answerable and single_answer results
    @throws ValueError if lang is not "th" or "en"
    @throws LLMError if the server can't be reached, errors, or times out
    """
    return _verify_with_chunk(verifier, item, chunk, lang)[0]


def verify_closed_book(verifier: LLMClient, item: MCQItem, lang: str) -> CheckResult:
    """
    Asks the verifier to answer without the lesson; warns if it confidently picks the key.

    @param verifier the verifier model client
    @param item the item
    @param lang the lesson's language, "th" or "en"
    @return the needs_lesson warning; an unusable reply fails it, with the reason in the detail
    @throws ValueError if lang is not "th" or "en"
    @throws LLMError if the server can't be reached, errors, or times out
    """
    return _verify_closed_book(verifier, item, lang)[0][0]


def verify_without_lesson(verifier: LLMClient, item: MCQItem, lang: str) -> list[CheckResult]:
    """
    The closed-book call with every check it hosts: needs_lesson (warn) and standalone (reject).

    standalone fails when the checker, seeing the question without the excerpt, finds that it
    only makes sense with the lesson's page open (self_contained false) or that it asks about an
    incidental detail of an example (example_trivia true). An unusable reply fails both; a reply
    without the stand-alone fields gives no standalone result.

    @param verifier the verifier model client
    @param item the item
    @param lang the lesson's language, "th" or "en"
    @return needs_lesson, then standalone when it was judged
    @throws ValueError if lang is not "th" or "en"
    @throws LLMError if the server can't be reached, errors, or times out
    """
    return _verify_closed_book(verifier, item, lang)[0]


def _verify_with_chunk(
    verifier: LLMClient, item: MCQItem, chunk: Chunk, lang: str
) -> tuple[list[CheckResult], LLMResult | None, bool]:
    """
    @param verifier the verifier model client
    @param item the item
    @param chunk the item's chunk
    @param lang "th" or "en"
    @return the two results, the raw reply, and whether the reply was unusable
    @throws LLMError if the call itself fails
    """
    result, verdict, problem = ask_verifier(verifier, verifier_messages(item, chunk, lang), item,
                                    closed_book=False)
    if verdict is None:
        return (
            [
                CheckResult(ANSWERABLE, False, REJECT, problem, None),
                CheckResult(SINGLE_ANSWER, False, REJECT, problem, None),
            ],
            result,
            True,
        )
    return with_chunk_results(item, verdict), result, False


def with_chunk_results(item: MCQItem, verdict: Verdict) -> list[CheckResult]:
    """
    Turns a with-chunk verdict into the answerable and single_answer results (see
    verify_with_chunk); qgen.scenario_checks reuses it for a verdict that read the scenario too.

    @param item the item
    @param verdict the verifier's parsed reply
    @return answerable, then single_answer
    """
    if item.type is QuestionType.TRUE_FALSE:
        return _true_false_results(item, verdict)
    if item.type is QuestionType.MULTI:
        return _multi_results(item, verdict)
    key = item.answer_index
    reasoning = quote_text(verdict.reasoning, 200)
    if verdict.best == key:
        answerable = CheckResult(
            ANSWERABLE,
            True,
            REJECT,
            f"The verifier chose the key {_option(item, key)}; its reasoning: {reasoning}",
            1.0,
        )
    else:
        answerable = CheckResult(
            ANSWERABLE,
            False,
            REJECT,
            f"A checker reading the excerpt chose {_option(item, verdict.best)}, not the key "
            f"{_option(item, key)}; its reasoning: {reasoning}",
            0.0,
        )
    others = sorted(verdict.correct - {key})
    if verdict.correct == {key}:
        single = CheckResult(
            SINGLE_ANSWER, True, REJECT, "Only the key was judged correct", 1.0
        )
    else:
        judged = ", ".join(_option(item, i) for i in others)
        if key in verdict.correct:
            detail = f"A checker judged distractor(s) {judged} correct as well as the key"
        else:
            detail = (
                f"A checker judged {judged} correct and not the key {_option(item, key)}"
            )
        single = CheckResult(
            SINGLE_ANSWER, False, REJECT, f"{detail}; its reasoning: {reasoning}",
            float(len(verdict.correct)),
        )
    return [answerable, single]


def _multi_results(item: MCQItem, verdict: Verdict) -> list[CheckResult]:
    """
    @param item a "select all that apply" item
    @param verdict the verifier's verdict on every option
    @return answerable (every key judged right) and single_answer (no wrong option judged right)
    """
    keys = set(item.answer_indices)
    missing = sorted(keys - verdict.correct)
    extra = sorted(verdict.correct - keys)
    reasoning = quote_text(verdict.reasoning, 200)
    if not missing:
        answerable = CheckResult(
            ANSWERABLE, True, REJECT,
            f"The verifier judged every key right ({_options(item, sorted(keys))}); its "
            f"reasoning: {reasoning}", 1.0)
    else:
        answerable = CheckResult(
            ANSWERABLE, False, REJECT,
            f"A checker reading the excerpt did not find the key(s) {_options(item, missing)} "
            f"right; its reasoning: {reasoning}", (len(keys) - len(missing)) / len(keys))
    if not extra:
        single = CheckResult(SINGLE_ANSWER, True, REJECT, "No wrong option was judged right", 1.0)
    else:
        single = CheckResult(
            SINGLE_ANSWER, False, REJECT,
            f"A checker judged the wrong option(s) {_options(item, extra)} right as well; its "
            f"reasoning: {reasoning}", float(len(extra)))
    return [answerable, single]


def _true_false_results(item: MCQItem, verdict: Verdict) -> list[CheckResult]:
    """
    @param item a true/false item
    @param verdict the verifier's verdict on the statement
    @return answerable (the verdict is the key) and single_answer (the excerpt decides it)
    """
    expected = "true" if item.is_true else "false"
    truth = verdict.truth
    key = quote_text(item.correct_answer)
    reasoning = quote_text(verdict.reasoning, 200)
    if truth == expected:
        answerable = CheckResult(
            ANSWERABLE, True, REJECT,
            f"The verifier judged the statement {truth}, as the key {key} says; its reasoning: "
            f"{reasoning}", 1.0)
    elif truth in ("true", "false"):
        answerable = CheckResult(
            ANSWERABLE, False, REJECT,
            f"A checker reading the excerpt judged the statement {truth}, but the key is {key}; "
            f"its reasoning: {reasoning}", 0.0)
    elif truth == "not_in_excerpt":
        answerable = CheckResult(
            ANSWERABLE, False, REJECT,
            f"A checker found that the excerpt neither states nor contradicts the statement, so "
            f"it can't be {key}; its reasoning: {reasoning}", 0.0)
    else:
        answerable = CheckResult(
            ANSWERABLE, False, REJECT,
            f"A checker found the statement only partly true, so it can't be {key}; its "
            f"reasoning: {reasoning}", 0.0)
    if truth in ("true", "false"):
        single = CheckResult(SINGLE_ANSWER, True, REJECT,
                             "The excerpt decides the statement one way", 1.0)
    else:
        single = CheckResult(
            SINGLE_ANSWER, False, REJECT,
            f"The excerpt does not decide the statement one way (the checker says "
            f"{truth.replace('_', ' ')}); its reasoning: {reasoning}", 0.0)
    return [answerable, single]


def _verify_closed_book(
    verifier: LLMClient, item: MCQItem, lang: str
) -> tuple[list[CheckResult], LLMResult | None, bool]:
    """
    @param verifier the verifier model client
    @param item the item
    @param lang "th" or "en"
    @return the needs_lesson result and, when judged, the standalone result; the raw reply; and
            whether the reply was unusable
    @throws LLMError if the call itself fails
    """
    require_language(lang)
    result, verdict, problem = ask_verifier(verifier, closed_book_messages(item), item, closed_book=True)
    if verdict is None:
        return ([CheckResult(NEEDS_LESSON, False, WARN, problem, None),
                 CheckResult(STANDALONE, False, REJECT, problem, None)], result, True)
    return closed_book_results(item, verdict), result, False


def closed_book_results(item: MCQItem, verdict: Verdict) -> list[CheckResult]:
    """
    Turns a closed-book verdict into needs_lesson and, when judged, standalone (see
    verify_without_lesson); qgen.scenario_checks reuses it for a verdict that saw the scenario.

    @param item the item
    @param verdict the verifier's parsed closed-book reply
    @return needs_lesson, then standalone when the reply carried the stand-alone judgement
    """
    standalone = _standalone_result(item, verdict)
    tail = [] if standalone is None else [standalone]
    if item.type is not QuestionType.SINGLE:
        return [_closed_book_other(item, verdict), *tail]
    key = item.answer_index
    picked_key = verdict.best == key
    confident = picked_key and verdict.confidence in CLOSED_BOOK_CONFIDENT
    if confident:
        detail = (
            f"Answerable without the lesson: the checker chose the key {_option(item, key)} "
            f"with {verdict.confidence} confidence"
        )
    elif picked_key:
        detail = f"Without the lesson the checker chose the key, with {verdict.confidence} confidence"
    else:
        detail = (
            f"Without the lesson the checker chose {_option(item, verdict.best)} "
            f"({verdict.confidence} confidence)"
        )
    return [CheckResult(NEEDS_LESSON, not confident, WARN, detail, float(picked_key)), *tail]


def _standalone_result(item: MCQItem, verdict: Verdict) -> CheckResult | None:
    """
    @param item an item
    @param verdict its closed-book verdict
    @return the standalone result: it fails when the question is not self-contained or asks about
            example trivia; None when the reply carried no stand-alone judgement
    """
    if verdict.self_contained is None or verdict.example_trivia is None:
        return None
    what = "statement" if item.type is QuestionType.TRUE_FALSE else "question"
    reason = quote_text(verdict.context_reason, 200) if verdict.context_reason else "no reason given"
    problems = []
    if not verdict.self_contained:
        problems.append(f"the {what} only makes sense with the lesson's page open")
    if verdict.example_trivia:
        problems.append(f"the {what} is about an incidental detail of an example, not what the "
                        "lesson teaches")
    if not problems:
        return CheckResult(STANDALONE, True, REJECT,
                           f"The {what} stands alone and asks about what the lesson teaches", 1.0)
    detail = "Without the lesson, a checker found that " + " and ".join(problems)
    return CheckResult(STANDALONE, False, REJECT, f"{detail}; its reason: {reason}", 0.0)


def _closed_book_other(item: MCQItem, verdict: Verdict) -> CheckResult:
    """
    @param item a multi or true/false item
    @param verdict the closed-book verdict
    @return the needs_lesson warning: it fails when the checker, without the lesson, confidently
            picks exactly the keys (multi) or judges the statement right (true/false)
    """
    if item.type is QuestionType.TRUE_FALSE:
        picked_key = verdict.truth == ("true" if item.is_true else "false")
        chose = f"judged the statement {verdict.truth}"
    else:
        picked_key = verdict.correct == set(item.answer_indices)
        chose = (f"picked {_options(item, sorted(verdict.correct))}" if verdict.correct
                 else "picked no option")
    confident = picked_key and verdict.confidence in CLOSED_BOOK_CONFIDENT
    if confident:
        detail = (f"Answerable without the lesson: the checker {chose}, the key, with "
                  f"{verdict.confidence} confidence")
    elif picked_key:
        detail = f"Without the lesson the checker {chose}, the key, with {verdict.confidence} confidence"
    else:
        detail = f"Without the lesson the checker {chose} ({verdict.confidence} confidence)"
    return CheckResult(NEEDS_LESSON, not confident, WARN, detail, float(picked_key))


def ask_verifier(
    verifier: LLMClient, messages: list[Message], item: MCQItem, *, closed_book: bool
) -> tuple[LLMResult | None, Verdict | None, str]:
    """
    Sends one verifier call and parses the reply.

    @param verifier the verifier model client
    @param messages the prompt
    @param item the item, whose type and option count decide the reply schema
    @param closed_book which reply schema to ask for
    @return the raw reply, the verdict (None if unusable), and the reason it is unusable
    @throws LLMError if the server can't be reached, errors, times out, or sends no message
    """
    name = getattr(verifier, "model", type(verifier).__name__)
    shape = {"closed_book": closed_book, "question_type": item.type, "n_options": item.n_options}
    try:
        result = verifier.chat(
            messages,
            schema=verifier_schema(**shape),
            temperature=VERIFIER_TEMPERATURE,
            max_tokens=VERIFIER_MAX_TOKENS,
            seed=VERIFIER_SEED,
        )
    except LLMError:
        raise
    except httpx.HTTPError as e:
        raise LLMError(f"verifier {name!r} call failed: {type(e).__name__}: {e}") from e
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"verifier {name!r} sent a reply without a message ({e!r})") from e
    try:
        return result, parse_verdict(result.text, **shape), ""
    except ValueError as e:
        problem = f"Verifier reply unusable: {e}"
        if result.completion_tokens is not None and result.completion_tokens >= VERIFIER_MAX_TOKENS:
            problem += f" (it hit VERIFIER_MAX_TOKENS={VERIFIER_MAX_TOKENS})"
        return result, None, problem + f"; reply starts {quote_text(result.text, 120)}"


# ---------------------------------------------------------------------------------------------
# All checks


def run_checks(
    items: list[MCQItem],
    chunk_indexes: list[int],
    chunks: list[Chunk],
    lang: str,
    *,
    verifier: LLMClient | None = None,
    embedder=None,
    closed_book: bool = True,
    on_progress: Callable[[str, int, int], None] | None = None,
    stats: CheckStats | None = None,
    duplicates: bool = True,
    final_attempt: bool = True,
    question_lang: str | None = None,
) -> list[ItemReport]:
    """
    Runs every check on a set of items.

    Phases, in order, so each model loads once: code checks (evidence, evidence_length, language,
    banned_option, length_cue, stem_echo), then with-chunk verifier calls in chunk order, then
    closed-book calls (needs_lesson and standalone), then one embedding batch for duplicates.
    Without a verifier, answerable, single_answer, needs_lesson and standalone are absent from the
    reports (without closed_book, needs_lesson and standalone are); without an embedder, duplicate
    compares stems only. With duplicates=False the duplicate check is absent too, for callers that
    judge duplicates against their own kept set (qgen.pipeline.recheck_duplicates): comparing a
    whole batch here would let a rejected item, or one from another document, reject a good one.

    @param items the items, in job order
    @param chunk_indexes for each item, the position of its chunk in chunks
    @param chunks the lesson's chunks
    @param lang the lesson's language, "th" or "en"
    @param verifier the verifier model client, or None to skip verifier checks
    @param embedder a qgen.embed.Embedder, or None for stem-only duplicate checks
    @param closed_book whether to run the closed-book call (one more call per item), which hosts
        the standalone reject check and the needs_lesson warning
    @param on_progress called as on_progress(phase, done, total) after each step, with phase one
        of "code", "verify", "closed_book", "duplicate"
    @param stats if given, filled with seconds per phase and verifier token counts
    @param duplicates whether to run the duplicate check (the "duplicate" phase)
    @param final_attempt false while a repair round can still follow: a form mismatch then
        rejects (and drives the repair); on the last attempt it only warns (check_form)
    @param question_lang the items' language when it is not the lesson's (JobRequest.question_lang),
        or None: the wording checks expect it, the evidence stays matched in lang
    @return one report per item, in input order
    @throws ValueError if lang or question_lang is unknown, the lists differ in length, or a chunk
        index is out of range
    @throws LLMError if the verifier or the embedder server fails
    """
    require_language(lang)
    qlang = question_lang or lang
    require_language(qlang)
    if len(items) != len(chunk_indexes):
        raise ValueError(f"{len(items)} items but {len(chunk_indexes)} chunk indexes")
    for index in chunk_indexes:
        if not 0 <= index < len(chunks):
            raise ValueError(f"chunk index {index} is out of range for {len(chunks)} chunks")
    stats = stats if stats is not None else CheckStats()
    total = len(items)

    def progress(phase: str, done: int) -> None:
        """
        @param phase the phase that advanced
        @param done steps finished in that phase
        """
        if on_progress is not None:
            on_progress(phase, done, total)

    reports: list[ItemReport] = []
    for done, (item, chunk_index) in enumerate(zip(items, chunk_indexes), 1):
        started = time.perf_counter()
        match = ground.locate_evidence(item.evidence, chunks[chunk_index], lang)
        checks = [_evidence_result(match), check_evidence_length(match)]
        span = match.span if match is not None and match.found else None
        grounded = time.perf_counter()
        checks += check_surface(item, qlang, lang)
        form = check_form(item, qlang, final=final_attempt)
        if form is not None:
            checks.append(form)
        stats.add_seconds("evidence", grounded - started)
        stats.add_seconds("surface", time.perf_counter() - grounded)
        reports.append(ItemReport(item, chunk_index, checks, span))
        progress("code", done)

    if verifier is not None:
        in_chunk_order = sorted(range(total), key=chunk_indexes.__getitem__)
        for done, i in enumerate(in_chunk_order, 1):
            started = time.perf_counter()
            results, reply, unusable = _verify_with_chunk(
                verifier, items[i], chunks[chunk_indexes[i]], lang
            )
            stats.add_seconds("verify", time.perf_counter() - started)
            stats.add_call(reply, unusable)
            reports[i].checks += results
            progress("verify", done)
        if closed_book:
            for done, i in enumerate(in_chunk_order, 1):
                started = time.perf_counter()
                results, reply, unusable = _verify_closed_book(verifier, items[i], lang)
                stats.add_seconds("closed_book", time.perf_counter() - started)
                stats.add_call(reply, unusable)
                reports[i].checks += results
                progress("closed_book", done)

    if not duplicates:
        return reports
    started = time.perf_counter()
    duplicate_results = check_duplicates(
        items, embedder, threshold=DUPLICATE_THRESHOLD, key_threshold=DUPLICATE_KEY_THRESHOLD
    )
    stats.add_seconds("duplicate", time.perf_counter() - started)
    stats.embedded_texts += 2 * total if embedder is not None else 0
    for report, result in zip(reports, duplicate_results):
        report.checks.append(result)
    progress("duplicate", total)
    return reports


def repair_feedback(report: ItemReport, lang: str) -> str:
    """
    Turns an item's failed checks into short instructions for regenerating it.

    Each failure becomes one line: what the check measured, then what to do
    (REPAIR_INSTRUCTIONS). The instructions are in English for both languages; the item's own
    text is quoted as written. Warnings are left out.

    @param report the item's report
    @param lang the item's language, "th" or "en" (the question language, which is the lesson's
           unless the request asked for another)
    @return the feedback text, or "" if the item passed
    @throws ValueError if lang is not "th" or "en"
    """
    require_language(lang)
    failures = report.failures
    if not failures:
        return ""
    item = report.item
    what = "statement" if item.type is QuestionType.TRUE_FALSE else "question"
    lines = [f"A check rejected this {what}: {quote_text(item.stem, 160)}. Fix these problems:"]
    instructions = {QuestionType.SINGLE: REPAIR_INSTRUCTIONS,
                    QuestionType.MULTI: MULTI_REPAIR_INSTRUCTIONS,
                    QuestionType.TRUE_FALSE: TRUE_FALSE_REPAIR_INSTRUCTIONS}[item.type]
    true_false = " / ".join(f'"{word}"' for word in TRUE_FALSE_OPTIONS[lang])
    for failure in failures:
        if failure.name == FORM and item.form is not None:
            instruction = (f"Ask it as a {forms.form_name(item.form)} question: "
                           f"{forms.form_instruction(item.form, lang)}.")
        else:
            instruction = instructions.get(failure.name, "")
        instruction = instruction.format(
            language_rule=LANGUAGE_RULES[lang], banned_examples=BANNED_OPTION_EXAMPLES[lang],
            n_options=_count_word(item.n_options), true_false=true_false,
        ) if failure.name != FORM else instruction
        detail = failure.detail.rstrip(".")
        lines.append(f"- {detail}. {instruction}".rstrip())
    return "\n".join(lines)


def _count_word(n: int) -> str:
    """
    @param n an option count
    @return it in words for 2-6 ("four"), else as digits
    """
    return {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}.get(n, str(n))


def _option(item: MCQItem, index: int) -> str:
    """
    @param item an item
    @param index an option index
    @return the option's label and quoted text, e.g. 'B "Mitochondria"'
    """
    return f"{OPTION_LABELS[index]} {quote_text(item.options[index])}"


def _options(item: MCQItem, indexes: Sequence[int]) -> str:
    """
    @param item an item
    @param indexes option indexes
    @return their labels and quoted texts, comma separated
    """
    return ", ".join(_option(item, index) for index in indexes)


def quote_text(text: str, limit: int = 80) -> str:
    """
    @param text any text
    @param limit most characters to keep
    @return the text on one line, shortened with an ellipsis if needed, in double quotes
    """
    flat = " ".join(text.split())
    if len(flat) > limit:
        flat = flat[: limit - 1].rstrip() + "\u2026"
    return f'"{flat}"'


def require_language(lang: str) -> None:
    """
    @param lang a language code
    @throws ValueError if lang is not "th" or "en"
    """
    if lang not in LANGUAGES:
        raise ValueError(f"lang must be 'th' or 'en', got {lang!r}")


# Former private names, kept as aliases for code written against them.
_ask = ask_verifier
_letter_counts = letter_counts
_quote = quote_text
_require_language = require_language
_without_terms = without_terms
