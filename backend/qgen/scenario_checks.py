"""
Checks of scenario sets (docs/design/scenario-sets.md): on each scenario before any question is written
on it, and on its questions.

The scenario (ScenarioCheck results, SCENARIO_CHECK_ORDER):

| check              | severity | what fails it                                                              |
|--------------------|----------|----------------------------------------------------------------------------|
| scenario_evidence  | reject   | a lesson_evidence quote not found in the scenario's chunks (qgen.ground)   |
| scenario_copy      | reject   | "new": over SCENARIO_MAX_COPIED_SHARE of it copied from the lesson; "lesson": the scenario is not a span of the lesson |
| scenario_language  | reject   | not in the lesson's language (share of Thai letters, as the item check)    |
| scenario_length    | reject   | outside qgen.schema.SCENARIO_WORD_LIMITS (Thai: THAI_SCENARIO_CHAR_LIMITS)  |
| scenario_grounded  | reject   | the verifier, reading the chunks and the scenario, finds a contradiction, or no lesson idea in it |
| scenario_distinct  | reject   | embedding cosine with an earlier scenario of the set >= SCENARIO_DISTINCT_THRESHOLD |

Its questions get the existing checks, adapted (run_question_checks), plus two new rejects:

- evidence: the lesson quote is found in the scenario's chunks and the scenario quote in the
  scenario; either may be empty, not both.
- answerable / single_answer: the with-chunk verifier prompts, reading the excerpt and the scenario.
- needs_lesson (warn) and standalone: the closed-book call with the scenario shown and the lesson
  hidden; a question may refer to "the scenario" and its people, because they are shown.
- uses_scenario: the lesson shown and the scenario hidden; a question the verifier answers with
  high confidence without the scenario, and that doesn't refer to its scenario (two of its own
  names, places or numbers, or "in this case"), belongs in a standalone set.
- scenario_leak: once a scenario's questions exist, one call per question; the scenario states its
  answer outright: the checker quotes the sentence, the quote is found in the scenario, and it
  holds at least LEAK_MIN_ANSWER_SHARE of the answer's content words.

Verifier failures follow qgen.checks: an unusable reply fails the check with "Verifier reply
unusable"; a server failure raises LLMError.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from qgen import ground
from qgen.checks import (
    ANSWERABLE,
    EVIDENCE,
    LANGUAGE_MAX_THAI_SHARE_EN,
    LANGUAGE_MIN_THAI_SHARE,
    LANGUAGE_NAMES,
    NEEDS_LESSON,
    REJECT,
    SCENARIO_LEAK,
    SINGLE_ANSWER,
    STANDALONE,
    STANDALONE_VERIFIER_STEPS,
    USES_SCENARIO,
    VERIFIER_MAX_TOKENS,
    VERIFIER_SEED,
    VERIFIER_TEMPERATURE,
    WARN,
    CheckResult,
    CheckStats,
    ItemReport,
    ask_verifier,
    check_evidence_length,
    check_form,
    check_surface,
    closed_book_results,
    content_words,
    format_question,
    letter_counts,
    parse_verdict,
    quote_text,
    require_language,
    verifier_schema,
    verifier_system_prompt,
    with_chunk_results,
    without_terms,
)
from qgen.embed import cosine_matrix
from qgen.llm import LLMClient, LLMError, LLMResult, Message
from qgen.schema import (
    SCENARIO_WORD_LIMITS,
    THAI_SCENARIO_CHAR_LIMITS,
    GeneratedScenario,
    MCQItem,
    QuestionType,
    ScenarioSource,
)
from qgen.text import Chunk, Span, detect_language, normalize, sentence_spans, visible_length, words

SCENARIO_EVIDENCE = "scenario_evidence"
SCENARIO_COPY = "scenario_copy"
SCENARIO_LANGUAGE = "scenario_language"
SCENARIO_LENGTH = "scenario_length"
SCENARIO_GROUNDED = "scenario_grounded"
SCENARIO_DISTINCT = "scenario_distinct"

SCENARIO_CHECK_ORDER = (SCENARIO_EVIDENCE, SCENARIO_COPY, SCENARIO_LANGUAGE, SCENARIO_LENGTH,
                        SCENARIO_GROUNDED, SCENARIO_DISTINCT)
"""Every scenario check, in the order they are reported."""

SCENARIO_VERIFIER_PROMPT_VERSION = "scenario-verify-v1"
"""Changes whenever a scenario verifier prompt below changes."""

SCENARIO_COPY_SENTENCE_SCORE = 0.95
"""A sentence of a "new" scenario counts as copied when it matches the lesson this well."""

SCENARIO_MAX_COPIED_SHARE = 0.5
"""
Most of a "new" scenario's characters that may sit in copied sentences: it must tell a new case,
not retell the lesson (one quoted rule is fine, a copied paragraph is not).
"""

SCENARIO_DISTINCT_THRESHOLD = 0.9
"""
Cosine (scenario texts, the duplicate check's embedder) at or above which a scenario repeats an
earlier one of the set. Two scenarios on one lesson share its terms, so this sits above the
question duplicate threshold (0.85); not measured yet.
"""

USES_SCENARIO_CONFIDENT = frozenset({"high"})
"""Confidence levels at which an answer found without the scenario fails uses_scenario."""

GROUNDED_REASONING_MAX_CHARS = 600
"""maxLength of the grounded call's reasoning."""

GROUNDED_PROMPT = (
    "You check a scenario written for exam questions against a lesson excerpt. The scenario may "
    "invent people, places, names and numbers; that is fine. Judge only whether what it says "
    "about how things work agrees with the excerpt. The excerpt and the scenario may be in Thai "
    "or English.\n"
    "1. In `reasoning`, say in one or two short English sentences which ideas of the excerpt the "
    "scenario uses and whether anything in it disagrees with the excerpt.\n"
    "2. In `contradicts_lesson`, give true if any fact, rule, cause or effect in the scenario "
    "contradicts the excerpt, and false otherwise.\n"
    "3. In `uses_lesson`, give true if the scenario is a case of at least one idea the excerpt "
    "teaches, and false if it has nothing to do with the excerpt.\n"
    "Reply with JSON only."
)
"""System prompt of the scenario_grounded call."""

SCENARIO_CONTEXT_NOTE = (
    "The question goes with a scenario that the student reads first; the scenario comes after "
    "the excerpt. Judge each option by the excerpt applied to the scenario.\n"
)
"""Added before "Reply with JSON only." of the with-chunk verifier prompts for scenario questions."""

SCENARIO_STANDALONE_STEPS = (
    "4. In `context_reason`, name in a few English words what the {question} is about and where "
    "a student finds it explained: in the scenario, in the {question}, or nowhere that is shown.\n"
    "5. In `self_contained`, give true if a student who has the scenario in front of them can "
    "understand the {question}; its mentions of \"the scenario\" and of the scenario's people, "
    "places and events count as explained, because the scenario is shown. Give false only if it "
    "refers to \"the example\", \"the table\", \"the above\", a slide, or a name or step that "
    "neither the {question} nor the scenario explains.\n"
    "6. In `example_trivia`, give true only if the {question} is about an incidental detail of the "
    "scenario (a name, a date, a colour) that no lesson idea decides. If it asks the student to "
    "apply or explain an idea, give false.\n"
)
"""
The stand-alone steps of the closed-book prompts when the scenario is shown, worded positively:
with "give false if ..., otherwise true", gemma3:4b wrote "true" as its reason and false as its
verdict for questions it had just answered from the scenario (observed in local scenario-set runs).
"""

_NO_LESSON = "there is no lesson to read."
_SCENARIO_ONLY = "there is no lesson to read, only the scenario the question goes with."

USES_SCENARIO_PROMPT = (
    "Answer an exam question using only the lesson excerpt. The question was written to go with "
    "a scenario that you are not shown. The excerpt and the question may be in Thai or English.\n"
    "1. In `reasoning`, explain in at most two short English sentences how you chose.\n"
    "2. {answer}\n"
    "3. In `confidence`, say \"high\" only if the excerpt and the question alone settle the "
    "answer, \"medium\" if you think so but the missing scenario might change it, and \"low\" if "
    "you are guessing.\n"
    "Reply with JSON only."
)
"""System prompt of the uses_scenario call ({answer}: the type's answer step)."""

USES_SCENARIO_ANSWER = {
    QuestionType.SINGLE: "In `best_option`, give the letter of the option you think is correct.",
    QuestionType.MULTI: "In `supported`, give each letter true if you think that option is a "
                        "right answer.",
    QuestionType.TRUE_FALSE: "In `verdict`, give \"true\" or \"false\".",
}
"""The answer step of the uses_scenario prompt per question type."""

LEAK_PROMPT = (
    "You check one exam question that goes with a scenario. Students read the scenario, then "
    "answer the question from what they learned in a lesson. The question leaks when the "
    "scenario itself states its correct answer, so a student can copy the answer from the "
    "scenario without using the lesson. The scenario and the question may be in Thai or English.\n"
    "1. In `reasoning`, say in one or two short English sentences where the correct answer comes "
    "from: a sentence of the scenario, or a lesson idea applied to the scenario.\n"
    "2. In `quote`, copy word for word the sentence of the scenario that states the correct "
    "answer; write an empty string if no sentence of the scenario states it.\n"
    "3. In `states_answer`, give true if you copied such a sentence, and false otherwise.\n"
    "Reply with JSON only."
)
"""
System prompt of the scenario_leak call, one per question once all of its scenario's questions
exist. A first version judged a scenario's questions in one call with a true/false per question;
gemma3:4b marked every question of every scenario as leaking, also where the scenario does not
say the answer (observed in local scenario-set runs). One question per call, with the leaking sentence quoted
and found in the scenario by code, keeps a rubber stamp from rejecting good questions.
"""

LEAK_QUOTE_MAX_CHARS = 400
"""maxLength of the leak call's quote."""

LEAK_MIN_ANSWER_SHARE = 0.5
"""
Share of the answer's content words (qgen.checks.content_words; a true/false item's statement)
that the quoted scenario sentence must hold for a leak. gemma3:4b also quoted sentences that only
mention the question's subject ("sunflowers grow larger" for the answer "they undergo more
photosynthesis in full sun"); a sentence that states the answer repeats most of its words.
"""


def answer_share(item: MCQItem, quote: str, lang: str) -> float:
    """
    @param item a scenario question
    @param quote a sentence of its scenario
    @param lang the lesson language
    @return the share of the answer's content words (the keys; a true/false item's statement)
            that the sentence holds, 0 when the answer has none
    """
    answer = item.stem if item.type is QuestionType.TRUE_FALSE else " ".join(item.correct_answers)
    words_of_answer = content_words(answer, lang)
    if not words_of_answer:
        return 0.0
    return len(words_of_answer & content_words(quote, lang)) / len(words_of_answer)

SCENARIO_REPAIR_INSTRUCTIONS = {
    SCENARIO_EVIDENCE: "Copy each lesson_evidence quote word for word from one sentence of the excerpt.",
    SCENARIO_COPY: {
        "new": "Tell a new case in your own words instead of copying the excerpt's sentences.",
        "lesson": "Copy the example word for word as one unbroken span of the excerpt.",
    },
    SCENARIO_LANGUAGE: "Write the title and the scenario {language_rule}.",
    SCENARIO_LENGTH: "Make the scenario {length}.",
    SCENARIO_GROUNDED: "Keep every fact, rule, cause and effect as the excerpt states it; invent "
                       "only the people, places and numbers.",
    SCENARIO_DISTINCT: "Use other ideas of the excerpt, or another kind of situation, than the "
                       "set's other scenarios.",
}
"""One instruction per scenario check, appended to its detail in scenario_feedback."""

LENGTH_RULES = {
    "en": f"{SCENARIO_WORD_LIMITS[0]} to {SCENARIO_WORD_LIMITS[1]} words long",
    "th": f"{THAI_SCENARIO_CHAR_LIMITS[0]} to {THAI_SCENARIO_CHAR_LIMITS[1]} Thai characters long",
}
"""The length rule in feedback, per language."""

LANGUAGE_RULES = {"th": "in Thai (English technical terms are fine)", "en": "in English only"}
"""The language rule in feedback, per language."""


@dataclass(frozen=True)
class ScenarioContext:
    """
    What a scenario question is checked against.

    @param scenario_id the scenario's id (MCQItem.scenario_id)
    @param title its title
    @param text the scenario
    @param chunks its lesson chunks, main chunk first
    @param chunk_index the main chunk's position in the lesson (ItemReport.chunk_index)
    """

    scenario_id: str
    title: str
    text: str
    chunks: tuple[Chunk, ...]
    chunk_index: int


# ---------------------------------------------------------------------------------------------
# The scenario


def scenario_code_checks(scenario: GeneratedScenario, chunks: Sequence[Chunk], lang: str,
                         source: ScenarioSource | str,
                         question_lang: str | None = None) -> list[CheckResult]:
    """
    The code checks of one scenario: evidence, copy, language and length.

    @param scenario the scenario as the model wrote it
    @param chunks its lesson chunks
    @param lang the lesson language, which the lesson_evidence quotes are in
    @param source "new" or "lesson"
    @param question_lang the language the scenario is written in, or None for lang: the language
           and length checks expect it
    @return the four results, in SCENARIO_CHECK_ORDER
    @throws ValueError if lang or question_lang is unknown
    """
    require_language(lang)
    qlang = question_lang or lang
    require_language(qlang)
    return [_evidence_check(scenario, chunks, lang),
            _copy_check(scenario, chunks, lang, source, qlang),
            _language_check(scenario, qlang), _length_check(scenario.scenario, qlang)]


def _best_match(text: str, chunks: Sequence[Chunk], lang: str) -> ground.EvidenceMatch | None:
    """
    @param text a quote
    @param chunks the chunks it may come from
    @param lang the lesson language
    @return its best match over the chunks (by score), or None if nothing could be matched
    """
    matches = [m for m in (ground.locate_evidence(text, chunk, lang) for chunk in chunks) if m]
    return max(matches, key=lambda m: m.score, default=None)


def _evidence_check(scenario: GeneratedScenario, chunks: Sequence[Chunk], lang: str) -> CheckResult:
    """
    @return scenario_evidence: every lesson_evidence quote is found in the chunks
    """
    missing, scores = [], []
    for quote in scenario.lesson_evidence:
        match = _best_match(quote, chunks, lang)
        scores.append(match.score if match else 0.0)
        if match is None or not match.found:
            missing.append((quote, match.score if match else 0.0))
    if not missing:
        return CheckResult(SCENARIO_EVIDENCE, True, REJECT,
                           f"All {len(scores)} lesson quotes found in the excerpt", min(scores))
    quote, score = missing[0]
    return CheckResult(SCENARIO_EVIDENCE, False, REJECT,
                       f"{len(missing)} of {len(scores)} lesson quotes were not found in the excerpt, "
                       f"e.g. {quote_text(quote)} (best match {score:.0%}, at least "
                       f"{ground.EVIDENCE_MIN_SCORE:.0%} needed)", min(scores))


def _copy_check(scenario: GeneratedScenario, chunks: Sequence[Chunk], lang: str,
                source: ScenarioSource | str, scenario_lang: str | None = None) -> CheckResult:
    """
    @param scenario_lang the scenario's language (its sentences are split by it), None for lang
    @return scenario_copy: a "lesson" scenario is a span of the lesson; a "new" one copies at most
            SCENARIO_MAX_COPIED_SHARE of its characters in whole sentences
    """
    text = scenario.scenario
    if ScenarioSource(source) is ScenarioSource.LESSON:
        match = _best_match(text, chunks, lang)
        score = match.score if match else 0.0
        if match is not None and match.found:
            return CheckResult(SCENARIO_COPY, True, REJECT,
                               f"The example is copied from the excerpt ({score:.0%} match)", score)
        return CheckResult(SCENARIO_COPY, False, REJECT,
                           f"The example is not copied from the excerpt (best match {score:.0%}, at "
                           f"least {ground.EVIDENCE_MIN_SCORE:.0%} needed)", score)
    copied = total = 0
    normalized = normalize(text)
    for span in sentence_spans(normalized, scenario_lang or lang):
        sentence = normalized[span.start:span.end]
        length = len(ground.match_key(sentence))
        total += length
        match = _best_match(sentence, chunks, lang) if length >= ground.EVIDENCE_MIN_CHARS else None
        if match is not None and match.score >= SCENARIO_COPY_SENTENCE_SCORE:
            copied += length
    share = copied / total if total else 0.0
    if share <= SCENARIO_MAX_COPIED_SHARE:
        return CheckResult(SCENARIO_COPY, True, REJECT,
                           f"{share:.0%} of the scenario is copied from the excerpt", share)
    return CheckResult(SCENARIO_COPY, False, REJECT,
                       f"{share:.0%} of the scenario is copied from the excerpt (at most "
                       f"{SCENARIO_MAX_COPIED_SHARE:.0%})", share)


def _language_check(scenario: GeneratedScenario, lang: str) -> CheckResult:
    """
    @return scenario_language: the title and the text are in the lesson's language
    """
    text = f"{scenario.title}\n{scenario.scenario}"
    thai, latin, other = letter_counts(text if lang == "en" else without_terms(text))
    letters = thai + latin + len(other)
    share = thai / letters if letters else (1.0 if lang == "th" else 0.0)
    if other:
        return CheckResult(SCENARIO_LANGUAGE, False, REJECT,
                           f"The scenario has {len(other)} letter(s) from another script", None)
    if lang == "en":
        passed = share <= LANGUAGE_MAX_THAI_SHARE_EN
        detail = f"{share:.0%} of the letters are Thai"
        return CheckResult(SCENARIO_LANGUAGE, passed, REJECT,
                           detail if passed else f"The scenario is not in English: {detail}", 1 - share)
    passed = share >= LANGUAGE_MIN_THAI_SHARE
    detail = f"{share:.0%} of the letters are Thai"
    return CheckResult(SCENARIO_LANGUAGE, passed, REJECT,
                       detail if passed else f"The scenario is not in Thai: {detail}", share)


def scenario_length(text: str, lang: str) -> int:
    """
    @param text a scenario
    @param lang the lesson language
    @return its length as the limits count it: words (English) or visible characters (Thai)
    """
    if lang == "th":
        return visible_length("".join(text.split()))
    return len(words(text, "en"))


def _length_check(text: str, lang: str) -> CheckResult:
    """
    @return scenario_length: within SCENARIO_WORD_LIMITS (Thai: THAI_SCENARIO_CHAR_LIMITS)
    """
    low, high = THAI_SCENARIO_CHAR_LIMITS if lang == "th" else SCENARIO_WORD_LIMITS
    unit = "Thai characters" if lang == "th" else "words"
    n = scenario_length(text, lang)
    if low <= n <= high:
        return CheckResult(SCENARIO_LENGTH, True, REJECT, f"{n} {unit} ({low} to {high})", float(n))
    side = "short" if n < low else "long"
    return CheckResult(SCENARIO_LENGTH, False, REJECT,
                       f"The scenario is too {side}: {n} {unit} ({low} to {high} needed)", float(n))


def grounded_schema() -> dict[str, Any]:
    """
    @return the JSON schema of the scenario_grounded reply
    """
    properties = {"reasoning": {"type": "string", "maxLength": GROUNDED_REASONING_MAX_CHARS},
                  "contradicts_lesson": {"type": "boolean"}, "uses_lesson": {"type": "boolean"}}
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def grounded_messages(scenario: GeneratedScenario, chunks: Sequence[Chunk], lang: str) -> list[Message]:
    """
    @param scenario the scenario
    @param chunks its lesson chunks
    @param lang the lesson language
    @return the scenario_grounded call's messages: the excerpts, then the scenario
    """
    return [{"role": "system", "content": GROUNDED_PROMPT},
            {"role": "user", "content": f"{_excerpt_block(chunks, lang)}\n\n"
                                        f"Scenario:\n<<<\n{scenario.title}\n{scenario.scenario}\n>>>"}]


def verify_scenario_grounded(verifier: LLMClient, scenario: GeneratedScenario,
                             chunks: Sequence[Chunk], lang: str,
                             stats: CheckStats | None = None) -> CheckResult:
    """
    Asks the verifier whether the scenario contradicts the lesson and uses its ideas.

    @param verifier the verifier
    @param scenario the scenario
    @param chunks its lesson chunks
    @param lang the lesson language
    @param stats filled with the call's time and tokens when given
    @return scenario_grounded: passes when nothing contradicts the lesson and a lesson idea is used
    @throws LLMError if the server fails
    """
    started = time.perf_counter()
    result, data, problem = _ask_json(verifier, grounded_messages(scenario, chunks, lang), grounded_schema())
    if stats is not None:
        stats.add_seconds("scenario_grounded", time.perf_counter() - started)
        stats.add_call(result, data is None)
    if data is None:
        return CheckResult(SCENARIO_GROUNDED, False, REJECT, problem, None)
    try:
        contradicts, uses = _bool(data, "contradicts_lesson"), _bool(data, "uses_lesson")
    except ValueError as e:
        return CheckResult(SCENARIO_GROUNDED, False, REJECT, f"Verifier reply unusable: {e}", None)
    reasoning = quote_text(str(data.get("reasoning", "")), 200)
    if contradicts:
        return CheckResult(SCENARIO_GROUNDED, False, REJECT,
                           f"A checker reading the excerpt found that the scenario contradicts it; "
                           f"its reasoning: {reasoning}", 0.0)
    if not uses:
        return CheckResult(SCENARIO_GROUNDED, False, REJECT,
                           f"A checker found no idea of the excerpt at work in the scenario; its "
                           f"reasoning: {reasoning}", 0.0)
    return CheckResult(SCENARIO_GROUNDED, True, REJECT,
                       f"Agrees with the excerpt and uses its ideas; its reasoning: {reasoning}", 1.0)


def check_scenarios_distinct(texts: Sequence[str], embedder,
                             threshold: float = SCENARIO_DISTINCT_THRESHOLD,
                             titles: Sequence[str] | None = None) -> list[CheckResult]:
    """
    Rejects each scenario that repeats an earlier one of the set, by its text or by its title;
    the earlier one passes. Two scenarios of one set often came back with one title ("The Valley
    Bloom" twice, on texts the cosine passed; observed in local scenario-set runs), which the set page and
    the exports can't tell apart.

    @param texts the scenarios' texts, in set order
    @param embedder a qgen.embed.Embedder, or None to compare the texts' match keys only
    @param threshold the cosine at or above which a scenario repeats an earlier one
    @param titles the scenarios' titles in the same order, or None to compare texts only
    @return one scenario_distinct result per text; score is the highest cosine to an earlier one
    @throws LLMError if the embedder fails
    """
    title_keys = [ground.match_key(title) for title in titles] if titles is not None else None
    if title_keys is not None:
        early = check_scenarios_distinct(texts, embedder, threshold)
        results = []
        for i, result in enumerate(early):
            twin = next((j for j in range(i) if title_keys[j] and title_keys[j] == title_keys[i]),
                        None)
            if result.passed and twin is not None:
                result = CheckResult(SCENARIO_DISTINCT, False, REJECT,
                                     f"The title is the same as scenario {twin + 1}'s; give this "
                                     "scenario its own title and situation", result.score)
            results.append(result)
        return results
    keys = [ground.match_key(text) for text in texts]
    similarity = None
    if embedder is not None and texts:
        vectors = embedder.embed_documents(list(texts))
        similarity = cosine_matrix(vectors, vectors)
    results = []
    for i in range(len(texts)):
        same = next((j for j in range(i) if keys[j] == keys[i]), None)
        best = nearest = None
        if similarity is not None and i > 0:
            nearest = int(similarity[i, :i].argmax())
            best = float(similarity[i, nearest])
        if same is not None:
            results.append(CheckResult(SCENARIO_DISTINCT, False, REJECT,
                                       f"The scenario is the same as scenario {same + 1}'s", best))
        elif best is not None and best >= threshold:
            results.append(CheckResult(SCENARIO_DISTINCT, False, REJECT,
                                       f"The scenario is almost the same as scenario {nearest + 1} "
                                       f"(cosine {best:.3f}, limit {threshold:.2f})", best))
        else:
            detail = ("First scenario" if i == 0 else f"Most similar earlier scenario: {nearest + 1} "
                      f"(cosine {best:.3f})" if best is not None else "No earlier scenario with the same text")
            results.append(CheckResult(SCENARIO_DISTINCT, True, REJECT, detail, best))
    return results


def scenario_feedback(checks: Sequence[CheckResult], lang: str, source: ScenarioSource | str) -> str:
    """
    @param checks a scenario's check results
    @param lang the lesson language
    @param source "new" or "lesson"
    @return one line per failed reject check, with what to do (SCENARIO_REPAIR_INSTRUCTIONS); ""
            if none failed
    """
    failures = [c for c in checks if not c.passed and c.severity == REJECT]
    if not failures:
        return ""
    lines = ["A check rejected the previous scenario. Fix these problems:"]
    for failure in failures:
        instruction = SCENARIO_REPAIR_INSTRUCTIONS.get(failure.name, "")
        if isinstance(instruction, dict):
            instruction = instruction[ScenarioSource(source).value]
        instruction = instruction.format(language_rule=LANGUAGE_RULES[lang], length=LENGTH_RULES[lang])
        lines.append(f"- {failure.detail.rstrip('.')}. {instruction}".rstrip())
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The questions


def check_question_evidence(item: MCQItem, context: ScenarioContext, lang: str,
                            scenario_lang: str | None = None
                            ) -> tuple[CheckResult, Span | None, ground.EvidenceMatch | None]:
    """
    Checks a scenario question's quotes, each against its own source.

    @param item a scenario question (evidence: the lesson quote; evidence_scenario)
    @param context its scenario and chunks
    @param lang the lesson language
    @param scenario_lang the scenario's language (the question language), None for lang
    @return the evidence result, the lesson quote's span in the lesson text (or None), and the
            lesson quote's match (for evidence_length)
    """
    parts, scores, failed = [], [], []
    lesson_match = None
    if item.evidence:
        lesson_match = _best_match(item.evidence, context.chunks, lang)
        score = lesson_match.score if lesson_match else 0.0
        scores.append(score)
        if lesson_match is not None and lesson_match.found:
            parts.append(f"lesson quote found ({score:.0%})")
        else:
            failed.append(f"the lesson quote was not found in the excerpt (best match {score:.0%})")
    if item.evidence_scenario:
        pseudo = Chunk("scenario", 0, 0, len(context.text), context.text, None, 0)
        match = ground.locate_evidence(item.evidence_scenario, pseudo, scenario_lang or lang)
        score = match.score if match else 0.0
        scores.append(score)
        if match is not None and match.found:
            parts.append(f"scenario quote found ({score:.0%})")
        else:
            failed.append(f"the scenario quote was not found in the scenario (best match {score:.0%})")
    span = lesson_match.span if lesson_match is not None and lesson_match.found else None
    score = min(scores) if scores else 0.0
    if not scores:
        return CheckResult(EVIDENCE, False, REJECT, "The question quotes neither the lesson nor "
                           "the scenario", 0.0), None, None
    if failed:
        detail = "; ".join(failed)
        return (CheckResult(EVIDENCE, False, REJECT, f"{detail[0].upper()}{detail[1:]} (at least "
                            f"{ground.EVIDENCE_MIN_SCORE:.0%} needed)", score), span, lesson_match)
    return CheckResult(EVIDENCE, True, REJECT, "; ".join(parts).capitalize(), score), span, lesson_match


def with_context_messages(item: MCQItem, context: ScenarioContext, lang: str) -> list[Message]:
    """
    Builds the answerable and single_answer verifier call for a scenario question.

    @param item the question to check
    @param context the scenario and the lesson excerpts it was written from
    @param lang the lesson language ("th" or "en"), used for the excerpt labels
    @return the messages: the type's verifier prompt with SCENARIO_CONTEXT_NOTE, then the
            excerpts, the scenario and the question
    """
    system = verifier_system_prompt(item).replace("Reply with JSON only.",
                                                  SCENARIO_CONTEXT_NOTE + "Reply with JSON only.")
    user = (f"{_excerpt_block(context.chunks, lang)}\n\n{_scenario_block(context)}\n\n"
            f"{format_question(item)}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def scenario_closed_book_messages(item: MCQItem, context: ScenarioContext) -> list[Message]:
    """
    Builds the closed-book verifier call for a scenario question, with the scenario shown.

    The call backs the needs_lesson and standalone checks.

    @param item the question to check
    @param context the scenario the question goes with
    @return the messages: the type's closed-book prompt with SCENARIO_STANDALONE_STEPS, then the
            scenario and the question
    """
    question = "statement" if item.type is QuestionType.TRUE_FALSE else "question"
    system = verifier_system_prompt(item, closed_book=True)
    system = system.replace(STANDALONE_VERIFIER_STEPS.format(question=question),
                            SCENARIO_STANDALONE_STEPS.format(question=question))
    system = system.replace(_NO_LESSON, _SCENARIO_ONLY)
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"{_scenario_block(context)}\n\n{format_question(item)}"}]


def uses_scenario_messages(item: MCQItem, context: ScenarioContext, lang: str) -> list[Message]:
    """
    Builds the uses_scenario call, which shows the excerpts and the question without the scenario.

    @param item the question to check
    @param context the scenario context whose excerpts are shown
    @param lang the lesson language ("th" or "en"), used for the excerpt labels
    @return the messages for the call
    """
    return [{"role": "system", "content": USES_SCENARIO_PROMPT.format(answer=USES_SCENARIO_ANSWER[item.type])},
            {"role": "user", "content": f"{_excerpt_block(context.chunks, lang)}\n\n{format_question(item)}"}]


def uses_scenario_schema(item: MCQItem) -> dict[str, Any]:
    """
    Builds the reply schema of the uses_scenario call.

    @param item the question to check; its type and option count shape the schema
    @return the closed-book reply schema of the item's type without the stand-alone fields
    """
    schema = verifier_schema(closed_book=True, question_type=item.type, n_options=item.n_options)
    for name in ("context_reason", "self_contained", "example_trivia"):
        schema["properties"].pop(name)
    schema["required"] = list(schema["properties"])
    return schema


SCENARIO_POINTERS = {
    "en": ("the scenario", "this scenario", "in this case", "this case", "the case above"),
    "th": ("สถานการณ์", "กรณีนี้", "ครั้งนี้", "ดังกล่าว", "เหตุการณ์นี้"),
}
"""Phrases (lower case) by which a question points at the scenario it goes with."""

_EN_STOPWORDS = frozenset(
    "about above after again also because been before being between both could does doing during "
    "each from have having into more most other over same should some such than that their them "
    "then there these they this those through under until very were what when where which while "
    "with would your".split())


def _is_stopword(word: str, lang: str) -> bool:
    """
    @param word a lower-case token (qgen.text.words)
    @param lang the lesson language
    @return true for a function word that says nothing about the scenario
    """
    if any("฀" <= ch <= "๿" for ch in word):
        from pythainlp.corpus import thai_stopwords
        return word in thai_stopwords() or len(word) < 2
    return word in _EN_STOPWORDS or (len(word) < 4 and not word[:1].isdigit())


def scenario_terms(context: ScenarioContext, lang: str) -> set[str]:
    """
    @param context the scenario and its lesson chunks
    @param lang the lesson language
    @return the scenario's own words: tokens of its title and text that no chunk of its lesson
            uses and that are not function words (names, places, numbers, the case's things)
    """
    lesson = {w for chunk in context.chunks for w in words(chunk.text, lang)}
    return {w for w in words(f"{context.title} {context.text}", lang)
            if w not in lesson and not _is_stopword(w, lang)}


MIN_SCENARIO_TERMS = 2
"""
Scenario words (scenario_terms) a question must use to count as about its scenario. One word is
often dressing ("the windowsill plant's leaf cells" for pure lesson recall); every question of the
local scenario-set runs that really asked about its case used two or more, or pointed at it.
"""


def references_scenario(item: MCQItem, context: ScenarioContext, lang: str) -> bool:
    """
    @param item a scenario question
    @param context its scenario and lesson chunks
    @param lang the lesson language
    @return true if the question points at its scenario ("in this case") or uses at least
            MIN_SCENARIO_TERMS of the scenario's own words (scenario_terms)
    """
    stem = item.stem.lower()
    if any(pointer in stem for pointer in SCENARIO_POINTERS.get(lang, ()) + SCENARIO_POINTERS["en"]):
        return True
    return len(set(words(item.stem, lang)) & scenario_terms(context, lang)) >= MIN_SCENARIO_TERMS


def uses_scenario_result(item: MCQItem, verdict, refers: bool = False) -> CheckResult:
    """
    Fails a question that the checker answers from the lesson alone, with a confidence in
    USES_SCENARIO_CONFIDENT, and that does not refer to its scenario. A question about the
    scenario's own case passes even when the lesson settles its answer: applying a lesson idea to
    the case is what a scenario question is for. (gemma3:4b answered most such questions from the
    lesson with high confidence, and the check rejected 8 of 12 questions, most of them about
    their scenario, in local scenario-set runs.)

    @param item a scenario question
    @param verdict its uses_scenario verdict (closed-book shape)
    @param refers whether the question refers to its scenario (references_scenario)
    @return uses_scenario
    """
    if item.type is QuestionType.TRUE_FALSE:
        picked = verdict.truth == ("true" if item.is_true else "false")
    elif item.type is QuestionType.MULTI:
        picked = verdict.correct == set(item.answer_indices)
    else:
        picked = verdict.best == item.answer_index
    reason = quote_text(verdict.reasoning, 200)
    if picked and verdict.confidence in USES_SCENARIO_CONFIDENT and refers:
        return CheckResult(USES_SCENARIO, True, REJECT,
                           "It asks about the scenario's own case; the lesson settles the answer, so "
                           "it applies a lesson idea to the case", 1.0)
    if picked and verdict.confidence in USES_SCENARIO_CONFIDENT:
        return CheckResult(USES_SCENARIO, False, REJECT,
                           f"A checker answered it from the lesson alone, without the scenario, with "
                           f"{verdict.confidence} confidence, so it belongs in a standalone set; its "
                           f"reasoning: {reason}", 0.0)
    detail = (f"Without the scenario the checker {'found the key' if picked else 'missed the key'} "
              f"({verdict.confidence} confidence)")
    return CheckResult(USES_SCENARIO, True, REJECT, detail, 1.0)


def run_question_checks(
    items: list[MCQItem],
    contexts: list[ScenarioContext],
    lang: str,
    *,
    verifier: LLMClient | None = None,
    closed_book: bool = True,
    stats: CheckStats | None = None,
    final_attempt: bool = True,
    on_progress: Callable[[str, int, int], None] | None = None,
    question_lang: str | None = None,
) -> list[ItemReport]:
    """
    Runs every per-question check on scenario questions (not scenario_leak or duplicate, which
    judge a scenario's questions together: check_leaks, qgen.pipeline.recheck_duplicates).

    Phases, so each model loads once: code checks; with-context verifier calls (answerable,
    single_answer); closed-book calls with the scenario shown (needs_lesson, standalone) when
    closed_book; uses_scenario calls (lesson without the scenario).

    @param items the questions
    @param contexts each question's scenario context, aligned with items
    @param lang the lesson language
    @param verifier the verifier, or None for the code checks only
    @param closed_book whether to run the closed-book call (standalone, needs_lesson)
    @param stats filled with seconds per phase and verifier tokens when given
    @param final_attempt false while a repair can follow (the form check then rejects)
    @param on_progress called as on_progress(phase, done, total)
    @param question_lang the language of the questions and their scenarios, or None for lang
    @return one report per item; chunk_index is the scenario's main chunk
    @throws ValueError if lang or question_lang is unknown or the lists differ in length
    @throws LLMError if the verifier server fails
    """
    require_language(lang)
    qlang = question_lang or lang
    require_language(qlang)
    if len(items) != len(contexts):
        raise ValueError(f"{len(items)} items but {len(contexts)} contexts")
    stats = stats if stats is not None else CheckStats()
    total = len(items)

    def progress(phase: str, done: int) -> None:
        """
        @param phase the phase that advanced
        @param done steps finished in it
        """
        if on_progress is not None:
            on_progress(phase, done, total)

    reports = []
    for done, (item, context) in enumerate(zip(items, contexts), 1):
        started = time.perf_counter()
        evidence, span, match = check_question_evidence(item, context, lang, qlang)
        checks = [evidence, check_evidence_length(match)]
        checks += check_surface(item, qlang, lang)
        form = check_form(item, qlang, final=final_attempt)
        if form is not None:
            checks.append(form)
        stats.add_seconds("evidence", time.perf_counter() - started)
        reports.append(ItemReport(item, context.chunk_index, checks, span))
        progress("code", done)
    if verifier is None:
        return reports
    phases = [("verify", lambda item, c: with_context_messages(item, c, lang), False)]
    if closed_book:
        phases.append(("closed_book", scenario_closed_book_messages, True))
    phases.append(("uses_scenario", lambda item, c: uses_scenario_messages(item, c, lang), None))
    for phase, build, closed in phases:
        for done, (item, context, report) in enumerate(zip(items, contexts, reports), 1):
            started = time.perf_counter()
            messages = build(item, context)
            if closed is None:
                result, data, problem = _ask_json(verifier, messages, uses_scenario_schema(item))
                verdict = None
                if data is not None:
                    try:
                        verdict = parse_verdict(result.text, closed_book=True, question_type=item.type,
                                                n_options=item.n_options)
                    except ValueError as e:
                        problem = f"Verifier reply unusable: {e}"
                results = ([uses_scenario_result(item, verdict,
                                                 references_scenario(item, context, qlang))]
                           if verdict is not None else
                           [CheckResult(USES_SCENARIO, False, REJECT, problem, None)])
                unusable = verdict is None
            else:
                result, verdict, problem = ask_verifier(verifier, messages, item, closed_book=closed)
                unusable = verdict is None
                if closed:
                    results = (closed_book_results(item, verdict) if verdict is not None else
                               [CheckResult(NEEDS_LESSON, False, WARN, problem, None),
                                CheckResult(STANDALONE, False, REJECT, problem, None)])
                else:
                    results = (with_chunk_results(item, verdict) if verdict is not None else
                               [CheckResult(ANSWERABLE, False, REJECT, problem, None),
                                CheckResult(SINGLE_ANSWER, False, REJECT, problem, None)])
            stats.add_seconds(phase, time.perf_counter() - started)
            stats.add_call(result, unusable)
            report.checks += results
            progress(phase, done)
    return reports


def leak_schema() -> dict[str, Any]:
    """
    @return the JSON schema of the scenario_leak reply: reasoning, the quote, the verdict
    """
    properties = {"reasoning": {"type": "string", "maxLength": GROUNDED_REASONING_MAX_CHARS},
                  "quote": {"type": "string", "maxLength": LEAK_QUOTE_MAX_CHARS},
                  "states_answer": {"type": "boolean"}}
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def leak_messages(item: MCQItem, context: ScenarioContext) -> list[Message]:
    """
    @param item one of the scenario's questions
    @param context the scenario
    @return the scenario_leak call: the scenario, then the question with its correct answer
    """
    if item.type is QuestionType.TRUE_FALSE:
        question = (f"Statement: {item.stem}\nCorrect answer: the statement is "
                    f"{'true' if item.is_true else 'false'}.")
    else:
        question = f"Question: {item.stem}\nCorrect answer: {'; '.join(item.correct_answers)}"
    return [{"role": "system", "content": LEAK_PROMPT},
            {"role": "user", "content": f"{_scenario_block(context)}\n\n{question}"}]


def check_leaks(verifier: LLMClient, items: Sequence[MCQItem], context: ScenarioContext,
                stats: CheckStats | None = None) -> list[CheckResult]:
    """
    Asks, question by question once all of a scenario's questions exist, whether the scenario
    states the answer outright. A leak counts only when the checker's quote is found in the
    scenario (qgen.ground), so a verdict without a real sentence behind it rejects nothing.

    @param verifier the verifier
    @param items the scenario's questions, in set order
    @param context the scenario
    @param stats filled with the calls' time and tokens when given
    @return one scenario_leak result per item; an unusable reply fails its item
    @throws LLMError if the server fails
    """
    pseudo = Chunk("scenario", 0, 0, len(context.text), context.text, None, 0)
    lang = detect_language(context.text)
    results = []
    for item in items:
        started = time.perf_counter()
        result, data, problem = _ask_json(verifier, leak_messages(item, context), leak_schema())
        if stats is not None:
            stats.add_seconds("scenario_leak", time.perf_counter() - started)
            stats.add_call(result, data is None)
        if data is not None:
            try:
                states = _bool(data, "states_answer")
                quote = data.get("quote", "")
                if not isinstance(quote, str):
                    raise ValueError(f"quote is {quote!r}, not a string")
            except ValueError as e:
                data, problem = None, f"Verifier reply unusable: {e}"
        if data is None:
            results.append(CheckResult(SCENARIO_LEAK, False, REJECT, problem, None))
            continue
        reasoning = quote_text(str(data.get("reasoning", "")), 200)
        match = ground.locate_evidence(quote, pseudo, lang) if quote.strip() else None
        found = match is not None and match.found
        share = answer_share(item, quote, lang) if states and found else 0.0
        if states and found and share >= LEAK_MIN_ANSWER_SHARE:
            results.append(CheckResult(SCENARIO_LEAK, False, REJECT,
                                       f"A checker found that the scenario states the answer "
                                       f"outright: {quote_text(quote, 160)} ({share:.0%} of the answer's "
                                       f"words); its reasoning: {reasoning}", 0.0))
        elif states and found:
            results.append(CheckResult(SCENARIO_LEAK, True, REJECT,
                                       f"A checker quoted {quote_text(quote, 120)}, but it holds only "
                                       f"{share:.0%} of the answer's words (a leak needs "
                                       f"{LEAK_MIN_ANSWER_SHARE:.0%})", 1.0 - share))
        elif states:
            results.append(CheckResult(SCENARIO_LEAK, True, REJECT,
                                       "A checker said the scenario states the answer, but its quote "
                                       "is not in the scenario, so it is not counted", 0.5))
        else:
            results.append(CheckResult(SCENARIO_LEAK, True, REJECT,
                                       "The scenario does not state the answer", 1.0))
    return results


# ---------------------------------------------------------------------------------------------
# Helpers


def _excerpt_block(chunks: Sequence[Chunk], lang: str) -> str:
    """
    @return the chunks as the verifier sees a lesson excerpt (one block, chunks separated by a
            blank line)
    """
    text = "\n\n".join(chunk.text for chunk in chunks)
    return f"Lesson excerpt ({LANGUAGE_NAMES[lang]}):\n<<<\n{text}\n>>>"


def _scenario_block(context: ScenarioContext) -> str:
    """
    @return the scenario as the verifier sees it
    """
    return f"Scenario (the student reads it first):\n<<<\n{context.title}\n{context.text}\n>>>"


def _bool(data: dict[str, Any], name: str) -> bool:
    """
    @return data[name]
    @throws ValueError if it is not a boolean
    """
    value = data.get(name)
    if not isinstance(value, bool):
        raise ValueError(f"{name} is {value!r}, not true or false")
    return value


def _ask_json(verifier: LLMClient, messages: list[Message], schema: dict[str, Any]
              ) -> tuple[LLMResult | None, dict[str, Any] | None, str]:
    """
    Sends one verifier call with its own schema and parses the reply as a JSON object.

    @return the raw reply, the parsed object (None if unusable), and why it is unusable
    @throws LLMError if the server can't be reached, errors or times out
    """
    name = getattr(verifier, "model", type(verifier).__name__)
    try:
        result = verifier.chat(messages, schema=schema, temperature=VERIFIER_TEMPERATURE,
                               max_tokens=VERIFIER_MAX_TOKENS, seed=VERIFIER_SEED)
    except LLMError:
        raise
    except httpx.HTTPError as e:
        raise LLMError(f"verifier {name!r} call failed: {type(e).__name__}: {e}") from e
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"verifier {name!r} sent a reply without a message ({e!r})") from e
    try:
        data = json.loads(result.text)
    except (json.JSONDecodeError, TypeError) as e:
        return result, None, f"Verifier reply unusable: not valid JSON ({e}); reply starts {quote_text(str(result.text), 120)}"
    if not isinstance(data, dict):
        return result, None, f"Verifier reply unusable: expected a JSON object, got {type(data).__name__}"
    return result, data, ""
