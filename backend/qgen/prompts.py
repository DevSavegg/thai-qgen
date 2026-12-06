"""
Generation prompts: the messages that ask the generator for one chunk's questions of one type.

Two styles share one output schema per call (qgen.schema.generated_set_schema(n, type, k)):

- "full" carries every item-writing rule of the question type. It is what a prompted model
  (Typhoon or Qwen3 out of the box, or the DeepSeek teacher) needs to write fair items.
- "short" is the minimal instruction the fine-tuned model is trained and served with: the field
  list, the excerpt, then "Write N questions in <language>:" with one level and difficulty per
  line (and the question form per line for single-answer questions, "true" or "false" per line
  for true/false statements). The fine-tune has to learn the
  rules from the training items instead. generation_messages(style="short") is the one function
  that writes it, both for the training rows (training/build_sft.py) and for serving.

Question forms (qgen.forms): a single-answer slot with a form gets it on its request line, with a
one-line instruction naming the question words of the lesson's language ("form: why (ask for a
cause ...; in Thai, use "เพราะเหตุใด" or "ทำไม")"), and the item echoes it in its "form" field.

One call asks for one question type and one option count (qgen.planner groups the slots so). Every
style of every type carries the stand-alone rule (STANDALONE_RULE, SHORT_STANDALONE_RULE): ask
about the concepts the lesson teaches, not incidental details of its examples, and write every
question so it makes sense without the slide. Apart from that rule, single-answer questions with
four options get the revision-4 prompts word for word.

Message layout ("per_type", the default), chosen for Ollama's prompt cache (it reuses the longest
prefix shared with the previous request, so a repeated prefix costs no prompt time):

1. system: the rules of the type and option count. Identical for every call of a style and type,
   so it is computed once (system_prompt is cached).
2. user, first part: lesson title, section heading and the excerpt. Identical for every call on
   the same chunk (a repair round or a regenerated item reuses it).
3. user, last part: the per-call request, i.e. the levels and difficulties, the language, then
   avoid_stems and feedback at the very end.

The "shared_prefix" layout (LAYOUTS; DeepSeek, which bills a cached prefix at a thirtieth of the
price) puts the rules of all three types in one system message that is byte-identical for every
call (shared_system_prompt), and starts the user message with the call's type and option count,
then the excerpt and the request. Its rules are the full style's, with n for the option count.

The prompts describe the fields in the order the model really writes them (write_order):
"sorted" is Ollama's (it builds its JSON grammar with the properties sorted alphabetically, so the
key comes first and the stem last; FIELD_ORDER), "declared" is the order qgen.schema declares
(evidence, stem, answers, rationale), which a backend that follows the schema or an example as
given keeps (DeepSeek's JSON mode, qgen.llm.DeepSeekClient.write_order).

Where to tune when an item is wrong:

- Not grounded, distractor also true, giveaway options, banned options: FULL_SYSTEM_PROMPT (single),
  MULTI_SYSTEM_TEMPLATE, TRUE_FALSE_SYSTEM_TEMPLATE.
- A field written badly (key copied as a whole sentence, rambling rationale): FIELD_GUIDE and its
  multi and true/false counterparts.
- Wrong Bloom's level or difficulty: BLOOM_DEFINITIONS, DIFFICULTY_DEFINITIONS and BLOOM_HINTS
  (the hint repeats the definition next to each requested item).
- Evidence not copied, distractors longer or shorter than the key, wrong language, a statement
  copied from the excerpt: the reminder at the end of the request (_FULL_REMINDER and its
  counterparts), which sits right before the model starts writing.

PROMPT_VERSION changes whenever any prompt text in this module changes; traces and training data
record it, so results from different prompts are never mixed up.
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Sequence

from qgen.forms import FORM_GUIDE, form_instruction
from qgen.llm import Message
from qgen.planner import Slot
from qgen.schema import (
    DEFAULT_OPTIONS,
    Bloom,
    Difficulty,
    GeneratedMCQ,
    GeneratedScenario,
    QuestionType,
    check_option_count,
    generated_item_model,
    scenario_item_model,
)
from qgen.text import Chunk

STYLES = ("full", "short")
"""The prompt styles generation_messages() accepts."""

WRITE_ORDERS = ("sorted", "declared")
"""
The field orders a prompt can describe: "sorted" (Ollama's alphabetical grammar, the default and
the order of every training completion) and "declared" (qgen.schema's order, for backends that
keep it).
"""

LANGUAGE_NAMES = {"th": "Thai", "en": "English"}
"""How each lesson language is named in the instructions."""

FIELD_ORDER: tuple[str, ...] = tuple(sorted(GeneratedMCQ.model_fields))
"""
The order the model writes a single-answer item's fields in when Ollama serves it.

qgen.schema declares the fields in the order we would like them written (level, evidence, stem,
key, distractors, rationale), but Ollama 0.40.15 builds its JSON grammar with the properties sorted
alphabetically. Every reply in our live check came out as bloom, correct_answer, difficulty,
distractors, evidence, rationale, stem: the key first and the stem last. With a prompt that
described the declared order (revision 1), the model wrote rationales before any question existed:
English ones ran to whole paragraphs and one Thai one looped until the output cap. Describing the
real order with a short-rationale rule (revision 2) removed both. field_order() gives the order of
every type, sorted or declared.
"""

NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
"""How the full prompt spells out a number of wrong answers."""

FIELD_GUIDE: dict[str, str] = {
    "bloom": "the Bloom's level requested for this question.",
    "correct_answer": (
        "the answer to the question you planned: a short phrase of a few words, not a whole "
        "sentence copied from the excerpt."
    ),
    "difficulty": "the difficulty requested for this question.",
    "distractors": (
        "three wrong answers to the same question, each made from the correct answer by changing "
        "what makes it right, with about as many words as the correct answer."
    ),
    "evidence": (
        "the sentence or clause of the excerpt that proves the correct answer, copied character "
        "for character as one unbroken span: the same first and last words, the same spelling "
        'and capital letters, no "..." and nothing added or changed. Keep it under about 200 '
        "characters; Thai text has no full stops, so copy only the clause you need."
    ),
    "form": (
        'the question form requested for this question ("what", "why", "how" ...), or null when '
        "none is requested; the stem asks in exactly that form."
    ),
    "rationale": "one short sentence (under 30 words) on why the correct answer is right.",
    "stem": (
        "the question itself, written last. It asks exactly what the correct answer answers, so "
        "the correct answer is a right reply to it and each distractor a wrong one; it never "
        "asks for something the correct answer only repeats."
    ),
}
"""What the full prompt says about each output field of a four-option single-answer item."""

DISTRACTORS_GUIDE = (
    "{count} to the same question, {each}made from the correct answer by changing what makes it "
    "right, with about as many words as the correct answer."
)
"""The distractors guide for any option count; FIELD_GUIDE has it for three distractors."""

DECLARED_STEM_GUIDE = (
    "the question about the evidence. It asks exactly what the correct answer answers, so the "
    "correct answer is a right reply to it and each distractor a wrong one; it never asks for "
    "something the correct answer only repeats."
)
"""The stem guide when the stem is written right after the evidence (declared order)."""

MULTI_FIELD_GUIDE: dict[str, str] = {
    "bloom": "the Bloom's level requested for this question.",
    "correct_answers": (
        "every right answer to the question: 1 to {max_keys} short phrases of a few words, each "
        "stated in the excerpt or following directly from it."
    ),
    "difficulty": "the difficulty requested for this question.",
    "distractors": (
        "the wrong answers, so that correct_answers and distractors are {k} options together; "
        "each one made from a right answer by changing what makes it right, with about as many "
        "words as the right answers."
    ),
    "evidence": (
        "the sentence or clause of the excerpt that proves the right answers, copied character "
        "for character as one unbroken span: the same first and last words, the same spelling "
        'and capital letters, no "..." and nothing added or changed. Keep it under about 200 '
        "characters; Thai text has no full stops, so copy only the clause you need."
    ),
    "rationale": "one short sentence (under 30 words) on why exactly these options are right.",
    "stem": (
        "the question itself, written last. It asks for every option that fits one clear "
        "criterion, so each right answer fits it and each wrong option does not."
    ),
}
"""What the full prompt says about each field of a "select all that apply" item."""

MULTI_DECLARED_STEM_GUIDE = (
    "the question about the evidence. It asks for every option that fits one clear criterion, so "
    "each right answer fits it and each wrong option does not."
)
"""The multi stem guide in declared order."""

TRUE_FALSE_FIELD_GUIDE: dict[str, str] = {
    "bloom": "the Bloom's level requested for this statement.",
    "difficulty": "the difficulty requested for this statement.",
    "evidence": (
        "the sentence or clause of the excerpt that decides the statement (states it, or "
        "contradicts it), copied character for character as one unbroken span: the same first "
        'and last words, the same spelling and capital letters, no "..." and nothing added or '
        "changed. Keep it under about 200 characters; Thai text has no full stops, so copy only "
        "the clause you need."
    ),
    "is_true": "true for a true statement, false for a false one, exactly as requested.",
    "rationale": (
        "one short sentence (under 30 words) on what the excerpt says about this point, which "
        "makes the statement true or false."
    ),
    "statement": (
        "the statement itself, written last: one plain sentence in your own words, true or false "
        "as is_true says."
    ),
}
"""What the full prompt says about each field of a true/false item."""

TRUE_FALSE_DECLARED_STATEMENT_GUIDE = (
    "the statement about the evidence: one plain sentence in your own words, true or false as "
    "requested."
)
"""The statement guide in declared order (the statement comes before is_true and the rationale)."""

SHORT_FIELD_HINTS: dict[str, str] = {
    "correct_answer": "a short answer",
    "distractors": "3 wrong answers",
    "evidence": "copied from the excerpt",
    "form": "the requested form",
    "stem": "the question",
}
"""The few words the short prompt adds after a field name (four-option single answer)."""

SHORT_MULTI_HINTS: dict[str, str] = {
    "correct_answers": "every right answer",
    "distractors": "the wrong answers",
    "evidence": "copied from the excerpt",
    "stem": "the question",
}
"""The short prompt's field hints for "select all that apply" items."""

SHORT_TRUE_FALSE_HINTS: dict[str, str] = {
    "evidence": "copied from the excerpt",
    "statement": "true or false as asked",
}
"""The short prompt's field hints for true/false items."""

BLOOM_DEFINITIONS: dict[Bloom, str] = {
    Bloom.REMEMBER: (
        "recall a fact, term or definition the excerpt states. "
        'Example: "What is ... called?", "Where does ... take place?"'
    ),
    Bloom.UNDERSTAND: (
        "explain, paraphrase or classify an idea from the excerpt; the correct answer says it "
        'in new words, not copied ones. Example: "Why does ...?", "Which statement best '
        'describes ...?"'
    ),
    Bloom.APPLY: (
        "use a rule or relationship from the excerpt in a new, concrete situation the excerpt "
        'does not describe. Example: "If ... were doubled, what would happen to ...?"'
    ),
    Bloom.ANALYZE: (
        "relate parts of the excerpt: a cause and its effect, a comparison of two things, or a "
        'conclusion that needs two statements together. Example: "What explains the difference '
        'between ... and ...?"'
    ),
    Bloom.EVALUATE: (
        "judge a claim or a choice against criteria the excerpt gives. "
        'Example: "Which conclusion is best supported by ...?"'
    ),
    Bloom.CREATE: (
        "combine ideas from the excerpt into a new prediction, plan or design. "
        'Example: "Which plan would best test whether ...?"'
    ),
}
"""One-line definition with an example stem for each Bloom's level, shown in the full prompt."""

BLOOM_HINTS: dict[Bloom, str] = {
    Bloom.REMEMBER: "recall a fact the excerpt states",
    Bloom.UNDERSTAND: "explain an idea of the excerpt in new words",
    Bloom.APPLY: "use an idea of the excerpt in a new situation the excerpt does not describe",
    Bloom.ANALYZE: "relate two parts of the excerpt: a cause and its effect, or a comparison",
    Bloom.EVALUATE: "judge a claim against what the excerpt says",
    Bloom.CREATE: "combine ideas of the excerpt into a new prediction or plan",
}
"""
A few words repeating each level's definition next to every requested item in the full prompt.

In our first live check the model labelled restated facts as "apply"; the definitions in the
system message alone sit 1,000 to 1,700 tokens before the point where it starts writing.
"""

DIFFICULTY_DEFINITIONS: dict[Difficulty, str] = {
    Difficulty.EASY: "a student who read the excerpt once can find the answer directly",
    Difficulty.MEDIUM: "needs understanding of the excerpt, not just matching its words",
    Difficulty.HARD: (
        "needs careful reading or combining two statements; the distractors are the "
        "misconceptions a half-prepared student would choose"
    ),
}
"""One-line definition of each difficulty, shown in the full prompt."""


def _definition_lines(definitions: dict) -> str:
    """
    Formats a definitions table as indented "- level: definition" lines.

    @param definitions level -> definition
    @return one line per level
    """
    return "\n".join(f"   - {level}: {text}" for level, text in definitions.items())


def _field_lines(guide: dict[str, str] = FIELD_GUIDE, order: Sequence[str] = FIELD_ORDER) -> str:
    """
    Formats a field guide as '- "field": guide' lines in the order the model writes them.

    @param guide field -> what to write in it
    @param order the field order
    @return one line per output field
    """
    return "\n".join(f'- "{name}": {guide[name]}' for name in order)


STANDALONE_RULE = (
    "Stand-alone: ask about the concepts the lesson teaches, not incidental details of its "
    "examples, case studies or sample scenarios (which room, what time, which colour was picked, "
    "the wording of a sample task). Every {question} must make sense to a student who studied the "
    "lesson but does not have the slide in front of them; if it needs part of an example, state "
    "that part in the {stem}. Never write \"the example\", \"this scenario\", \"the suggested "
    "convention\", \"the above\", \"the table\" or a step name without saying what it belongs to. "
    "A line that runs table cells or slide labels together is not a sentence: use only what it "
    "clearly states."
)
"""
The stand-alone rule of every full-style prompt ({question}/{stem}: "question"/"stem", or
"statement"/"statement" for true/false). Slide decks made the generator ask about a lecture's
running example ("what path is followed when booking a room fails") and about trivia of a sample
task; the questions passed every check, because the verifier reads them with the excerpt. The
standalone check (qgen.checks, closed-book call) now rejects them.
"""

SHORT_STANDALONE_RULE = (
    "Ask about what the lesson teaches, not details of its examples. Every {question} must make "
    "sense without the excerpt: state any example detail it needs, and never write \"the "
    "example\", \"this scenario\", \"the suggested convention\", \"the above\", \"the table\" or a "
    "step name without saying what it belongs to."
)
"""The stand-alone rule in the short style's system message, in as few words as it can take."""

STANDALONE_REMINDER = "Every {question} makes sense without the excerpt and asks about what the lesson teaches."
"""The stand-alone rule once more at the end of a full-style request, right before the model writes."""

SORTED_ORDER_INTRO = (
    "The output format makes you write the fields in this order, so the question itself comes last:"
)
"""How the full prompt introduces the field list when Ollama sorts the fields (stem last)."""

TRUE_FALSE_SORTED_ORDER_INTRO = (
    "The output format makes you write the fields in this order, so the statement itself comes "
    "last:"
)
"""The same for true/false items, whose statement comes last."""

DECLARED_ORDER_INTRO = "Write the fields in exactly this order:"
"""How the full prompt introduces the field list in declared order."""

FULL_SYSTEM_TEMPLATE = """\
You write multiple-choice exam questions for students, using only the lesson excerpt you are given.

Before writing each question, plan it: pick one point of the excerpt, the question you will ask \
about it, and its short answer. Then write it as a JSON object. {order_intro}
{fields}

Rules for every question:
1. Grounded: the correct answer is stated in the excerpt or follows directly from it. Use no \
facts from outside the excerpt.
2. {standalone}
3. Stem: a complete question that a student can understand and answer before reading the \
options. It must not contain or hint at the answer. Ask it positively: avoid "not", "except", \
"ไม่", "ยกเว้น".
4. Distractors look like the correct answer: the same kind of answer (a term for a term, a number \
for a number, a reason for a reason), the same grammatical form, and about the same number of \
words. The correct answer must never be the longest or most detailed option.
5. Distractors are wrong: each one is false as an answer to the stem, according to the excerpt. \
Make each one from the correct answer by changing what makes it right, so the excerpt shows it is \
false: reverse a direction (increases / decreases), change a number, place, time or order, or \
swap in a related term that the excerpt says does something else. These are the answers a \
student who half-understands the lesson would pick. Anything the excerpt lists together with the \
correct answer (another factor, cause, product or example of the same thing) is also a right \
answer, so it can never be a distractor. So when the excerpt names several things of one kind, \
never ask which one of them is right; ask about the role, number or effect of one of them instead.
6. Never use options such as "all of the above", "none of the above" or "both A and B", nor \
their Thai forms ("ถูกทุกข้อ", "ไม่มีข้อใดถูก", "ผิดทุกข้อ", "ถูกทั้งข้อ ก และ ข").
7. Each question tests a different point of the excerpt.
8. Follow the requested Bloom's level, difficulty and question form for each question. A form \
asks for one kind of answer (why: a cause or purpose; how: a process or method; what_if: a \
consequence), and the stem is worded with its question word.
   Bloom's levels:
{blooms}
   Difficulty:
{difficulties}
9. Language: write every field in the language of the excerpt. For a Thai excerpt write Thai; a \
technical term may keep its English word in parentheses, e.g. "คลอโรฟิลล์ (chlorophyll)".
"""
"""The single-answer rules with the field list and the definitions as placeholders."""

FULL_SYSTEM_PROMPT = FULL_SYSTEM_TEMPLATE.format(
    order_intro=SORTED_ORDER_INTRO,
    fields=_field_lines(),
    standalone=STANDALONE_RULE.format(question="question", stem="stem"),
    blooms=_definition_lines(BLOOM_DEFINITIONS),
    difficulties=_definition_lines(DIFFICULTY_DEFINITIONS),
)
"""
The item-writing rules for prompted models: the system message of the "full" style for
single-answer questions with four options (the revision-4 text plus the stand-alone rule).

It is identical for every call, so Ollama processes it once per loaded model and reuses it.
"""

MULTI_SYSTEM_TEMPLATE = """\
You write "select all that apply" exam questions for students, using only the lesson excerpt you \
are given. Each question has exactly {k} options, and a student must pick every option that is \
right.

Before writing each question, plan it: pick one point of the excerpt that has several answers of \
one kind (causes, products, properties, steps or examples it names), the question you will ask, \
which of its answers are right, and the wrong options you will put next to them. Then write it as \
a JSON object. {order_intro}
{fields}

Rules for every question:
1. Grounded: every right answer is stated in the excerpt or follows directly from it. Use no \
facts from outside the excerpt.
2. {standalone}
3. Stem: a complete question that asks for every option fitting one clear criterion, e.g. "Which \
of the following are products of photosynthesis? (Select all that apply.)". A student can \
understand it before reading the options. Ask it positively: avoid "not", "except", "ไม่", \
"ยกเว้น".
4. Exactly {k} options: correct_answers holds every right answer and distractors the wrong ones. \
At least one option is right and at least one is wrong. Vary how many are right from question to \
question instead of always using the same number.
5. Each option is clearly right or clearly wrong according to the excerpt: never partly right, \
and never something the excerpt does not mention. Make each wrong option from a right one by \
changing what makes it right: reverse a direction (increases / decreases), change a number, place, \
time or order, or swap in a related term that the excerpt says does something else. Anything the \
excerpt lists together with the right answers as the same kind of thing is also right, so it \
belongs in correct_answers, never in distractors.
6. Options look alike: the same kind of answer, the same grammatical form, and about the same \
number of words. The right answers must never be longer or more detailed than the wrong ones.
7. Never use options such as "all of the above", "none of the above" or "both A and B", nor \
their Thai forms ("ถูกทุกข้อ", "ไม่มีข้อใดถูก", "ผิดทุกข้อ", "ถูกทั้งข้อ ก และ ข").
8. Each question tests a different point of the excerpt.
9. Follow the requested Bloom's level and difficulty for each question.
   Bloom's levels:
{blooms}
   Difficulty:
{difficulties}
10. Language: write every field in the language of the excerpt. For a Thai excerpt write Thai; a \
technical term may keep its English word in parentheses, e.g. "คลอโรฟิลล์ (chlorophyll)".
"""
"""The system message of the "full" style for "select all that apply" questions with k options."""

TRUE_FALSE_SYSTEM_TEMPLATE = """\
You write true/false exam statements for students, using only the lesson excerpt you are given. \
A student reads each statement and decides whether it is true or false.

Before writing each statement, plan it: pick one point of the excerpt, and decide how to say it \
truly or falsely, as requested. Then write it as a JSON object. {order_intro}
{fields}

Rules for every statement:
1. Decided by the excerpt: a true statement says what the excerpt states, or what follows \
directly from it. A false statement says something the excerpt clearly contradicts: take a fact \
of the excerpt and change what makes it true (reverse a direction, change a number, place, time \
or order, or swap in a related term that the excerpt says does something else). A claim the \
excerpt does not mention is neither true nor false here, so never write one.
2. {standalone}
3. Paraphrase: say it in your own words, as one plain sentence. Never copy a sentence of the \
excerpt word for word; only "evidence" is copied.
4. One idea per statement: no second claim joined on with "and" or "because", no opinion, nothing \
partly true and partly false.
5. No give-away words: avoid "always", "never", "all", "none" and "only" ("เสมอ", "ไม่เคย", \
"ทั้งหมด", "เท่านั้น") unless the excerpt itself says them, and never make a statement false by \
adding "not" ("ไม่"); change a fact instead.
6. Write a true or a false statement exactly as each line of the request asks, and set is_true \
to match.
7. Each statement tests a different point of the excerpt.
8. Follow the requested Bloom's level and difficulty for each statement.
   Bloom's levels:
{blooms}
   Difficulty:
{difficulties}
9. Language: write every field in the language of the excerpt. For a Thai excerpt write Thai; a \
technical term may keep its English word in parentheses, e.g. "คลอโรฟิลล์ (chlorophyll)".
"""
"""The system message of the "full" style for true/false statements."""

SHORT_SINGLE_INTRO = "Write multiple-choice questions from the lesson excerpt."
"""How the short system message of a single-answer call starts."""

SHORT_MULTI_INTRO = 'Write "select all that apply" questions from the lesson excerpt, {k} options each.'
"""How the short system message of a multi call starts."""

SHORT_TRUE_FALSE_INTRO = "Write true/false statements from the lesson excerpt."
"""How the short system message of a true/false call starts."""

SHORT_JSON_LEAD = " Answer with JSON: "
"""What comes between the short system message's rules and its field list."""

SHORT_SYSTEM_PROMPT = (
    SHORT_SINGLE_INTRO + " " + SHORT_STANDALONE_RULE.format(question="question")
    + SHORT_JSON_LEAD + '{"items": [{'
    + ", ".join(
        f'"{name}" ({SHORT_FIELD_HINTS[name]})' if name in SHORT_FIELD_HINTS else f'"{name}"'
        for name in FIELD_ORDER
    )
    + "}]}."
)
"""
The system message of the "short" style for four-option single-answer questions: the revision-4
text with the short stand-alone rule before the field list.
"""

SHORT_WRONG_ANSWERS = {1: "1 wrong answer", 2: "{n} wrong answers"}
"""The short prompt's distractors hint: singular for one, "{n} wrong answers" otherwise."""

_LESSON_LINE = "Lesson: {title}"
_SECTION_LINE = "Section: {heading}"
_EXCERPT_BLOCK = "<excerpt>\n{text}\n</excerpt>"
_FULL_REQUEST = "Write {questions} about this excerpt, in this order:"
_FULL_ITEM_LINE = "{number}. bloom: {bloom} ({hint}), difficulty: {difficulty}"
_FULL_FORM_PART = ", form: {form} ({instruction})"
_SHORT_FORM_PART = ", {form}"
_FULL_TRUE_FALSE_LINE = "{number}. bloom: {bloom} ({hint}), difficulty: {difficulty}, {truth}"
_FULL_TRUTH = {True: "a true statement", False: "a false statement", None: "a true or a false statement"}
_FULL_REMINDER_TEMPLATE = {
    "th": (
        "Write every field in Thai (a technical term may keep its English word in parentheses). "
        "For each question: the correct answer is a short phrase; each distractor is the correct "
        "answer changed so that the excerpt shows it is false (never something the excerpt also "
        "lists as right), with about as many words as the correct answer; \"evidence\" is one "
        "unbroken span copied word for word from the excerpt; the rationale is one short "
        "sentence; {stem} exactly what the correct answer answers."
    ),
    "en": (
        "Write every field in English. For each question: the correct answer is a short phrase; "
        "each distractor is the correct answer changed so that the excerpt shows it is false "
        "(never something the excerpt also lists as right), with about as many words as the "
        'correct answer; "evidence" is one unbroken span copied word for word from the excerpt, '
        "capital letters included; the rationale is one short sentence; {stem} exactly what "
        "the correct answer answers."
    ),
}
_STEM_CLAUSE = {"sorted": "the stem, written last, asks", "declared": "the stem asks"}
_FULL_REMINDER = {lang: text.format(stem=_STEM_CLAUSE["sorted"])
                  for lang, text in _FULL_REMINDER_TEMPLATE.items()}
_MULTI_REMINDER = {
    "th": (
        "Write every field in Thai (a technical term may keep its English word in parentheses). "
        "For each question: exactly {k} options, every right answer in correct_answers and the "
        "wrong ones in distractors, at least one of each; each wrong option is a right answer "
        "changed so that the excerpt shows it is false, and every option has about as many words "
        "as the others; \"evidence\" is one unbroken span copied word for word from the excerpt; "
        "the rationale is one short sentence; {stem} for every option that fits one criterion."
    ),
    "en": (
        "Write every field in English. For each question: exactly {k} options, every right answer "
        "in correct_answers and the wrong ones in distractors, at least one of each; each wrong "
        "option is a right answer changed so that the excerpt shows it is false, and every option "
        'has about as many words as the others; "evidence" is one unbroken span copied word for '
        "word from the excerpt, capital letters included; the rationale is one short sentence; "
        "{stem} for every option that fits one criterion."
    ),
}
_TRUE_FALSE_REMINDER = {
    "th": (
        "Write every field in Thai (a technical term may keep its English word in parentheses). "
        "For each statement: one plain sentence in your own words, never copied from the excerpt; "
        "a false statement changes a fact so that the excerpt clearly contradicts it (never a "
        "claim the excerpt does not mention, and never just \"ไม่\" added); \"evidence\" is one "
        "unbroken span copied word for word from the excerpt; is_true is what the line asks; the "
        "rationale is one short sentence."
    ),
    "en": (
        "Write every field in English. For each statement: one plain sentence in your own words, "
        "never copied from the excerpt; a false statement changes a fact so that the excerpt "
        'clearly contradicts it (never a claim the excerpt does not mention, and never just "not" '
        'added); "evidence" is one unbroken span copied word for word from the excerpt, capital '
        "letters included; is_true is what the line asks; the rationale is one short sentence."
    ),
}
_SHORT_REQUEST = "Write {questions} in {language}:"
_ONE_QUESTION = "1 question"
_N_QUESTIONS = "{n} questions"
_ONE_STATEMENT = "1 statement"
_N_STATEMENTS = "{n} statements"
_SHORT_ITEM_LINE = "{number}. {bloom}, {difficulty}"
_SHORT_TRUE_FALSE_LINE = "{number}. {bloom}, {difficulty}, {truth}"
_SHORT_TRUTH = {True: "true", False: "false", None: "true or false"}
_AVOID_HEADER = "These questions are already in the set. Ask about other points:"
_AVOID_LINE = "- {stem}"
_FEEDBACK_HEADER = "Your previous attempt had these problems. Fix them:"

# ---------------------------------------------------------------------------------------------
# Question language (revision 7): questions in Thai or English, whatever the lesson's language.
# A call whose question language is the lesson's gets exactly the revision-6 text. A cross-language
# call swaps the system message's language rule for CROSS_LANGUAGE_RULE and opens the closing
# reminder with _CROSS_REMINDER_LEAD (the question language's reminder, its own first sentence
# left out). The wording names no "..." or "/" patterns: Typhoon copies them into Thai stems.

SAME_LANGUAGE_RULE = (
    'Language: write every field in the language of the excerpt. For a Thai excerpt write Thai; a '
    'technical term may keep its English word in parentheses, e.g. "คลอโรฟิลล์ (chlorophyll)".'
)
"""The language rule of every revision-6 system message, which a cross-language call replaces."""

CROSS_LANGUAGE_RULE = (
    "Language: write in the language the request names, even though the excerpt is in another "
    "language. Everything you write yourself is in that language, translated from the excerpt; "
    "only the evidence quotes are copied word for word from their source, in its own language. A "
    'Thai text may keep a technical term\'s English word in parentheses, e.g. "คลอโรฟิลล์ '
    '(chlorophyll)".'
)
"""The language rule of a cross-language system message (standalone and scenario calls)."""

_REMINDER_LEAD = {
    "th": "Write every field in Thai (a technical term may keep its English word in parentheses). ",
    "en": "Write every field in English. ",
}
"""The first sentence of each same-language reminder, which a cross-language reminder replaces."""

_CROSS_FIELDS = {"question": "the stem, the options and the rationale",
                 "statement": "the statement and the rationale"}
"""What a cross-language reminder names as written in the question language."""

_CROSS_REMINDER_LEAD = {
    "en": ('Write {fields} in English, translated from the Thai excerpt; only "evidence" stays in '
           "Thai, copied word for word from the excerpt. "),
    "th": ("Write {fields} in Thai, translated from the English excerpt (a technical term may keep "
           'its English word in parentheses); only "evidence" stays in English, copied word for '
           "word from the excerpt, capital letters included. "),
}
"""The cross-language reminder's first sentence, by question language (the lesson has the other)."""

_CROSS_SCENARIO_REMINDER_LEAD = {
    "en": ("Write {fields} in English, translated from the Thai excerpt; evidence_lesson stays in "
           "Thai, copied word for word from the excerpt, and evidence_scenario is copied word for "
           "word from the scenario. "),
    "th": ("Write {fields} in Thai, translated from the English excerpt (a technical term may keep "
           "its English word in parentheses); evidence_lesson stays in English, copied word for "
           "word from the excerpt, capital letters included, and evidence_scenario is copied word "
           "for word from the scenario. "),
}
"""The cross-language scenario-questions reminder's first sentence, by question language."""

_CROSS_SCENARIO_REQUEST = (
    "The excerpt is in {lesson_language}; write the title, the concepts and the scenario in "
    "{language}, and copy each lesson_evidence quote word for word from the excerpt, in "
    "{lesson_language}."
)
"""Added to a cross-language scenario request, after the request line."""

QUESTION_LANGUAGE_TEXTS = [
    SAME_LANGUAGE_RULE,
    CROSS_LANGUAGE_RULE,
    *_REMINDER_LEAD.values(),
    *_CROSS_FIELDS.values(),
    *_CROSS_REMINDER_LEAD.values(),
    *_CROSS_SCENARIO_REMINDER_LEAD.values(),
    _CROSS_SCENARIO_REQUEST,
]
"""Every question-language prompt text, part of PROMPT_VERSION's digest."""


def question_language(lang: str, question_lang: str | None = None) -> str:
    """
    Resolves the language a call's items are written in.

    @param lang the lesson's language, "th" or "en"
    @param question_lang "th", "en", or None for the lesson's language
    @return the question language, "th" or "en"
    @throws ValueError if either language is unknown
    """
    if lang not in LANGUAGE_NAMES:
        raise ValueError(f"unknown language {lang!r} (expected 'th' or 'en')")
    if question_lang is None:
        return lang
    if question_lang not in LANGUAGE_NAMES:
        raise ValueError(f"unknown question language {question_lang!r} (expected 'th', 'en' or None)")
    return question_lang


def _cross_language(text: str, count: int = 1) -> str:
    """
    @param text a revision-6 system message
    @param count how many times it holds SAME_LANGUAGE_RULE (3 in the shared_prefix one)
    @return it with CROSS_LANGUAGE_RULE in place of SAME_LANGUAGE_RULE
    """
    assert text.count(SAME_LANGUAGE_RULE) == count, "the language rule moved"
    return text.replace(SAME_LANGUAGE_RULE, CROSS_LANGUAGE_RULE)


def _cross_reminder(reminder: str, lang: str, question_lang: str, statements: bool = False,
                    scenario: bool = False) -> str:
    """
    @param reminder the question language's same-language reminder
    @param lang the lesson's language
    @param question_lang the question language
    @param statements true for true/false statements
    @param scenario true for a scenario-questions call
    @return the reminder unchanged when the languages match; otherwise with its first sentence
            replaced by the cross-language one, which says the evidence stays in the lesson's
            language
    """
    if lang == question_lang:
        return reminder
    lead = _REMINDER_LEAD[question_lang]
    assert reminder.startswith(lead), "the reminder's first sentence moved"
    leads = _CROSS_SCENARIO_REMINDER_LEAD if scenario else _CROSS_REMINDER_LEAD
    fields = _CROSS_FIELDS["statement" if statements else "question"]
    return leads[question_lang].format(fields=fields) + reminder[len(lead):]

LAYOUTS = ("per_type", "shared_prefix")
"""
How a call's messages are laid out. "per_type" (Ollama and the fine-tune, the default): the system
message holds the rules of the call's type and option count. "shared_prefix" (full style only; the
DeepSeek teacher): one system message with the rules of every type, byte-identical for every call,
and the user message starts with the call's type and option count (n). DeepSeek bills prompt tokens
it has cached from an earlier request with the same prefix at a thirtieth of the price; in the
20-call pilot ("per_type", calls in plan order, so consecutive calls rarely shared a type and
option count) 28% of the teacher's prompt tokens were cache hits.
"""

SHARED_PREFIX_INTRO = (
    "You write exam items for students, using only the lesson excerpt you are given. There are "
    'three item types: "single" (multiple choice with one correct answer), "multi" ("select all '
    'that apply") and "true_false" (true/false statements). Each request starts with its type and '
    "its number of options per question, n; follow the instructions of that type below."
)
"""The first paragraph of the shared_prefix system message."""

_SHARED_TYPE_HEADING = '## Type "{type}"'
_SHARED_LEVELS_HEADING = "## Bloom's levels and difficulty (every type)"
_SHARED_LEVELS_POINTER = "Bloom's levels and difficulties are defined at the end of these instructions."
_SHARED_N = "n"
_SHARED_N_WRONG = "n - 1"
_SHARED_WRONG_ANSWERS = "n - 1 wrong answers"
_SHARED_TYPE_LINE = {
    QuestionType.SINGLE: 'Type "single", n = {k}: one correct answer and {wrong} distractors per question.',
    QuestionType.MULTI: (
        'Type "multi", n = {k}: correct_answers and distractors together hold {k} options per '
        "question, 1 to {max_keys} of them right."
    ),
    QuestionType.TRUE_FALSE: 'Type "true_false": statements, each true or false as its line asks.',
}

# ---------------------------------------------------------------------------------------------
# Scenario sets (docs/design/scenario-sets.md), full style. The wording names question words and avoids
# "..." and "/" patterns: Typhoon copied them literally into Thai stems (observed in the forms check).

SCENARIO_FIELD_GUIDE: dict[str, str] = {
    "concepts": (
        "the lesson ideas the scenario makes a student use: 1 to 5 short phrases, each one an idea "
        "the excerpt states (a rule, a cause and its effect, a process, a property)."
    ),
    "lesson_evidence": (
        "1 to 4 sentences or clauses of the excerpt that state those ideas, each copied character "
        "for character as one unbroken span: the same words, spelling and capital letters, nothing "
        "added or changed. Thai text has no full stops, so copy only the clause you need."
    ),
    "title": "a short title for the scenario, a few words.",
}
"""What the scenario prompt says about each field but the scenario text itself."""

SCENARIO_TEXT_GUIDE = {
    "new": (
        "the scenario itself: a new, concrete case in one or two paragraphs, with made-up people, "
        "places and numbers, in which the ideas in concepts are at work. Make it a realistic "
        "situation that could happen in daily life, work or study, told in plain sentences that "
        "follow from each other; never invent customs, beliefs, rituals or events the excerpt "
        "doesn't describe."
    ),
    "lesson": (
        "the worked example, case or scenario of the excerpt, copied character for character as "
        "one unbroken span of the excerpt."
    ),
}
"""The `scenario` field's guide per source."""

SCENARIO_SYSTEM_TEMPLATE = {
    "new": """\
You write a scenario for a set of exam questions, using only the lesson excerpt you are given. \
Students read the scenario first, then answer several questions that make them apply the lesson's \
ideas to it.

Before writing, plan the scenario: pick one to five ideas of the excerpt that work together, and a \
situation in which a student has to use them. Then write it as a JSON object. {order_intro}
{fields}

Rules:
1. Grounded: everything the scenario says about how things work agrees with the excerpt. Invent \
the people, places, names and numbers, never the lesson's facts.
2. New: tell a new case in your own words. Never copy or retell a paragraph of the excerpt, and do \
not reuse the excerpt's own examples.
3. Show, don't explain: tell only what the people do, see and measure, in everyday words. Never \
write the lesson terms you listed in concepts, and never say why something happens: working that \
out with the lesson is what the questions will ask for.
4. Self-contained: a student who reads only the scenario knows everything about the situation that \
the questions need, such as who did what, the numbers and the order of events.
5. Length: as the request says, in one or two paragraphs.
6. Language: write every field in the language of the excerpt. For a Thai excerpt write Thai; a \
technical term may keep its English word in parentheses, e.g. "คลอโรฟิลล์ (chlorophyll)".
""",
    "lesson": """\
You choose the scenario for a set of exam questions from the lesson excerpt you are given: a worked \
example, case or scenario that the excerpt itself describes. Students read it first, then answer \
several questions about it.

Before writing, find the example in the excerpt and the lesson ideas it shows. Then write it as a \
JSON object. {order_intro}
{fields}

Rules:
1. Copied: "scenario" is the example's own text, copied character for character as one unbroken \
span of the excerpt. You may leave out sentences at its start or end that are not part of the \
example, but never change, add or reorder words.
2. A real example: choose a passage that describes one concrete case (people, a situation, a \
problem and what was done), not a definition or a list.
3. Length: as the request says; take the whole example even when it is a little shorter.
4. Language: copy the example as it is written; write the title and concepts in the language of \
the excerpt.
""",
}
"""The scenario call's system message per source, field list as placeholders."""

_SCENARIO_REQUEST = {
    "new": (
        "Write one new scenario that applies this excerpt, in {language}, {length}. Describe only "
        "what happens and what is seen; leave the lesson's terms and explanations out of the "
        "scenario."
    ),
    "lesson": "Copy one worked example, case or scenario from this excerpt, {length}.",
}
_SCENARIO_LENGTH = {
    "en": "80 to 220 words (aim for about 120 to 180)",
    "th": "300 to 825 Thai characters (aim for about 450 to 650)",
}
_SCENARIO_AVOID_HEADER = (
    "These scenarios are already in the set. Write about other ideas of the excerpt, in another "
    "situation with other people and another setting:"
)
_SCENARIO_AVOID_LINE = "- {title}: {opening}"

SCENARIO_QUESTION_FIELD_GUIDE: dict[str, str] = {
    "evidence_scenario": (
        "the sentence or clause of the scenario that the {question} is about, copied character for "
        "character as one unbroken span; an empty string when it uses none."
    ),
    "evidence_lesson": (
        "the sentence or clause of the excerpt with the idea the answer rests on, copied character "
        "for character as one unbroken span; an empty string when it needs none. Give at least one "
        "of the two; an apply or analyze {question} gives both."
    ),
    "form": (
        'the question form requested for this question, for example "why" or "how", or null when '
        "none is requested; the stem asks in exactly that form."
    ),
}
"""The scenario questions' own field guides; the other fields keep the standalone guides."""

SCENARIO_BLOOM_HINTS: dict[Bloom, str] = {
    Bloom.REMEMBER: "recall the lesson idea that the scenario shows",
    Bloom.UNDERSTAND: "explain what happens in the scenario with an idea of the excerpt",
    Bloom.APPLY: "use a rule of the excerpt to work out something about the scenario",
    Bloom.ANALYZE: "relate two parts of the scenario through the excerpt: a cause and its effect, or a comparison",
    Bloom.EVALUATE: "judge a choice made in the scenario against what the excerpt says",
    Bloom.CREATE: "plan a next step for the scenario from the ideas of the excerpt",
}
"""The level hints of a scenario question's request line (and the level definitions)."""

SCENARIO_QUESTION_TEMPLATE = """\
You write exam {questions} that go with a scenario, using only the lesson excerpt and the scenario \
you are given. Students read the scenario, but they do not have the lesson in front of them; they \
answer from what they learned.

Before writing each {question}, plan it: pick a detail of the scenario and the lesson idea that \
explains or decides it, the {question} that links them, and its answer. Then write it as a JSON \
object. {order_intro}
{fields}

Rules for every {question}:
1. Needs the scenario: it is about the scenario's people, things or events, named as the scenario \
names them, and a student who has not read the scenario cannot answer it.
2. Needs the lesson: the answer comes from applying an idea of the excerpt to the scenario. Never \
ask for something the scenario states outright.
3. Grounded: use no facts from outside the excerpt and the scenario.
4. Shown with the scenario: the {question} may say "the scenario" or name its people and places, \
because the scenario is printed above it; never refer to the lesson's page, slides, tables or \
examples.
{type_rules}
{follow}. Follow the requested Bloom's level, difficulty{and_form} for each {question}.
   Bloom's levels:
{blooms}
   Difficulty:
{difficulties}
{language}. Language: write every field in the language of the excerpt. For a Thai excerpt write \
Thai; a technical term may keep its English word in parentheses, e.g. "คลอโรฟิลล์ (chlorophyll)".
"""
"""The system message of a scenario-questions call: shared rules, then the type's own rules."""

SCENARIO_TYPE_RULES = {
    QuestionType.SINGLE: """\
5. Stem: a complete question that a student can understand and answer before reading the options. \
It must not contain or hint at the answer. Ask it positively: avoid "not", "except", "ไม่", \
"ยกเว้น".
6. Distractors look like the correct answer: the same kind of answer, the same grammatical form and \
about the same number of words. The correct answer must never be the longest or most detailed \
option.
7. Distractors are wrong for this scenario according to the excerpt: make each one from the correct \
answer by changing what makes it right (the other direction, another number, step or term), as a \
student who half-understands the lesson would answer.
8. Never use options such as "all of the above", "none of the above" or "both A and B", nor their \
Thai forms ("ถูกทุกข้อ", "ไม่มีข้อใดถูก", "ผิดทุกข้อ", "ถูกทั้งข้อ ก และ ข").
9. Each question tests a different point.""",
    QuestionType.MULTI: """\
5. Stem: a complete question that asks for every option fitting one clear criterion, e.g. "Which of \
these steps did Mali do correctly? (Select all that apply.)". Ask it positively: avoid "not", \
"except", "ไม่", "ยกเว้น".
6. Exactly {k} options: correct_answers holds every right answer and distractors the wrong ones, at \
least one of each. Each option is clearly right or clearly wrong for this scenario according to the \
excerpt, never partly right.
7. Options look alike: the same kind of answer, the same grammatical form and about the same number \
of words. The right answers must never be longer or more detailed than the wrong ones.
8. Never use options such as "all of the above", "none of the above" or "both A and B", nor their \
Thai forms ("ถูกทุกข้อ", "ไม่มีข้อใดถูก", "ผิดทุกข้อ", "ถูกทั้งข้อ ก และ ข").
9. Each question tests a different point.""",
    QuestionType.TRUE_FALSE: """\
5. Decided by the excerpt: a true statement says what follows for the scenario from the excerpt; a \
false one says something the excerpt clearly contradicts for the scenario. A claim neither the \
scenario nor the excerpt decides is never a statement here.
6. Paraphrase, one idea: one plain sentence in your own words, never copied from the scenario or the \
excerpt, with no second claim joined on with "and" or "because".
7. No give-away words: avoid "always", "never", "all", "none" and "only" ("เสมอ", "ไม่เคย", \
"ทั้งหมด", "เท่านั้น") unless the excerpt says them, and never make a statement false by adding \
"not" ("ไม่"); change a fact instead.
8. Write a true or a false statement exactly as each line of the request asks, and set is_true to \
match.
9. Each statement tests a different point.""",
}
"""The type-specific rules of a scenario-questions call ({k}: the option count)."""

_SCENARIO_BLOCK = '<scenario title="{title}">\n{text}\n</scenario>'
_SCENARIO_QUESTION_REQUEST = "Write {questions} about this scenario, in this order:"
_SCENARIO_REMINDER = {
    "th": (
        "Write every field in Thai (a technical term may keep its English word in parentheses). "
        "For each {question}: a student needs both the scenario and the lesson to answer it, and the "
        "scenario never states its answer; evidence_scenario and evidence_lesson are copied word for "
        "word from the scenario and the excerpt (or left empty, never both); the rationale is one "
        "short sentence."
    ),
    "en": (
        "Write every field in English. For each {question}: a student needs both the scenario and "
        "the lesson to answer it, and the scenario never states its answer; evidence_scenario and "
        "evidence_lesson are copied word for word from the scenario and the excerpt, capital "
        "letters included (or left empty, never both); the rationale is one short sentence."
    ),
}

SCENARIO_SORTED_INTRO = "The output format makes you write the fields in this order:"
"""How the scenario prompt introduces its field list in Ollama's sorted order."""

SCENARIO_TEXTS = [
    SCENARIO_SORTED_INTRO,
    *SCENARIO_FIELD_GUIDE.values(),
    *SCENARIO_TEXT_GUIDE.values(),
    *SCENARIO_SYSTEM_TEMPLATE.values(),
    *_SCENARIO_REQUEST.values(),
    *_SCENARIO_LENGTH.values(),
    _SCENARIO_AVOID_HEADER,
    _SCENARIO_AVOID_LINE,
    *SCENARIO_QUESTION_FIELD_GUIDE.values(),
    *SCENARIO_BLOOM_HINTS.values(),
    SCENARIO_QUESTION_TEMPLATE,
    *SCENARIO_TYPE_RULES.values(),
    _SCENARIO_BLOCK,
    _SCENARIO_QUESTION_REQUEST,
    *_SCENARIO_REMINDER.values(),
]
"""Every scenario prompt text, part of PROMPT_VERSION's digest."""

_ALL_TEXT = [
    FULL_SYSTEM_PROMPT,
    SHORT_SYSTEM_PROMPT,
    _LESSON_LINE,
    _SECTION_LINE,
    _EXCERPT_BLOCK,
    _FULL_REQUEST,
    _FULL_ITEM_LINE,
    _FULL_FORM_PART,
    _SHORT_FORM_PART,
    *(text for guide in FORM_GUIDE.values() for text in guide),
    *_FULL_REMINDER.values(),
    _SHORT_REQUEST,
    _ONE_QUESTION,
    _N_QUESTIONS,
    _SHORT_ITEM_LINE,
    _AVOID_HEADER,
    _AVOID_LINE,
    _FEEDBACK_HEADER,
    *LANGUAGE_NAMES.values(),
    *BLOOM_HINTS.values(),
    # Revision 5: every question type and option count, and the stand-alone rule.
    STANDALONE_RULE,
    SHORT_STANDALONE_RULE,
    STANDALONE_REMINDER,
    SHORT_JSON_LEAD,
    FULL_SYSTEM_TEMPLATE,
    MULTI_SYSTEM_TEMPLATE,
    TRUE_FALSE_SYSTEM_TEMPLATE,
    SORTED_ORDER_INTRO,
    TRUE_FALSE_SORTED_ORDER_INTRO,
    DECLARED_ORDER_INTRO,
    DISTRACTORS_GUIDE,
    DECLARED_STEM_GUIDE,
    MULTI_DECLARED_STEM_GUIDE,
    TRUE_FALSE_DECLARED_STATEMENT_GUIDE,
    *FIELD_GUIDE.values(),
    *MULTI_FIELD_GUIDE.values(),
    *TRUE_FALSE_FIELD_GUIDE.values(),
    *SHORT_FIELD_HINTS.values(),
    *SHORT_MULTI_HINTS.values(),
    *SHORT_TRUE_FALSE_HINTS.values(),
    SHORT_SINGLE_INTRO,
    SHORT_MULTI_INTRO,
    SHORT_TRUE_FALSE_INTRO,
    *SHORT_WRONG_ANSWERS.values(),
    *NUMBER_WORDS.values(),
    _FULL_TRUE_FALSE_LINE,
    *_FULL_TRUTH.values(),
    *_FULL_REMINDER_TEMPLATE.values(),
    *_STEM_CLAUSE.values(),
    *_MULTI_REMINDER.values(),
    *_TRUE_FALSE_REMINDER.values(),
    _ONE_STATEMENT,
    _N_STATEMENTS,
    _SHORT_TRUE_FALSE_LINE,
    *_SHORT_TRUTH.values(),
    *BLOOM_DEFINITIONS.values(),
    *DIFFICULTY_DEFINITIONS.values(),
    # Revision 5, DeepSeek: the shared_prefix layout.
    SHARED_PREFIX_INTRO,
    _SHARED_TYPE_HEADING,
    _SHARED_LEVELS_HEADING,
    _SHARED_LEVELS_POINTER,
    _SHARED_N,
    _SHARED_N_WRONG,
    _SHARED_WRONG_ANSWERS,
    *_SHARED_TYPE_LINE.values(),
    # Revision 6: scenario sets.
    *SCENARIO_TEXTS,
    # Revision 7: the question language.
    *QUESTION_LANGUAGE_TEXTS,
]

PROMPT_REVISION = 7
"""
Bumped by hand on a deliberate prompt change, so reports can say "revision 2 vs revision 1".

History (revisions 1-4 measured with evaluation/try_generate.py; outputs in runs/try_generate/r<N>.json):

1. First version: fields described in the schema's declared order.
2. Fields described in the order Ollama really writes them (FIELD_ORDER); the key is a short
   phrase; the rationale is under 30 words; a hint for the requested level sits next to each item.
3. Distractors are made from the key by changing what makes it right; evidence is one unbroken span
   with its capital letters; the short style says what correct_answer is.
4. Never ask "which one" when the excerpt names several things of a kind; the stem must not ask for
   something the key only repeats.
5. Question types and option counts: single-answer prompts for 2-6 options, "select all that
   apply" (multi) and true/false prompts in both styles, and the declared field order for backends
   that keep it. The stand-alone rule in every style (STANDALONE_RULE, SHORT_STANDALONE_RULE,
   STANDALONE_REMINDER): ask about what the lesson teaches, not its examples' incidental details,
   and make every question make sense without the slide. Question forms (qgen.forms) on each
   single-answer request line, echoed in the item's "form" field. Otherwise single-answer prompts
   with four options are word for word revision 4. The shared_prefix layout (LAYOUTS) for the
   DeepSeek teacher: the same rules, all types in one cached system message.
6. Scenario sets (docs/design/scenario-sets.md), full style: the scenario call (SCENARIO_SYSTEM_TEMPLATE,
   "new" and "lesson") and the scenario-questions call (SCENARIO_QUESTION_TEMPLATE with
   SCENARIO_TYPE_RULES, evidence_scenario and evidence_lesson). Standalone prompts are unchanged.
7. The question language (question_lang): questions in Thai or English, whatever the lesson's
   language. A cross-language call gets CROSS_LANGUAGE_RULE in its system message and a reminder
   that opens with the cross-language sentence (the evidence stays a word-for-word quote in the
   lesson's language); form instructions use the question language's words. A call whose question
   language is the lesson's is word for word revision 6, so the fine-tune's prompts are unchanged.
"""


def prompt_digest(texts: Sequence[str]) -> str:
    """
    Fingerprints prompt text, so any edit to it gives a new PROMPT_VERSION.

    @param texts every template string, in a fixed order
    @return the first 8 hex digits of the SHA-256 of the texts
    """
    return hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()[:8]


PROMPT_VERSION = f"r{PROMPT_REVISION}-{prompt_digest(_ALL_TEXT)}"
"""
Version of the prompt text, e.g. "r2-1a2b3c4d": the hand-bumped revision, then a digest of every
template in this module, so it changes whenever the text changes even if nobody bumps the revision.
"""


def field_order(
    question_type: QuestionType | str = QuestionType.SINGLE, write_order: str = "sorted"
) -> tuple[str, ...]:
    """
    The order the model writes an item's fields in.

    @param question_type "single", "multi" or "true_false"
    @param write_order "sorted" (Ollama) or "declared" (qgen.schema's order)
    @return the field names; for single and "sorted" this is FIELD_ORDER
    @throws ValueError if the type or write order is unknown
    """
    if write_order not in WRITE_ORDERS:
        raise ValueError(f"unknown write order {write_order!r} (expected one of {WRITE_ORDERS})")
    qtype = _question_type(question_type)
    declared = tuple(generated_item_model(qtype, 2 if qtype is QuestionType.TRUE_FALSE
                                          else DEFAULT_OPTIONS).model_fields)
    return tuple(sorted(declared)) if write_order == "sorted" else declared


def _question_type(value: QuestionType | str) -> QuestionType:
    """
    @param value a question type or its name
    @return it as a QuestionType
    @throws ValueError if it is unknown
    """
    try:
        return QuestionType(value)
    except ValueError:
        names = ", ".join(t.value for t in QuestionType)
        raise ValueError(f"unknown question type {value!r} (expected one of {names})") from None


@functools.cache
def system_prompt(
    question_type: QuestionType | str = QuestionType.SINGLE,
    n_options: int = DEFAULT_OPTIONS,
    style: str = "full",
    write_order: str = "sorted",
    cross_language: bool = False,
) -> str:
    """
    The system message of one call: the rules (full) or the field list (short) of one question type
    and option count.

    @param question_type "single", "multi" or "true_false"
    @param n_options options per question (ignored for true_false)
    @param style "full" or "short"
    @param write_order "sorted" or "declared" (see field_order)
    @param cross_language true when the questions are in another language than the lesson: the
           full style's language rule becomes CROSS_LANGUAGE_RULE (the short style has none)
    @return the system message; FULL_SYSTEM_PROMPT and SHORT_SYSTEM_PROMPT for single answer with
            four options in sorted order
    @throws ValueError if the type, option count, style or write order is invalid
    """
    if cross_language and style == "full":
        return _cross_language(system_prompt(question_type, n_options, style, write_order))
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r} (expected one of {STYLES})")
    qtype = _question_type(question_type)
    if qtype is not QuestionType.TRUE_FALSE:
        check_option_count(qtype, n_options)
    order = field_order(qtype, write_order)
    if style == "short":
        return _short_system(qtype, n_options, order)
    blooms = _definition_lines(BLOOM_DEFINITIONS)
    difficulties = _definition_lines(DIFFICULTY_DEFINITIONS)
    declared = write_order == "declared"
    questions_rule = STANDALONE_RULE.format(question="question", stem="stem")
    if qtype is QuestionType.SINGLE:
        guide = dict(FIELD_GUIDE)
        n_wrong = n_options - 1
        guide["distractors"] = DISTRACTORS_GUIDE.format(
            count=f"{NUMBER_WORDS[n_wrong]} wrong answer{'s' if n_wrong > 1 else ''}",
            each="each " if n_wrong > 1 else "")
        if declared:
            guide["stem"] = DECLARED_STEM_GUIDE
        return FULL_SYSTEM_TEMPLATE.format(
            order_intro=DECLARED_ORDER_INTRO if declared else SORTED_ORDER_INTRO,
            fields=_field_lines(guide, order), standalone=questions_rule, blooms=blooms,
            difficulties=difficulties)
    if qtype is QuestionType.MULTI:
        guide = {name: text.format(k=n_options, max_keys=n_options - 1)
                 for name, text in MULTI_FIELD_GUIDE.items()}
        if declared:
            guide["stem"] = MULTI_DECLARED_STEM_GUIDE
        return MULTI_SYSTEM_TEMPLATE.format(
            k=n_options, order_intro=DECLARED_ORDER_INTRO if declared else SORTED_ORDER_INTRO,
            fields=_field_lines(guide, order), standalone=questions_rule, blooms=blooms,
            difficulties=difficulties)
    guide = dict(TRUE_FALSE_FIELD_GUIDE)
    if declared:
        guide["statement"] = TRUE_FALSE_DECLARED_STATEMENT_GUIDE
    return TRUE_FALSE_SYSTEM_TEMPLATE.format(
        order_intro=DECLARED_ORDER_INTRO if declared else TRUE_FALSE_SORTED_ORDER_INTRO,
        fields=_field_lines(guide, order),
        standalone=STANDALONE_RULE.format(question="statement", stem="statement"), blooms=blooms,
        difficulties=difficulties)


@functools.cache
def shared_system_prompt(write_order: str = "declared", cross_language: bool = False) -> str:
    """
    The system message of the shared_prefix layout: the full-style rules of every question type,
    with n for the option count, and the Bloom's level and difficulty definitions once at the end.
    It is the same text for every call, so a backend that caches prompt prefixes reuses it.

    @param write_order "sorted" or "declared" (see field_order)
    @param cross_language true for questions in another language than the lesson
           (CROSS_LANGUAGE_RULE in every type's rules)
    @return the system message
    @throws ValueError if the write order is unknown
    """
    if cross_language:
        return _cross_language(shared_system_prompt(write_order), count=len(QuestionType))
    if write_order not in WRITE_ORDERS:
        raise ValueError(f"unknown write order {write_order!r} (expected one of {WRITE_ORDERS})")
    declared = write_order == "declared"
    single_guide = dict(FIELD_GUIDE)
    single_guide["distractors"] = DISTRACTORS_GUIDE.format(count=_SHARED_WRONG_ANSWERS, each="each ")
    multi_guide = {name: text.format(k=_SHARED_N, max_keys=_SHARED_N_WRONG)
                   for name, text in MULTI_FIELD_GUIDE.items()}
    true_false_guide = dict(TRUE_FALSE_FIELD_GUIDE)
    if declared:
        single_guide["stem"] = DECLARED_STEM_GUIDE
        multi_guide["stem"] = MULTI_DECLARED_STEM_GUIDE
        true_false_guide["statement"] = TRUE_FALSE_DECLARED_STATEMENT_GUIDE
    intro = DECLARED_ORDER_INTRO if declared else SORTED_ORDER_INTRO
    sentinel = "\x00levels\x00"  # where the definitions would go; replaced below
    levels = {"blooms": sentinel, "difficulties": sentinel}
    sections = {
        QuestionType.SINGLE: FULL_SYSTEM_TEMPLATE.format(
            order_intro=intro, fields=_field_lines(single_guide, field_order(QuestionType.SINGLE, write_order)),
            standalone=STANDALONE_RULE.format(question="question", stem="stem"), **levels),
        QuestionType.MULTI: MULTI_SYSTEM_TEMPLATE.format(
            k=_SHARED_N, order_intro=intro,
            fields=_field_lines(multi_guide, field_order(QuestionType.MULTI, write_order)),
            standalone=STANDALONE_RULE.format(question="question", stem="stem"), **levels),
        QuestionType.TRUE_FALSE: TRUE_FALSE_SYSTEM_TEMPLATE.format(
            order_intro=DECLARED_ORDER_INTRO if declared else TRUE_FALSE_SORTED_ORDER_INTRO,
            fields=_field_lines(true_false_guide, field_order(QuestionType.TRUE_FALSE, write_order)),
            standalone=STANDALONE_RULE.format(question="statement", stem="statement"), **levels),
    }
    block = f"\n   Bloom's levels:\n{sentinel}\n   Difficulty:\n{sentinel}"
    parts = [SHARED_PREFIX_INTRO]
    for qtype, text in sections.items():
        assert text.count(block) == 1, qtype
        parts.append(_SHARED_TYPE_HEADING.format(type=qtype.value) + "\n"
                     + text.replace(block, " " + _SHARED_LEVELS_POINTER).rstrip())
    parts.append(f"{_SHARED_LEVELS_HEADING}\n   Bloom's levels:\n{_definition_lines(BLOOM_DEFINITIONS)}"
                 f"\n   Difficulty:\n{_definition_lines(DIFFICULTY_DEFINITIONS)}")
    return "\n\n".join(parts) + "\n"


def shared_type_line(question_type: QuestionType | str, n_options: int) -> str:
    """
    @param question_type the call's question type
    @param n_options its options per question
    @return the line that opens a shared_prefix user message: the type and n
    """
    qtype = _question_type(question_type)
    return _SHARED_TYPE_LINE[qtype].format(k=n_options, wrong=n_options - 1, max_keys=n_options - 1)


def _short_system(qtype: QuestionType, n_options: int, order: Sequence[str]) -> str:
    """
    @param qtype the question type
    @param n_options options per question
    @param order the field order
    @return the short-style system message: the field list with a few words per field
    """
    question = "question"
    if qtype is QuestionType.SINGLE:
        intro, hints = SHORT_SINGLE_INTRO, dict(SHORT_FIELD_HINTS)
        n_wrong = n_options - 1
        hints["distractors"] = SHORT_WRONG_ANSWERS[min(n_wrong, 2)].format(n=n_wrong)
    elif qtype is QuestionType.MULTI:
        intro, hints = SHORT_MULTI_INTRO.format(k=n_options), SHORT_MULTI_HINTS
    else:
        intro, hints, question = SHORT_TRUE_FALSE_INTRO, SHORT_TRUE_FALSE_HINTS, "statement"
    fields = ", ".join(f'"{name}" ({hints[name]})' if name in hints else f'"{name}"'
                       for name in order)
    return (intro + " " + SHORT_STANDALONE_RULE.format(question=question) + SHORT_JSON_LEAD
            + '{"items": [{' + fields + "}]}.")


def generation_messages(
    chunk: Chunk,
    slots: Sequence[Slot],
    lang: str,
    *,
    style: str = "full",
    lesson_title: str | None = None,
    avoid_stems: Sequence[str] = (),
    feedback: str | None = None,
    write_order: str = "sorted",
    layout: str = "per_type",
    question_lang: str | None = None,
) -> list[Message]:
    """
    Builds the chat messages that ask for one chunk's questions of one type and option count.

    @param chunk the excerpt to ask about
    @param slots the planned items for this call, in the order the model should write them; they
           share one question type and option count (Slot.group)
    @param lang "th" or "en", the lesson's language (the evidence is quoted in it)
    @param style "full" (every rule, for prompted models) or "short" (fine-tuned model)
    @param lesson_title the lesson's title, shown above the excerpt when known
    @param avoid_stems stems already in the set, listed so the model asks about other points
    @param feedback what was wrong with the previous attempt, for a repair round
    @param write_order "sorted" (Ollama, the default) or "declared": the field order the system
           message describes
    @param layout "per_type" (the default) or "shared_prefix" (full style only): see LAYOUTS
    @param question_lang "th" or "en", the language the stem, options and rationale are written
           in; None (the default) for the lesson's language, which gives the revision-6 text
    @return a system message and one user message; the user message ends with the per-call parts
    @throws ValueError if lang, question_lang, style, write_order or layout is unknown, slots is
            empty, the slots mix question types or option counts, or shared_prefix is asked for
            the short style
    """
    qlang = question_language(lang, question_lang)
    cross = qlang != lang
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r} (expected one of {STYLES})")
    if write_order not in WRITE_ORDERS:
        raise ValueError(f"unknown write order {write_order!r} (expected one of {WRITE_ORDERS})")
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r} (expected one of {LAYOUTS})")
    if layout == "shared_prefix" and style != "full":
        raise ValueError("the shared_prefix layout is for the full style only")
    if not slots:
        raise ValueError("slots must not be empty")
    groups = {slot.group for slot in slots}
    if len(groups) > 1:
        raise ValueError(f"one call asks for one question type and option count, got {sorted(groups)}")
    qtype, n_options = next(iter(groups))
    statements = qtype is QuestionType.TRUE_FALSE
    sections = []
    if layout == "shared_prefix":
        system = shared_system_prompt(write_order, cross)
        sections.append(shared_type_line(qtype, n_options))
    else:
        system = system_prompt(qtype, n_options, style, write_order, cross)
    sections.append(_excerpt_section(chunk, lesson_title))
    if style == "full":
        request = [_FULL_REQUEST.format(questions=_questions(len(slots), statements))]
        for i, s in enumerate(slots, 1):
            if statements:
                request.append(_FULL_TRUE_FALSE_LINE.format(
                    number=i, bloom=s.bloom.value, hint=BLOOM_HINTS[s.bloom],
                    difficulty=s.difficulty.value, truth=_FULL_TRUTH[s.wants_true]))
            else:
                line = _FULL_ITEM_LINE.format(number=i, bloom=s.bloom.value,
                                              hint=BLOOM_HINTS[s.bloom],
                                              difficulty=s.difficulty.value)
                if s.form is not None:
                    line += _FULL_FORM_PART.format(form=s.form.value,
                                                   instruction=form_instruction(s.form, qlang))
                request.append(line)
        request.append(_reminder(qtype, n_options, lang, write_order, qlang))
    else:
        request = [_SHORT_REQUEST.format(questions=_questions(len(slots), statements),
                                         language=LANGUAGE_NAMES[qlang])]
        for i, s in enumerate(slots, 1):
            if statements:
                request.append(_SHORT_TRUE_FALSE_LINE.format(
                    number=i, bloom=s.bloom.value, difficulty=s.difficulty.value,
                    truth=_SHORT_TRUTH[s.wants_true]))
            else:
                line = _SHORT_ITEM_LINE.format(number=i, bloom=s.bloom.value,
                                               difficulty=s.difficulty.value)
                if s.form is not None:
                    line += _SHORT_FORM_PART.format(form=s.form.value)
                request.append(line)
    sections.append("\n".join(request))

    stems = [" ".join(stem.split()) for stem in avoid_stems if stem.strip()]
    if stems:
        sections.append("\n".join([_AVOID_HEADER, *(_AVOID_LINE.format(stem=s) for s in stems)]))
    if feedback and feedback.strip():
        sections.append(f"{_FEEDBACK_HEADER}\n{feedback.strip()}")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def _reminder(qtype: QuestionType, n_options: int, lang: str, write_order: str,
              question_lang: str | None = None) -> str:
    """
    @param qtype the question type
    @param n_options options per question
    @param lang "th" or "en", the lesson's language
    @param write_order "sorted" or "declared"
    @param question_lang the question language, or None for the lesson's
    @return the reminder that closes a full-style request, right before the model writes, with
            the stand-alone rule once more at its end; the question language's reminder, opened
            by the cross-language sentence when it is not the lesson's (_cross_reminder)
    """
    qlang = question_language(lang, question_lang)
    if qtype is QuestionType.TRUE_FALSE:
        reminder = _cross_reminder(_TRUE_FALSE_REMINDER[qlang], lang, qlang, statements=True)
        return f"{reminder} {STANDALONE_REMINDER.format(question='statement')}"
    stem = _STEM_CLAUSE[write_order]
    if qtype is QuestionType.MULTI:
        reminder = _MULTI_REMINDER[qlang].format(k=n_options, stem=stem)
    else:
        reminder = _FULL_REMINDER_TEMPLATE[qlang].format(stem=stem)
    reminder = _cross_reminder(reminder, lang, qlang)
    return f"{reminder} {STANDALONE_REMINDER.format(question='question')}"


def _excerpt_section(chunk: Chunk, lesson_title: str | None) -> str:
    """
    Formats the cacheable head of the user message: title, section heading and excerpt.

    @param chunk the excerpt to show
    @param lesson_title the lesson's title, or None
    @return the lines above and including the excerpt
    """
    lines = []
    title = lesson_title.strip() if lesson_title else ""
    if title:
        lines.append(_LESSON_LINE.format(title=title))
    heading = chunk.heading.strip() if chunk.heading else ""
    if heading and heading != title:
        lines.append(_SECTION_LINE.format(heading=heading))
    lines.append(_EXCERPT_BLOCK.format(text=chunk.text))
    return "\n".join(lines)


def _questions(n: int, statements: bool = False) -> str:
    """
    Counts questions (or true/false statements) in words, singular or plural.

    @param n how many
    @param statements true for true/false statements
    @return "1 question", "<n> questions", "1 statement" or "<n> statements"
    """
    if statements:
        return _ONE_STATEMENT if n == 1 else _N_STATEMENTS.format(n=n)
    return _ONE_QUESTION if n == 1 else _N_QUESTIONS.format(n=n)


# ---------------------------------------------------------------------------------------------
# Scenario sets: the scenario call and the scenario-questions call (full style)


def scenario_field_order(write_order: str = "sorted") -> tuple[str, ...]:
    """
    @param write_order "sorted" (Ollama) or "declared" (concepts, lesson_evidence, title, scenario)
    @return the order the model writes a scenario's fields in
    @throws ValueError if the write order is unknown
    """
    if write_order not in WRITE_ORDERS:
        raise ValueError(f"unknown write order {write_order!r} (expected one of {WRITE_ORDERS})")
    declared = tuple(GeneratedScenario.model_fields)
    return tuple(sorted(declared)) if write_order == "sorted" else declared


def scenario_question_field_order(
    question_type: QuestionType | str = QuestionType.SINGLE, write_order: str = "sorted"
) -> tuple[str, ...]:
    """
    @param question_type "single", "multi" or "true_false"
    @param write_order "sorted" or "declared"
    @return the order the model writes a scenario question's fields in
    @throws ValueError if the type or write order is unknown
    """
    if write_order not in WRITE_ORDERS:
        raise ValueError(f"unknown write order {write_order!r} (expected one of {WRITE_ORDERS})")
    qtype = _question_type(question_type)
    model = scenario_item_model(qtype, 2 if qtype is QuestionType.TRUE_FALSE else DEFAULT_OPTIONS)
    declared = tuple(model.model_fields)
    return tuple(sorted(declared)) if write_order == "sorted" else declared


def _scenario_source(source: str) -> str:
    """
    @param source "new" or "lesson" (a ScenarioSource or its value)
    @return it as a string
    @throws ValueError if it is unknown
    """
    value = str(getattr(source, "value", source))
    if value not in SCENARIO_SYSTEM_TEMPLATE:
        raise ValueError(f"unknown scenario source {source!r} (expected 'new' or 'lesson')")
    return value


@functools.cache
def scenario_system_prompt(source: str = "new", write_order: str = "sorted",
                           cross_language: bool = False) -> str:
    """
    @param source "new" (write a new case) or "lesson" (copy an example of the excerpt)
    @param write_order "sorted" or "declared"
    @param cross_language true for a new scenario in another language than the lesson
           (CROSS_LANGUAGE_RULE)
    @return the scenario call's system message
    @throws ValueError if the source or write order is unknown, or cross_language is asked for a
            copied ("lesson") scenario, which stays in the lesson's language
    """
    source = _scenario_source(source)
    if cross_language:
        if source != "new":
            raise ValueError("a scenario copied from the lesson stays in the lesson's language")
        return _cross_language(scenario_system_prompt(source, write_order))
    order = scenario_field_order(write_order)
    guide = {**SCENARIO_FIELD_GUIDE, "scenario": SCENARIO_TEXT_GUIDE[source]}
    intro = DECLARED_ORDER_INTRO if write_order == "declared" else SCENARIO_SORTED_INTRO
    return SCENARIO_SYSTEM_TEMPLATE[source].format(order_intro=intro, fields=_field_lines(guide, order))


@functools.cache
def scenario_question_system_prompt(
    question_type: QuestionType | str = QuestionType.SINGLE,
    n_options: int = DEFAULT_OPTIONS,
    write_order: str = "sorted",
    cross_language: bool = False,
) -> str:
    """
    @param question_type "single", "multi" or "true_false"
    @param n_options options per question (ignored for true_false)
    @param write_order "sorted" or "declared"
    @param cross_language true for questions in another language than the lesson
           (CROSS_LANGUAGE_RULE)
    @return the system message of a scenario-questions call of that type and option count
    @throws ValueError if the type, option count or write order is invalid
    """
    if cross_language:
        return _cross_language(scenario_question_system_prompt(question_type, n_options, write_order))
    qtype = _question_type(question_type)
    if qtype is not QuestionType.TRUE_FALSE:
        check_option_count(qtype, n_options)
    order = scenario_question_field_order(qtype, write_order)
    declared = write_order == "declared"
    question = "statement" if qtype is QuestionType.TRUE_FALSE else "question"
    if qtype is QuestionType.SINGLE:
        guide = dict(FIELD_GUIDE)
        n_wrong = n_options - 1
        guide["distractors"] = DISTRACTORS_GUIDE.format(
            count=f"{NUMBER_WORDS[n_wrong]} wrong answer{'s' if n_wrong > 1 else ''}",
            each="each " if n_wrong > 1 else "")
        if declared:
            guide["stem"] = DECLARED_STEM_GUIDE
        intro = DECLARED_ORDER_INTRO if declared else SORTED_ORDER_INTRO
    elif qtype is QuestionType.MULTI:
        guide = {name: text.format(k=n_options, max_keys=n_options - 1)
                 for name, text in MULTI_FIELD_GUIDE.items()}
        if declared:
            guide["stem"] = MULTI_DECLARED_STEM_GUIDE
        intro = DECLARED_ORDER_INTRO if declared else SORTED_ORDER_INTRO
    else:
        guide = dict(TRUE_FALSE_FIELD_GUIDE)
        if declared:
            guide["statement"] = TRUE_FALSE_DECLARED_STATEMENT_GUIDE
        intro = DECLARED_ORDER_INTRO if declared else TRUE_FALSE_SORTED_ORDER_INTRO
    guide.pop("evidence", None)
    guide |= {name: text.format(question=question) for name, text in SCENARIO_QUESTION_FIELD_GUIDE.items()}
    single = qtype is QuestionType.SINGLE
    return SCENARIO_QUESTION_TEMPLATE.format(
        questions=f"{question}s", question=question, order_intro=intro,
        fields=_field_lines(guide, order), type_rules=SCENARIO_TYPE_RULES[qtype].format(k=n_options),
        follow=10, and_form=" and question form" if single else "",
        blooms=_definition_lines(SCENARIO_BLOOM_HINTS),
        difficulties=_definition_lines(DIFFICULTY_DEFINITIONS), language=11)


def scenario_messages(
    chunks: Sequence[Chunk],
    lang: str,
    source: str = "new",
    *,
    lesson_title: str | None = None,
    avoid: Sequence[tuple[str, str]] = (),
    feedback: str | None = None,
    write_order: str = "sorted",
    question_lang: str | None = None,
) -> list[Message]:
    """
    Builds the messages of one scenario call.

    @param chunks the 1-2 excerpts the scenario is written from, main chunk first
    @param lang "th" or "en", the lesson's language
    @param source "new" or "lesson"
    @param lesson_title the lesson's title, shown above the excerpts
    @param avoid (title, text) of the set's other scenarios, so this one differs from them
    @param feedback what was wrong with the previous attempt, for a regeneration
    @param write_order "sorted" or "declared"
    @param question_lang the language the scenario and its questions are written in, or None for
           the lesson's; another language than the lesson's needs the "new" source
    @return a system message and one user message
    @throws ValueError if lang, question_lang, source or write_order is unknown, chunks is empty,
            or a "lesson" scenario is asked for in another language
    """
    qlang = question_language(lang, question_lang)
    cross = qlang != lang
    if not chunks:
        raise ValueError("chunks must not be empty")
    source = _scenario_source(source)
    system = scenario_system_prompt(source, write_order, cross)
    request = _SCENARIO_REQUEST[source].format(language=LANGUAGE_NAMES[qlang],
                                               length=_SCENARIO_LENGTH[qlang])
    if cross:
        request += " " + _CROSS_SCENARIO_REQUEST.format(lesson_language=LANGUAGE_NAMES[lang],
                                                        language=LANGUAGE_NAMES[qlang])
    sections = [_excerpts_section(chunks, lesson_title), request]
    others = [_SCENARIO_AVOID_LINE.format(title=" ".join(title.split()),
                                          opening=_opening(text)) for title, text in avoid]
    if others:
        sections.append("\n".join([_SCENARIO_AVOID_HEADER, *others]))
    if feedback and feedback.strip():
        sections.append(f"{_FEEDBACK_HEADER}\n{feedback.strip()}")
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(sections)}]


def scenario_question_messages(
    chunks: Sequence[Chunk],
    scenario_title: str,
    scenario_text: str,
    slots: Sequence[Slot],
    lang: str,
    *,
    lesson_title: str | None = None,
    avoid_stems: Sequence[str] = (),
    feedback: str | None = None,
    write_order: str = "sorted",
    question_lang: str | None = None,
) -> list[Message]:
    """
    Builds the messages of one scenario-questions call: the excerpts, the scenario, then one
    request line per slot as in the standalone full style.

    @param chunks the scenario's excerpts, main chunk first
    @param scenario_title the scenario's title
    @param scenario_text the scenario
    @param slots the questions to write, all of one type and option count
    @param lang "th" or "en"
    @param lesson_title the lesson's title
    @param avoid_stems stems already kept for this scenario or set
    @param feedback what was wrong with the previous attempt, for a repair
    @param write_order "sorted" or "declared"
    @param question_lang the language of the questions (and of the scenario), or None for the
           lesson's
    @return a system message and one user message
    @throws ValueError if lang, question_lang or write_order is unknown, chunks or slots is empty,
            or the slots mix question types or option counts
    """
    qlang = question_language(lang, question_lang)
    cross = qlang != lang
    if not chunks or not slots:
        raise ValueError("chunks and slots must not be empty")
    groups = {slot.group for slot in slots}
    if len(groups) > 1:
        raise ValueError(f"one call asks for one question type and option count, got {sorted(groups)}")
    qtype, n_options = next(iter(groups))
    statements = qtype is QuestionType.TRUE_FALSE
    request = [_SCENARIO_QUESTION_REQUEST.format(questions=_questions(len(slots), statements))]
    for i, s in enumerate(slots, 1):
        hint = SCENARIO_BLOOM_HINTS[s.bloom]
        if statements:
            request.append(_FULL_TRUE_FALSE_LINE.format(number=i, bloom=s.bloom.value, hint=hint,
                                                        difficulty=s.difficulty.value,
                                                        truth=_FULL_TRUTH[s.wants_true]))
            continue
        line = _FULL_ITEM_LINE.format(number=i, bloom=s.bloom.value, hint=hint,
                                      difficulty=s.difficulty.value)
        if s.form is not None:
            line += _FULL_FORM_PART.format(form=s.form.value, instruction=form_instruction(s.form, qlang))
        request.append(line)
    reminder = _SCENARIO_REMINDER[qlang].format(question="statement" if statements else "question")
    request.append(_cross_reminder(reminder, lang, qlang, statements=statements, scenario=True))
    sections = [_excerpts_section(chunks, lesson_title),
                _SCENARIO_BLOCK.format(title=" ".join(scenario_title.split()), text=scenario_text.strip()),
                "\n".join(request)]
    stems = [" ".join(stem.split()) for stem in avoid_stems if stem.strip()]
    if stems:
        sections.append("\n".join([_AVOID_HEADER, *(_AVOID_LINE.format(stem=s) for s in stems)]))
    if feedback and feedback.strip():
        sections.append(f"{_FEEDBACK_HEADER}\n{feedback.strip()}")
    return [{"role": "system", "content": scenario_question_system_prompt(qtype, n_options, write_order,
                                                                        cross)},
            {"role": "user", "content": "\n\n".join(sections)}]


def _excerpts_section(chunks: Sequence[Chunk], lesson_title: str | None) -> str:
    """
    @param chunks one or more excerpts
    @param lesson_title the lesson's title, or None
    @return the first excerpt's section (_excerpt_section), then each further excerpt with its
            own section heading
    """
    parts = [_excerpt_section(chunks[0], lesson_title)]
    for chunk in chunks[1:]:
        heading = chunk.heading.strip() if chunk.heading else ""
        lines = [_SECTION_LINE.format(heading=heading)] if heading else []
        lines.append(_EXCERPT_BLOCK.format(text=chunk.text))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _opening(text: str, limit: int = 120) -> str:
    """
    @param text a scenario
    @param limit most characters to keep
    @return its start on one line, cut at a word where it is too long
    """
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit].rsplit(" ", 1)[0] if " " in flat[:limit] else flat[:limit]
    return cut + " (cut)"
