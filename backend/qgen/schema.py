"""
Output contract: what the LLM must write, and what the app stores.

Three question types (QuestionType), all closed and auto-gradable:

| type       | options                         | keys                 | the model writes                         |
|------------|---------------------------------|----------------------|------------------------------------------|
| single     | 2-6 (default 4)                 | exactly one          | correct_answer + k-1 distractors          |
| multi      | 3-6, "select all that apply"    | 1 to k-1             | correct_answers + distractors, k in total |
| true_false | 2, fixed and localized          | True or False        | statement + is_true                       |

Two layers:

1. The generated models (GeneratedMCQ, GeneratedMulti, GeneratedTrueFalse): exactly what the model
   writes. generated_set_schema(n, type, k) is handed to Ollama (`format=`) or vLLM
   (`response_format=`), so the decoder can only produce JSON that fits it; one call asks for one
   type and one option count. Fields are declared in generation order: the level labels, the
   evidence, the stem (or statement), the answers, the rationale.
2. MCQItem: what the app stores and shows, after to_mcq_item() places the answers in display order.
   It stays backward compatible with the items stored before question types existed (`type`
   defaults to "single", `answer_index` is still read and written for one-key items).
"""

from __future__ import annotations

import copy
import functools
import random
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Any, ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    create_model,
    model_serializer,
    model_validator,
)

NonEmptyText = Annotated[str, Field(min_length=1)]


class Bloom(StrEnum):
    """Revised Bloom's taxonomy levels, lowest first."""

    REMEMBER = "remember"
    UNDERSTAND = "understand"
    APPLY = "apply"
    ANALYZE = "analyze"
    EVALUATE = "evaluate"
    CREATE = "create"


class Difficulty(StrEnum):
    """How hard a question is for the lesson's intended students."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class QuestionType(StrEnum):
    """The closed, auto-gradable question types, in the order a plan lists them."""

    SINGLE = "single"
    MULTI = "multi"
    TRUE_FALSE = "true_false"


class QuestionForm(StrEnum):
    """
    What a single-answer question asks for (5W1H), in the fixed order ties are broken in.
    qgen.forms classifies stems and plans forms; multi and true/false items have no form.
    """

    WHAT = "what"
    WHICH = "which"
    WHY = "why"
    HOW = "how"
    WHEN = "when"
    WHERE = "where"
    WHO = "who"
    HOW_MUCH = "how_much"
    WHAT_IF = "what_if"


DEFAULT_OPTIONS = 4
"""Options per single or multi question when the caller gives none (the app's A-D format)."""

MAX_OPTIONS = 6
"""Most options any question may have (letters A-F)."""

OPTION_LIMITS: dict[QuestionType, tuple[int, int]] = {
    QuestionType.SINGLE: (2, MAX_OPTIONS),
    QuestionType.MULTI: (3, MAX_OPTIONS),
    QuestionType.TRUE_FALSE: (2, 2),
}
"""
Fewest and most options per question type.

A multi question needs at least 3 options so that it can hold one key and one wrong option and still
be more than a two-way choice; with 2 options "select all that apply" is a true/false question in
disguise. Six (A-F) is the upper bound; more options mostly add weak distractors.
"""

OPTION_LETTERS = "ABCDEF"
"""Letters of the options in display order, as students and the verifier see them."""

TRUE_FALSE_OPTIONS: dict[str, tuple[str, str]] = {
    "en": ("True", "False"),
    "th": ("ถูก", "ผิด"),
}
"""The fixed options of a true/false item per lesson language: the true answer first."""


def normalize_option(option: str) -> str:
    """
    Reduces an option to the form used for comparing options with each other.

    @param option the option text
    @return the text with whitespace collapsed and case folded
    """
    return " ".join(option.split()).casefold()


def check_option_count(question_type: QuestionType | str, n_options: int) -> QuestionType:
    """
    Validates an option count for a question type.

    @param question_type "single", "multi" or "true_false"
    @param n_options how many options each question gets (2 for true_false)
    @return the question type as a QuestionType
    @throws ValueError if the type is unknown or the count is outside OPTION_LIMITS
    """
    try:
        qtype = QuestionType(question_type)
    except ValueError:
        names = ", ".join(t.value for t in QuestionType)
        raise ValueError(f"unknown question type {question_type!r} (expected one of {names})") from None
    low, high = OPTION_LIMITS[qtype]
    if isinstance(n_options, bool) or not isinstance(n_options, int) or not low <= n_options <= high:
        if qtype is QuestionType.TRUE_FALSE:
            raise ValueError(f"true_false questions always have 2 options, got {n_options!r}")
        raise ValueError(f"{qtype.value} questions take {low} to {high} options, got {n_options!r}")
    return qtype


def true_false_options(lang: str) -> tuple[str, str]:
    """
    @param lang "th" or "en"
    @return the true/false item's options in that language, the true answer first
    @throws ValueError if lang is unknown
    """
    if lang not in TRUE_FALSE_OPTIONS:
        raise ValueError(f"lang must be 'th' or 'en', got {lang!r}")
    return TRUE_FALSE_OPTIONS[lang]


OPTION_ABBREVIATIONS = frozenset({"etc.", "e.g.", "i.e.", "vs.", "inc.", "ltd.", "co.", "no.",
                                  "dr.", "mr.", "mrs.", "ms.", "st.", "a.m.", "p.m."})
"""Last words whose full stop belongs to the word, so even_option_endings keeps it."""

SENTENCE_OPTION_MIN_WORDS = 4
"""Words every option needs before a full stop on all of them counts as sentence punctuation."""


_SELECT_ALL_NOTE = re.compile(
    r"(?:\s*[\(\[]\s*(?:select|choose|mark|tick|check|เลือก|ตอบ)[^\)\]]{0,40}[\)\]]\s*\.?"
    r"|\s+(?:select|choose|mark|tick|check) all (?:that|which) appl(?:y|ies)\.?)\s*$",
    re.IGNORECASE)
"""A closing "(Select all that apply.)" or "(เลือกได้มากกว่า 1 ข้อ)" in a select-all stem."""


def _trim_multi_options(keys: list[str], wrong: list[str], n_options: int
                        ) -> tuple[list[str], list[str]]:
    """
    Trims a select-all question that wrote too many options down to n_options: extra wrong
    options go first, then extra right ones, keeping at least one of each. Models often wrote
    3 right and 3 wrong for a 4-option question, and the whole question was lost (observed: two empty
    slots in a 20-question set); dropping options keeps every remaining one true to its
    role. Too few options can't be fixed here and still fail validation.

    @param keys the right options as written
    @param wrong the wrong options as written
    @param n_options how many options the question must have
    @return the kept right and wrong options
    """
    while len(keys) + len(wrong) > n_options and len(wrong) > 1:
        wrong.pop()
    while len(keys) + len(wrong) > n_options and len(keys) > 1:
        keys.pop()
    return keys, wrong


def without_select_all_note(stem: str) -> str:
    """
    Drops a closing select-all note from a stem: the app, the exports and the practice page add
    their own ("Choose all that apply."), so the note showed twice.

    @param stem a select-all stem
    @return the stem without the note (unchanged if it has none, or if nothing would be left)
    """
    trimmed = _SELECT_ALL_NOTE.sub("", stem).rstrip()
    return trimmed or stem


def _has_full_stop(option: str) -> bool:
    """
    @param option one answer option
    @return true if it ends with a full stop that isn't part of an abbreviation or an ellipsis
    """
    text = option.rstrip()
    if not text.endswith(".") or text.endswith(".."):
        return False
    last = text.split()[-1].lower()
    return last not in OPTION_ABBREVIATIONS and not (len(last) >= 4 and last.count(".") >= 2)


def even_option_endings(options: Sequence[str]) -> list[str]:
    """
    Makes the options of one question end alike, so a full stop gives nothing away. Models put a
    full stop on some options and not others: in one 50-question set (a private slide deck,
    fine-tuned Typhoon) 33 of 136 wrong options and none of the 34 keys ended with one, so "ends
    with a full stop" meant "wrong". A Thai option never keeps a full stop (Thai writing doesn't use it);
    English options keep theirs only when every option has one and has at least
    SENTENCE_OPTION_MIN_WORDS words, that is when they are all sentences.

    @param options every option of one question, in any order
    @return the options with the full stops that don't belong removed
    """
    stops = [_has_full_stop(o) for o in options]
    thai = [any("฀" <= ch <= "๿" for ch in o) for o in options]
    sentences = all(stops) and all(len(o.split()) >= SENTENCE_OPTION_MIN_WORDS for o in options)
    return [o.rstrip()[:-1].rstrip() if stop and (is_thai or not sentences) else o
            for o, stop, is_thai in zip(options, stops, thai)]


def _require_distinct(options: Sequence[str], what: str) -> None:
    """
    @param options every option of one question
    @param what how the error names them, e.g. "correct_answer and distractors"
    @throws ValueError if two options match after normalize_option()
    """
    if len({normalize_option(o) for o in options}) != len(options):
        raise ValueError(f"{what} must be {len(options)} different options")


class GeneratedMCQ(BaseModel):
    """
    One single-answer question with four options, exactly as the LLM writes it. Other option
    counts are subclasses from generated_item_model("single", k), with k - 1 distractors.

    Fields are declared in generation order: the model echoes the question form it was asked for
    (qgen.forms; None in items written before forms existed), commits to a level, then copies its
    evidence from the lesson, then writes the question about that evidence, its answers and the
    rationale.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    QUESTION_TYPE: ClassVar[QuestionType] = QuestionType.SINGLE

    form: QuestionForm | None = None
    bloom: Bloom
    difficulty: Difficulty
    evidence: str = Field(min_length=1, description="Lesson sentence, copied word for word")
    stem: str = Field(min_length=1)
    correct_answer: str = Field(min_length=1)
    distractors: list[NonEmptyText] = Field(min_length=3, max_length=3)
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def _require_distinct_options(self) -> GeneratedMCQ:
        """
        Makes the options end alike (even_option_endings), then rejects an item whose options are
        not all different.

        @return this item, with its options' endings evened out
        @throws ValueError if two options match after normalize_option()
        """
        options = even_option_endings([self.correct_answer, *self.distractors])
        self.correct_answer, self.distractors = options[0], options[1:]
        _require_distinct(options, "correct_answer and distractors")
        return self

    @model_serializer(mode="wrap")
    def _omit_missing_form(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """
        Leaves `form` out of the dump when the item has none, so items written before question
        forms existed dump exactly as they did.

        @param handler pydantic's default serializer
        @return the fields, without a None form
        """
        data = handler(self)
        if data.get("form", "") is None:
            data.pop("form")
        return data

    @property
    def question_type(self) -> QuestionType:
        """
        @return QuestionType.SINGLE
        """
        return QuestionType.SINGLE

    @property
    def n_options(self) -> int:
        """
        @return the key plus the distractors
        """
        return 1 + len(self.distractors)


class GeneratedMulti(BaseModel):
    """
    One "select all that apply" question, exactly as the LLM writes it: every right answer, then
    the wrong ones, N_OPTIONS in total. generated_item_model("multi", k) gives the class for k
    options (each list holds 1 to k - 1 answers; the total is checked after decoding, because a
    JSON schema can't state it).
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    QUESTION_TYPE: ClassVar[QuestionType] = QuestionType.MULTI
    N_OPTIONS: ClassVar[int] = DEFAULT_OPTIONS

    bloom: Bloom
    difficulty: Difficulty
    evidence: str = Field(min_length=1, description="Lesson sentence, copied word for word")
    stem: str = Field(min_length=1)
    correct_answers: list[NonEmptyText] = Field(min_length=1, max_length=DEFAULT_OPTIONS - 1)
    distractors: list[NonEmptyText] = Field(min_length=1, max_length=DEFAULT_OPTIONS - 1)
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def _require_option_count(self) -> GeneratedMulti:
        """
        Makes the options end alike (even_option_endings), then rejects an item whose options
        don't add up to N_OPTIONS or repeat each other.

        @return this item, with its options' endings evened out
        @throws ValueError if the total is wrong or two options match after normalize_option()
        """
        self.stem = without_select_all_note(self.stem)
        self.correct_answers, self.distractors = _trim_multi_options(
            list(self.correct_answers), list(self.distractors), self.N_OPTIONS)
        options = even_option_endings([*self.correct_answers, *self.distractors])
        n_keys = len(self.correct_answers)
        self.correct_answers, self.distractors = options[:n_keys], options[n_keys:]
        if len(options) != self.N_OPTIONS:
            raise ValueError(f"correct_answers and distractors must be {self.N_OPTIONS} options in "
                             f"total, got {len(self.correct_answers)} + {len(self.distractors)}")
        _require_distinct(options, "correct_answers and distractors")
        return self

    @property
    def question_type(self) -> QuestionType:
        """
        @return QuestionType.MULTI
        """
        return QuestionType.MULTI

    @property
    def n_options(self) -> int:
        """
        @return the right answers plus the wrong ones
        """
        return len(self.correct_answers) + len(self.distractors)


class GeneratedTrueFalse(BaseModel):
    """
    One true/false statement, exactly as the LLM writes it. A false statement must be clearly
    contradicted by the evidence, not just unmentioned (the verifier checks it).
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    QUESTION_TYPE: ClassVar[QuestionType] = QuestionType.TRUE_FALSE

    bloom: Bloom
    difficulty: Difficulty
    evidence: str = Field(min_length=1, description="Lesson sentence, copied word for word")
    statement: str = Field(min_length=1)
    is_true: bool
    rationale: str = Field(min_length=1)

    @property
    def question_type(self) -> QuestionType:
        """
        @return QuestionType.TRUE_FALSE
        """
        return QuestionType.TRUE_FALSE

    @property
    def n_options(self) -> int:
        """
        @return 2 (True and False)
        """
        return 2


GeneratedItem = GeneratedMCQ | GeneratedMulti | GeneratedTrueFalse
"""Any question as the model writes it."""


class GeneratedSet(BaseModel):
    """What one LLM call returns: the single-answer, four-option questions for one chunk."""

    model_config = ConfigDict(extra="forbid")

    items: list[GeneratedMCQ] = Field(min_length=1)


@functools.cache
def generated_item_model(
    question_type: QuestionType | str = QuestionType.SINGLE, n_options: int = DEFAULT_OPTIONS
) -> type[BaseModel]:
    """
    The model class one item of a call must validate against.

    @param question_type "single", "multi" or "true_false"
    @param n_options options per question (ignored for true_false, which always has 2)
    @return GeneratedMCQ for single with 4 options, GeneratedTrueFalse for true_false, otherwise a
            subclass fixed to n_options (cached, so a type and count always give the same class)
    @throws ValueError if the type is unknown or the count is outside OPTION_LIMITS
    """
    qtype = QuestionType(question_type) if question_type in set(QuestionType) else question_type
    if qtype == QuestionType.TRUE_FALSE:
        return GeneratedTrueFalse
    qtype = check_option_count(qtype, n_options)
    if qtype is QuestionType.SINGLE:
        if n_options == DEFAULT_OPTIONS:
            return GeneratedMCQ
        return create_model(
            f"GeneratedSingle{n_options}",
            __base__=GeneratedMCQ,
            __doc__=f"One single-answer question with {n_options} options, as the LLM writes it.",
            distractors=(list[NonEmptyText],
                         Field(min_length=n_options - 1, max_length=n_options - 1)),
        )
    # The examples show one split that adds up to n_options, for backends that are shown an
    # example of the shape instead of being held to the schema (qgen.llm.json_example).
    n_keys = n_options // 2
    model = create_model(
        f"GeneratedMulti{n_options}",
        __base__=GeneratedMulti,
        __doc__=f'One "select all that apply" question with {n_options} options, as the LLM '
                "writes it.",
        correct_answers=(list[NonEmptyText], Field(
            min_length=1, max_length=n_options - 1,
            json_schema_extra={"examples": [["<a right answer>"] * n_keys]})),
        distractors=(list[NonEmptyText], Field(
            min_length=1, max_length=n_options - 1,
            json_schema_extra={"examples": [["<a wrong answer>"] * (n_options - n_keys)]})),
    )
    model.N_OPTIONS = n_options
    return model


@functools.cache
def generated_set_model(
    question_type: QuestionType | str = QuestionType.SINGLE, n_options: int = DEFAULT_OPTIONS
) -> type[BaseModel]:
    """
    The model class a whole reply of one call must validate against.

    @param question_type "single", "multi" or "true_false"
    @param n_options options per question (ignored for true_false)
    @return GeneratedSet for single with 4 options, otherwise a set of generated_item_model items
    @throws ValueError if the type is unknown or the count is outside OPTION_LIMITS
    """
    item = generated_item_model(question_type, n_options)
    if item is GeneratedMCQ:
        return GeneratedSet
    return create_model(
        f"{item.__name__}Set",
        __config__=ConfigDict(extra="forbid"),
        __doc__="What one LLM call returns: the questions for one chunk.",
        items=(list[item], Field(min_length=1)),
    )


def generated_set_schema(
    n_items: int,
    question_type: QuestionType | str = QuestionType.SINGLE,
    n_options: int = DEFAULT_OPTIONS,
    *,
    with_form: bool = False,
) -> dict:
    """
    Builds the JSON schema handed to the decoder for one call.

    Each call gets its own copy, so changing one schema never affects another.

    @param n_items exact number of questions the model must write
    @param question_type the type every question of the call has
    @param n_options options per question (ignored for true_false)
    @param with_form true when the call's slots ask for question forms: a single-answer item must
           then write its `form` (optional otherwise, so items without one stay valid)
    @return a JSON schema for a set with exactly n_items items of that type and option count
    @throws ValueError if n_items is less than 1, or the type or option count is invalid
    """
    if n_items < 1:
        raise ValueError("n_items must be >= 1")
    schema = copy.deepcopy(generated_set_model(question_type, n_options).model_json_schema())
    schema["properties"]["items"]["minItems"] = n_items
    schema["properties"]["items"]["maxItems"] = n_items
    if with_form:
        for definition in schema.get("$defs", {}).values():
            if "form" in definition.get("properties", {}) and "form" not in definition["required"]:
                definition["required"] = ["form", *definition["required"]]
    return schema


def parse_generated(data: Mapping[str, Any]) -> GeneratedItem:
    """
    Validates one item in generated form, finding its type and option count from its fields.

    Used for stored training records, which hold items of every type side by side.

    @param data the item's fields (a "statement" means true/false, "correct_answers" multi,
           otherwise single with 1 + len(distractors) options)
    @return the validated item
    @throws ValueError (pydantic's ValidationError is one) if the item is invalid or its option
            count is outside OPTION_LIMITS
    """
    if not isinstance(data, Mapping):
        raise ValueError(f"an item must be a JSON object, got {type(data).__name__}")
    if "statement" in data or "is_true" in data:
        return GeneratedTrueFalse.model_validate(data)
    wrong = data.get("distractors")
    n_wrong = len(wrong) if isinstance(wrong, list) else 0
    if "correct_answers" in data:
        keys = data.get("correct_answers")
        n_options = n_wrong + (len(keys) if isinstance(keys, list) else 0)
        return generated_item_model(QuestionType.MULTI, n_options).model_validate(data)
    return generated_item_model(QuestionType.SINGLE, 1 + n_wrong).model_validate(data)


class MCQItem(BaseModel):
    """
    A question as the app stores and shows it, with its options in display order.

    `answer_indices` lists the keys' positions (one for single and true_false, one to k - 1 for
    multi). For the items stored before question types existed, and for callers written then:
    `type` defaults to "single"; `answer_index` is accepted on input and, for a one-key item, wins
    over answer_indices (so `{**item.model_dump(), "answer_index": i}` moves the key, as the app's
    edit form does); and model_dump() still writes `answer_index` for single and true_false items.
    A true/false item's stem is its statement and its options are TRUE_FALSE_OPTIONS. `form` is the
    question form the planner asked for (qgen.forms); None for multi and true/false items and for
    items stored before forms existed, which load and dump as before.

    A question of a scenario set (docs/design/scenario-sets.md) carries `scenario_id`, the job-local id
    of its scenario (Scenario.id), and `evidence_scenario`, its quote from the scenario; its
    `evidence` is then the quote from the lesson, which may be empty when the scenario quote is
    there. Standalone items have neither field, and both are left out of the dump when None, so
    every item stored before scenario sets loads and dumps exactly as before.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    type: QuestionType = QuestionType.SINGLE
    form: QuestionForm | None = None
    bloom: Bloom
    difficulty: Difficulty
    evidence: str
    stem: str = Field(min_length=1)
    options: list[NonEmptyText] = Field(min_length=2, max_length=MAX_OPTIONS)
    answer_indices: list[int] = Field(min_length=1, max_length=MAX_OPTIONS - 1)
    rationale: str = Field(min_length=1)
    scenario_id: str | None = None
    evidence_scenario: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _read_answer_index(cls, data: Any) -> Any:
        """
        Turns the old `answer_index` field into answer_indices.

        @param data the input, usually a dict
        @return the input with answer_index replaced by answer_indices = [answer_index] (a None
                answer_index, as a multi item may carry it, is dropped)
        @throws ValueError if a multi item is given an answer_index
        """
        if not isinstance(data, Mapping) or "answer_index" not in data:
            return data
        data = dict(data)
        index = data.pop("answer_index")
        if index is None:
            return data
        if str(data.get("type", QuestionType.SINGLE)) == QuestionType.MULTI:
            raise ValueError("a multi item has several keys: give answer_indices, not answer_index")
        data["answer_indices"] = [index]
        return data

    @model_validator(mode="after")
    def _check_answers(self) -> MCQItem:
        """
        Checks the option count and the keys against the question type.

        @return this item, with answer_indices sorted
        @throws ValueError if the option count is outside OPTION_LIMITS, a key is out of range or
                repeated, the number of keys doesn't fit the type, a true/false item's options
                are not one of TRUE_FALSE_OPTIONS, or the item has no evidence (a scenario
                question may leave `evidence` empty when it quotes its scenario)
        """
        if not self.evidence and not (self.scenario_id is not None and self.evidence_scenario):
            raise ValueError("evidence: String should have at least 1 character")
        low, high = OPTION_LIMITS[self.type]
        k = len(self.options)
        if not low <= k <= high:
            raise ValueError(f"a {self.type.value} item needs {low} to {high} options, got {k}")
        keys = self.answer_indices
        if len(set(keys)) != len(keys):
            raise ValueError(f"answer_indices repeats an option: {keys}")
        if any(not 0 <= key < k for key in keys):
            raise ValueError(f"answer_indices {keys} are not all between 0 and {k - 1}")
        if self.type is QuestionType.MULTI:
            if len(keys) > k - 1:
                raise ValueError("a multi item needs at least one wrong option")
        elif len(keys) != 1:
            raise ValueError(f"a {self.type.value} item has exactly one key, got {len(keys)}")
        if self.type is not QuestionType.SINGLE and self.form is not None:
            raise ValueError(f"a {self.type.value} item has no question form, got {self.form.value}")
        if self.type is QuestionType.TRUE_FALSE and tuple(self.options) not in TRUE_FALSE_OPTIONS.values():
            raise ValueError(f"a true_false item's options are one of {list(TRUE_FALSE_OPTIONS.values())}, "
                             f"got {self.options}")
        if keys != sorted(keys):
            self.answer_indices = sorted(keys)
        return self

    @model_serializer(mode="wrap")
    def _write_answer_index(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """
        Writes `answer_index` next to answer_indices for one-key items, as stored items had it,
        and leaves out a None form.

        @param handler pydantic's default serializer
        @return the fields, plus answer_index for single and true_false items
        """
        data = handler(self)
        for name in ("form", "scenario_id", "evidence_scenario"):
            if data.get(name, "") is None:
                data.pop(name)  # items without them dump as they did before forms and scenarios
        if self.type is QuestionType.MULTI or "answer_indices" not in data:
            return data
        written: dict[str, Any] = {}
        for name, value in data.items():
            if name == "answer_indices":
                written["answer_index"] = self.answer_indices[0]
            written[name] = value
        return written

    @property
    def n_options(self) -> int:
        """
        @return how many options the item has
        """
        return len(self.options)

    @property
    def answer_index(self) -> int | None:
        """
        @return the key's position for a single or true_false item; None for a multi item, which
                has several (answer_indices)
        """
        return None if self.type is QuestionType.MULTI else self.answer_indices[0]

    @property
    def correct_answer(self) -> str:
        """
        @return the text of the key (for true_false: "True"/"False" in the item's language)
        @throws ValueError for a multi item, which has several keys (correct_answers)
        """
        if self.type is QuestionType.MULTI:
            raise ValueError("a multi item has several keys; use correct_answers")
        return self.options[self.answer_indices[0]]

    @property
    def correct_answers(self) -> list[str]:
        """
        @return the text of every key, in display order
        """
        return [self.options[i] for i in self.answer_indices]

    @property
    def distractors(self) -> list[str]:
        """
        @return every wrong option, in display order
        """
        keys = set(self.answer_indices)
        return [o for i, o in enumerate(self.options) if i not in keys]

    @property
    def is_true(self) -> bool | None:
        """
        @return for a true/false item, whether the statement is true; None for other types
        """
        if self.type is not QuestionType.TRUE_FALSE:
            return None
        return self.answer_indices[0] == 0


def item_language(text: str) -> str:
    """
    @param text a statement or any item text
    @return "th" or "en", as qgen.text.detect_language decides
    """
    from qgen.text import detect_language  # pythainlp is only loaded when it is needed

    return detect_language(text)


def to_mcq_item(
    gen: GeneratedItem,
    rng: random.Random,
    *,
    key_position: int | None = None,
    lang: str | None = None,
    form: QuestionForm | None = None,
) -> MCQItem:
    """
    Puts a generated item's answers in display order.

    The model never chooses the answer position, so position bias can't leak into the key. With
    key_position (planned per set by qgen.planner so every letter is used about equally) the key
    goes there and the other options are shuffled with rng; without it every option is shuffled
    with rng, as before question types existed. A multi item's first key goes to key_position and
    its other keys to random positions. A true/false item is never shuffled: its options are
    TRUE_FALSE_OPTIONS (true first) and its key is True or False.

    @param gen the question as the model wrote it
    @param rng the only source of randomness, so a seed always gives the same item
    @param key_position where the (first) key goes, or None to shuffle every option
    @param lang the lesson language for a true/false item's options; None detects it from the
           statement
    @param form the question form the slot asked for, stored with a single-answer item (the
           form check compares the stem with it); None keeps the form the model echoed
    @return the stored form of the question
    @throws ValueError if key_position is outside the item's options
    """
    if isinstance(gen, GeneratedTrueFalse):
        options = true_false_options(lang or item_language(gen.statement))
        return MCQItem(type=QuestionType.TRUE_FALSE, bloom=gen.bloom, difficulty=gen.difficulty,
                       evidence=gen.evidence, stem=gen.statement, options=list(options),
                       answer_indices=[0 if gen.is_true else 1], rationale=gen.rationale)
    if isinstance(gen, GeneratedMulti):
        keys, wrong = list(gen.correct_answers), list(gen.distractors)
        qtype = QuestionType.MULTI
    else:
        keys, wrong = [gen.correct_answer], list(gen.distractors)
        qtype = QuestionType.SINGLE
    n_options = len(keys) + len(wrong)
    if key_position is None:
        pairs = [(text, True) for text in keys] + [(text, False) for text in wrong]
        rng.shuffle(pairs)
    else:
        if not 0 <= key_position < n_options:
            raise ValueError(f"key_position {key_position} is outside {n_options} options")
        rest = [(text, True) for text in keys[1:]] + [(text, False) for text in wrong]
        rng.shuffle(rest)
        pairs = rest[:key_position] + [(keys[0], True)] + rest[key_position:]
    return MCQItem(
        type=qtype,
        form=(form or gen.form) if qtype is QuestionType.SINGLE else None,
        bloom=gen.bloom,
        difficulty=gen.difficulty,
        evidence=gen.evidence,
        stem=gen.stem,
        options=[text for text, _ in pairs],
        answer_indices=[i for i, (_, is_key) in enumerate(pairs) if is_key],
        rationale=gen.rationale,
    )


def as_written(gen: GeneratedItem, *, lang: str | None = None) -> MCQItem:
    """
    The generated item as an MCQItem without shuffling (keys first), for code checks on training
    targets, where the option order doesn't matter.

    @param gen the question as the model wrote it
    @param lang the lesson language for a true/false item's options; None detects it
    @return the item with its keys first, then the wrong options, in written order
    """
    if isinstance(gen, GeneratedTrueFalse):
        return to_mcq_item(gen, random.Random(0), lang=lang)
    keys = list(gen.correct_answers) if isinstance(gen, GeneratedMulti) else [gen.correct_answer]
    return MCQItem(type=gen.question_type, form=getattr(gen, "form", None), bloom=gen.bloom,
                   difficulty=gen.difficulty, evidence=gen.evidence, stem=gen.stem,
                   options=[*keys, *gen.distractors], answer_indices=list(range(len(keys))),
                   rationale=gen.rationale)


def to_generated(item: MCQItem, evidence: str | None = None) -> GeneratedItem:
    """
    The inverse of to_mcq_item: a stored item in the form the model writes (training targets).

    @param item a stored item
    @param evidence the evidence to write instead of the item's (an exact passage copy), or None
    @return the generated form: the keys and the wrong options in display order, or the
            statement and its truth for a true/false item
    """
    common = {"bloom": item.bloom, "difficulty": item.difficulty,
              "evidence": evidence or item.evidence, "rationale": item.rationale}
    if item.type is QuestionType.TRUE_FALSE:
        return GeneratedTrueFalse(statement=item.stem, is_true=bool(item.is_true), **common)
    model = generated_item_model(item.type, item.n_options)
    if item.type is QuestionType.MULTI:
        return model(stem=item.stem, correct_answers=item.correct_answers,
                     distractors=item.distractors, **common)
    return model(form=item.form, stem=item.stem, correct_answer=item.correct_answer,
                 distractors=item.distractors, **common)


# ---------------------------------------------------------------------------------------------
# Scenario sets (docs/design/scenario-sets.md): a short scenario followed by 2-6 questions answered with it


class QuestionStyle(StrEnum):
    """How a set's questions are written: each on its own, or in groups under a scenario."""

    STANDALONE = "standalone"
    SCENARIO = "scenario"


class ScenarioSource(StrEnum):
    """Where a scenario comes from: written new from the lesson's ideas, or a lesson example."""

    NEW = "new"
    LESSON = "lesson"


class ScenarioStatus(StrEnum):
    """A kept scenario passed its checks ("ok") or is kept for a teacher to look at."""

    OK = "ok"
    NEEDS_REVIEW = "needs_review"


SCENARIO_LIMITS = (1, 10)
"""Fewest and most scenarios one set may ask for."""

QUESTIONS_PER_SCENARIO_LIMITS = (2, 6)
"""Fewest and most questions per scenario."""

DEFAULT_SCENARIOS = 2
"""Scenarios per set when the caller gives none."""

DEFAULT_QUESTIONS_PER_SCENARIO = 3
"""Questions per scenario when the caller gives none."""

SCENARIO_WORD_LIMITS = (80, 220)
"""Length of an English scenario, in words (qgen.text.words)."""

THAI_VISIBLE_CHARS_PER_WORD = 3.75
"""
Visible Thai characters (qgen.text.visible_length) per English word of the same content: an
English word with its space is about 5.7 characters, a Thai translation is about 0.8 of the
English length, and tone marks and upper vowels (a fifth of Thai characters) take no column.
"""

THAI_SCENARIO_CHAR_LIMITS = (round(SCENARIO_WORD_LIMITS[0] * THAI_VISIBLE_CHARS_PER_WORD),
                             round(SCENARIO_WORD_LIMITS[1] * THAI_VISIBLE_CHARS_PER_WORD))
"""Length of a Thai scenario in visible characters: the word limits' equivalent, 300 to 825."""

SCENARIO_TITLE_MAX_CHARS = 120
"""Longest scenario title."""

MAX_SCENARIO_CONCEPTS = 5
"""Most lesson ideas one scenario lists in `concepts`."""

MAX_SCENARIO_EVIDENCE = 4
"""Most lesson sentences one scenario quotes in `lesson_evidence`."""


class GeneratedScenario(BaseModel):
    """
    One scenario exactly as the LLM writes it, fields in generation order: the lesson ideas it
    exercises, the lesson sentences it relies on (copied word for word), then its title and text.
    Writing the concepts and the evidence first makes the model commit to what the lesson says
    before it invents a situation around it.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    concepts: list[NonEmptyText] = Field(min_length=1, max_length=MAX_SCENARIO_CONCEPTS)
    lesson_evidence: list[NonEmptyText] = Field(min_length=1, max_length=MAX_SCENARIO_EVIDENCE)
    title: str = Field(min_length=1, max_length=SCENARIO_TITLE_MAX_CHARS)
    scenario: str = Field(min_length=1)


def scenario_schema() -> dict:
    """
    @return the JSON schema of one scenario call's reply (a fresh copy per call)
    """
    return copy.deepcopy(GeneratedScenario.model_json_schema())


class Scenario(BaseModel):
    """
    A scenario as the app stores and shows it above its questions.

    @param id the job-local id the scenario's questions carry in MCQItem.scenario_id ("s1", ...)
    @param position its place in the set, from 0
    @param source "new" (written by the model) or "lesson" (a lesson example, shown as written)
    @param title its title
    @param text the scenario itself
    @param concepts the lesson ideas it exercises
    @param lesson_evidence the lesson sentences it relies on, as the model quoted them
    @param chunk_indexes positions of the lesson chunks it was written from
    @param status "ok", or "needs_review" when it still failed a check after its regeneration
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    id: str = Field(min_length=1)
    position: int = Field(ge=0)
    source: ScenarioSource = ScenarioSource.NEW
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    concepts: list[str] = Field(default_factory=list)
    lesson_evidence: list[str] = Field(default_factory=list)
    chunk_indexes: list[int] = Field(default_factory=list)
    status: ScenarioStatus = ScenarioStatus.OK


class ScenarioQuestionBase(BaseModel):
    """
    The rules shared by every scenario question as the LLM writes it (scenario_item_model makes
    one class per type and option count). The fields are an existing type's, with `evidence`
    split in two: `evidence_scenario` (copied from the scenario) and `evidence_lesson` (copied
    from the lesson excerpt). Either may be empty, never both.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    QUESTION_TYPE: ClassVar[QuestionType] = QuestionType.SINGLE
    N_OPTIONS: ClassVar[int] = DEFAULT_OPTIONS

    @model_validator(mode="after")
    def _check_scenario_question(self) -> ScenarioQuestionBase:
        """
        @return this item, unchanged
        @throws ValueError if both evidence fields are empty, or the options repeat each other or
                (multi) don't add up to N_OPTIONS
        """
        if not self.evidence_scenario and not self.evidence_lesson:
            raise ValueError("give evidence_scenario, evidence_lesson or both")
        if self.QUESTION_TYPE is QuestionType.SINGLE:
            _require_distinct([self.correct_answer, *self.distractors], "correct_answer and distractors")
        elif self.QUESTION_TYPE is QuestionType.MULTI:
            options = [*self.correct_answers, *self.distractors]
            if len(options) != self.N_OPTIONS:
                raise ValueError(f"correct_answers and distractors must be {self.N_OPTIONS} options "
                                 f"in total, got {len(self.correct_answers)} + {len(self.distractors)}")
            _require_distinct(options, "correct_answers and distractors")
        return self

    @model_serializer(mode="wrap")
    def _omit_missing_form(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """
        @param handler pydantic's default serializer
        @return the fields, without a None form
        """
        data = handler(self)
        if data.get("form", "") is None:
            data.pop("form")
        return data

    @property
    def question_type(self) -> QuestionType:
        """
        @return the class's question type
        """
        return self.QUESTION_TYPE

    @property
    def n_options(self) -> int:
        """
        @return the class's option count (2 for true/false)
        """
        return self.N_OPTIONS


_EVIDENCE_SCENARIO = (str, Field(description="Scenario sentence, copied word for word, or empty"))
_EVIDENCE_LESSON = (str, Field(description="Lesson sentence, copied word for word, or empty"))


@functools.cache
def scenario_item_model(
    question_type: QuestionType | str = QuestionType.SINGLE, n_options: int = DEFAULT_OPTIONS
) -> type[ScenarioQuestionBase]:
    """
    The class one scenario question must validate against, fields in generation order: (form,)
    bloom, difficulty, evidence_scenario, evidence_lesson, then the type's own fields.

    @param question_type "single", "multi" or "true_false"
    @param n_options options per question (ignored for true_false)
    @return the class (cached, so a type and count always give the same class)
    @throws ValueError if the type is unknown or the count is outside OPTION_LIMITS
    """
    qtype = QuestionType(question_type) if question_type in set(QuestionType) else question_type
    if qtype != QuestionType.TRUE_FALSE:
        qtype = check_option_count(qtype, n_options)
    else:
        qtype, n_options = QuestionType.TRUE_FALSE, 2
    fields: dict[str, Any] = {}
    if qtype is QuestionType.SINGLE:
        fields["form"] = (QuestionForm | None, None)
    fields |= {"bloom": (Bloom, ...), "difficulty": (Difficulty, ...),
               "evidence_scenario": _EVIDENCE_SCENARIO, "evidence_lesson": _EVIDENCE_LESSON}
    if qtype is QuestionType.SINGLE:
        fields |= {"stem": (str, Field(min_length=1)), "correct_answer": (str, Field(min_length=1)),
                   "distractors": (list[NonEmptyText],
                                   Field(min_length=n_options - 1, max_length=n_options - 1))}
    elif qtype is QuestionType.MULTI:
        n_keys = n_options // 2
        fields |= {
            "stem": (str, Field(min_length=1)),
            "correct_answers": (list[NonEmptyText], Field(
                min_length=1, max_length=n_options - 1,
                json_schema_extra={"examples": [["<a right answer>"] * n_keys]})),
            "distractors": (list[NonEmptyText], Field(
                min_length=1, max_length=n_options - 1,
                json_schema_extra={"examples": [["<a wrong answer>"] * (n_options - n_keys)]})),
        }
    else:
        fields |= {"statement": (str, Field(min_length=1)), "is_true": (bool, ...)}
    fields["rationale"] = (str, Field(min_length=1))
    model = create_model(f"Scenario{qtype.value.title().replace('_', '')}{n_options}",
                         __base__=ScenarioQuestionBase,
                         __doc__=f"One {qtype.value} scenario question with {n_options} options.",
                         **fields)
    model.QUESTION_TYPE = qtype
    model.N_OPTIONS = n_options
    return model


@functools.cache
def _scenario_set_model(question_type: QuestionType, n_options: int) -> type[BaseModel]:
    """
    @param question_type the call's question type
    @param n_options its option count
    @return the class of a whole questions-call reply: {"items": [...]}
    """
    item = scenario_item_model(question_type, n_options)
    return create_model(f"{item.__name__}Set", __config__=ConfigDict(extra="forbid"),
                        items=(list[item], Field(min_length=1)))


def scenario_questions_schema(
    n_items: int,
    question_type: QuestionType | str = QuestionType.SINGLE,
    n_options: int = DEFAULT_OPTIONS,
    *,
    with_form: bool = False,
) -> dict:
    """
    The JSON schema of one scenario-questions call, as generated_set_schema is for standalone calls.

    @param n_items exact number of questions
    @param question_type the type every question of the call has
    @param n_options options per question (ignored for true_false)
    @param with_form true when the slots ask for question forms (single answer must write `form`)
    @return the schema
    @throws ValueError if n_items < 1, or the type or option count is invalid
    """
    if n_items < 1:
        raise ValueError("n_items must be >= 1")
    model = scenario_item_model(question_type, n_options)
    schema = copy.deepcopy(_scenario_set_model(model.QUESTION_TYPE, model.N_OPTIONS).model_json_schema())
    schema["properties"]["items"]["minItems"] = n_items
    schema["properties"]["items"]["maxItems"] = n_items
    if with_form:
        for definition in schema.get("$defs", {}).values():
            if "form" in definition.get("properties", {}) and "form" not in definition["required"]:
                definition["required"] = ["form", *definition["required"]]
    return schema


def to_scenario_item(
    gen: ScenarioQuestionBase,
    rng: random.Random,
    *,
    scenario_id: str,
    key_position: int | None = None,
    lang: str | None = None,
    form: QuestionForm | None = None,
) -> MCQItem:
    """
    Puts a scenario question's answers in display order, as to_mcq_item does for standalone ones.

    @param gen the question as the model wrote it
    @param rng the only source of randomness
    @param scenario_id the id of its scenario (Scenario.id)
    @param key_position where the (first) key goes, or None to shuffle every option
    @param lang the lesson language for a true/false item's options; None detects it
    @param form the question form the slot asked for (single answer only)
    @return the stored item: `evidence` is the lesson quote (may be empty), `evidence_scenario`
            the scenario quote
    @throws ValueError if key_position is outside the item's options
    """
    fields = gen.model_dump(exclude={"evidence_scenario", "evidence_lesson"})
    fields["evidence"] = gen.evidence_lesson or gen.evidence_scenario
    standalone = generated_item_model(gen.QUESTION_TYPE, gen.N_OPTIONS).model_validate(fields)
    item = to_mcq_item(standalone, rng, key_position=key_position, lang=lang, form=form)
    return MCQItem.model_validate({**item.model_dump(), "evidence": gen.evidence_lesson,
                                   "evidence_scenario": gen.evidence_scenario,
                                   "scenario_id": scenario_id})
