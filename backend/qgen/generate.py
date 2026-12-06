"""
Generation: one schema-constrained LLM call per chunk and question type, validated item by item.

Each call asks for exactly len(slots) items of one question type and option count
(generated_set_schema(n, type, k)), so the decoder can only write JSON of the right shape.
Validation then runs on each item separately with that type's model (qgen.schema.
generated_item_model): one item with a duplicate option, or a multi item whose options don't add
up, is dropped and recorded, and the others in the same reply are kept.

Nothing here raises because of the model or the server. A server error, a timeout or an
unparseable reply end up in GenerationCall.error, so a job always finishes and the inspector shows
exactly what came back. A reply cut off part-way (the output cap stopping a loop) keeps its
complete leading items; only the items after the break are lost, each with its reason.

Tuning knobs:

- DEFAULT_TEMPERATURE: higher gives more varied stems and distractors, lower gives fewer schema
  slips and more literal copying of evidence.
- MAX_TOKENS_PER_ITEM and MAX_TOKENS_BASE: the output cap per call. It only stops a runaway reply
  (a loop inside a JSON string); a normal reply never reaches it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import httpx
from pydantic import ValidationError

from qgen.llm import LLMClient, LLMError, LLMResult, Message
from qgen.planner import Slot
from qgen.prompts import LAYOUTS, WRITE_ORDERS, generation_messages
from qgen.schema import (
    DEFAULT_OPTIONS,
    GeneratedItem,
    GeneratedTrueFalse,
    QuestionType,
    generated_item_model,
    generated_set_schema,
)
from qgen.text import Chunk

DEFAULT_TEMPERATURE = 0.7
"""Sampling temperature for generation when the caller gives none."""

MAX_TOKENS_PER_ITEM = 600
"""
Output-token budget per requested item.

Measured with Typhoon 2.5 4B on our live check (evaluation/try_generate.py, prompt revisions 2 to 4):
a Thai item took 224 to 390 output tokens and an English item 135 to 180. So 600 per item never cuts
a normal reply and only stops loops: in revision 1 one Thai reply looped inside a rationale until
this cap (1,864 tokens for 3 items, 212 s on a busy GPU).
"""

MAX_TOKENS_BASE = 64
"""Output tokens added once per call, for the {"items": [...]} wrapper."""


@dataclass
class GenerationCall:
    """
    Everything about one generation call: what was asked, what came back, and what was usable.

    @param chunk_index position of the chunk in the chunk list given to generate()
    @param slots the planned items this call asked for
    @param messages the exact messages sent
    @param result the raw reply with token counts and timings, or None if the call failed
    @param items one entry per slot: the validated item, or None where it failed validation
    @param item_errors one entry per slot: why that item is None, or None if it is valid
    @param error why the whole call failed (server error, unparseable JSON), or None; a reply cut
           off after some complete items is not a whole-call failure
    """

    chunk_index: int
    slots: list[Slot]
    messages: list[Message]
    result: LLMResult | None = None
    items: list[GeneratedItem | None] = field(default_factory=list)
    item_errors: list[str | None] = field(default_factory=list)
    error: str | None = None

    @property
    def question_type(self) -> QuestionType:
        """
        @return the question type every slot of the call has
        """
        return self.slots[0].type if self.slots else QuestionType.SINGLE

    @property
    def n_options(self) -> int:
        """
        @return the option count every slot of the call has
        """
        return self.slots[0].n_options if self.slots else DEFAULT_OPTIONS

    @property
    def valid_items(self) -> list[GeneratedItem]:
        """
        @return the items that passed validation, in slot order
        """
        return [item for item in self.items if item is not None]

    @property
    def label_mismatches(self) -> list[int]:
        """
        @return positions (in slots) of valid items whose Bloom's level or difficulty differs
                from what the slot asked for
        """
        return [
            i
            for i, (slot, item) in enumerate(zip(self.slots, self.items, strict=True))
            if item is not None and (item.bloom != slot.bloom or item.difficulty != slot.difficulty)
        ]

    @property
    def form_mismatches(self) -> list[int]:
        """
        @return positions (in slots) of valid single-answer items whose echoed form differs from
                the form the slot asked for (the form check reads the stem itself)
        """
        return [
            i
            for i, (slot, item) in enumerate(zip(self.slots, self.items, strict=True))
            if item is not None and slot.form is not None
            and getattr(item, "form", None) is not None and item.form != slot.form
        ]

    @property
    def truth_mismatches(self) -> list[int]:
        """
        @return positions (in slots) of valid true/false items whose is_true differs from the
                truth the slot asked for (the key position the planner balanced)
        """
        return [
            i
            for i, (slot, item) in enumerate(zip(self.slots, self.items, strict=True))
            if isinstance(item, GeneratedTrueFalse) and slot.wants_true is not None
            and item.is_true != slot.wants_true
        ]


def generate_for_chunk(
    client: LLMClient,
    chunk: Chunk,
    slots: Sequence[Slot],
    lang: str,
    *,
    style: str = "full",
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = None,
    lesson_title: str | None = None,
    avoid_stems: Sequence[str] = (),
    feedback: str | None = None,
    write_order: str | None = None,
    layout: str | None = None,
    question_lang: str | None = None,
) -> GenerationCall:
    """
    Asks the model for one chunk's items of one type and validates each item on its own.

    @param client the generator
    @param chunk the excerpt to ask about
    @param slots the planned items for this call, in order: one chunk, one question type and one
           option count (Slot.group)
    @param lang "th" or "en"
    @param style "full" or "short" (see qgen.prompts)
    @param temperature sampling temperature
    @param seed sampling seed, or None
    @param lesson_title the lesson's title, shown above the excerpt
    @param avoid_stems stems already in the set, for a regenerate or repair call
    @param feedback what was wrong with the previous attempt, for a repair call
    @param write_order the field order the prompt describes ("sorted" or "declared"); None takes
           the client's write_order attribute, else "sorted" (Ollama's order)
    @param layout the message layout ("per_type" or "shared_prefix", qgen.prompts.LAYOUTS); None
           takes the client's prompt_layout attribute for the full style, else "per_type"
    @param question_lang the language the items are written in, or None for lang (the lesson's)
    @return the call record; a model or server failure is recorded in it, never raised. Its
            chunk_index is the slots' chunk_index; items beyond len(slots) in a reply are ignored
    @throws ValueError if slots is empty, point to different chunks or mix question types or
            option counts, or lang, style or write_order is unknown
    """
    slots = list(slots)
    if len({slot.chunk_index for slot in slots}) > 1:
        raise ValueError("all slots of one call must point to the same chunk")
    if len({slot.group for slot in slots}) > 1:
        raise ValueError("all slots of one call must have the same question type and option count")
    order = write_order or getattr(client, "write_order", None) or "sorted"
    if order not in WRITE_ORDERS:
        order = "sorted"
    if layout is None:
        layout = getattr(client, "prompt_layout", None) if style == "full" else None
        layout = layout if layout in LAYOUTS else "per_type"
    messages = generation_messages(
        chunk,
        slots,
        lang,
        style=style,
        lesson_title=lesson_title,
        avoid_stems=avoid_stems,
        feedback=feedback,
        write_order=order,
        layout=layout,
        question_lang=question_lang,
    )
    call = GenerationCall(chunk_index=slots[0].chunk_index, slots=slots, messages=messages)
    qtype, n_options = slots[0].group
    item_model = generated_item_model(qtype, n_options)
    try:
        call.result = client.chat(
            messages,
            schema=generated_set_schema(len(slots), qtype, n_options,
                                        with_form=any(slot.form is not None for slot in slots)),
            temperature=temperature,
            max_tokens=MAX_TOKENS_BASE + MAX_TOKENS_PER_ITEM * len(slots),
            seed=seed,
        )
    except (LLMError, httpx.HTTPError) as e:
        return fail_call(call, f"call failed: {e}")
    except (KeyError, TypeError, ValueError) as e:
        return fail_call(call, f"call failed: unexpected server reply ({type(e).__name__}: {e})")

    raw_items, missing_reason = parse_raw_items(call.result.text)
    if raw_items is None:
        return fail_call(call, missing_reason)
    for position in range(len(slots)):
        if position >= len(raw_items):
            call.items.append(None)
            call.item_errors.append(missing_reason)
            continue
        try:
            call.items.append(item_model.model_validate(raw_items[position]))
            call.item_errors.append(None)
        except ValidationError as e:
            call.items.append(None)
            call.item_errors.append(describe_validation_error(e))
    return call


def generate(
    client: LLMClient,
    chunks: Sequence[Chunk],
    slots: Sequence[Slot],
    lang: str,
    *,
    style: str = "full",
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = 0,
    lesson_title: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    question_lang: str | None = None,
) -> list[GenerationCall]:
    """
    Runs one generation call per chunk and slot group (question type and option count).

    Calls run one after another, grouped by question type, then in chunk order: Ollama serves one
    request per model at a time unless OLLAMA_NUM_PARALLEL is raised, and consecutive calls of one
    type share their system prompt, which Ollama then reuses from its cache.

    @param client the generator
    @param chunks the chunk list the slots' chunk_index refers to
    @param slots the job's plan (from plan_slots)
    @param lang "th" or "en"
    @param style "full" or "short"
    @param temperature sampling temperature
    @param seed base sampling seed; a call on chunk position i uses seed + i (whatever its type:
           the prompts of two types differ), or None for none
    @param lesson_title the lesson's title, shown above every excerpt
    @param on_progress called as on_progress(done, total) once before the first call (done = 0)
           and after every call
    @param question_lang the language the items are written in, or None for lang (the lesson's)
    @return one GenerationCall per (slot group, chunk) with slots, by group in QuestionType order
            then chunk order (a single-only plan: chunk order); GenerationCall.chunk_index is the
            chunk's position in chunks
    @throws ValueError if a slot points outside chunks, or lang or style is unknown
    """
    by_call: dict[tuple[int, int, int], list[Slot]] = {}
    types = list(QuestionType)
    for slot in slots:
        if not 0 <= slot.chunk_index < len(chunks):
            raise ValueError(f"slot {slot.index} points to chunk {slot.chunk_index}, outside chunks")
        key = (types.index(slot.type), slot.n_options, slot.chunk_index)
        by_call.setdefault(key, []).append(slot)

    total = len(by_call)
    if on_progress:
        on_progress(0, total)
    calls: list[GenerationCall] = []
    for key in sorted(by_call):
        chunk_index = key[2]
        call = generate_for_chunk(
            client,
            chunks[chunk_index],
            by_call[key],
            lang,
            style=style,
            temperature=temperature,
            seed=None if seed is None else seed + chunk_index,
            lesson_title=lesson_title,
            question_lang=question_lang,
        )
        calls.append(call)
        if on_progress:
            on_progress(len(calls), total)
    return calls


def fail_call(call: GenerationCall, error: str) -> GenerationCall:
    """
    Marks a whole call as failed: no item is usable.

    @param call the call record to update
    @param error why the call failed
    @return the same call, with every item None and every item error set to error
    """
    call.error = error
    call.items = [None] * len(call.slots)
    call.item_errors = [error] * len(call.slots)
    return call


def parse_raw_items(text: object) -> tuple[list | None, str]:
    """
    Pulls the list of raw items out of a reply, salvaging what it can from a broken one.

    @param text the reply text
    @return (items, reason items after the last one are missing), or (None, why the whole reply
            is unusable)
    """
    if not isinstance(text, str):
        return None, "reply has no text"
    try:
        reply = json.loads(text)
    except json.JSONDecodeError as e:
        salvaged = _complete_leading_items(text)
        if not salvaged:
            return None, f"unparseable JSON ({e}); reply starts {text[:120]!r}"
        return salvaged, (
            f"lost: the reply broke off after {len(salvaged)} complete items "
            f"(unparseable JSON: {e})"
        )
    items = reply.get("items") if isinstance(reply, dict) else None
    if not isinstance(items, list):
        return None, "reply is not a JSON object with an 'items' list"
    return items, f"missing: the reply had {len(items)} items"


def _complete_leading_items(text: str) -> list:
    """
    Recovers the complete items at the start of a reply that is not valid JSON.

    A reply cut off by the output cap (usually a loop inside one string) still holds every item
    before the broken one; this keeps them instead of losing the whole call.

    @param text the raw reply, e.g. '{"items": [{...}, {...}, {"bloom": "app'
    @return the JSON values decoded before the first broken one; empty if there is no
            '"items": [' at the start of the reply
    """
    decoder = json.JSONDecoder()
    opening = re.match(r'\s*\{\s*"items"\s*:\s*\[', text)
    if not opening:
        return []
    items = []
    position = opening.end()
    while True:
        position = _skip(text, position, " \t\r\n")
        try:
            value, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            return items
        items.append(value)
        position = _skip(text, position, " \t\r\n")
        if not text.startswith(",", position):
            return items
        position += 1


def _skip(text: str, position: int, characters: str) -> int:
    """
    Moves past a run of the given characters.

    @param text any text
    @param position where to start
    @param characters the characters to skip
    @return the first position at or after position whose character is not in characters
    """
    while position < len(text) and text[position] in characters:
        position += 1
    return position


def describe_validation_error(error: ValidationError) -> str:
    """
    Shortens a pydantic error to one line per problem, e.g. "distractors: List should have ...".

    @param error the validation error for one item
    @return the problems joined with "; "
    """
    problems = []
    for detail in error.errors():
        where = ".".join(str(part) for part in detail["loc"]) or "item"
        message = detail["msg"].removeprefix("Value error, ")
        problems.append(f"{where}: {message}")
    return "; ".join(problems)


# Former private names, kept as aliases for code written against them.
_describe = describe_validation_error
_failed = fail_call
_raw_items = parse_raw_items
