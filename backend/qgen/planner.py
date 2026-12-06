"""
Planner: decides which chunk each question is about, its type, Bloom's level and difficulty, and
where its key goes.

The planner runs before any model call, so it is pure arithmetic and fully deterministic for a
seed. It works in four steps:

1. Allocate items to chunks (at most MAX_ITEMS per set).
   - "spread" (whole-lesson mode) covers the lesson: every chunk gets one item before any chunk
     gets two. With fewer items than chunks it picks evenly spaced chunks, so a 3-item quiz on a
     10-chunk lesson asks about its beginning, middle and end. Items beyond one per chunk go to
     chunks in proportion to their length (n_tokens), because a long chunk holds more facts.
   - "top" (topic mode) follows weights, e.g. retrieval scores: items go to chunks in proportion
     to their weight, and a chunk with weight 0 gets none.
   Both strategies give no chunk more than max_per_chunk items; a chunk that would get more gives
   its surplus to the others. When the chunks can't hold the request, plan_set() plans what they
   can hold and says so in plain words (Plan.note: "This lesson supports about 23 questions;
   making 23.").
2. Assign Bloom's levels and difficulties. The counts come from the requested mixes by the
   largest-remainder method (10 items at the default mix are exactly 3/3/2/2 levels). Levels are
   then dealt so each chunk gets levels that differ from each other where the counts allow, since
   three "remember" questions on one excerpt tend to ask about the same sentence.
3. Assign question types (qgen.schema.QuestionType) from the type mix, also by largest remainder.
   One generation call writes one type, so types are clustered: a chunk takes as few types as the
   counts allow (its items of one type share one call, which writes distinct items), while the
   types alternate along the lesson (each chunk takes the type furthest behind its share).
4. Plan the key positions: within each (type, option count) group of the set, a seeded balanced
   permutation gives every letter the key about equally often (counts differ by at most one), and
   for true/false about half the statements are planned true. A repair or a regeneration keeps the
   slot's planned position, so the set stays balanced.
5. Plan the question forms of the single-answer slots (qgen.forms): each chunk's cue words say
   which forms it supports, each Bloom's level allows some, and qgen.forms.allocate_forms picks
   the one furthest below its target share, with what + which held to 45% of the set. Multi and
   true/false slots have no form. Deterministic: no seed.

Slots of one chunk are ordered by type, then from the lowest Bloom's level up.

Scenario sets (docs/design/scenario-sets.md): plan_scenarios picks 1-2 chunks per scenario (a chunk with
an example cue for "Use an example from the lesson", falling back to "new" with a plain note when
there is none), then plans each scenario's questions with plan_set as above.

Tuning knobs, and the metric each one moves (measured in the scorecard):

- DEFAULT_BLOOM_MIX, DEFAULT_DIFFICULTY_MIX, DEFAULT_TYPE_MIX: the mixes of a set.
- DEFAULT_MAX_PER_CHUNK: duplicates and output length per call versus chunk coverage.
- MAX_ITEMS: the largest set the planner makes.
- strategy and weights: chunk coverage (spread) versus topic focus (top).
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TypeVar

from qgen.schema import (
    DEFAULT_OPTIONS,
    DEFAULT_QUESTIONS_PER_SCENARIO,
    DEFAULT_SCENARIOS,
    QUESTIONS_PER_SCENARIO_LIMITS,
    SCENARIO_LIMITS,
    Bloom,
    Difficulty,
    QuestionForm,
    QuestionType,
    ScenarioSource,
    check_option_count,
)
from qgen.text import Chunk, detect_language

DEFAULT_BLOOM_MIX: dict[Bloom, float] = {
    Bloom.REMEMBER: 0.3,
    Bloom.UNDERSTAND: 0.3,
    Bloom.APPLY: 0.2,
    Bloom.ANALYZE: 0.2,
}
"""
Share of each Bloom's level in a set when the caller gives no mix.

Evaluate and create are left out by default: a 4-option question with a single key, grounded in one
excerpt, rarely tests them honestly. A caller can still ask for them.
"""

DEFAULT_DIFFICULTY_MIX: dict[Difficulty, float] = {
    Difficulty.EASY: 0.3,
    Difficulty.MEDIUM: 0.5,
    Difficulty.HARD: 0.2,
}
"""Share of each difficulty in a set when the caller gives no mix."""

DEFAULT_MAX_PER_CHUNK = 4

MAX_PER_LONG_CHUNK = 8
"""
How far the per-chunk cap stretches when a request needs more than max_per_chunk per chunk
(elastic_cap). A flat cap of 4 let a 22,000-character slide deck in four full chunks support only
16 of the 20 questions asked for.
"""


def elastic_cap(n_items: int, usable_chunks: int, max_per_chunk: int) -> int:
    """
    @param n_items items asked for
    @param usable_chunks chunks that may get items
    @param max_per_chunk the usual cap
    @return max_per_chunk when it holds the request, else the smallest cap that does, at most
            MAX_PER_LONG_CHUNK (never below max_per_chunk)
    """
    if usable_chunks <= 0 or n_items <= usable_chunks * max_per_chunk:
        return max_per_chunk
    return max(max_per_chunk, min(MAX_PER_LONG_CHUNK, -(-n_items // usable_chunks)))
"""
Most items any one chunk gets in a job.

A 1200-token chunk usually has four or five distinct testable points; asking one call for more
items produces near-duplicate questions and long outputs (about 300 output tokens per Thai item).
Raise it for long chunks or small lessons; lower it if the duplicate check fires often.
"""

DEFAULT_TYPE_MIX: dict[QuestionType, float] = {QuestionType.SINGLE: 1.0}
"""
Share of each question type in a set when the caller gives no types: single-answer only, the
format every set had before question types existed, so old requests plan exactly as before.
"""

MAX_ITEMS = 50
"""
Most items one set may ask for. A 50-item set on a 1,200-token-chunk lesson needs 13 chunks at
DEFAULT_MAX_PER_CHUNK, so longer requests mostly end in a capacity note; about 15 s per item on the
RTX 4060 (qgen_api.presets.SECONDS_PER_ITEM) also makes 50 items a 12-minute job already.
"""

LESSON_CAPACITY_NOTE = "This lesson supports about {n} {questions}; making {n}."
"""The plain-language note when a whole-lesson plan holds fewer items than were asked for."""

TOPIC_CAPACITY_NOTE = "The sections found for this topic support about {n} {questions}; making {n}."
"""The plain-language note when a topic plan (strategy "top") holds fewer items than were asked for."""

STRATEGIES = ("spread", "top")
"""The allocation strategies plan_slots() accepts."""

_Label = TypeVar("_Label", bound=StrEnum)


@dataclass(frozen=True)
class Slot:
    """
    One planned question: where it comes from and what kind of question it should be.

    @param index item number in the job, 0-based
    @param chunk_index position of the chunk in the list passed to plan_slots
    @param bloom the Bloom's level the generator is asked for
    @param difficulty the difficulty the generator is asked for
    @param type the question type (one generation call writes one type)
    @param n_options how many options the question gets (2 for true_false)
    @param key_position where the key goes in the displayed options (a multi item's first key);
           for true_false 0 asks for a true statement and 1 for a false one. None for slots made
           before positions were planned: the options are then shuffled freely
    @param form the question form asked for (qgen.forms), single-answer slots only; None for
           multi, true/false and slots made before forms were planned (no form is asked for)
    @param form_cue the excerpt's cue word that allowed the form ("because", "เพราะ"; "always" for
           what and which), recorded in the trace
    """

    index: int
    chunk_index: int
    bloom: Bloom
    difficulty: Difficulty
    type: QuestionType = QuestionType.SINGLE
    n_options: int = DEFAULT_OPTIONS
    key_position: int | None = None
    form: QuestionForm | None = None
    form_cue: str | None = None

    @property
    def group(self) -> tuple[QuestionType, int]:
        """
        @return (type, n_options): slots of one chunk with the same group share one call
        """
        return (self.type, self.n_options)

    @property
    def wants_true(self) -> bool | None:
        """
        @return for a true/false slot, whether a true statement is asked for (None when no
                position was planned, or for other types)
        """
        if self.type is not QuestionType.TRUE_FALSE or self.key_position is None:
            return None
        return self.key_position == 0


@dataclass(frozen=True)
class Plan:
    """
    A planned set and what it says about the request.

    @param slots the slots, grouped by chunk, then by type, then from the lowest level up
    @param requested how many items were asked for
    @param capacity how many items the chunks can hold (their count with a positive weight, times
           max_per_chunk)
    @param note a plain-language note when fewer slots than requested were planned, else None
    """

    slots: list[Slot]
    requested: int
    capacity: int
    note: str | None = None


def plan_slots(
    chunks: Sequence[Chunk],
    n_items: int,
    *,
    bloom_mix: Mapping[Bloom | str, float] | None = None,
    difficulty_mix: Mapping[Difficulty | str, float] | None = None,
    strategy: str = "spread",
    weights: Sequence[float] | None = None,
    max_per_chunk: int = DEFAULT_MAX_PER_CHUNK,
    seed: int = 0,
    types: Mapping[QuestionType | str, float] | Sequence[QuestionType | str] | None = None,
    n_options: int = DEFAULT_OPTIONS,
    lang: str | None = None,
    forms: bool = True,
) -> list[Slot]:
    """
    Plans a job: which chunk each item is about, its type, level, difficulty, key position and
    question form.

    The slots of plan_set(); see there.

    @param chunks the chunks to ask about (a whole lesson, or the chunks a topic retrieved)
    @param n_items how many items the job asks for, at most MAX_ITEMS
    @param bloom_mix relative share per Bloom's level (need not sum to 1); None for
           DEFAULT_BLOOM_MIX
    @param difficulty_mix relative share per difficulty; None for DEFAULT_DIFFICULTY_MIX
    @param strategy "spread" to cover every chunk, or "top" to follow weights
    @param weights one non-negative weight per chunk. "top" needs them and allocates every item by
           them; "spread" uses them, if given, only for items beyond one per chunk (default: each
           chunk's n_tokens)
    @param max_per_chunk most items any one chunk may get
    @param seed seed for breaking ties and for the key positions; the same seed always gives the
           same plan
    @param types the question types: a list (equal shares) or a mix of relative shares; None for
           DEFAULT_TYPE_MIX (single only)
    @param n_options options per single or multi question (true_false always has 2)
    @param lang the lesson language for the form cues, or None to detect it per chunk
    @param forms whether to plan question forms for the single-answer slots
    @return at most n_items slots; fewer only when the chunks can't hold them all
            (len(chunks) * max_per_chunk, or fewer chunks with positive weight under "top")
    @throws ValueError for an invalid argument (see plan_set)
    """
    return plan_set(chunks, n_items, bloom_mix=bloom_mix, difficulty_mix=difficulty_mix,
                    strategy=strategy, weights=weights, max_per_chunk=max_per_chunk, seed=seed,
                    types=types, n_options=n_options, lang=lang, forms=forms).slots


def plan_set(
    chunks: Sequence[Chunk],
    n_items: int,
    *,
    bloom_mix: Mapping[Bloom | str, float] | None = None,
    difficulty_mix: Mapping[Difficulty | str, float] | None = None,
    strategy: str = "spread",
    weights: Sequence[float] | None = None,
    max_per_chunk: int = DEFAULT_MAX_PER_CHUNK,
    seed: int = 0,
    types: Mapping[QuestionType | str, float] | Sequence[QuestionType | str] | None = None,
    n_options: int = DEFAULT_OPTIONS,
    lang: str | None = None,
    forms: bool = True,
) -> Plan:
    """
    Plans a set and says, in plain words, when the chunks can't hold the request.

    Slots come out grouped by chunk, in chunk-list order; within a chunk by question type, then
    from the lowest Bloom's level up, so each generation call takes a run of consecutive slots.
    The levels and difficulties come from the seed exactly as before question types existed; the
    types and the key positions use their own seeded streams, so a single-only plan is unchanged.

    @param chunks the chunks to ask about (a whole lesson, or the chunks a topic retrieved)
    @param n_items how many items the job asks for, 0 to MAX_ITEMS
    @param bloom_mix relative share per Bloom's level; None for DEFAULT_BLOOM_MIX
    @param difficulty_mix relative share per difficulty; None for DEFAULT_DIFFICULTY_MIX
    @param strategy "spread" to cover every chunk, or "top" to follow weights
    @param weights one non-negative weight per chunk (see plan_slots)
    @param max_per_chunk most items any one chunk may get
    @param seed the seed of every choice in the plan
    @param types the question types, as a list (equal shares) or a mix; None for DEFAULT_TYPE_MIX
    @param n_options options per single or multi question (true_false always has 2)
    @param lang the lesson language for the form cues ("th" or "en"), or None to detect it per
           chunk
    @param forms whether to plan question forms (qgen.forms) for the single-answer slots
    @return the plan: slots, the request, the capacity and the note when capacity ran short
    @throws ValueError if n_items is outside 0..MAX_ITEMS, max_per_chunk < 1, the strategy is
            unknown, weights are missing for "top", weights don't match the chunks or are
            negative, a mix is invalid, a type is unknown, or n_options doesn't fit a requested
            type (single 2-6, multi 3-6)
    """
    if n_items < 0 or n_items > MAX_ITEMS:
        raise ValueError(f"n_items must be between 0 and {MAX_ITEMS}, got {n_items}")
    if max_per_chunk < 1:
        raise ValueError("max_per_chunk must be >= 1")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r} (expected one of {STRATEGIES})")
    if weights is not None:
        weights = _checked_weights(weights, len(chunks))
    elif strategy == "top":
        raise ValueError("strategy 'top' needs weights, e.g. retrieval scores")
    bloom_shares = _checked_mix(bloom_mix or DEFAULT_BLOOM_MIX, Bloom, "bloom_mix")
    difficulty_shares = _checked_mix(
        difficulty_mix or DEFAULT_DIFFICULTY_MIX, Difficulty, "difficulty_mix"
    )
    type_shares = checked_types(types)
    for qtype in type_shares:
        if qtype is not QuestionType.TRUE_FALSE:
            check_option_count(qtype, n_options)
    usable = len(chunks) if strategy == "spread" else sum(w > 0 for w in weights or [])
    capacity = usable * max_per_chunk
    if n_items == 0 or not chunks:
        return Plan([], n_items, capacity, _capacity_note(n_items, 0, strategy) if n_items else None)

    if strategy == "spread":
        per_chunk = _spread_counts(chunks, n_items, weights, max_per_chunk)
    else:
        per_chunk = apportion(n_items, weights, [max_per_chunk] * len(chunks))

    rng = random.Random(seed)
    n_planned = sum(per_chunk)
    blooms = _deal_labels(per_chunk, _mix_counts(n_planned, bloom_shares), rng)
    difficulties = _deal_labels(per_chunk, _mix_counts(n_planned, difficulty_shares), rng)
    type_rng = random.Random(f"{seed}:types")
    chunk_types = _cluster_types(per_chunk, _mix_counts(n_planned, type_shares), type_rng)

    order = list(QuestionType)
    planned: list[tuple[int, QuestionType, Bloom, Difficulty]] = []
    for chunk_index, count in enumerate(per_chunk):
        chunk_blooms = sorted(blooms[chunk_index], key=list(Bloom).index)
        chunk_difficulties = list(difficulties[chunk_index])
        # Pair levels with difficulties at random so "remember" doesn't always land on "easy".
        rng.shuffle(chunk_difficulties)
        types_here = list(chunk_types[chunk_index])
        if len(set(types_here)) > 1:
            type_rng.shuffle(types_here)
        rows = list(zip(types_here, chunk_blooms, chunk_difficulties, strict=True))
        rows.sort(key=lambda row: (order.index(row[0]), list(Bloom).index(row[1])))
        planned += [(chunk_index, qtype, bloom, difficulty) for qtype, bloom, difficulty in rows]

    slots = [Slot(i, chunk_index, bloom, difficulty, qtype,
                  2 if qtype is QuestionType.TRUE_FALSE else n_options)
             for i, (chunk_index, qtype, bloom, difficulty) in enumerate(planned)]
    slots = _with_key_positions(slots, f"{seed}:{_chunks_digest(chunks)}")
    if forms:
        slots = with_forms(slots, chunks, lang)
    note = _capacity_note(n_items, len(slots), strategy) if len(slots) < n_items else None
    return Plan(slots, n_items, capacity, note)


def with_forms(slots: Sequence[Slot], chunks: Sequence[Chunk], lang: str | None = None) -> list[Slot]:
    """
    Plans the question forms of the single-answer slots (qgen.forms.allocate_forms).

    @param slots the planned slots, in set order
    @param chunks the chunks the slots' chunk_index refers to
    @param lang the lesson language, or None to detect it per chunk
    @return the same slots, single-answer ones with form and form_cue set
    """
    from qgen.forms import allocate_forms, supported_forms

    supported = {}
    for index in {slot.chunk_index for slot in slots if slot.type is QuestionType.SINGLE}:
        text = chunks[index].text
        supported[index] = supported_forms(text, lang or detect_language(text))
    singles = [i for i, slot in enumerate(slots) if slot.type is QuestionType.SINGLE]
    picks = allocate_forms([(slots[i].bloom, supported[slots[i].chunk_index], slots[i].chunk_index)
                            for i in singles])
    placed = list(slots)
    for i, (form, cue) in zip(singles, picks, strict=True):
        placed[i] = replace(placed[i], form=form, form_cue=cue)
    return placed


def checked_types(
    types: Mapping[QuestionType | str, float] | Sequence[QuestionType | str] | str | None,
) -> dict[QuestionType, float]:
    """
    Validates the requested question types.

    @param types a list of type names (equal shares), a mix of relative shares, one name, or None
           for DEFAULT_TYPE_MIX
    @return positive shares keyed by QuestionType, in QuestionType order
    @throws ValueError if a type is unknown, a share is negative or not finite, or none is left
    """
    if types is None:
        return dict(DEFAULT_TYPE_MIX)
    if isinstance(types, str):
        types = [types]
    if not isinstance(types, Mapping):
        types = list(types)
        if not types:
            raise ValueError("types: give at least one question type")
        types = {qtype: 1.0 for qtype in types}
    return _checked_mix(types, QuestionType, "types", noun="question type")


def balanced_positions(n: int, n_options: int, rng: random.Random) -> list[int]:
    """
    Key positions for n questions with n_options options each: every position is used n //
    n_options or n // n_options + 1 times, in a seeded random order.

    A balanced permutation rather than n independent draws: 10 four-option items get positions
    used 3, 3, 2, 2 times, never 5, 2, 2, 1 as coin flips can give.

    @param n how many questions
    @param n_options options per question
    @param rng the source of randomness (which positions get the extra uses, and the order)
    @return one position (0 to n_options - 1) per question
    """
    letters = list(range(n_options))
    rng.shuffle(letters)
    positions = [letters[i % n_options] for i in range(n)]
    rng.shuffle(positions)
    return positions


def _chunks_digest(chunks: Sequence[Chunk]) -> str:
    """
    @param chunks the chunks a plan covers
    @return a short digest of their text, so two lessons planned with one seed draw different
            key positions
    """
    digest = hashlib.sha1()
    for chunk in chunks:
        digest.update(chunk.text.encode("utf-8"))
    return digest.hexdigest()[:12]


def _with_key_positions(slots: list[Slot], seed: int | str) -> list[Slot]:
    """
    Plans every slot's key position, balanced within each (type, option count) group of the set.

    A group smaller than its option count leaves some letters out. The seed therefore carries the
    lesson's digest (_chunks_digest): seeded by the job's seed alone, every set made with the
    default seed left out the same letter, and a 10-lesson scorecard of 5-option questions never
    put the key on E.

    @param slots the planned slots, without positions
    @param seed the plan's seed with the lesson's digest; each group draws from its own stream
    @return the same slots with key_position set
    """
    groups: dict[tuple[QuestionType, int], list[int]] = {}
    for position, slot in enumerate(slots):
        groups.setdefault(slot.group, []).append(position)
    placed = list(slots)
    for (qtype, n_options), members in groups.items():
        rng = random.Random(f"{seed}:keys:{qtype.value}:{n_options}")
        for position, key in zip(members, balanced_positions(len(members), n_options, rng),
                                 strict=True):
            placed[position] = replace(placed[position], key_position=key)
    return placed


def _capacity_note(requested: int, planned: int, strategy: str) -> str:
    """
    @param requested items asked for
    @param planned items the chunks can hold
    @param strategy "spread" (a lesson) or "top" (a topic)
    @return the plain-language note, e.g. "This lesson supports about 23 questions; making 23."
    """
    template = LESSON_CAPACITY_NOTE if strategy == "spread" else TOPIC_CAPACITY_NOTE
    return template.format(n=planned, questions="question" if planned == 1 else "questions")


def _cluster_types(
    per_chunk: list[int], type_counts: dict[QuestionType, int], rng: random.Random
) -> list[list[QuestionType]]:
    """
    Gives each chunk its question types: as few types per chunk as the counts allow, alternating
    along the lesson.

    Chunks are visited in order; each fills up with the type furthest behind its share of the
    items handed out so far (ties broken by a seeded draw), and only takes a second type when the
    first runs out. So two types at 50/50 over chunks of two items go A A | B B | A A | B B, not
    A B | A B: a call writes one type, and the items of one call on one excerpt come out distinct,
    while separate one-item calls on the same excerpt tend to ask about the same sentence.

    @param per_chunk items per chunk
    @param type_counts items per type; sums to sum(per_chunk)
    @param rng the source of tie-breaking randomness
    @return the types of each chunk's items, aligned with per_chunk
    """
    total = sum(type_counts.values()) or 1
    order = list(type_counts)
    if len(order) == 1:
        return [[order[0]] * count for count in per_chunk]
    tie = {qtype: rng.random() for qtype in order}
    left = dict(type_counts)
    given = dict.fromkeys(order, 0)
    handed = 0
    dealt: list[list[QuestionType]] = []
    for need in per_chunk:
        handed += need
        types: list[QuestionType] = []
        while need > 0:
            candidates = [qtype for qtype in order if left[qtype] > 0]
            if not candidates:
                break
            best = max(candidates,
                       key=lambda qtype: (type_counts[qtype] / total * handed - given[qtype],
                                          tie[qtype]))
            take = min(need, left[best])
            types += [best] * take
            left[best] -= take
            given[best] += take
            need -= take
        dealt.append(types)
    return dealt


def _checked_weights(weights: Sequence[float], n_chunks: int) -> list[float]:
    """
    Validates per-chunk weights.

    @param weights one weight per chunk
    @param n_chunks number of chunks
    @return the weights as floats
    @throws ValueError if the count is wrong or a weight is negative or not finite
    """
    if len(weights) != n_chunks:
        raise ValueError(f"got {len(weights)} weights for {n_chunks} chunks")
    checked = [float(w) for w in weights]
    if any(not math.isfinite(w) or w < 0 for w in checked):
        raise ValueError("weights must be finite and >= 0")
    return checked


def _checked_mix(
    mix: Mapping[_Label | str, float], label_type: type[_Label], name: str, noun: str = "level"
) -> dict[_Label, float]:
    """
    Validates a mix and orders it from the lowest level up.

    @param mix relative share per label; keys may be enum members or their string values
    @param label_type Bloom, Difficulty or QuestionType
    @param name the parameter name, for error messages
    @param noun what a label is called in the error message
    @return the shares keyed by enum member, in the enum's order, without zero shares
    @throws ValueError if a key is unknown, a share is negative or not finite, or all are zero
    """
    shares: dict[_Label, float] = {}
    for key, share in mix.items():
        try:
            label = label_type(key)
        except ValueError:
            known = ", ".join(member.value for member in label_type)
            raise ValueError(f"{name}: unknown {noun} {key!r} (expected one of {known})") from None
        share = float(share)
        if not math.isfinite(share) or share < 0:
            raise ValueError(f"{name}: share for {label} must be finite and >= 0")
        shares[label] = shares.get(label, 0.0) + share
    if sum(shares.values()) <= 0:
        raise ValueError(f"{name}: at least one share must be > 0")
    return {label: shares[label] for label in label_type if shares.get(label, 0.0) > 0}


def _spread_counts(
    chunks: Sequence[Chunk], n_items: int, weights: list[float] | None, max_per_chunk: int
) -> list[int]:
    """
    Allocates items so the whole lesson is covered.

    @param chunks the lesson's chunks
    @param n_items items to allocate
    @param weights weights for the items beyond one per chunk, or None for chunk n_tokens; once
           the positive-weight chunks are full, the rest goes to the others by n_tokens
    @param max_per_chunk most items per chunk
    @return items per chunk, aligned with chunks
    """
    n_chunks = len(chunks)
    if n_items < n_chunks:
        # One pick from the middle of each of n_items equal strata of the chunk list.
        counts = [0] * n_chunks
        for i in range(n_items):
            counts[(2 * i + 1) * n_chunks // (2 * n_items)] = 1
        return counts
    sizes = [max(c.n_tokens, 1) for c in chunks]
    extra_weights = weights if weights is not None else sizes
    caps = [max_per_chunk - 1] * n_chunks
    extras = apportion(n_items - n_chunks, extra_weights, caps)
    left = n_items - n_chunks - sum(extras)
    if left > 0:
        # The positive weights are saturated: the rest goes to the zero-weight chunks by length,
        # so a plan is only short of n_items when every chunk is full.
        more = apportion(left, sizes, [cap - extra for cap, extra in zip(caps, extras)])
        extras = [extra + added for extra, added in zip(extras, more)]
    return [1 + extra for extra in extras]


def apportion(total: int, weights: Sequence[float], caps: Sequence[int]) -> list[int]:
    """
    Splits a whole number in proportion to weights, under per-position caps (largest remainder).

    Positions whose proportional share exceeds their cap are fixed at the cap and the rest is
    re-split among the others. Remainder ties go to the larger weight, then the earlier position.

    @param total the number to split
    @param weights non-negative weights; positions with weight 0 get nothing
    @param caps the most each position may get
    @return the counts, aligned with weights; they sum to total, or to the total capacity of the
            positions with positive weight if that is smaller
    """
    counts = [0] * len(weights)
    active = [i for i, w in enumerate(weights) if w > 0 and caps[i] > 0]
    remaining = total
    while remaining > 0 and active:
        weight_sum = sum(weights[i] for i in active)
        shares = {i: remaining * weights[i] / weight_sum for i in active}
        saturated = [i for i in active if shares[i] >= caps[i] - counts[i]]
        if saturated:
            for i in saturated:
                remaining -= caps[i] - counts[i]
                counts[i] = caps[i]
            active = [i for i in active if i not in saturated]
            continue
        floors = {i: math.floor(shares[i]) for i in active}
        for i in active:
            counts[i] += floors[i]
        leftover = remaining - sum(floors.values())
        # Rounded so float noise (7 * 0.3 = 2.0999...) doesn't decide a tie.
        by_remainder = sorted(
            active, key=lambda i: (-round(shares[i] - floors[i], 9), -weights[i], i)
        )
        for i in by_remainder[:leftover]:
            counts[i] += 1
        remaining = 0
    return counts


def _mix_counts(n_items: int, shares: dict[_Label, float]) -> dict[_Label, int]:
    """
    Turns a mix into whole counts by the largest-remainder method.

    @param n_items how many labels to hand out
    @param shares positive relative share per label, lowest level first
    @return how many items get each label; ties go to the larger share, then the lower level
    """
    labels = list(shares)
    counts = apportion(n_items, [shares[label] for label in labels], [n_items] * len(labels))
    return dict(zip(labels, counts, strict=True))


# ---------------------------------------------------------------------------------------------
# Scenario sets (docs/design/scenario-sets.md)

SCENARIO_BLOOM_MIX: dict[Bloom, float] = {
    Bloom.REMEMBER: 0.1,
    Bloom.UNDERSTAND: 0.3,
    Bloom.APPLY: 0.35,
    Bloom.ANALYZE: 0.25,
}
"""
Bloom's mix of a scenario set when the caller gives none: a scenario exists to make students use
the lesson on a case, so apply and analyze take 60% (standalone sets: 40%).
"""

MAX_SCENARIOS_PER_CHUNK = 2
"""Most scenarios one chunk may be the main excerpt of ("new" scenarios; a lesson example: one)."""

SCENARIO_TWO_PER_CHUNK_TOKENS = 600
"""A chunk needs at least this many tokens to carry a second "new" scenario."""

SCENARIO_PAIR_MAX_TOKENS = 500
"""
A "new" scenario's main chunk shorter than this gets the next chunk as a second excerpt (1-2
chunks per scenario), so a short section still gives the model enough ideas to combine.
"""

SCENARIO_CAPACITY_NOTE = "This lesson supports about {n} {scenarios}; making {n}."
"""The note when the lesson's chunks hold fewer scenarios than were asked for."""

NO_EXAMPLE_NOTE = (
    "This lesson has no worked example or case to use, so the scenarios are new ones written "
    "from its ideas."
)
"""The note when "Use an example from the lesson" finds no example and falls back to "new"."""

EXAMPLE_CAPACITY_NOTE = "This lesson has {n} worked {examples} to use; making {n} {scenarios}."
"""The note when the lesson has fewer examples than scenarios were asked for."""

EN_EXAMPLE_CUES: tuple[tuple[str, str], ...] = (
    (r"\bworked examples?\b", "worked example"),
    (r"\bexample\s*\d*\s*[:.]", "example"),
    (r"(?m)^#{1,6}[^\n]*\bexamples?\b", "example"),
    (r"\bcase stud(?:y|ies)\b", "case study"),
    (r"\b(?:the following|consider the|sample|a typical) case\b", "case"),
    (r"\bscenarios?\b", "scenario"),
    (r"\bsample (?:problem|task|scenario|exercise)s?\b", "sample"),
)
"""
English cues that a chunk holds a worked example, case or scenario: (pattern on the lowered text,
cue). Conservative on purpose: "for example" and a bare "case" ("in this case", "lower case") are
everyday words, not a worked case, so neither counts.
"""

TH_EXAMPLE_CUES: tuple[tuple[str, str], ...] = (
    ("กรณีศึกษา", "กรณีศึกษา"),
    ("ตัวอย่าง(?!เช่น)(?:ที่\\s*[0-9๐-๙]+|\\s*[0-9๐-๙]+|\\s*[:：]|การ|โจทย์|สถานการณ์)", "ตัวอย่าง"),
    ("(?m)^#{1,6}[^\n]*ตัวอย่าง", "ตัวอย่าง"),
    ("สถานการณ์(?:ต่อไปนี้|สมมติ|สมมุติ|จำลอง|ตัวอย่าง)", "สถานการณ์"),
    ("(?:จาก|พิจารณา)สถานการณ์", "สถานการณ์"),
)
"""
Thai cues, the same way: กรณีศึกษา (case study), ตัวอย่าง as a numbered or labelled example (never
ตัวอย่างเช่น, "for example"), and สถานการณ์ only where it introduces a scenario ("สถานการณ์ต่อไปนี้",
"จากสถานการณ์"), since on its own it is the everyday word for "situation".
"""


@dataclass(frozen=True)
class ScenarioSlot:
    """
    One planned scenario: where it comes from and the questions to write on it.

    @param index its place in the set, from 0
    @param chunk_indexes the 1-2 chunks it is written from, main chunk first
    @param source "new" or "lesson" (after any fallback)
    @param questions its question slots (Slot.chunk_index is the main chunk); one generation call
           per question type and option count among them
    @param example_cue the cue that marked the main chunk as holding an example ("lesson" only)
    """

    index: int
    chunk_indexes: tuple[int, ...]
    source: ScenarioSource
    questions: tuple[Slot, ...]
    example_cue: str | None = None

    @property
    def id(self) -> str:
        """
        @return the scenario's job-local id, "s1" for the first (MCQItem.scenario_id)
        """
        return f"s{self.index + 1}"


@dataclass(frozen=True)
class ScenarioPlan:
    """
    A planned scenario set.

    @param scenarios the planned scenarios, in set order
    @param requested scenarios asked for
    @param per_scenario questions per scenario
    @param source_requested the source the teacher chose
    @param source the source used ("new" after a fallback)
    @param capacity how many scenarios the chunks can hold
    @param notes plain-language notes on a fallback or a smaller set
    """

    scenarios: list[ScenarioSlot]
    requested: int
    per_scenario: int
    source_requested: ScenarioSource
    source: ScenarioSource
    capacity: int
    notes: tuple[str, ...] = ()

    @property
    def slots(self) -> list[Slot]:
        """
        @return every question slot, in set order (scenario by scenario)
        """
        return [slot for scenario in self.scenarios for slot in scenario.questions]

    @property
    def note(self) -> str | None:
        """
        @return the notes in one line, or None
        """
        return " ".join(self.notes) or None


def check_scenario_shape(n_scenarios: int, per_scenario: int) -> None:
    """
    Validates the size of a scenario set, with messages a form can show.

    @param n_scenarios scenarios asked for
    @param per_scenario questions per scenario
    @throws ValueError if either is outside its limits (SCENARIO_LIMITS,
            QUESTIONS_PER_SCENARIO_LIMITS) or the set would pass MAX_ITEMS questions
    """
    low, high = SCENARIO_LIMITS
    if isinstance(n_scenarios, bool) or not isinstance(n_scenarios, int) or not low <= n_scenarios <= high:
        raise ValueError(f"scenarios must be between {low} and {high}, got {n_scenarios!r}")
    low, high = QUESTIONS_PER_SCENARIO_LIMITS
    if isinstance(per_scenario, bool) or not isinstance(per_scenario, int) or not low <= per_scenario <= high:
        raise ValueError(f"questions per scenario must be between {low} and {high}, got {per_scenario!r}")
    if n_scenarios * per_scenario > MAX_ITEMS:
        raise ValueError(f"{n_scenarios} scenarios of {per_scenario} questions are "
                         f"{n_scenarios * per_scenario} questions; a set has at most {MAX_ITEMS}")


def example_cue(text: str, lang: str) -> str | None:
    """
    Says whether an excerpt holds a worked example, case or scenario (conservative cues).

    @param text the excerpt
    @param lang "th" or "en"
    @return the cue found (e.g. "case study", "กรณีศึกษา"), or None
    """
    if lang == "th":
        for pattern, cue in TH_EXAMPLE_CUES:
            if re.search(pattern, text):
                return cue
        return None
    lowered = text.lower()
    for pattern, cue in EN_EXAMPLE_CUES:
        if re.search(pattern, lowered):
            return cue
    return None


def plan_scenarios(
    chunks: Sequence[Chunk],
    n_scenarios: int = DEFAULT_SCENARIOS,
    per_scenario: int = DEFAULT_QUESTIONS_PER_SCENARIO,
    *,
    source: ScenarioSource | str = ScenarioSource.NEW,
    bloom_mix: Mapping[Bloom | str, float] | None = None,
    difficulty_mix: Mapping[Difficulty | str, float] | None = None,
    strategy: str = "spread",
    weights: Sequence[float] | None = None,
    seed: int = 0,
    types: Mapping[QuestionType | str, float] | Sequence[QuestionType | str] | None = None,
    n_options: int = DEFAULT_OPTIONS,
    lang: str | None = None,
    forms: bool = True,
) -> ScenarioPlan:
    """
    Plans a scenario set: the chunks of each scenario, then its question slots.

    1. Chunks. "spread" uses every chunk, "top" the positive-weight ones, best first. With
       source "lesson", only chunks with an example cue (example_cue) can hold a scenario, one
       each; none at all falls back to "new" (NO_EXAMPLE_NOTE). A "new" scenario takes one main
       chunk, a different one per scenario where possible (a chunk of
       SCENARIO_TWO_PER_CHUNK_TOKENS or more may carry a second), spread over the lesson like
       standalone items; a main chunk under SCENARIO_PAIR_MAX_TOKENS gets the next chunk too.
       When the chunks can't hold the request, fewer scenarios are planned, with a note.
    2. Questions: plan_set on the scenarios' main chunks with per_scenario items each, so the
       levels (SCENARIO_BLOOM_MIX by default), difficulties, types, key positions and forms are
       planned exactly as for a standalone set; a scenario's questions share as few types as the
       counts allow.

    @param chunks the chunks to plan on (a whole lesson, or the chunks a topic retrieved)
    @param n_scenarios scenarios asked for (1-10)
    @param per_scenario questions per scenario (2-6)
    @param source "new" or "lesson"
    @param bloom_mix Bloom's mix of the questions; None for SCENARIO_BLOOM_MIX
    @param difficulty_mix difficulty mix; None for DEFAULT_DIFFICULTY_MIX
    @param strategy "spread" or "top"
    @param weights one weight per chunk ("top" needs them)
    @param seed the seed of every choice
    @param types the question types (see plan_set)
    @param n_options options per single or multi question
    @param lang the lesson language, or None to detect it per chunk
    @param forms whether to plan question forms
    @return the plan; no scenarios when there are no chunks
    @throws ValueError for an invalid size, source, strategy, weights, mix or type
    """
    check_scenario_shape(n_scenarios, per_scenario)
    requested_source = ScenarioSource(source)
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r} (expected one of {STRATEGIES})")
    if weights is not None:
        weights = _checked_weights(weights, len(chunks))
    elif strategy == "top":
        raise ValueError("strategy 'top' needs weights, e.g. retrieval scores")
    if strategy == "top":
        usable = sorted((i for i in range(len(chunks)) if weights[i] > 0), key=lambda i: (-weights[i], i))
    else:
        usable = list(range(len(chunks)))
    notes: list[str] = []
    used_source = requested_source
    cues: dict[int, str] = {}
    if requested_source is ScenarioSource.LESSON:
        for i in usable:
            cue = example_cue(chunks[i].text, lang or detect_language(chunks[i].text))
            if cue:
                cues[i] = cue
        if not cues:
            used_source = ScenarioSource.NEW
            notes.append(NO_EXAMPLE_NOTE)
    if used_source is ScenarioSource.LESSON:
        candidates = [i for i in usable if i in cues]
        capacity = len(candidates)
        mains = _pick_spread(candidates, min(n_scenarios, capacity), strategy)
        if capacity < n_scenarios:
            notes.append(EXAMPLE_CAPACITY_NOTE.format(
                n=capacity, examples="example" if capacity == 1 else "examples",
                scenarios="scenario" if capacity == 1 else "scenarios"))
    else:
        capacity = sum(MAX_SCENARIOS_PER_CHUNK if chunks[i].n_tokens >= SCENARIO_TWO_PER_CHUNK_TOKENS
                       else 1 for i in usable)
        n = min(n_scenarios, capacity)
        mains = _pick_spread(usable, min(n, len(usable)), strategy)
        seconds = sorted((i for i in usable if chunks[i].n_tokens >= SCENARIO_TWO_PER_CHUNK_TOKENS),
                         key=lambda i: (-chunks[i].n_tokens, i))
        mains += seconds[: n - len(mains)]
        if capacity < n_scenarios:
            notes.append(SCENARIO_CAPACITY_NOTE.format(
                n=capacity, scenarios="scenario" if capacity == 1 else "scenarios"))
    if not mains:
        return ScenarioPlan([], n_scenarios, per_scenario, requested_source, used_source, capacity,
                            tuple(notes))
    if strategy == "spread" or used_source is ScenarioSource.LESSON:
        mains.sort()
    question_plan = plan_set([chunks[i] for i in mains], len(mains) * per_scenario,
                             bloom_mix=bloom_mix or SCENARIO_BLOOM_MIX, difficulty_mix=difficulty_mix,
                             strategy="spread", max_per_chunk=per_scenario, seed=seed, types=types,
                             n_options=n_options, lang=lang, forms=forms)
    by_scenario: dict[int, list[Slot]] = {}
    for slot in question_plan.slots:
        by_scenario.setdefault(slot.chunk_index, []).append(
            replace(slot, chunk_index=mains[slot.chunk_index]))
    taken = set(mains)
    scenarios = []
    for position, main in enumerate(mains):
        chunk_indexes: tuple[int, ...] = (main,)
        follower = main + 1
        if (used_source is ScenarioSource.NEW and chunks[main].n_tokens < SCENARIO_PAIR_MAX_TOKENS
                and follower in usable and follower not in taken):
            chunk_indexes = (main, follower)
        scenarios.append(ScenarioSlot(position, chunk_indexes, used_source,
                                      tuple(by_scenario.get(position, [])), cues.get(main)))
    return ScenarioPlan(scenarios, n_scenarios, per_scenario, requested_source, used_source,
                        capacity, tuple(notes))


def _pick_spread(candidates: Sequence[int], n: int, strategy: str) -> list[int]:
    """
    @param candidates chunk positions, in lesson order ("spread") or best first ("top")
    @param n how many to pick, at most len(candidates)
    @param strategy "spread" picks the middle of each of n equal strata; "top" the first n
    @return the picked positions
    """
    if n <= 0:
        return []
    if strategy == "top":
        return list(candidates[:n])
    m = len(candidates)
    return [candidates[(2 * i + 1) * m // (2 * n)] for i in range(n)]


def _deal_labels(
    per_chunk: list[int], label_counts: dict[_Label, int], rng: random.Random
) -> list[list[_Label]]:
    """
    Deals labels to chunks so each chunk's labels differ from each other where the counts allow.

    Chunks with more slots choose first. Each chunk takes the labels with the most copies left,
    one copy per label before any label twice, so no level runs out early and leaves the last
    chunks with only one kind of question. Ties are broken by a seeded shuffle.

    @param per_chunk items per chunk
    @param label_counts how many items get each label; sums to sum(per_chunk)
    @param rng the source of tie-breaking randomness
    @return the labels for each chunk, aligned with per_chunk
    """
    left = dict(label_counts)
    dealt: list[list[_Label]] = [[] for _ in per_chunk]
    chunk_order = list(range(len(per_chunk)))
    rng.shuffle(chunk_order)
    chunk_order.sort(key=lambda c: -per_chunk[c])
    for chunk_index in chunk_order:
        need = per_chunk[chunk_index]
        while need > 0:
            labels = [label for label in left if left[label] > 0]
            if not labels:
                break
            rng.shuffle(labels)
            labels.sort(key=lambda label: -left[label])
            for label in labels[:need]:
                dealt[chunk_index].append(label)
                left[label] -= 1
            need -= min(need, len(labels))
    return dealt


# Former private names, kept as aliases for code written against them.
_apportion = apportion
