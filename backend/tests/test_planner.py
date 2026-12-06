"""
Tests for qgen.planner: chunk allocation ("spread" and "top"), per-chunk caps, Bloom's and
difficulty mixes, and seeded determinism. Pure arithmetic, no models.

    uv run pytest backend/tests/test_planner.py -q -p no:cacheprovider
"""

import random
from collections import Counter

import pytest

from qgen.planner import (
    DEFAULT_BLOOM_MIX,
    DEFAULT_DIFFICULTY_MIX,
    DEFAULT_MAX_PER_CHUNK,
    Slot,
    plan_slots,
)
from qgen.schema import Bloom, Difficulty
from qgen.text import Chunk


def make_chunks(n: int, tokens: list[int] | None = None) -> list[Chunk]:
    tokens = tokens or [600] * n
    return [Chunk("lesson", i, i * 100, i * 100 + 50, "x" * 50, None, tokens[i]) for i in range(n)]


def per_chunk(slots: list[Slot], n_chunks: int) -> list[int]:
    counts = Counter(s.chunk_index for s in slots)
    return [counts[i] for i in range(n_chunks)]


# --- defaults --------------------------------------------------------------------------------


def test_default_mixes_match_the_design():
    assert DEFAULT_BLOOM_MIX == {
        Bloom.REMEMBER: 0.3,
        Bloom.UNDERSTAND: 0.3,
        Bloom.APPLY: 0.2,
        Bloom.ANALYZE: 0.2,
    }
    assert DEFAULT_DIFFICULTY_MIX == {
        Difficulty.EASY: 0.3,
        Difficulty.MEDIUM: 0.5,
        Difficulty.HARD: 0.2,
    }
    assert sum(DEFAULT_BLOOM_MIX.values()) == pytest.approx(1)
    assert sum(DEFAULT_DIFFICULTY_MIX.values()) == pytest.approx(1)
    assert DEFAULT_MAX_PER_CHUNK == 4


# --- spread allocation -----------------------------------------------------------------------


def test_spread_with_fewer_items_than_chunks_picks_evenly_spaced_chunks():
    assert [s.chunk_index for s in plan_slots(make_chunks(10), 3)] == [1, 5, 8]
    assert [s.chunk_index for s in plan_slots(make_chunks(10), 2)] == [2, 7]
    assert [s.chunk_index for s in plan_slots(make_chunks(10), 1)] == [5]
    assert [s.chunk_index for s in plan_slots(make_chunks(4), 2)] == [1, 3]


def test_spread_gives_every_chunk_one_item_before_any_gets_two():
    assert per_chunk(plan_slots(make_chunks(5), 5), 5) == [1, 1, 1, 1, 1]
    for n_items in range(5, 21):
        counts = per_chunk(plan_slots(make_chunks(5, [300, 1200, 500, 900, 400]), n_items), 5)
        assert min(counts) >= 1
        assert sum(counts) == n_items


def test_spread_weights_extra_items_by_chunk_tokens():
    chunks = make_chunks(3, [1200, 300, 300])
    # 3 extras over tokens 1200:300:300 -> 2, 0.5, 0.5 -> 2 + one more by remainder tie (earlier).
    assert per_chunk(plan_slots(chunks, 6), 3) == [3, 2, 1]
    assert per_chunk(plan_slots(chunks, 5), 3) == [3, 1, 1]


def test_spread_uses_given_weights_only_for_the_extra_items():
    chunks = make_chunks(3, [1200, 300, 300])
    slots = plan_slots(chunks, 5, weights=[0, 0, 1])
    assert per_chunk(slots, 3) == [1, 1, 3]


def test_spread_caps_items_per_chunk_and_spills_to_the_others():
    chunks = make_chunks(3, [5000, 300, 300])
    assert per_chunk(plan_slots(chunks, 8, max_per_chunk=4), 3) == [4, 2, 2]
    assert per_chunk(plan_slots(chunks, 8, max_per_chunk=3), 3) == [3, 3, 2]


def test_returns_at_most_chunks_times_max_per_chunk():
    slots = plan_slots(make_chunks(3), 50, max_per_chunk=2)
    assert len(slots) == 6
    assert per_chunk(slots, 3) == [2, 2, 2]


# --- top allocation --------------------------------------------------------------------------


def test_top_follows_weights():
    slots = plan_slots(make_chunks(4), 4, strategy="top", weights=[3, 1, 0, 0])
    assert per_chunk(slots, 4) == [3, 1, 0, 0]


def test_top_spills_over_the_cap_to_the_next_weights():
    slots = plan_slots(make_chunks(3), 5, strategy="top", weights=[10, 1, 1], max_per_chunk=2)
    assert per_chunk(slots, 3) == [2, 2, 1]


def test_top_breaks_remainder_ties_by_weight_then_order():
    slots = plan_slots(make_chunks(4), 2, strategy="top", weights=[0.5, 0.6, 0.5, 0.6])
    assert per_chunk(slots, 4) == [0, 1, 0, 1]


def test_top_never_uses_zero_weight_chunks_even_when_capacity_runs_out():
    slots = plan_slots(make_chunks(3), 10, strategy="top", weights=[1, 0, 1], max_per_chunk=4)
    assert per_chunk(slots, 3) == [4, 0, 4]
    assert plan_slots(make_chunks(2), 3, strategy="top", weights=[0, 0]) == []


# --- invariants over many random plans --------------------------------------------------------


@pytest.mark.parametrize("trial", range(60))
def test_invariants_hold_for_random_plans(trial):
    rng = random.Random(trial)
    n_chunks = rng.randint(1, 9)
    chunks = make_chunks(n_chunks, [rng.randint(50, 1200) for _ in range(n_chunks)])
    n_items = rng.randint(1, 30)
    max_per_chunk = rng.randint(1, 5)
    strategy = rng.choice(["spread", "top"])
    weights = [rng.random() for _ in range(n_chunks)] if strategy == "top" else None
    slots = plan_slots(
        chunks, n_items, strategy=strategy, weights=weights, max_per_chunk=max_per_chunk,
        seed=trial,
    )

    assert len(slots) == min(n_items, n_chunks * max_per_chunk)
    assert [s.index for s in slots] == list(range(len(slots)))
    chunk_indexes = [s.chunk_index for s in slots]
    assert chunk_indexes == sorted(chunk_indexes)
    counts = per_chunk(slots, n_chunks)
    assert max(counts) <= max_per_chunk
    if strategy == "spread":
        assert max(counts) <= 1 or min(counts) >= 1
    for chunk_index in set(chunk_indexes):
        levels = [list(Bloom).index(s.bloom) for s in slots if s.chunk_index == chunk_index]
        assert levels == sorted(levels)


# --- Bloom's levels and difficulties ---------------------------------------------------------


@pytest.mark.parametrize(
    ("n_items", "blooms", "difficulties"),
    [
        (10, [3, 3, 2, 2], [3, 5, 2]),
        (7, [2, 2, 2, 1], [2, 4, 1]),
        (3, [1, 1, 1, 0], [1, 1, 1]),
        (1, [1, 0, 0, 0], [0, 1, 0]),
    ],
)
def test_mix_counts_use_the_largest_remainder(n_items, blooms, difficulties):
    slots = plan_slots(make_chunks(12), n_items)
    bloom_counts = Counter(s.bloom for s in slots)
    difficulty_counts = Counter(s.difficulty for s in slots)
    assert [bloom_counts[b] for b in list(DEFAULT_BLOOM_MIX)] == blooms
    assert [difficulty_counts[d] for d in list(DEFAULT_DIFFICULTY_MIX)] == difficulties


def test_mix_counts_do_not_depend_on_the_seed():
    plans = [plan_slots(make_chunks(4), 13, seed=seed) for seed in range(10)]
    bloom_counts = {tuple(sorted(Counter(s.bloom for s in p).items())) for p in plans}
    difficulty_counts = {tuple(sorted(Counter(s.difficulty for s in p).items())) for p in plans}
    assert len(bloom_counts) == 1
    assert len(difficulty_counts) == 1


def test_each_chunk_gets_different_levels_when_counts_allow():
    for n_chunks, n_items in [(2, 8), (4, 12), (3, 9), (5, 10)]:
        for seed in range(5):
            slots = plan_slots(make_chunks(n_chunks), n_items, seed=seed)
            for chunk_index in range(n_chunks):
                blooms = [s.bloom for s in slots if s.chunk_index == chunk_index]
                assert len(set(blooms)) == len(blooms), (n_chunks, n_items, seed, blooms)


def test_each_chunk_gets_different_difficulties_when_counts_allow():
    even = {"easy": 1, "medium": 1, "hard": 1}
    for seed in range(5):
        slots = plan_slots(make_chunks(4), 12, difficulty_mix=even, seed=seed)
        for chunk_index in range(4):
            difficulties = [s.difficulty for s in slots if s.chunk_index == chunk_index]
            assert len(set(difficulties)) == 3


def test_a_level_too_rare_for_every_chunk_still_goes_to_as_many_chunks_as_it_can():
    # 12 items at the default difficulty mix: 4 easy, 6 medium, 2 hard over 4 chunks of 3.
    slots = plan_slots(make_chunks(4), 12, seed=1)
    chunks_with_hard = {s.chunk_index for s in slots if s.difficulty == Difficulty.HARD}
    assert len(chunks_with_hard) == 2
    for chunk_index in range(4):
        difficulties = [s.difficulty for s in slots if s.chunk_index == chunk_index]
        assert len(set(difficulties)) >= 2


def test_skewed_mix_still_spreads_the_rare_level():
    slots = plan_slots(make_chunks(3), 9, bloom_mix={"remember": 2, "analyze": 1})
    for chunk_index in range(3):
        blooms = [s.bloom for s in slots if s.chunk_index == chunk_index]
        assert blooms == [Bloom.REMEMBER, Bloom.REMEMBER, Bloom.ANALYZE]


def test_mixes_accept_strings_and_unnormalized_shares():
    slots = plan_slots(
        make_chunks(2), 4, bloom_mix={"apply": 3, "create": 1}, difficulty_mix={"hard": 5}
    )
    assert Counter(s.bloom for s in slots) == {Bloom.APPLY: 3, Bloom.CREATE: 1}
    assert {s.difficulty for s in slots} == {Difficulty.HARD}


def test_same_seed_gives_the_same_plan_and_seeds_differ():
    chunks = make_chunks(5, [300, 1200, 500, 900, 400])
    assert plan_slots(chunks, 11, seed=7) == plan_slots(chunks, 11, seed=7)
    plans = {tuple(plan_slots(chunks, 11, seed=seed)) for seed in range(8)}
    assert len(plans) > 1


def test_levels_and_difficulties_are_not_locked_together():
    pairs = Counter()
    for seed in range(20):
        for s in plan_slots(make_chunks(4), 10, seed=seed):
            pairs[(s.bloom, s.difficulty)] += 1
    assert pairs[(Bloom.REMEMBER, Difficulty.HARD)] > 0
    assert pairs[(Bloom.ANALYZE, Difficulty.EASY)] > 0


# --- edge cases and errors -------------------------------------------------------------------


def test_nothing_to_plan_gives_no_slots():
    assert plan_slots([], 5) == []
    assert plan_slots(make_chunks(3), 0) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_items": -1},
        {"max_per_chunk": 0},
        {"strategy": "random"},
        {"strategy": "top"},
        {"strategy": "top", "weights": [1, 2]},
        {"strategy": "top", "weights": [1, -1, 1]},
        {"strategy": "top", "weights": [1, float("nan"), 1]},
        {"weights": [1, 1]},
        {"bloom_mix": {"memorize": 1}},
        {"bloom_mix": {"remember": -0.1, "apply": 1}},
        {"bloom_mix": {"remember": 0}},
        {"difficulty_mix": {"trivial": 1}},
        {"difficulty_mix": {"easy": float("inf")}},
    ],
)
def test_bad_arguments_raise(kwargs):
    args = {"n_items": 3, **kwargs}
    n_items = args.pop("n_items")
    with pytest.raises(ValueError):
        plan_slots(make_chunks(3), n_items, **args)


def test_spread_with_a_zero_weight_chunk_still_fills_to_capacity():
    chunks = make_chunks(2)
    slots = plan_slots(chunks, 32, weights=[1.0, 0.0], max_per_chunk=2)
    assert per_chunk(slots, 2) == [2, 2]
    slots = plan_slots(make_chunks(3), 6, weights=[1.0, 0.0, 0.0], max_per_chunk=3)
    assert per_chunk(slots, 3)[0] == 3 and len(slots) == 6


# --- question types, option counts, set size and key positions --------------------------------


from qgen.planner import (  # noqa: E402
    MAX_ITEMS,
    balanced_positions,
    checked_types,
    plan_set,
)
from qgen.schema import QuestionType  # noqa: E402


def test_a_single_only_plan_is_unchanged_apart_from_key_positions():
    for seed in range(5):
        for slot in plan_slots(make_chunks(4), 10, seed=seed):
            assert slot.type is QuestionType.SINGLE and slot.n_options == 4
            assert slot.key_position in range(4)


def test_types_follow_the_mix_and_cluster_within_a_chunk():
    slots = plan_slots(make_chunks(5), 10, types={"single": 1, "true_false": 1}, seed=3)
    assert Counter(s.type for s in slots) == {QuestionType.SINGLE: 5, QuestionType.TRUE_FALSE: 5}
    groups_per_chunk = [len({s.type for s in slots if s.chunk_index == c}) for c in range(5)]
    assert sum(groups_per_chunk) <= 6                      # mostly one type per chunk (one call)
    first_types = [next(s.type for s in slots if s.chunk_index == c) for c in range(5)]
    assert len(set(first_types)) == 2                       # the types alternate along the lesson
    for chunk_index in range(5):
        here = [s for s in slots if s.chunk_index == chunk_index]
        order = [(list(QuestionType).index(s.type), list(Bloom).index(s.bloom)) for s in here]
        assert order == sorted(order)                       # by type, then from the lowest level


def test_a_list_of_types_means_equal_shares():
    slots = plan_slots(make_chunks(6), 12, types=["single", "multi", "true_false"], n_options=5)
    assert Counter(s.type for s in slots) == {t: 4 for t in QuestionType}
    assert {s.n_options for s in slots if s.type is not QuestionType.TRUE_FALSE} == {5}
    assert {s.n_options for s in slots if s.type is QuestionType.TRUE_FALSE} == {2}


@pytest.mark.parametrize("n, k", [(10, 4), (12, 4), (7, 3), (50, 6), (9, 2)])
def test_key_positions_are_a_balanced_permutation(n, k):
    counts = Counter(balanced_positions(n, k, random.Random(n)))
    assert set(counts) <= set(range(k)) and sum(counts.values()) == n
    assert max(counts.values()) - min(counts[p] for p in range(k)) <= 1


def test_planned_keys_are_balanced_per_type_and_option_count():
    slots = plan_slots(make_chunks(10), 40, types={"single": 3, "true_false": 1}, n_options=4,
                       seed=1)
    single = Counter(s.key_position for s in slots if s.type is QuestionType.SINGLE)
    truths = Counter(s.wants_true for s in slots if s.type is QuestionType.TRUE_FALSE)
    assert max(single.values()) - min(single.values()) <= 1 and len(single) == 4
    assert abs(truths[True] - truths[False]) <= 1


def test_a_lesson_too_small_for_the_request_plans_what_it_holds_with_a_note():
    plan = plan_set(make_chunks(5), 23, max_per_chunk=4)
    assert len(plan.slots) == 20 and plan.capacity == 20
    assert plan.note == "This lesson supports about 20 questions; making 20."
    assert plan_set(make_chunks(5), 12).note is None
    topic = plan_set(make_chunks(3), 9, strategy="top", weights=[1, 0, 1], max_per_chunk=2)
    assert len(topic.slots) == 4 and topic.note.startswith("The sections found for this topic")
    assert plan_set(make_chunks(1), 1, max_per_chunk=1).note is None


@pytest.mark.parametrize("kwargs", [
    {"n_items": MAX_ITEMS + 1},
    {"types": ["essay"]},
    {"types": []},
    {"types": {"single": -1}},
    {"types": ["multi"], "n_options": 2},
    {"types": ["single"], "n_options": 7},
    {"types": ["single"], "n_options": 1},
])
def test_set_size_types_and_option_counts_are_validated(kwargs):
    args = {"n_items": 3, **kwargs}
    with pytest.raises(ValueError):
        plan_slots(make_chunks(3), args.pop("n_items"), **args)


def test_true_false_ignores_the_option_count_and_types_accept_one_name():
    slots = plan_slots(make_chunks(2), 4, types="true_false", n_options=2)
    assert {s.n_options for s in slots} == {2}
    assert checked_types(None) == {QuestionType.SINGLE: 1.0}
    assert list(checked_types({"true_false": 1, "single": 2})) == [QuestionType.SINGLE,
                                                                   QuestionType.TRUE_FALSE]


def test_two_lessons_planned_with_one_seed_leave_out_different_key_letters():
    from collections import Counter
    from qgen.planner import plan_slots
    letters = Counter()
    for lesson in range(12):
        chunks = [Chunk("lesson", 0, 0, 60, f"Lesson {lesson}: plants make food in their leaves.",
                        None, 600)]
        slots = plan_slots(chunks, 4, seed=0, n_options=5, types=["single"], forms=False)
        letters.update(slot.key_position for slot in slots)
    assert set(letters) == {0, 1, 2, 3, 4}


def test_the_elastic_cap_stretches_only_when_a_request_needs_it():
    from qgen.planner import MAX_PER_LONG_CHUNK, elastic_cap
    assert elastic_cap(16, 4, 4) == 4
    assert elastic_cap(20, 4, 4) == 5
    assert elastic_cap(50, 4, 4) == MAX_PER_LONG_CHUNK
    assert elastic_cap(10, 0, 4) == 4
