"""
Tests for qgen.generate: one call per chunk, seeds, output caps, lost and invalid items, and
progress, with a fake Ollama (httpx.MockTransport). No network, no GPU.

    uv run pytest backend/tests/test_generate.py -q -p no:cacheprovider
"""

import json

import httpx
import pytest

from qgen.generate import (
    MAX_TOKENS_BASE,
    MAX_TOKENS_PER_ITEM,
    GenerationCall,
    generate,
    generate_for_chunk,
)
from qgen.llm import OllamaClient
from qgen.planner import Slot
from qgen.prompts import generation_messages
from qgen.schema import Bloom, Difficulty, GeneratedMCQ, generated_set_schema
from qgen.text import Chunk

CHUNKS = [
    Chunk("lesson", i, i * 100, i * 100 + 40, f"Chunk {i} says plants make sugar.", f"H{i}", 10)
    for i in range(3)
]


def item(stem="What do plants make?", key="sugar", distractors=("salt", "oil", "sand"),
         bloom="remember", difficulty="easy") -> dict:
    return {
        "bloom": bloom,
        "difficulty": difficulty,
        "evidence": "plants make sugar",
        "stem": stem,
        "correct_answer": key,
        "distractors": list(distractors),
        "rationale": "The chunk says so.",
    }


def ollama_reply(content: str) -> dict:
    return {
        "model": "fake",
        "message": {"role": "assistant", "content": content},
        "prompt_eval_count": 100,
        "eval_count": 50,
        "prompt_eval_duration": 200_000_000,
        "eval_duration": 1_000_000_000,
        "total_duration": 1_300_000_000,
    }


def fake_client(replies: list, seen: list | None = None) -> OllamaClient:
    """An OllamaClient whose server answers each request with the next entry of replies."""
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        content = reply if isinstance(reply, str) else json.dumps({"items": reply})
        return httpx.Response(200, json=ollama_reply(content))

    return OllamaClient("fake", transport=httpx.MockTransport(handler))


def slots_for(chunk_index: int, n: int, start: int = 0) -> list[Slot]:
    levels = [Bloom.REMEMBER, Bloom.APPLY, Bloom.ANALYZE, Bloom.UNDERSTAND]
    return [
        Slot(start + i, chunk_index, levels[i % 4], Difficulty.EASY) for i in range(n)
    ]


# --- one call --------------------------------------------------------------------------------


def test_valid_reply_gives_validated_items_and_sends_the_exact_schema():
    seen: list = []
    slots = slots_for(1, 2)
    client = fake_client([[item(), item(stem="Which gas?", key="oxygen",
                                        distractors=("neon", "argon", "xenon"),
                                        bloom="apply")]], seen)
    call = generate_for_chunk(client, CHUNKS[1], slots, "en", lesson_title="Plants", seed=5,
                              temperature=0.2)

    assert call.error is None
    assert call.item_errors == [None, None]
    assert all(isinstance(i, GeneratedMCQ) for i in call.items)
    assert call.items[1].correct_answer == "oxygen"
    assert call.valid_items == call.items
    assert call.chunk_index == 1
    assert call.slots == slots
    assert call.result.prompt_tokens == 100
    assert call.result.tokens_per_s == pytest.approx(50.0)

    body = seen[0]
    assert body["format"] == generated_set_schema(2)
    assert body["format"]["properties"]["items"]["minItems"] == 2
    assert body["format"]["properties"]["items"]["maxItems"] == 2
    assert body["options"]["temperature"] == 0.2
    assert body["options"]["seed"] == 5
    assert body["options"]["num_predict"] == MAX_TOKENS_BASE + 2 * MAX_TOKENS_PER_ITEM
    expected = generation_messages(CHUNKS[1], slots, "en", lesson_title="Plants")
    assert body["messages"] == expected == call.messages


def test_style_avoid_stems_and_feedback_reach_the_prompt():
    seen: list = []
    client = fake_client([[item()]], seen)
    generate_for_chunk(client, CHUNKS[0], slots_for(0, 1), "th", style="short",
                       avoid_stems=["Old stem?"], feedback="Make it shorter.")
    user = seen[0]["messages"][1]["content"]
    assert "Write 1 question in Thai:" in user
    assert "- Old stem?" in user
    assert user.endswith("Make it shorter.")


def test_duplicate_option_drops_only_that_item():
    client = fake_client([[item(), item(key="salt"), item(stem="Third?", key="glucose")]])
    call = generate_for_chunk(client, CHUNKS[0], slots_for(0, 3), "en")

    assert call.error is None
    assert call.items[0] is not None and call.items[2] is not None
    assert call.items[1] is None
    assert "4 different options" in call.item_errors[1]
    assert call.item_errors[0] is None and call.item_errors[2] is None
    assert len(call.valid_items) == 2


def test_each_bad_field_is_named_in_the_item_error():
    bad = item()
    bad["distractors"] = ["only one"]
    bad["bloom"] = "memorize"
    bad["extra"] = 1
    call = generate_for_chunk(fake_client([[bad, item()]]), CHUNKS[0], slots_for(0, 2), "en")
    assert call.items[0] is None
    assert "distractors:" in call.item_errors[0]
    assert "bloom:" in call.item_errors[0]
    assert "extra:" in call.item_errors[0]
    assert call.items[1] is not None


def test_malformed_json_is_recorded_not_raised():
    client = fake_client(['{"items": [{"bloom": "remember", "stem": "cut off'])
    call = generate_for_chunk(client, CHUNKS[0], slots_for(0, 2), "en")
    assert call.error.startswith("unparseable JSON")
    assert "cut off" in call.error
    assert call.items == [None, None]
    assert call.item_errors == [call.error, call.error]
    assert call.result is not None
    assert call.valid_items == []


def test_reply_cut_off_after_complete_items_keeps_them():
    # Two whole items, then the third breaks off mid-string, as when the output cap stops a loop.
    cut = json.dumps({"items": [item(), item(stem="B?", key="b")]})[:-2] + ', {"bloom": "app'
    call = generate_for_chunk(fake_client([cut]), CHUNKS[0], slots_for(0, 3), "en")
    assert call.error is None
    assert call.items[0].stem == "What do plants make?"
    assert call.items[1].stem == "B?"
    assert call.items[2] is None
    assert call.item_errors[2].startswith("lost: the reply broke off after 2 complete items")


def test_cut_off_reply_still_validates_each_salvaged_item():
    cut = json.dumps({"items": [item(key="salt"), item(stem="B?", key="b")]})[:-2] + ", {"
    call = generate_for_chunk(fake_client([cut]), CHUNKS[0], slots_for(0, 3), "en")
    assert call.items[0] is None and "4 different options" in call.item_errors[0]
    assert call.items[1] is not None
    assert call.item_errors[2].startswith("lost:")


@pytest.mark.parametrize("content", ['Sure! {"items": []}', '{"items": [', '{"answer": [{}'])
def test_reply_with_nothing_to_salvage_is_a_whole_call_failure(content):
    call = generate_for_chunk(fake_client([content]), CHUNKS[0], slots_for(0, 2), "en")
    assert call.error.startswith("unparseable JSON")
    assert call.items == [None, None]


@pytest.mark.parametrize(
    "content", ['["not", "an object"]', '{"questions": []}', '{"items": 3}', "null", '"text"']
)
def test_reply_without_an_items_list_is_recorded(content):
    call = generate_for_chunk(fake_client([content]), CHUNKS[0], slots_for(0, 1), "en")
    assert call.error == "reply is not a JSON object with an 'items' list"
    assert call.items == [None]


def test_server_error_is_recorded_not_raised():
    client = fake_client([httpx.Response(500, json={"error": "model runner crashed"})])
    call = generate_for_chunk(client, CHUNKS[0], slots_for(0, 2), "en")
    assert call.result is None
    assert call.error.startswith("call failed:")
    assert "500" in call.error and "model runner crashed" in call.error
    assert call.items == [None, None]
    assert call.messages


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("too slow")],
)
def test_network_failures_are_recorded_not_raised(failure):
    call = generate_for_chunk(fake_client([failure]), CHUNKS[0], slots_for(0, 1), "en")
    assert call.error.startswith("call failed:")
    assert call.items == [None]


def test_server_reply_of_the_wrong_shape_is_recorded_not_raised():
    client = fake_client([httpx.Response(200, json={"done": True})])
    call = generate_for_chunk(client, CHUNKS[0], slots_for(0, 1), "en")
    assert "unexpected server reply" in call.error


def test_short_reply_marks_missing_items_and_extra_items_are_ignored():
    short = generate_for_chunk(fake_client([[item()]]), CHUNKS[0], slots_for(0, 3), "en")
    assert short.error is None
    assert short.items[0] is not None and short.items[1:] == [None, None]
    assert short.item_errors[1] == "missing: the reply had 1 items"

    extra = [item(), item(stem="B?", key="b"), item(stem="C?", key="c")]
    long = generate_for_chunk(fake_client([extra]), CHUNKS[0], slots_for(0, 2), "en")
    assert len(long.items) == 2 and all(long.items)


def test_label_mismatches_compare_items_with_their_slots():
    slots = slots_for(0, 2)  # remember/easy, apply/easy
    reply = [item(bloom="remember"), item(stem="B?", key="b", bloom="analyze")]
    call = generate_for_chunk(fake_client([reply]), CHUNKS[0], slots, "en")
    assert call.label_mismatches == [1]


def test_bad_arguments_raise_before_any_call():
    client = fake_client([])
    with pytest.raises(ValueError):
        generate_for_chunk(client, CHUNKS[0], [], "en")
    with pytest.raises(ValueError):
        generate_for_chunk(client, CHUNKS[0], slots_for(0, 1), "de")
    with pytest.raises(ValueError):
        generate_for_chunk(client, CHUNKS[0], [*slots_for(0, 1), *slots_for(1, 1, start=1)], "en")


# --- a whole job -----------------------------------------------------------------------------


def test_generate_makes_one_call_per_chunk_with_slots_in_chunk_order():
    seen: list = []
    slots = [*slots_for(0, 2), *slots_for(2, 1, start=2)]
    client = fake_client([[item(), item(stem="B?", key="b")], [item()]], seen)
    progress: list = []
    calls = generate(client, CHUNKS, slots, "en", seed=10, lesson_title="Plants",
                     on_progress=lambda done, total: progress.append((done, total)))

    assert [c.chunk_index for c in calls] == [0, 2]
    assert [len(c.slots) for c in calls] == [2, 1]
    assert [len(c.valid_items) for c in calls] == [2, 1]
    assert progress == [(0, 2), (1, 2), (2, 2)]
    assert [b["options"]["seed"] for b in seen] == [10, 12]
    assert "Chunk 0 says" in seen[0]["messages"][1]["content"]
    assert "Chunk 2 says" in seen[1]["messages"][1]["content"]
    assert all(b["format"]["properties"]["items"]["maxItems"] == len(c.slots)
               for b, c in zip(seen, calls))


def test_generate_keeps_going_after_a_failed_call():
    slots = [*slots_for(0, 1), *slots_for(1, 1, start=1), *slots_for(2, 1, start=2)]
    client = fake_client([httpx.Response(500, json={"error": "boom"}), "not json", [item()]])
    calls = generate(client, CHUNKS, slots, "en", seed=None)
    assert [c.error is not None for c in calls] == [True, True, False]
    assert calls[2].items[0].stem == "What do plants make?"


def test_generate_groups_slots_by_chunk_even_if_unsorted():
    slots = [Slot(0, 2, Bloom.REMEMBER, Difficulty.EASY), Slot(1, 0, Bloom.APPLY, Difficulty.HARD),
             Slot(2, 2, Bloom.ANALYZE, Difficulty.MEDIUM)]
    client = fake_client([[item()], [item(), item(stem="B?", key="b")]])
    calls = generate(client, CHUNKS, slots, "en")
    assert [(c.chunk_index, [s.index for s in c.slots]) for c in calls] == [(0, [1]), (2, [0, 2])]


def test_generate_with_no_slots_makes_no_calls():
    progress: list = []
    assert generate(fake_client([]), CHUNKS, [], "en", on_progress=lambda *a: progress.append(a)) == []
    assert progress == [(0, 0)]


def test_generate_rejects_a_slot_outside_the_chunks():
    with pytest.raises(ValueError):
        generate(fake_client([]), CHUNKS, [Slot(0, 3, Bloom.REMEMBER, Difficulty.EASY)], "en")


def test_generation_call_defaults_are_independent():
    a = GenerationCall(0, [], [])
    b = GenerationCall(1, [], [])
    a.items.append(None)
    assert b.items == []
