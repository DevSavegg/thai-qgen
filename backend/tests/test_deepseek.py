"""
Tests for the DeepSeek client (qgen.llm.DeepSeekClient and its helpers) and the shared_prefix
prompt layout it asks for. Every HTTP call goes to an httpx.MockTransport: no network, no key.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
import pytest

from qgen import llm
from qgen.generate import generate_for_chunk
from qgen.llm import (
    Budget,
    BudgetExceeded,
    DeepSeekClient,
    LLMError,
    deepseek_cost,
    is_off_peak,
    json_example,
    read_api_key,
    schema_model,
    with_json_example,
)
from qgen.planner import Slot
from qgen.prompts import (
    LAYOUTS,
    generation_messages,
    shared_system_prompt,
    shared_type_line,
    system_prompt,
)
from qgen.schema import Bloom, Difficulty, QuestionForm, QuestionType, generated_set_schema
from qgen.text import Chunk

OFF_PEAK = datetime(2026, 11, 8, 12, 0, tzinfo=timezone.utc)  # a Sunday
PEAK = datetime(2026, 11, 9, 2, 30, tzinfo=timezone.utc)  # Monday 02:30 UTC

_TEXT = ("Photosynthesis takes place in the chloroplasts. Light energy is turned into chemical "
         "energy, and oxygen is released as a by-product.")
CHUNK = Chunk(lesson_id="en-1", index=0, start=0, end=len(_TEXT), text=_TEXT, heading=None,
              n_tokens=30)

SINGLE_ITEM = {
    "form": "where",
    "bloom": "remember",
    "difficulty": "easy",
    "evidence": "Photosynthesis takes place in the chloroplasts.",
    "stem": "Where does photosynthesis take place?",
    "correct_answer": "In the chloroplasts",
    "distractors": ["In the mitochondria", "In the nucleus", "In the cell wall"],
    "rationale": "The excerpt says it takes place in the chloroplasts.",
}


def reply(content: str, *, finish: str = "stop", prompt=100, hit=0, completion=50, reasoning=0):
    """
    @return a chat-completions reply body with the given content and usage
    """
    usage = {"prompt_tokens": prompt, "completion_tokens": completion,
             "prompt_cache_hit_tokens": hit, "prompt_cache_miss_tokens": prompt - hit}
    if reasoning:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return {"model": "deepseek-v4-pro", "usage": usage,
            "choices": [{"message": {"content": content}, "finish_reason": finish}]}


def client_with(replies, *, budget=None, thinking=False, clock=OFF_PEAK):
    """
    @param replies reply bodies (dicts) or httpx.Response objects, served in order
    @return (client, requests): requests collects every request body sent
    """
    queue = list(replies)
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        item = queue.pop(0)
        return item if isinstance(item, httpx.Response) else httpx.Response(200, json=item)

    client = DeepSeekClient(api_key="sk-test-not-real", transport=httpx.MockTransport(handler),
                            clock=lambda: clock, sleep=lambda s: None, budget=budget,
                            thinking=thinking)
    return client, requests


def one_item_schema():
    return generated_set_schema(1, QuestionType.SINGLE, 4, with_form=True)


# --- JSON mode, example, validation ----------------------------------------------------------


def test_json_mode_sends_the_example_and_validates_the_reply():
    client, requests = client_with([reply(json.dumps({"items": [SINGLE_ITEM]}))])
    result = client.chat([{"role": "system", "content": "rules"},
                          {"role": "user", "content": "excerpt"}],
                         schema=one_item_schema(), max_tokens=700)
    body = requests[0]
    assert body["response_format"] == {"type": "json_object"}
    assert body["thinking"] == {"type": "disabled"}
    assert body["temperature"] == 0.7
    assert body["max_tokens"] == 700
    assert body["messages"][0]["content"] == "rules"
    assert body["messages"][-1]["content"].startswith("excerpt\n\n" + llm.JSON_EXAMPLE_INTRO)
    assert result.json()["items"][0]["stem"] == SINGLE_ITEM["stem"]
    assert result.usage["valid"] is True and result.usage["attempts"] == 1
    assert client.usage.calls == 1 and client.usage.retries == 0


def test_blank_and_invalid_replies_are_retried_and_counted():
    bad = dict(SINGLE_ITEM, distractors=["only one"])
    client, requests = client_with([reply("   "), reply(json.dumps({"items": [bad]})),
                                    reply(json.dumps({"items": [SINGLE_ITEM]}))])
    result = client.chat([{"role": "user", "content": "x"}], schema=one_item_schema())
    assert len(requests) == 3
    assert result.usage["valid"] is True
    assert result.usage["failures"][0].startswith("blank")
    assert result.usage["failures"][1].startswith("invalid")
    assert client.usage.blank_replies == 1 and client.usage.invalid_replies == 1
    assert client.usage.retries == 2 and client.usage.failed_calls == 0


def test_a_reply_still_invalid_after_every_retry_is_returned_marked_invalid():
    client, requests = client_with([reply("not json")] * 3)
    result = client.chat([{"role": "user", "content": "x"}], schema=one_item_schema())
    assert len(requests) == 3
    assert result.usage["valid"] is False
    assert client.usage.failed_calls == 1


def test_json_example_follows_the_declared_order_and_option_count():
    example = json_example(generated_set_schema(2, QuestionType.SINGLE, 5, with_form=True))
    item = example["items"][0]
    assert list(item) == ["form", "bloom", "difficulty", "evidence", "stem", "correct_answer",
                          "distractors", "rationale"]
    assert len(example["items"]) == 2 and len(item["distractors"]) == 4


def test_schema_model_accepts_the_shape_and_rejects_a_wrong_count():
    model = schema_model(one_item_schema())
    model.model_validate({"items": [SINGLE_ITEM]})
    with pytest.raises(ValueError):
        model.model_validate({"items": [dict(SINGLE_ITEM, distractors=["a", "b"])]})
    with pytest.raises(ValueError):
        model.model_validate({"items": [SINGLE_ITEM, SINGLE_ITEM]})


def test_with_json_example_appends_to_the_last_user_message_only():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    out = with_json_example(messages, one_item_schema())
    assert out[0] == messages[0] and messages[1]["content"] == "u"
    assert out[1]["content"].startswith("u\n\n")


# --- thinking --------------------------------------------------------------------------------


def test_a_thinking_call_gets_room_for_the_reasoning_and_no_temperature():
    client, requests = client_with([reply(json.dumps({"items": [SINGLE_ITEM]}), reasoning=3000,
                                          completion=3400)], thinking=True)
    result = client.chat([{"role": "user", "content": "x"}], schema=one_item_schema(), max_tokens=664)
    body = requests[0]
    assert body["thinking"] == {"type": "enabled"}
    assert "temperature" not in body
    assert body["max_tokens"] == 664 + llm.DEEPSEEK_THINKING_TOKENS
    assert result.usage["reply_thinking"] is True and result.usage["fallback_plain"] is False
    assert result.usage["reasoning_tokens"] == 3000
    assert client.usage.thinking_calls == 1 and client.usage.thinking_replies == 1


def test_a_blank_thinking_reply_is_retried_once_with_thinking_off():
    # The pilot's failure: the reasoning used up max_tokens, so the answer was blank.
    cut = reply("", finish="length", completion=17048, reasoning=17048)
    client, requests = client_with([cut, reply(json.dumps({"items": [SINGLE_ITEM]}))],
                                   thinking=True)
    result = client.chat([{"role": "user", "content": "x"}], schema=one_item_schema(), max_tokens=664)
    assert [r["thinking"]["type"] for r in requests] == ["enabled", "disabled"]
    assert requests[1]["max_tokens"] == 664 and requests[1]["temperature"] == 0.7
    usage = result.usage
    assert usage["valid"] is True and usage["fallback_plain"] is True
    assert usage["reply_thinking"] is False and usage["thinking"] is True
    assert usage["finish_reasons"] == ["length", "stop"]
    assert usage["reasoning_by_attempt"] == [17048, 0]
    assert usage["failures"] == ["blank reply (finish_reason length)"]
    assert client.usage.plain_fallbacks == 1 and client.usage.cut_off_replies == 1
    # The failed thinking attempt is billed: its 17,048 output tokens are in the cost.
    assert usage["cost_usd"] > 17048 * llm.DEEPSEEK_PRICES["deepseek-v4-pro"].output / 1e6


def test_the_fallback_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(llm, "DEEPSEEK_THINKING_FALLBACK", False)
    client, requests = client_with([reply("", finish="length"),
                                    reply(json.dumps({"items": [SINGLE_ITEM]}))], thinking=True)
    client.chat([{"role": "user", "content": "x"}], schema=one_item_schema())
    assert [r["thinking"]["type"] for r in requests] == ["enabled", "enabled"]


def test_a_call_can_override_the_clients_thinking_setting():
    client, requests = client_with([reply(json.dumps({"items": [SINGLE_ITEM]}))], thinking=True)
    client.chat([{"role": "user", "content": "x"}], schema=one_item_schema(), thinking=False)
    assert requests[0]["thinking"] == {"type": "disabled"}


# --- usage, cost, off-peak, budget -----------------------------------------------------------


def test_usage_and_cost_count_cache_hits_and_reasoning():
    client, _ = client_with([reply("{}", prompt=1000, hit=600, completion=500, reasoning=200)])
    result = client.chat([{"role": "user", "content": "x"}])
    usage = result.usage
    assert usage["cache_hit_tokens"] == 600 and usage["cache_miss_tokens"] == 400
    assert usage["completion_tokens"] == 500 and usage["reasoning_tokens"] == 200
    price = llm.DEEPSEEK_PRICES["deepseek-v4-pro"]
    expected = (400 * price.input_miss + 600 * price.input_hit + 500 * price.output) / 1e6
    assert usage["cost_usd"] == pytest.approx(expected)
    assert usage["off_peak"] is True


def test_peak_hours_cost_twice_as_much():
    assert not is_off_peak(PEAK) and is_off_peak(OFF_PEAK)
    assert is_off_peak(datetime(2026, 11, 9, 5, 0, tzinfo=timezone.utc))  # between the peaks
    off = deepseek_cost("deepseek-flash", cache_miss_tokens=1000, cache_hit_tokens=0,
                        output_tokens=100, off_peak=True)
    on = deepseek_cost("deepseek-flash", cache_miss_tokens=1000, cache_hit_tokens=0,
                       output_tokens=100, off_peak=False)
    assert on == pytest.approx(off * llm.DEEPSEEK_PEAK_FACTOR)


def test_the_budget_refuses_a_request_before_it_is_sent():
    budget = Budget(0.0001)
    client, requests = client_with([reply("{}")], budget=budget)
    with pytest.raises(BudgetExceeded):
        client.chat([{"role": "user", "content": "x" * 500}], max_tokens=4000)
    assert requests == [] and budget.refused == 1 and budget.spent_usd == 0


def test_the_budget_settles_on_the_real_cost():
    budget = Budget(1.0)
    client, _ = client_with([reply("{}", prompt=100, completion=10)], budget=budget)
    result = client.chat([{"role": "user", "content": "x"}])
    assert budget.spent_usd == pytest.approx(result.usage["cost_usd"])
    assert budget.reserved_usd == pytest.approx(0.0)


def test_rate_limits_are_retried_and_client_errors_raise():
    client, requests = client_with([httpx.Response(429, text="slow down"), reply("{}")])
    client.chat([{"role": "user", "content": "x"}])
    assert len(requests) == 2
    client, _ = client_with([httpx.Response(401, json={"error": "bad key"})])
    with pytest.raises(LLMError, match="401"):
        client.chat([{"role": "user", "content": "x"}])


# --- the key ---------------------------------------------------------------------------------


def test_the_env_file_key_wins_over_the_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('OTHER=1\nexport DEEPSEEK_API_KEY="from-file"\n', encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "from-environment")
    assert read_api_key(env_file=env) == "from-file"
    assert read_api_key(env_file=tmp_path / "missing.env") == "from-environment"
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert read_api_key(env_file=tmp_path / "missing.env") is None


def test_the_client_never_shows_its_key():
    client, _ = client_with([])
    assert "sk-test-not-real" not in repr(client)
    assert "sk-test-not-real" not in str(vars(client.usage))


def test_no_key_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(llm, "ENV_FILE", tmp_path / "none.env")
    monkeypatch.setattr(llm, "read_api_key", lambda *a, **k: None)
    with pytest.raises(LLMError, match="no DeepSeek API key"):
        DeepSeekClient()


# --- the shared_prefix layout ----------------------------------------------------------------


def slots(qtype: QuestionType, k: int, n: int = 2, form: QuestionForm | None = None):
    return [Slot(i, 0, Bloom.REMEMBER, Difficulty.EASY, qtype, k,
                 key_position=i % 2, form=form if qtype is QuestionType.SINGLE else None)
            for i in range(n)]


def test_the_shared_system_message_is_the_same_for_every_type_and_option_count():
    systems = set()
    for qtype, k in [(QuestionType.SINGLE, 2), (QuestionType.SINGLE, 6), (QuestionType.MULTI, 3),
                     (QuestionType.MULTI, 5), (QuestionType.TRUE_FALSE, 2)]:
        for lang in ("th", "en"):
            messages = generation_messages(CHUNK, slots(qtype, k, form=QuestionForm.WHERE), lang,
                                           write_order="declared", layout="shared_prefix")
            systems.add(messages[0]["content"])
            assert messages[1]["content"].startswith(shared_type_line(qtype, k) + "\n\n")
    assert systems == {shared_system_prompt("declared")}


def test_the_shared_system_message_holds_every_types_rules_once():
    text = shared_system_prompt("declared")
    for qtype in QuestionType:
        assert text.count(f'## Type "{qtype.value}"') == 1
    assert text.count("- remember:") == 1  # the definitions are written once, at the end
    assert "Each question has exactly n options" in text
    assert '"distractors": n - 1 wrong answers' in text
    assert "\x00" not in text
    assert shared_type_line(QuestionType.SINGLE, 4) == (
        'Type "single", n = 4: one correct answer and 3 distractors per question.')
    assert "1 to 3 of them right" in shared_type_line(QuestionType.MULTI, 4)


def test_the_shared_layout_keeps_the_request_and_reminder_of_the_per_type_layout():
    shared = generation_messages(CHUNK, slots(QuestionType.SINGLE, 4, form=QuestionForm.WHERE),
                                 "en", write_order="declared", layout="shared_prefix")
    per_type = generation_messages(CHUNK, slots(QuestionType.SINGLE, 4, form=QuestionForm.WHERE),
                                   "en", write_order="declared")
    assert per_type[0]["content"] == system_prompt(QuestionType.SINGLE, 4, "full", "declared")
    assert shared[1]["content"] == shared_type_line(QuestionType.SINGLE, 4) + "\n\n" + per_type[1]["content"]


def test_the_shared_layout_is_for_the_full_style_only():
    assert LAYOUTS == ("per_type", "shared_prefix")
    with pytest.raises(ValueError, match="full style"):
        generation_messages(CHUNK, slots(QuestionType.SINGLE, 4), "en", style="short",
                            layout="shared_prefix")
    with pytest.raises(ValueError, match="unknown layout"):
        generation_messages(CHUNK, slots(QuestionType.SINGLE, 4), "en", layout="nope")


def test_generate_takes_the_layout_from_the_client():
    client, requests = client_with([reply(json.dumps({"items": [SINGLE_ITEM]}))])
    call = generate_for_chunk(client, CHUNK, slots(QuestionType.SINGLE, 4, 1, QuestionForm.WHERE),
                              "en")
    assert call.error is None and call.valid_items[0].form is QuestionForm.WHERE
    assert requests[0]["messages"][0]["content"] == shared_system_prompt("declared")
    # The short style (the fine-tune) never uses it, whatever the client says.
    client, requests = client_with([reply(json.dumps({"items": [SINGLE_ITEM]}))])
    generate_for_chunk(client, CHUNK, slots(QuestionType.SINGLE, 4, 1, QuestionForm.WHERE), "en",
                       style="short")
    assert requests[0]["messages"][0]["content"] == system_prompt(QuestionType.SINGLE, 4, "short",
                                                                  "declared")
