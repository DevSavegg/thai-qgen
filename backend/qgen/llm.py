"""
LLM clients with JSON-schema-constrained output.

One interface, three backends:

- OllamaClient talks to Ollama's native /api/chat. The native API reports where the time went
  (model load, prompt processing, generation), which feeds the latency breakdown.
- OpenAICompatClient talks to any OpenAI-compatible server, e.g. `vllm serve` on RunPod, using
  response_format={"type": "json_schema", ...}.
- DeepSeekClient talks to the DeepSeek API (the teacher for training data,
  training/distill_deepseek.py). It has no schema enforcement, only JSON-object mode, so it shows the model
  an example of the schema's shape, validates each reply against the schema with pydantic
  (schema_model) and retries a blank or invalid reply up to DEEPSEEK_MAX_RETRIES times. Every call
  records its tokens (prompt, completion, reasoning, cache hit and miss) and its cost from
  DEEPSEEK_PRICES, with off-peak detection.

All return an LLMResult with the raw text. Parsing and validation of the items belong to the
caller (qgen.schema), so a malformed output stays visible instead of being silently retried; the
DeepSeek client's retries only stand in for the schema enforcement the API lacks.
"""

from __future__ import annotations

import functools
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    create_model,
)

from qgen import remote

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}

# Short names used by scripts and the app. Pull each one with `ollama pull <name>` first.
MODEL_ALIASES = {
    "typhoon": "hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M",
    "qwen": "qwen3:4b-instruct-2507-q4_K_M",
    "gemma": "gemma3:4b",
}


class LLMError(RuntimeError):
    """Raised when a model server can't be reached or answers with an error."""


@dataclass
class LLMResult:
    """
    One model reply with its token counts and timings.

    @param text the raw reply text
    @param model the model name the server reports
    @param prompt_tokens tokens in the prompt, if the server reports them
    @param completion_tokens tokens generated, if the server reports them
    @param wall_s seconds from sending the request to receiving the reply
    @param timings server-reported seconds; Ollama gives load_s, prompt_s, generate_s, total_s
    @param usage billing details where the backend has them (DeepSeekClient: CallUsage.to_dict(),
           summed over the retries of one call); empty otherwise
    """

    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    wall_s: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)

    def json(self) -> Any:
        """
        @return the reply parsed as JSON
        @throws json.JSONDecodeError if the reply isn't valid JSON
        """
        return json.loads(self.text)

    @property
    def tokens_per_s(self) -> float | None:
        """
        @return generation speed in tokens per second, or None if the server didn't report it
        """
        generate_s = self.timings.get("generate_s")
        if self.completion_tokens and generate_s:
            return self.completion_tokens / generate_s
        return None


class LLMClient(Protocol):
    """Anything that can answer a chat request; both backends below implement it."""

    model: str

    def chat(
        self,
        messages: list[Message],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> LLMResult: ...


class OllamaClient:
    """
    Client for Ollama's native chat API (https://docs.ollama.com/api).

    @param model a model name, or a short alias from MODEL_ALIASES
    @param base_url where the Ollama server listens
    @param num_ctx context window to allocate, in tokens
    @param keep_alive how long Ollama keeps the model loaded after the last request
    @param think whether hybrid-thinking models should think; None leaves the field out
    @param timeout seconds to wait for one reply
    @param transport replacement HTTP transport, used by tests
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        *,
        num_ctx: int = 8192,
        keep_alive: str = "30m",
        think: bool | None = None,
        timeout: float = 600.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = MODEL_ALIASES.get(model, model)
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.think = think
        self._binding = remote.bind(base_url)
        self._http = self._binding.client(timeout=timeout, transport=transport)

    def chat(
        self,
        messages: list[Message],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> LLMResult:
        """
        Sends one chat request and returns the reply.

        @param messages the conversation, oldest first
        @param schema JSON schema the reply must follow, or None for free text
        @param temperature sampling temperature
        @param max_tokens cap on generated tokens, or None for the server default
        @param seed sampling seed for reproducible output, or None
        @return the reply with token counts and Ollama's timing breakdown
        @throws LLMError if the server can't be reached or answers with an error
        """
        options: dict[str, Any] = {"temperature": temperature, "num_ctx": self.num_ctx}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if seed is not None:
            options["seed"] = seed
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
            "keep_alive": self.keep_alive,
        }
        if schema is not None:
            payload["format"] = schema
        if self.think is not None:
            payload["think"] = self.think

        if self._binding.remote:
            data, wall_s = _post_remote(self._http, "/api/chat", payload, self._binding)
        else:
            data, wall_s = _post(self._http, "/api/chat", payload)
        return LLMResult(
            text=data["message"]["content"],
            model=data.get("model", self.model),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            wall_s=wall_s,
            timings={
                "load_s": data.get("load_duration", 0) / 1e9,
                "prompt_s": data.get("prompt_eval_duration", 0) / 1e9,
                "generate_s": data.get("eval_duration", 0) / 1e9,
                "total_s": data.get("total_duration", 0) / 1e9,
            },
        )


class OpenAICompatClient:
    """
    Client for OpenAI-compatible chat completions, e.g. `vllm serve` (default port 8000).

    @param model the model name the server expects
    @param base_url the server's /v1 root
    @param api_key bearer token, if the server needs one
    @param timeout seconds to wait for one reply
    @param transport replacement HTTP transport, used by tests
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        *,
        api_key: str | None = None,
        timeout: float = 600.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url, headers=headers, timeout=timeout, transport=transport
        )

    def chat(
        self,
        messages: list[Message],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> LLMResult:
        """
        Sends one chat completion request and returns the reply.

        @param messages the conversation, oldest first
        @param schema JSON schema the reply must follow, or None for free text
        @param temperature sampling temperature
        @param max_tokens cap on generated tokens, or None for the server default
        @param seed sampling seed for reproducible output, or None
        @return the reply with token counts (no timing breakdown)
        @throws LLMError if the server can't be reached or answers with an error
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if seed is not None:
            payload["seed"] = seed
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": True},
            }

        data, wall_s = _post(self._http, "/chat/completions", payload)
        usage = data.get("usage") or {}
        return LLMResult(
            text=data["choices"][0]["message"]["content"],
            model=data.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            wall_s=wall_s,
        )


# ---------------------------------------------------------------------------------------------
# DeepSeek


DEEPSEEK_BASE_URL = "https://api.deepseek.com"
"""The DeepSeek API root (OpenAI-compatible: POST /chat/completions)."""

DEEPSEEK_API_KEY_ENV = "DEEPSEEK_API_KEY"
"""Environment variable (or line of the git-ignored .env) that holds the DeepSeek API key."""

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
"""The repo's git-ignored .env file, read for the API key when the environment has none."""

DEEPSEEK_MODELS = ("deepseek-v4-pro", "deepseek-flash")
"""The DeepSeek models used: the teacher (v4-pro) and the lower-cost verifier (flash)."""


@dataclass(frozen=True)
class Price:
    """
    One model's off-peak prices in US dollars per million tokens.

    @param input_miss prompt tokens not found in DeepSeek's context cache
    @param input_hit prompt tokens served from the context cache
    @param output generated tokens, reasoning tokens included
    """

    input_miss: float
    input_hit: float
    output: float


DEEPSEEK_PRICES_CHECKED = "2026-11-08"
"""When DEEPSEEK_PRICES were read off api-docs.deepseek.com/quick_start/pricing."""

DEEPSEEK_PRICES: dict[str, Price] = {
    "deepseek-v4-pro": Price(input_miss=0.66, input_hit=0.022, output=1.98),
    "deepseek-flash": Price(input_miss=0.15, input_hit=0.003, output=0.60),
}
"""
Off-peak prices per million tokens (checked DEEPSEEK_PRICES_CHECKED). Peak hours cost
DEEPSEEK_PEAK_FACTOR times as much. A model not listed is priced as deepseek-v4-pro, the dearest,
so an estimate never comes out low.
"""

DEEPSEEK_PEAK_FACTOR = 2.0
"""Peak rates are twice the off-peak rates (the pricing page: off-peak is half of peak)."""

DEEPSEEK_PEAK_HOURS_UTC = ((1, 4), (6, 10))
"""
Peak hours, [start, end) in UTC, Monday to Friday: 01:00-04:00 and 06:00-10:00. Every other hour is
off-peak, weekends included. Chinese public holidays are off-peak too, but is_off_peak does not
know them, so on such a day it reports peak and the cost estimate comes out high, never low.
"""

DEEPSEEK_MAX_RETRIES = 2
"""
Retries of a blank or invalid reply (JSON mode replaces non-JSON content with spaces, and nothing
enforces the schema), so a call is sent at most 3 times. Each retry is billed and counted.
"""

DEEPSEEK_HTTP_RETRIES = 4
"""Retries of a rate-limited (429), overloaded (5xx) or dropped request, with backoff."""

DEEPSEEK_BACKOFF_S = 2.0
"""First backoff before an HTTP retry; it doubles each time (2, 4, 8, 16 s)."""

DEEPSEEK_TIMEOUT_S = 600.0
"""Seconds to wait for one non-streaming reply; a thinking call on a long chunk can take minutes."""

DEEPSEEK_THINKING_TOKENS = 16384
"""
Output tokens added to a call's max_tokens when thinking is on, for the reasoning: reasoning tokens
count against max_tokens, and a reply cut off inside the reasoning is blank (no JSON at all).
Measured in a 20-call pilot at 8,192: the ten thinking calls that answered reasoned
for 2.7k-6.5k tokens; two "select all that apply" calls with three options spent the whole cap on
reasoning three times each (9,456 and 10,656 output tokens per attempt, all of it reasoning) and
cost $0.123 without producing an answer. 16,384 is 2.5 times the longest reasoning that answered.
The cap only stops runaways; billing is per token used, but Budget reserves the whole cap per
request.
"""

DEEPSEEK_THINKING_FALLBACK = True
"""
After an unusable thinking reply (blank, cut off, not JSON or off the schema), retry with thinking
off instead of thinking again: the reasoning of a failed attempt is billed and lost, and a plain
attempt costs about a fifth of a thinking one. The remaining retries run plain too. The call's
usage records it (CallUsage.fallback_plain), so the item is known to come from a plain reply.
"""

DEEPSEEK_DEFAULT_MAX_TOKENS = 4096
"""max_tokens when the caller gives none (the API's own default is 8K without thinking)."""

JSON_EXAMPLE_INTRO = (
    "Reply with one json object only, shaped exactly like this example (the same keys, in this "
    "order; replace every placeholder):"
)
"""How DeepSeekClient introduces the shape example; JSON mode needs the word "json" in the prompt."""


def is_off_peak(when: datetime) -> bool:
    """
    @param when a moment (naive datetimes are read as UTC)
    @return true outside DEEPSEEK_PEAK_HOURS_UTC on weekdays, and all weekend
    """
    moment = when if when.tzinfo else when.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    if moment.weekday() >= 5:
        return True
    return not any(start <= moment.hour < end for start, end in DEEPSEEK_PEAK_HOURS_UTC)


def deepseek_cost(model: str, *, cache_miss_tokens: int, cache_hit_tokens: int,
                  output_tokens: int, off_peak: bool) -> float:
    """
    @param model the model name
    @param cache_miss_tokens prompt tokens billed at the cache-miss rate
    @param cache_hit_tokens prompt tokens billed at the cache-hit rate
    @param output_tokens generated tokens, reasoning included
    @param off_peak whether the call ran off-peak
    @return the call's cost in US dollars
    """
    price = DEEPSEEK_PRICES.get(model, DEEPSEEK_PRICES["deepseek-v4-pro"])
    dollars = (cache_miss_tokens * price.input_miss + cache_hit_tokens * price.input_hit
               + output_tokens * price.output) / 1e6
    return dollars if off_peak else dollars * DEEPSEEK_PEAK_FACTOR


@dataclass
class CallUsage:
    """
    What one DeepSeek call (all its attempts) used and cost.

    @param attempts requests sent (1 plus the retries)
    @param prompt_tokens prompt tokens over every attempt
    @param completion_tokens generated tokens over every attempt (reasoning included)
    @param reasoning_tokens of those, reasoning tokens (thinking mode)
    @param cache_hit_tokens prompt tokens served from DeepSeek's context cache
    @param cache_miss_tokens prompt tokens not in the cache
    @param cost_usd the cost of every attempt, at the price of the hour each ran in
    @param off_peak true if every attempt ran off-peak
    @param thinking whether thinking mode was asked for
    @param failures why each retried attempt was unusable ("blank", "not JSON ...", "invalid ...")
    @param valid whether the reply returned validated against the schema (true without a schema)
    @param finish_reason the last attempt's finish_reason
    @param finish_reasons every attempt's finish_reason, in order ("length": cut off by max_tokens)
    @param reasoning_by_attempt every attempt's reasoning tokens, in order
    @param fallback_plain true if a thinking reply was unusable and the retries ran with thinking
           off (DEEPSEEK_THINKING_FALLBACK)
    @param reply_thinking whether the reply returned came from a thinking attempt
    """

    attempts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    cost_usd: float = 0.0
    off_peak: bool = True
    thinking: bool = False
    failures: list[str] = field(default_factory=list)
    valid: bool = True
    finish_reason: str | None = None
    finish_reasons: list[str | None] = field(default_factory=list)
    reasoning_by_attempt: list[int] = field(default_factory=list)
    fallback_plain: bool = False
    reply_thinking: bool = False

    def to_dict(self) -> dict[str, Any]:
        """
        @return the usage as JSON-ready values
        """
        return asdict(self)


@dataclass
class UsageTotals:
    """
    Running totals of one DeepSeekClient (thread-safe through add).

    @param calls chat calls made
    @param attempts requests sent, retries included
    @param retries attempts that were retried for a blank or invalid reply
    @param blank_replies attempts whose content was blank
    @param invalid_replies attempts whose content was not JSON or did not fit the schema
    @param failed_calls calls still invalid after every retry
    @param prompt_tokens prompt tokens
    @param completion_tokens generated tokens (reasoning included)
    @param reasoning_tokens reasoning tokens
    @param cache_hit_tokens prompt tokens from the context cache
    @param cache_miss_tokens prompt tokens not in the cache
    @param cost_usd dollars spent
    @param thinking_calls calls that asked for thinking
    @param thinking_replies calls whose returned reply came from a thinking attempt
    @param plain_fallbacks thinking calls retried with thinking off (DEEPSEEK_THINKING_FALLBACK)
    @param cut_off_replies attempts that stopped at max_tokens (finish_reason "length")
    """

    calls: int = 0
    attempts: int = 0
    retries: int = 0
    blank_replies: int = 0
    invalid_replies: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    cost_usd: float = 0.0
    thinking_calls: int = 0
    thinking_replies: int = 0
    plain_fallbacks: int = 0
    cut_off_replies: int = 0

    def add(self, usage: CallUsage) -> None:
        """
        @param usage one call's usage, added to the totals
        """
        self.calls += 1
        self.attempts += usage.attempts
        self.retries += len(usage.failures) - (0 if usage.valid else 1) if usage.failures else 0
        self.blank_replies += sum(f.startswith("blank") for f in usage.failures)
        self.invalid_replies += sum(not f.startswith("blank") for f in usage.failures)
        self.failed_calls += int(not usage.valid)
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.reasoning_tokens += usage.reasoning_tokens
        self.cache_hit_tokens += usage.cache_hit_tokens
        self.cache_miss_tokens += usage.cache_miss_tokens
        self.cost_usd += usage.cost_usd
        self.thinking_calls += int(usage.thinking)
        self.thinking_replies += int(usage.reply_thinking)
        self.plain_fallbacks += int(usage.fallback_plain)
        self.cut_off_replies += sum(reason == "length" for reason in usage.finish_reasons)


class BudgetExceeded(LLMError):
    """Raised before a request that could push the spending past a Budget's limit."""


class Budget:
    """
    A hard spending cap shared by DeepSeek clients (and threads).

    Before each request a client reserves the request's worst-case cost (worst_case_cost: every
    prompt character a token at the cache-miss rate, plus max_tokens of output); after the reply
    the reservation is replaced by the real cost. A request whose reservation doesn't fit raises
    BudgetExceeded instead of being sent, so the money spent never passes the limit.

    @param limit_usd the cap in US dollars
    @param spent_usd what earlier runs already spent against it
    """

    def __init__(self, limit_usd: float, spent_usd: float = 0.0):
        self.limit_usd = limit_usd
        self.spent_usd = spent_usd
        self.reserved_usd = 0.0
        self.refused = 0
        self._lock = threading.Lock()

    @property
    def remaining_usd(self) -> float:
        """
        @return what is left after spending and the reservations of requests in flight
        """
        with self._lock:
            return self.limit_usd - self.spent_usd - self.reserved_usd

    def reserve(self, amount_usd: float) -> None:
        """
        @param amount_usd the worst-case cost of the next request
        @throws BudgetExceeded if it doesn't fit under the limit
        """
        with self._lock:
            if self.spent_usd + self.reserved_usd + amount_usd > self.limit_usd:
                self.refused += 1
                raise BudgetExceeded(
                    f"budget: ${self.spent_usd:.4f} spent and ${self.reserved_usd:.4f} reserved; "
                    f"a request that may cost ${amount_usd:.4f} would pass ${self.limit_usd:.2f}")
            self.reserved_usd += amount_usd

    def settle(self, reserved_usd: float, actual_usd: float) -> None:
        """
        @param reserved_usd what reserve() took for the request
        @param actual_usd what the request cost (0 if it failed before the reply)
        """
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - reserved_usd)
            self.spent_usd += actual_usd


def worst_case_cost(model: str, payload: dict[str, Any], off_peak: bool) -> float:
    """
    @param model the model billed
    @param payload a chat request body (messages and max_tokens)
    @param off_peak whether it runs off-peak
    @return the most it can cost: every prompt character counted as a cache-miss token (more than
            any tokenizer makes of Thai or English) and max_tokens of output
    """
    prompt_chars = sum(len(str(m.get("content", ""))) for m in payload.get("messages", []))
    return deepseek_cost(model, cache_miss_tokens=prompt_chars, cache_hit_tokens=0,
                         output_tokens=int(payload.get("max_tokens") or DEEPSEEK_DEFAULT_MAX_TOKENS),
                         off_peak=off_peak)


def read_api_key(name: str = DEEPSEEK_API_KEY_ENV, env_file: Path = ENV_FILE) -> str | None:
    """
    Reads an API key from a KEY=value line of the repo's .env file, else from the environment.
    The .env file wins: the working key is kept there, and a stale key left in a user's
    environment once shadowed it (DeepSeek answered 401). The key is returned to the caller only;
    nothing here prints or logs it.

    @param name the variable name
    @param env_file the .env file
    @return the key, or None if neither has one
    """
    try:
        lines = env_file.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        lines = []
    for line in lines:
        key, sep, rest = line.strip().partition("=")
        if sep and key.strip().removeprefix("export ").strip() == name:
            rest = rest.strip().strip('"').strip("'")
            if rest:
                return rest
    return os.environ.get(name, "").strip() or None


def json_example(schema: dict[str, Any]) -> Any:
    """
    Builds an example value of a JSON schema's shape, for prompts of backends without schema
    enforcement: a node's own "examples"[0] where it has one, else objects with their keys in
    schema order, arrays with exactly minItems entries (at least one), "<one of: a, b>" for enums,
    "<description or text>" for strings, and booleans alternating true, false down a list.

    @param schema a JSON schema in the subset pydantic writes ($defs/$ref, objects, arrays,
           strings, enums, booleans, numbers)
    @return the example value
    """
    definitions = schema.get("$defs", {})

    def build(node: dict[str, Any], position: int = 0) -> Any:
        node = _resolve_ref(node, definitions)
        if node.get("examples"):
            return node["examples"][0]
        if "anyOf" in node:
            options = [_resolve_ref(o, definitions) for o in node["anyOf"]]
            usable = [o for o in options if o.get("type") != "null"] or options
            return build(usable[0], position)
        if "enum" in node:
            return f"<one of: {', '.join(str(v) for v in node['enum'])}>"
        kind = node.get("type")
        if kind == "object" or "properties" in node:
            return {name: build(child, position) for name, child in node.get("properties", {}).items()}
        if kind == "array":
            count = max(1, int(node.get("minItems", 1)))
            return [build(node.get("items", {}), i) for i in range(count)]
        if kind == "boolean":
            return position % 2 == 0  # alternate down a list, so the example leans neither way
        if kind in ("integer", "number"):
            return 0
        description = node.get("description")
        return f"<{description}>" if description else "<text>"

    return build(schema)


def _resolve_ref(node: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    """
    @param node a schema node
    @param definitions the schema's $defs
    @return the node with a local $ref, or a one-entry allOf, followed to its definition
    """
    while True:
        if "$ref" in node:
            node = definitions[node["$ref"].split("/")[-1]]
        elif len(node.get("allOf", [])) == 1:
            node = node["allOf"][0]
        else:
            return node


@functools.lru_cache(maxsize=256)
def _schema_model_cached(schema_json: str) -> type[BaseModel]:
    """
    @param schema_json a JSON schema, serialized with sorted keys (the cache key)
    @return the pydantic model that validates it
    """
    schema = json.loads(schema_json)
    definitions = schema.get("$defs", {})
    counter = iter(range(1_000_000))

    def annotation(node: dict[str, Any], name: str) -> Any:
        node = _resolve_ref(node, definitions)
        if "anyOf" in node:
            kinds = tuple(annotation(option, f"{name}Option{i}")
                          for i, option in enumerate(node["anyOf"]))
            union = kinds[0]
            for kind in kinds[1:]:
                union = union | kind
            return union
        if node.get("type") == "null":
            return type(None)
        if "enum" in node:
            return Literal[tuple(node["enum"])]
        kind = node.get("type")
        if kind == "object" or "properties" in node:
            return model(node, name)
        if kind == "array":
            inner = annotation(node.get("items", {}), f"{name}Item")
            return Annotated[list[inner], Field(min_length=node.get("minItems"),
                                                max_length=node.get("maxItems"))]
        if kind == "string":
            return Annotated[StrictStr, Field(min_length=node.get("minLength"),
                                              max_length=node.get("maxLength"))]
        if kind == "boolean":
            return StrictBool
        if kind == "integer":
            return StrictInt
        if kind == "number":
            return StrictInt | StrictFloat
        return Any

    def model(node: dict[str, Any], name: str) -> type[BaseModel]:
        required = set(node.get("required", []))
        fields = {}
        for prop, child in node.get("properties", {}).items():
            kind = annotation(child, f"{name}_{prop}")
            fields[prop] = (kind, ...) if prop in required else (kind | None, None)
        extra = "forbid" if node.get("additionalProperties") is False else "ignore"
        return create_model(f"{name}{next(counter)}", __config__=ConfigDict(extra=extra), **fields)

    return model(schema, str(schema.get("title") or "Reply"))


def schema_model(schema: dict[str, Any]) -> type[BaseModel]:
    """
    A pydantic model that validates the replies a JSON schema describes, so a backend without
    schema enforcement can check a reply as constrained decoding would have produced it: the
    keys, types, enums, lengths and item counts (strictly: "true" is not a boolean).

    @param schema a JSON schema in the subset pydantic writes (see json_example)
    @return the model (cached per schema)
    """
    return _schema_model_cached(json.dumps(schema, sort_keys=True))


def with_json_example(messages: list[Message], schema: dict[str, Any]) -> list[Message]:
    """
    Appends the shape example to the last user message (the end of the prompt, so the cached
    prefix of the system message and the excerpt stays the same across calls).

    @param messages the conversation
    @param schema the JSON schema of the reply
    @return a copy of the messages with JSON_EXAMPLE_INTRO and the example at the end
    """
    example = json.dumps(json_example(schema), ensure_ascii=False)
    note = f"{JSON_EXAMPLE_INTRO}\n{example}"
    copied = [dict(m) for m in messages]
    for message in reversed(copied):
        if message.get("role") == "user":
            message["content"] = f"{message['content']}\n\n{note}"
            return copied
    return [*copied, {"role": "user", "content": note}]


class DeepSeekClient:
    """
    Client for the DeepSeek API (OpenAI-compatible chat completions), with JSON-object mode
    standing in for schema enforcement, per-call usage and cost, and retries.

    A call with a schema sends response_format {"type": "json_object"}, appends an example of the
    schema's shape to the prompt (with_json_example), validates the reply with schema_model and
    retries a blank or invalid reply up to max_retries times; if every attempt is unusable, the
    last reply is returned (its usage says valid = False) and the caller's own parsing records
    why. Rate limits and server errors are retried with backoff (DEEPSEEK_HTTP_RETRIES); a reply
    that never comes raises LLMError. The model writes fields in the order of the example, which
    is the schema's declared order (write_order = "declared", read by qgen.generate). DeepSeek
    caches prompt prefixes (a cached token costs a thirtieth of a new one), so the client asks for
    the "shared_prefix" prompt layout (prompt_layout, read by qgen.generate): one system message,
    byte-identical for every type and option count, before anything that changes between calls.

    @param model "deepseek-v4-pro" or "deepseek-flash"
    @param api_key the key, or None to read DEEPSEEK_API_KEY from the environment or .env
    @param base_url the API root
    @param thinking whether thinking mode is on by default (each chat call can override it)
    @param reasoning_effort "low", "high" or "max" for thinking calls, or None for the API default
    @param max_retries retries of a blank or invalid reply
    @param timeout seconds to wait for one reply
    @param transport replacement HTTP transport, used by tests
    @param clock returns the current time (UTC), for off-peak pricing; tests pass a fixed one
    @param sleep waits between HTTP retries; tests pass a no-op
    @param budget a shared hard cap: each request reserves its worst-case cost first and raises
           BudgetExceeded when that doesn't fit; None for no cap
    @throws LLMError if no API key is found
    """

    write_order = "declared"
    prompt_layout = "shared_prefix"

    def __init__(
        self,
        model: str = "deepseek-v4-pro",
        *,
        api_key: str | None = None,
        base_url: str = DEEPSEEK_BASE_URL,
        thinking: bool = False,
        reasoning_effort: str | None = None,
        max_retries: int = DEEPSEEK_MAX_RETRIES,
        timeout: float = DEEPSEEK_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
        clock=None,
        sleep=time.sleep,
        budget: Budget | None = None,
    ):
        key = api_key or read_api_key()
        if not key:
            raise LLMError(f"no DeepSeek API key: set {DEEPSEEK_API_KEY_ENV} in the environment "
                           f"or in {ENV_FILE.name}")
        self.model = model
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.budget = budget
        self.usage = UsageTotals()
        self._lock = threading.Lock()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport,
                                  headers={"Authorization": f"Bearer {key}"})

    def __repr__(self) -> str:
        """
        @return the model and the thinking setting, never the key
        """
        return f"DeepSeekClient(model={self.model!r}, thinking={self.thinking})"

    def chat(
        self,
        messages: list[Message],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        seed: int | None = None,
        thinking: bool | None = None,
    ) -> LLMResult:
        """
        Sends one chat call (retrying a blank or invalid reply) and returns the reply.

        @param messages the conversation, oldest first
        @param schema JSON schema the reply must fit, or None for free text
        @param temperature sampling temperature (thinking mode ignores it, so it is not sent then)
        @param max_tokens cap on the answer's tokens, or None for DEEPSEEK_DEFAULT_MAX_TOKENS;
               thinking adds DEEPSEEK_THINKING_TOKENS for the reasoning
        @param seed ignored: the DeepSeek API has no seed parameter
        @param thinking thinking mode for this call, or None for the client's default; after an
               unusable thinking reply the retries run with thinking off (DEEPSEEK_THINKING_FALLBACK)
        @return the last attempt's reply; usage holds CallUsage.to_dict() over every attempt
        @throws LLMError if the server can't be reached, keeps failing, or answers with an error
        """
        thinking = self.thinking if thinking is None else thinking
        validator = schema_model(schema) if schema is not None else None
        usage = CallUsage(thinking=thinking)
        started = time.perf_counter()
        text, model_name = "", self.model
        attempt_thinking = thinking
        payload = self._payload(messages, schema, temperature, max_tokens, attempt_thinking)
        for _ in range(self.max_retries + 1):
            reasoning_before = usage.reasoning_tokens
            data = self._post(payload, usage)
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            text = message.get("content") or ""
            model_name = data.get("model", self.model)
            usage.finish_reason = choice.get("finish_reason")
            usage.finish_reasons.append(usage.finish_reason)
            usage.reasoning_by_attempt.append(usage.reasoning_tokens - reasoning_before)
            usage.reply_thinking = attempt_thinking
            problem = _reply_problem(text, validator, usage.finish_reason)
            usage.valid = problem is None
            if problem is None:
                break
            usage.failures.append(problem)
            if attempt_thinking and DEEPSEEK_THINKING_FALLBACK:
                attempt_thinking = False
                usage.fallback_plain = True
                payload = self._payload(messages, schema, temperature, max_tokens, False)
        with self._lock:
            self.usage.add(usage)
        return LLMResult(text=text, model=model_name, prompt_tokens=usage.prompt_tokens,
                         completion_tokens=usage.completion_tokens,
                         wall_s=time.perf_counter() - started, usage=usage.to_dict())

    def _payload(self, messages: list[Message], schema: dict[str, Any] | None, temperature: float,
                 max_tokens: int | None, thinking: bool) -> dict[str, Any]:
        """
        @param messages the conversation
        @param schema the reply's JSON schema, or None for free text
        @param temperature sampling temperature (sent only without thinking, which ignores it)
        @param max_tokens cap on the answer's tokens, or None for DEEPSEEK_DEFAULT_MAX_TOKENS
        @param thinking whether this attempt thinks (adds DEEPSEEK_THINKING_TOKENS to the cap)
        @return the request body of one attempt
        """
        cap = (max_tokens or DEEPSEEK_DEFAULT_MAX_TOKENS) + (DEEPSEEK_THINKING_TOKENS if thinking else 0)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": with_json_example(messages, schema) if schema is not None else messages,
            "stream": False,
            "max_tokens": cap,
            "thinking": {"type": "enabled" if thinking else "disabled"},
        }
        if thinking and self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if not thinking:
            payload["temperature"] = temperature
        if schema is not None:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post(self, payload: dict[str, Any], usage: CallUsage) -> dict[str, Any]:
        """
        Sends one attempt, retrying rate limits and server errors, and adds its usage.

        @param payload the request body
        @param usage the call's usage, updated with this attempt's tokens and cost
        @return the decoded reply
        @throws LLMError if every HTTP attempt fails or the server answers with a client error
        """
        last_error = ""
        for retry in range(DEEPSEEK_HTTP_RETRIES + 1):
            if retry:
                self._sleep(DEEPSEEK_BACKOFF_S * 2 ** (retry - 1))
            when = self._clock()
            reserved = 0.0
            if self.budget is not None:
                reserved = worst_case_cost(self.model, payload, is_off_peak(when))
                self.budget.reserve(reserved)
            cost_before = usage.cost_usd
            try:
                try:
                    resp = self._http.post("/chat/completions", json=payload)
                except (httpx.TransportError, httpx.TimeoutException) as e:
                    last_error = f"{type(e).__name__}: {e}"
                    continue
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    continue
                if not resp.is_success:
                    try:
                        detail = resp.json().get("error", resp.text)
                    except ValueError:
                        detail = resp.text
                    raise LLMError(f"POST {resp.request.url} -> {resp.status_code}: {detail}")
                data = resp.json()
                _add_usage(usage, data.get("usage") or {}, self.model, is_off_peak(when))
                return data
            finally:
                if self.budget is not None:
                    self.budget.settle(reserved, usage.cost_usd - cost_before)
        raise LLMError(f"DeepSeek kept failing after {DEEPSEEK_HTTP_RETRIES + 1} tries: {last_error}")

    def close(self) -> None:
        """Closes the HTTP connections."""
        self._http.close()


def _add_usage(usage: CallUsage, reported: dict[str, Any], model: str, off_peak: bool) -> None:
    """
    Adds one attempt's reported usage and cost to a call's usage.

    @param usage the call's usage
    @param reported the reply's `usage` object
    @param model the model billed
    @param off_peak whether the attempt ran off-peak
    """
    prompt = int(reported.get("prompt_tokens") or 0)
    completion = int(reported.get("completion_tokens") or 0)
    hit = int(reported.get("prompt_cache_hit_tokens") or 0)
    miss = int(reported.get("prompt_cache_miss_tokens") or max(prompt - hit, 0))
    reasoning = int((reported.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    # Reasoning is billed as output; completion_tokens includes it unless it is smaller.
    output = completion if completion >= reasoning else completion + reasoning
    usage.attempts += 1
    usage.prompt_tokens += prompt
    usage.completion_tokens += output
    usage.reasoning_tokens += reasoning
    usage.cache_hit_tokens += hit
    usage.cache_miss_tokens += miss
    usage.off_peak = usage.off_peak and off_peak
    usage.cost_usd += deepseek_cost(model, cache_miss_tokens=miss, cache_hit_tokens=hit,
                                    output_tokens=output, off_peak=off_peak)


def _reply_problem(text: str, validator: type[BaseModel] | None, finish_reason: str | None) -> str | None:
    """
    @param text a reply's content
    @param validator the schema's model, or None for free text
    @param finish_reason the reply's finish_reason
    @return why the reply is unusable ("blank ...", "not JSON ...", "invalid ...", "cut off ..."),
            or None if it is fine
    """
    if not text.strip():
        return f"blank reply (finish_reason {finish_reason})"
    if validator is None:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        cut = " (cut off by max_tokens)" if finish_reason == "length" else ""
        return f"not JSON{cut}: {e.msg} at character {e.pos}"
    try:
        validator.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(part) for part in first.get("loc", ())) or "reply"
        return f"invalid: {where}: {first['msg']} ({e.error_count()} problem(s))"
    return None


def make_client(
    model: str | None = None, backend: str | None = None, base_url: str | None = None, **kwargs
) -> LLMClient:
    """
    Builds a client, falling back to the QGEN_BACKEND, QGEN_MODEL and QGEN_BASE_URL variables.

    @param model model name or alias; defaults to QGEN_MODEL, then "typhoon"
    @param backend "ollama", "openai" or "deepseek"; defaults to QGEN_BACKEND, then "ollama"
    @param base_url server address; defaults to QGEN_BASE_URL, then the backend's default
    @param kwargs passed on to the client's constructor
    @return a ready client
    @throws ValueError if the backend is unknown
    @throws LLMError for "deepseek" without an API key
    """
    backend = backend or os.environ.get("QGEN_BACKEND", "ollama")
    model = model or os.environ.get("QGEN_MODEL", "typhoon")
    base_url = base_url or os.environ.get("QGEN_BASE_URL")
    if backend == "ollama":
        return OllamaClient(model, base_url or "http://localhost:11434", **kwargs)
    if backend == "openai":
        return OpenAICompatClient(model, base_url or "http://localhost:8000/v1", **kwargs)
    if backend == "deepseek":
        return DeepSeekClient(model, base_url=base_url or DEEPSEEK_BASE_URL, **kwargs)
    raise ValueError(f"unknown backend {backend!r} (expected 'ollama', 'openai' or 'deepseek')")


def _post_remote(http: httpx.Client, path: str, payload: dict[str, Any],
                 binding: remote.Binding) -> tuple[dict[str, Any], float]:
    """
    POSTs to the remote inference server (qgen.remote: bearer token, streaming, retries).

    @param http a client built by binding.client()
    @param path path relative to the client's base URL
    @param payload the JSON body
    @param binding the server the client is bound to
    @return the decoded (or assembled) reply and the wall-clock seconds of the successful try
    @throws LLMError if the server refuses the request or still fails after every try; the
            message never contains the token
    """
    try:
        return remote.post_json(http, path, payload, binding=binding)
    except remote.RemoteError as e:
        raise LLMError(str(e)) from e


def _post(http: httpx.Client, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """
    POSTs JSON and returns the decoded reply with the elapsed time.

    @param http the client to send with
    @param path path relative to the client's base URL
    @param payload the JSON body
    @return the decoded JSON reply and the wall-clock seconds it took
    @throws LLMError if the server can't be reached or answers with a non-2xx status
    """
    start = time.perf_counter()
    try:
        resp = http.post(path, json=payload)
    except httpx.ConnectError as e:
        raise LLMError(f"can't reach {http.base_url} — is the server running? ({e})") from e
    wall_s = time.perf_counter() - start
    if not resp.is_success:
        try:
            detail = resp.json().get("error", resp.text)
        except ValueError:
            detail = resp.text
        raise LLMError(f"POST {resp.request.url} -> {resp.status_code}: {detail}")
    return resp.json(), wall_s
