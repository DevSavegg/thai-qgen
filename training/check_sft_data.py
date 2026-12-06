"""
Validates the fine-tuning files against docs/design/design.md before a GPU is rented, and
compares the training chat template with the one Ollama uses at inference.

    uv run python training/check_sft_data.py --train data/sft/train.jsonl --val data/sft/val.jsonl
    uv run python training/check_sft_data.py --template-only --ollama-model typhoon --live-ollama
    uv run python training/check_sft_data.py --template-only --ollama-model qgen-typhoon-sft \
        --live-ollama --require-template-match           # after `ollama create` of the fine-tune

(jinja2 is in the `training` dependency group, which `uv sync` installs: transformers renders
chat templates with it. The tokenizer download goes to the Hugging Face cache, HF_HOME if set.)

Every line of train/val must be a TRL conversational prompt-completion record:

1. `prompt` is system + user messages, `completion` is exactly one assistant message.
2. The row says its question type, option count and thinking flag (`type`, `n_options`,
   `thinking`). The completion parses as a set of that type and option count, and its items match
   the slots the prompt asks for (same count, same Bloom's level and difficulty, in order; for
   true/false the requested truth too). Slots are read only from the request after the
   `</excerpt>` block, one per line ("1. understand, medium, why", "2. apply, hard, false"), so a
   passage line that happens to name a level and a difficulty is never taken for a slot. A
   single-answer item's `form` is the form its slot asks for, and its stem has that form by
   qgen.forms.classify (build_sft labels every row with it, so the prompt asks for the form its
   completion has).
3. It is what the app serves (train/serve match): each item's keys are in the order Ollama makes
   the model write them (qgen.prompts.field_order(type, "sorted"); FIELD_ORDER for single answer),
   prompt_version is qgen.prompts.PROMPT_VERSION, and the prompt is exactly
   generation_messages(style="short") for its excerpt, title, section and slots. Each item's
   evidence is an exact copy of the excerpt, and each item passes qgen.checks.check_language.
4. It renders with the base model's chat template (transformers, no torch), and the prompt render
   (with the generation prompt) is an exact prefix of the full render, as text and as tokens.
   That prefix is where TRL starts the completion-only loss.
5. No record is longer than --max-length tokens, the length train_lora.py truncates at.

Train and val must not share a passage or a split group (build_sft.py's `split_group`: a source
document joined with its other-language counterpart). The set must also pass build_sft.py's
readiness rules (enough Thai rows in train and val; --allow-not-ready skips them for plumbing
runs). The script prints the token-length distribution and the total token count, which is what
the GPU time estimate in training/runpod/README.md scales with.

The template comparison reads Ollama's template for each --ollama-model (repeatable) through
POST /api/show (or `ollama show --template`), compares system-prompt and thinking-block handling
with the Hugging Face template, and writes training/cards/chat_template.md. --live-ollama adds two short
calls per model: /api/chat with the messages, and /api/generate with raw=true and the prompt
rendered by Hugging Face. If Ollama formats the chat like Hugging Face, both calls see the same
number of prompt tokens and greedy decoding gives the same text. The live result is the one that
counts: Ollama 0.40.15 reports `{{ .Prompt }}` for the Typhoon GGUF yet formats its chat correctly.

The live sample is a real short-style prompt (the first train row's, or a built-in Thai one with
--template-only), with a nonce in front of its system message.

Exit status: 0 if every record passes, the set is ready (or --allow-not-ready), and, with
--require-template-match, every model's live verdict is "match" (a "length-match", the same prompt
length but a different greedy output, is retried once and fails if it repeats); 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from pydantic import ValidationError

from qgen.checks import check_language
from qgen.forms import QuestionForm, classify
from qgen.pipeline import DEFAULT_OLLAMA_URL as PIPELINE_OLLAMA_URL
from qgen.planner import Slot
from qgen.prompts import FIELD_ORDER, PROMPT_VERSION, field_order, generation_messages
from qgen.schema import (
    Bloom,
    Difficulty,
    GeneratedItem,
    GeneratedTrueFalse,
    MCQItem,
    QuestionType,
    as_written,
    check_option_count,
    generated_set_model,
)
from qgen.text import Chunk, estimate_tokens, normalize

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BASE = "typhoon-ai/typhoon2.5-qwen3-4b"
"""Hugging Face repo whose chat template and tokenizer the fine-tune is trained with."""

DEFAULT_MAX_LENGTH = 4096
"""Longest record in tokens; keep equal to train_lora.py --max-length so nothing is truncated."""

DEFAULT_OLLAMA_MODEL = "typhoon"
"""Ollama model (or qgen.llm alias) whose template is compared; "none" skips the comparison."""

DEFAULT_OLLAMA_URL = PIPELINE_OLLAMA_URL
"""Where the Ollama server listens: qgen.pipeline.DEFAULT_OLLAMA_URL (127.0.0.1, QGEN_OLLAMA_URL)."""

OLLAMA_EXE_ENV = "OLLAMA_EXE"
"""Environment variable naming the Ollama binary for the fallback."""

DEFAULT_OLLAMA_EXE = os.environ.get(OLLAMA_EXE_ENV) or shutil.which("ollama")
"""
Ollama binary, used only when the HTTP API can't be reached: OLLAMA_EXE if set, else `ollama` on
PATH, else None (no fallback).
"""

DEFAULT_REPORT = ROOT / "training" / "cards" / "chat_template.md"
"""Where the template comparison is written."""

LIVE_NUM_PREDICT = 16
"""Tokens generated by each --live-ollama call; enough to compare two greedy outputs, cheap on GPU."""

LIVE_NUM_CTX = 8192
"""num_ctx for the live calls; the same as qgen.llm.OllamaClient, so Ollama doesn't reload the model
with a different context size while others are using it."""

LIVE_KEEP_ALIVE = "30m"
"""keep_alive for the live calls; the same as qgen.llm.OllamaClient, so we never unload a model others use."""

LENGTH_BUCKETS = (512, 1024, 2048, 3072, 4096, 6144, 8192)
"""Upper edges of the token-length histogram."""

MAX_PROBLEMS_SHOWN = 20
"""How many failing records are printed in full; the rest are counted."""

PROMPT_ROLES = {"system", "user"}
"""Roles a prompt may hold; it must end with the user message."""

_BLOOMS = "|".join(b.value for b in Bloom)
_DIFFICULTIES = "|".join(d.value for d in Difficulty)
_FORMS = "|".join(form.value for form in QuestionForm)
SHORT_SLOT_RE = re.compile(rf"\d+\. ({_BLOOMS}), ({_DIFFICULTIES})"
                           rf"(?:, (true|false|true or false|{_FORMS}))?")
FULL_SLOT_RE = re.compile(rf"\d+\. bloom: ({_BLOOMS}) \([^\n]*?\), difficulty: ({_DIFFICULTIES})"
                          r"(?:, (a true statement|a false statement|a true or a false statement))?"
                          rf"(?:, form: ({_FORMS}) \(.*\))?")
TRUTH_WORDS = {"true": True, "false": False, "a true statement": True, "a false statement": False}
"""How a true/false request line asks for a true or a false statement."""
EXCERPT_RE = re.compile(r"\A(?P<head>.*?)<excerpt>\n(?P<passage>.*)\n</excerpt>(?P<request>.*)\Z", re.S)
JSON_SLOT_RE = re.compile(
    r'"bloom"\s*:\s*"(\w+)"[^{}]*?"difficulty"\s*:\s*"(\w+)"', flags=re.IGNORECASE
)
THINK_MARKERS = ("<think>", "</think>", "enable_thinking", "reasoning_content")


class ChatRenderer(Protocol):
    """Renders and tokenizes a conversation with one chat template; HFChatRenderer is the real one."""

    name: str
    chat_template: str

    def render(self, messages: list[dict], *, add_generation_prompt: bool) -> str:
        """
        Renders a conversation to text with the chat template.

        @param messages the conversation, oldest first
        @param add_generation_prompt whether to end with the assistant header, as at inference
        @return the rendered text
        """
        ...

    def token_ids(self, messages: list[dict], *, add_generation_prompt: bool) -> list[int]:
        """
        Tokenizes a conversation the way TRL does.

        @param messages the conversation, oldest first
        @param add_generation_prompt whether to end with the assistant header
        @return the token ids
        """
        ...


class HFChatRenderer:
    """
    Renders with a Hugging Face tokenizer's own chat template, exactly as TRL's SFTTrainer does.

    @param base Hugging Face repo id or local directory of the base model
    @param revision repo revision (branch, tag or commit), or None for the default branch
    @throws RuntimeError if jinja2 is missing (transformers needs it to render templates)
    """

    def __init__(self, base: str, *, revision: str | None = None):
        try:
            import jinja2  # noqa: F401  (transformers imports it lazily and fails late)
        except ImportError as e:
            raise RuntimeError(
                "jinja2 is not installed, and transformers needs it to render chat templates. "
                "Install the training group (`uv sync --group training`, part of the default "
                "dev install) and run `uv run python training/check_sft_data.py ...`."
            ) from e
        from transformers import AutoTokenizer

        self.name = base
        self.tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
        self.chat_template = self.tokenizer.chat_template or ""

    def render(
        self, messages: list[dict], *, add_generation_prompt: bool, chat_template: str | None = None
    ) -> str:
        """
        Renders a conversation to text.

        @param messages the conversation, oldest first
        @param add_generation_prompt whether to end with the assistant header, as at inference
        @param chat_template another template to render with instead of the tokenizer's own
        @return the rendered text
        """
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            chat_template=chat_template,
        )

    def count_text_tokens(self, text: str) -> int:
        """
        @param text plain text, no chat template applied
        @return its token count
        """
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def token_ids(self, messages: list[dict], *, add_generation_prompt: bool) -> list[int]:
        """
        Tokenizes a conversation the way TRL does (apply_chat_template with tokenize=True).

        @param messages the conversation, oldest first
        @param add_generation_prompt whether to end with the assistant header
        @return the token ids
        """
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, add_generation_prompt=add_generation_prompt
        )
        return list(encoded["input_ids"])


@dataclass
class RowReport:
    """
    What check_row found in one record.

    @param line_no 1-based line number in the file
    @param errors problems that make the record unusable for training
    @param warnings things worth a look that don't block training
    @param prompt_tokens tokens in the prompt render (with the generation prompt)
    @param total_tokens tokens in the full prompt + completion render
    @param n_items questions in the completion
    @param passage_id the record's passage_id, if any
    @param source the record's source, if any
    @param lang the record's language, if any
    @param split_group the record's split group (split_group, else document_id, else passage_id)
    @param question_type the record's question type, if valid
    @param n_options the record's option count, if valid
    """

    line_no: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    prompt_tokens: int | None = None
    total_tokens: int | None = None
    n_items: int | None = None
    passage_id: str | None = None
    source: str | None = None
    lang: str | None = None
    split_group: str | None = None
    question_type: QuestionType | None = None
    n_options: int | None = None

    @property
    def ok(self) -> bool:
        """
        @return True if the record has no errors
        """
        return not self.errors

    @property
    def completion_tokens(self) -> int | None:
        """
        @return tokens that carry the loss (full render minus the prompt), or None if not rendered
        """
        if self.total_tokens is None or self.prompt_tokens is None:
            return None
        return self.total_tokens - self.prompt_tokens


@dataclass
class FileReport:
    """
    What check_file found in one JSONL file.

    @param path the file checked
    @param rows one report per non-empty line
    """

    path: str
    rows: list[RowReport]

    @property
    def n_failed(self) -> int:
        """
        @return how many records have errors
        """
        return sum(not r.ok for r in self.rows)

    def lengths(self, kind: str) -> list[int]:
        """
        @param kind "total", "prompt" or "completion"
        @return the token lengths of every rendered record
        @throws ValueError if kind is unknown
        """
        if kind not in ("total", "prompt", "completion"):
            raise ValueError(f"unknown length kind {kind!r}")
        values = (getattr(r, f"{kind}_tokens") for r in self.rows)
        return [v for v in values if v is not None]

    @property
    def passage_ids(self) -> set[str]:
        """
        @return the distinct passage_ids in the file
        """
        return {r.passage_id for r in self.rows if r.passage_id}

    @property
    def split_groups(self) -> set[str]:
        """
        @return the distinct split groups in the file
        """
        return {r.split_group for r in self.rows if r.split_group}

    def strata(self) -> Counter:
        """
        @return rows per (source, lang), for the readiness rules
        """
        return Counter((r.source, r.lang) for r in self.rows)

    def types(self) -> Counter:
        """
        @return rows per (question type, option count, lang), for the readiness rules
        """
        return Counter((r.question_type.value, r.n_options, r.lang) for r in self.rows
                       if r.question_type is not None)


def requested_slots(prompt: list[dict]) -> list[tuple[str, str]]:
    """
    Reads which (Bloom's level, difficulty) pairs the prompt asks for, in order.

    Only the request after the last "</excerpt>" is read, so a passage line that names a level and
    a difficulty ("it is easy to understand") is never a slot. A slot is a whole line in the short
    style, "1. understand, medium", or the full style, "1. bloom: apply (hint), difficulty: hard".
    If no line is one, JSON-style slots ({"bloom": "...", "difficulty": "..."}) are read instead.

    @param prompt the prompt messages; only the last user message is read
    @return the requested slots, or an empty list if none can be found
    """
    user_texts = [m.get("content", "") for m in prompt if m.get("role") == "user"]
    if not user_texts:
        return []
    request = user_texts[-1].rsplit("</excerpt>", 1)[-1]
    slots = []
    for line in request.splitlines():
        match = SHORT_SLOT_RE.fullmatch(line.strip()) or FULL_SLOT_RE.fullmatch(line.strip())
        if match:
            slots.append((match.group(1), match.group(2)))
    if slots:
        return slots
    return [(b.lower(), d.lower()) for b, d in JSON_SLOT_RE.findall(request)]


def requested_truths(prompt: list[dict]) -> list[bool | None]:
    """
    Reads whether each slot asks for a true or a false statement (true/false requests).

    @param prompt the prompt messages; only the request after the last "</excerpt>" is read
    @return one entry per slot line: True, False, or None when the line asks for no truth
    """
    user_texts = [m.get("content", "") for m in prompt if m.get("role") == "user"]
    if not user_texts:
        return []
    truths = []
    for line in user_texts[-1].rsplit("</excerpt>", 1)[-1].splitlines():
        match = SHORT_SLOT_RE.fullmatch(line.strip()) or FULL_SLOT_RE.fullmatch(line.strip())
        if match:
            truths.append(TRUTH_WORDS.get(match.group(3) or ""))
    return truths


def requested_forms(prompt: list[dict]) -> list[QuestionForm | None]:
    """
    Reads the question form each slot asks for (single-answer requests).

    @param prompt the prompt messages; only the request after the last "</excerpt>" is read
    @return one entry per slot line: its QuestionForm, or None when the line asks for no form
    """
    user_texts = [m.get("content", "") for m in prompt if m.get("role") == "user"]
    if not user_texts:
        return []
    found = []
    for line in user_texts[-1].rsplit("</excerpt>", 1)[-1].splitlines():
        short = SHORT_SLOT_RE.fullmatch(line.strip())
        full = None if short else FULL_SLOT_RE.fullmatch(line.strip())
        if short:
            word = short.group(3)
            found.append(QuestionForm(word) if word in {f.value for f in QuestionForm} else None)
        elif full:
            found.append(QuestionForm(full.group(4)) if full.group(4) else None)
    return found


def row_type(row: dict) -> tuple[QuestionType, int, bool] | str:
    """
    @param row a decoded training record
    @return its (question type, option count, thinking flag), or why they are missing or invalid
    """
    qtype, n_options, thinking = row.get("type"), row.get("n_options"), row.get("thinking")
    if qtype is None or n_options is None or thinking is None:
        return ("`type`, `n_options` and `thinking` must be on every record "
                "(rebuild with training/build_sft.py)")
    try:
        checked = QuestionType(qtype)
        if checked is QuestionType.TRUE_FALSE:
            if n_options != 2:
                raise ValueError(f"true_false rows have 2 options, got {n_options!r}")
        else:
            check_option_count(checked, n_options)
    except ValueError as e:
        return f"invalid question type or option count: {e}"
    if not isinstance(thinking, bool):
        return f"`thinking` must be true or false, got {thinking!r}"
    return checked, int(n_options), thinking


@dataclass(frozen=True)
class PromptParts:
    """
    What a short-style generation prompt was built from, read back from its user message.

    @param title the "Lesson:" line's title, or None
    @param heading the "Section:" line's heading, or None
    @param passage the excerpt text
    @param lang "th" or "en", from the request line ("in Thai" / "in English")
    """

    title: str | None
    heading: str | None
    passage: str
    lang: str | None


def prompt_parts(prompt: list[dict]) -> PromptParts | None:
    """
    Reads the title, section, excerpt and language back from a generation prompt.

    @param prompt the prompt messages; the last user message is read
    @return the parts, or None if the user message has no <excerpt> block
    """
    user_texts = [m.get("content", "") for m in prompt if m.get("role") == "user"]
    match = EXCERPT_RE.match(user_texts[-1]) if user_texts else None
    if match is None:
        return None
    title = heading = None
    for line in match.group("head").splitlines():
        if line.startswith("Lesson: "):
            title = line.removeprefix("Lesson: ")
        elif line.startswith("Section: "):
            heading = line.removeprefix("Section: ")
    request = match.group("request")
    lang = "th" if " in Thai:" in request else "en" if " in English:" in request else None
    return PromptParts(title, heading, match.group("passage"), lang)


def _message_errors(messages: Any, field_name: str) -> list[str]:
    """
    Checks that a value is a list of {"role", "content"} messages with non-empty string content.

    @param messages the value to check
    @param field_name "prompt" or "completion", for the error text
    @return the problems found, empty if none
    """
    if not isinstance(messages, list) or not messages:
        return [f"`{field_name}` must be a non-empty list of messages"]
    errors = []
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) - {"role", "content"}:
            errors.append(f"`{field_name}[{i}]` must have only `role` and `content`")
            continue
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            errors.append(f"`{field_name}[{i}].content` must be a non-empty string")
    return errors


def check_row(row: Any, renderer: ChatRenderer, max_length: int, line_no: int = 1) -> RowReport:
    """
    Checks one training record against the contract in docs/design/design.md.

    @param row the decoded JSON line
    @param renderer renders and tokenizes with the base model's chat template
    @param max_length longest allowed full render, in tokens
    @param line_no 1-based line number, for the report
    @return what was found; report.ok is True if the record is usable
    """
    report = RowReport(line_no=line_no)
    if not isinstance(row, dict):
        report.errors.append("line is not a JSON object")
        return report
    report.passage_id = row.get("passage_id")
    report.source = row.get("source")
    report.lang = row.get("lang")
    report.split_group = row.get("split_group") or row.get("document_id") or report.passage_id
    for key in ("source", "passage_id", "lang", "split_group"):
        if not isinstance(row.get(key), str) or not row.get(key):
            report.warnings.append(f"`{key}` is missing (needed for the split and the data card)")

    prompt, completion = row.get("prompt"), row.get("completion")
    report.errors += _message_errors(prompt, "prompt") + _message_errors(completion, "completion")
    if report.errors:
        return report
    prompt_roles = [m["role"] for m in prompt]
    if set(prompt_roles) - PROMPT_ROLES or prompt_roles[-1] != "user":
        report.errors.append(f"prompt roles must be system/user and end with user, got {prompt_roles}")
    if "system" in prompt_roles[1:]:
        report.errors.append("a system message may only come first")
    if len(completion) != 1 or completion[0]["role"] != "assistant":
        report.errors.append("completion must be exactly one assistant message")
    if report.errors:
        return report

    shape = row_type(row)
    if isinstance(shape, str):
        report.errors.append(shape)
        return report
    report.question_type, report.n_options, _ = shape
    content = completion[0]["content"]
    _check_items(report, prompt, content)
    _check_served_form(report, row, prompt, content)
    _check_render(report, renderer, prompt, completion, content, max_length)
    return report


def _parse_items(report: RowReport, content: str) -> list[GeneratedItem]:
    """
    @param report the row's report (its type and option count)
    @param content the assistant message text
    @return the completion's items, validated as the row's type and option count
    @throws ValidationError if the completion is not such a set
    """
    model = generated_set_model(report.question_type, report.n_options)
    return list(model.model_validate_json(content).items)


def _check_served_form(report: RowReport, row: dict, prompt: list[dict], content: str) -> None:
    """
    Checks that the record is what the app serves and asks for: field order, prompt text and
    version, exact evidence, item language.

    @param report where errors are added
    @param row the decoded record
    @param prompt the prompt messages
    @param content the assistant message text
    """
    try:
        raw_items = json.loads(content).get("items")
    except (json.JSONDecodeError, AttributeError):
        return  # _check_items already reported it
    if not isinstance(raw_items, list):
        return
    order = list(field_order(report.question_type, "sorted"))
    name = ("FIELD_ORDER" if report.question_type is QuestionType.SINGLE
            else f"the {report.question_type.value} field order")
    for i, raw in enumerate(raw_items, start=1):
        if isinstance(raw, dict) and list(raw) != order:
            report.errors.append(f"item {i} writes its keys as {list(raw)}, not in {name} "
                                 f"{order} (the order Ollama makes the model write)")
    if row.get("prompt_version") != PROMPT_VERSION:
        report.errors.append(f"prompt_version {row.get('prompt_version')!r} is not the app's "
                             f"{PROMPT_VERSION!r}; rebuild with training/build_sft.py")
    parts = prompt_parts(prompt)
    if parts is None:
        report.errors.append("the prompt has no <excerpt> block, so it is not the app's prompt")
        return
    lang = report.lang or parts.lang
    slots = requested_slots(prompt)
    truths = requested_truths(prompt)
    if lang in ("th", "en") and slots:
        chunk = Chunk(report.passage_id or "row", 0, 0, len(parts.passage), parts.passage,
                      parts.heading, estimate_tokens(parts.passage, lang))
        forms_asked = requested_forms(prompt)
        planned = []
        for i, (b, d) in enumerate(slots):
            truth = truths[i] if i < len(truths) else None
            key = None if truth is None else (0 if truth else 1)
            form = forms_asked[i] if i < len(forms_asked) else None
            planned.append(Slot(i, 0, Bloom(b), Difficulty(d), report.question_type,
                                report.n_options, key, form))
        served = generation_messages(chunk, planned, lang, style="short", lesson_title=parts.title)
        if served != prompt:
            report.errors.append("the prompt is not what qgen.prompts.generation_messages "
                                 "(style short) writes for this excerpt, title, type and slots")
    try:
        items = _parse_items(report, content)
    except ValidationError:
        return
    for i, item in enumerate(items, start=1):
        if normalize(item.evidence).strip() not in parts.passage:
            report.errors.append(f"item {i} evidence is not an exact copy of the excerpt")
        if lang in ("th", "en"):
            language = check_language(_as_mcq(item, lang), lang)
            if not language.passed:
                report.errors.append(f"item {i} fails the language check: {language.detail}")


def _as_mcq(item: GeneratedItem, lang: str | None = None) -> MCQItem:
    """
    @param item a completion item of any type
    @param lang the row's language, for a true/false item's options
    @return it as an MCQItem with the keys first, for qgen.checks
    """
    return as_written(item, lang=lang)


def _check_items(report: RowReport, prompt: list[dict], content: str) -> None:
    """
    Parses the completion as a set of the row's type and option count and matches its items to
    the prompt's slots.

    @param report where errors are added
    @param prompt the prompt messages
    @param content the assistant message text
    """
    try:
        items = _parse_items(report, content)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ()))
        model = generated_set_model(report.question_type, report.n_options).__name__
        report.errors.append(
            f"completion is not a valid {model} ({report.question_type.value}, "
            f"{report.n_options} options; {where}: {first['msg']})")
        return
    report.n_items = len(items)
    slots = requested_slots(prompt)
    if not slots:
        report.errors.append("can't find the requested slots (bloom + difficulty) in the prompt")
        return
    if len(slots) != len(items):
        report.errors.append(f"completion has {len(items)} items, prompt asks for {len(slots)}")
        return
    truths = requested_truths(prompt)
    forms_asked = requested_forms(prompt)
    for i, ((bloom, difficulty), item) in enumerate(zip(slots, items), start=1):
        asked = forms_asked[i - 1] if i - 1 < len(forms_asked) else None
        echoed = getattr(item, "form", None)
        if echoed != asked and report.question_type is QuestionType.SINGLE:
            report.errors.append(f"item {i} echoes the form {echoed and echoed.value!r} but slot {i} "
                                 f"asks for {asked and asked.value!r}")
        if asked is not None and classify(item.stem)[1] != asked.value:
            report.errors.append(f"item {i}'s stem asks a {classify(item.stem)[1]} question, but "
                                 f"slot {i} asks for {asked.value} (label the row with "
                                 "qgen.forms.classify)")
        if (item.bloom.value, item.difficulty.value) != (bloom, difficulty):
            report.errors.append(
                f"item {i} is ({item.bloom.value}, {item.difficulty.value}) "
                f"but slot {i} asks for ({bloom}, {difficulty})"
            )
        truth = truths[i - 1] if i - 1 < len(truths) else None
        if isinstance(item, GeneratedTrueFalse) and truth is not None and item.is_true != truth:
            report.errors.append(f"item {i} is {'true' if item.is_true else 'false'} but slot {i} "
                                 f"asks for a {'true' if truth else 'false'} statement")


def _check_render(
    report: RowReport,
    renderer: ChatRenderer,
    prompt: list[dict],
    completion: list[dict],
    content: str,
    max_length: int,
) -> None:
    """
    Renders the record and checks the completion-only loss boundary and the length.

    @param report where errors, warnings and token counts are added
    @param renderer the base model's chat template
    @param prompt the prompt messages
    @param completion the completion messages
    @param content the assistant message text
    @param max_length longest allowed full render, in tokens
    """
    try:
        prompt_text = renderer.render(prompt, add_generation_prompt=True)
        full_text = renderer.render(prompt + completion, add_generation_prompt=False)
        prompt_ids = renderer.token_ids(prompt, add_generation_prompt=True)
        full_ids = renderer.token_ids(prompt + completion, add_generation_prompt=False)
    except Exception as e:  # a template can raise anything (jinja2 errors, TemplateError, ...)
        report.errors.append(f"chat template failed to render: {type(e).__name__}: {e}")
        return
    report.prompt_tokens, report.total_tokens = len(prompt_ids), len(full_ids)

    if not full_text.startswith(prompt_text):
        report.errors.append(
            "prompt render is not a prefix of the full render, so the completion-only loss "
            "boundary is wrong (does the template change the generation prompt?)"
        )
    else:
        after_prompt = full_text[len(prompt_text):]
        at = after_prompt.find(content)
        if at < 0:
            report.errors.append("the template rewrote the completion (its text is not in the render)")
        elif at > 0:
            report.warnings.append(
                f"template inserts {after_prompt[:at]!r} before the completion; the model learns "
                "to write it, so inference must expect it"
            )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        report.errors.append("prompt tokens are not a prefix of the full tokens (tokens merge at the boundary)")
    if len(full_ids) > max_length:
        report.errors.append(
            f"{len(full_ids)} tokens > --max-length {max_length}; truncation would cut the answer"
        )


def iter_jsonl(path: Path) -> Iterable[tuple[int, Any, str | None]]:
    """
    Reads a JSONL file line by line, skipping blank lines.

    @param path the file
    @return (line number, decoded value or None, error text or None) for each non-blank line
    @throws OSError if the file can't be read
    """
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line), None
            except json.JSONDecodeError as e:
                yield line_no, None, f"invalid JSON: {e.msg} at column {e.colno}"


def check_file(path: Path, renderer: ChatRenderer, max_length: int) -> FileReport:
    """
    Checks every record in a JSONL file.

    @param path the train or val file
    @param renderer the base model's chat template
    @param max_length longest allowed full render, in tokens
    @return one RowReport per non-blank line
    @throws OSError if the file can't be read
    """
    rows = []
    for line_no, value, error in iter_jsonl(path):
        if error:
            rows.append(RowReport(line_no=line_no, errors=[error]))
        else:
            rows.append(check_row(value, renderer, max_length, line_no))
    return FileReport(path=str(path), rows=rows)


def split_overlap(train: FileReport, val: FileReport) -> set[str]:
    """
    Finds passages or split groups that appear in both splits (we split by whole documents joined
    with their counterparts, so there must be none).

    @param train the train file report
    @param val the val file report
    @return passage_ids and split groups present in both
    """
    return (train.passage_ids & val.passage_ids) | (train.split_groups & val.split_groups)


def load_build_sft():
    """
    @return training/build_sft.py as a module, for its readiness rules
    """
    if "build_sft" in sys.modules:
        return sys.modules["build_sft"]
    spec = importlib.util.spec_from_file_location("build_sft", ROOT / "training" / "build_sft.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_sft"] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


def length_stats(values: list[int]) -> dict[str, float]:
    """
    Summarizes a list of token lengths with nearest-rank percentiles.

    @param values token lengths
    @return n, total, mean, min, p50, p90, p95, p99 and max; only n and total when empty
    """
    if not values:
        return {"n": 0, "total": 0}
    ordered = sorted(values)

    def percentile(q: float) -> int:
        rank = max(1, -(-len(ordered) * q // 100))  # ceil without floats
        return ordered[int(rank) - 1]

    return {
        "n": len(ordered),
        "total": sum(ordered),
        "mean": round(sum(ordered) / len(ordered), 1),
        "min": ordered[0],
        "p50": percentile(50),
        "p90": percentile(90),
        "p95": percentile(95),
        "p99": percentile(99),
        "max": ordered[-1],
    }


def length_histogram(values: list[int], edges: tuple[int, ...] = LENGTH_BUCKETS) -> dict[str, int]:
    """
    Counts token lengths per bucket.

    @param values token lengths
    @param edges ascending upper bucket edges; longer values go to a final "> last edge" bucket
    @return bucket label -> count, in bucket order
    """
    counts = {f"<={edge}": 0 for edge in edges} | {f">{edges[-1]}": 0}
    for v in values:
        label = next((f"<={edge}" for edge in edges if v <= edge), f">{edges[-1]}")
        counts[label] += 1
    return counts


@dataclass
class OllamaTemplateInfo:
    """
    The prompt template Ollama uses for one model.

    @param model the model name asked about
    @param template the template text (Go template, or Jinja if the GGUF carries one)
    @param template_source what Ollama says the template came from, if it says
    @param parameters the model's default parameters (stop tokens etc.), as Ollama prints them
    @param capabilities what Ollama says the model can do ("completion", "tools", "thinking", ...)
    @param via "api" or "cli"
    """

    model: str
    template: str
    template_source: str | None = None
    parameters: str | None = None
    capabilities: list[str] = field(default_factory=list)
    via: str = "api"


def fetch_ollama_template(
    model: str,
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    ollama_exe: str | None = DEFAULT_OLLAMA_EXE,
    transport: Any = None,
) -> OllamaTemplateInfo:
    """
    Reads a model's template from Ollama: POST /api/show, or `ollama show --template` if the
    server can't be reached. Neither loads the model onto the GPU.

    @param model Ollama model name or qgen.llm alias
    @param base_url where the Ollama server listens
    @param ollama_exe Ollama binary for the fallback, or None for no fallback
    @param transport replacement httpx transport, used by tests
    @return the template and what Ollama reports about it
    @throws RuntimeError if neither the API nor the binary answers
    """
    import httpx

    from qgen.llm import MODEL_ALIASES

    name = MODEL_ALIASES.get(model, model)
    try:
        with httpx.Client(base_url=base_url, timeout=60.0, transport=transport) as http:
            resp = http.post("/api/show", json={"model": name})
            resp.raise_for_status()
            data = resp.json()
        return OllamaTemplateInfo(
            model=name,
            template=data.get("template", ""),
            template_source=data.get("template_source"),
            parameters=data.get("parameters"),
            capabilities=list(data.get("capabilities") or []),
        )
    except httpx.HTTPError as api_error:
        if not ollama_exe:
            raise RuntimeError(f"Ollama API failed for {name}: {api_error}") from api_error
        try:
            done = subprocess.run(
                [ollama_exe, "show", "--template", name],
                capture_output=True, text=True, encoding="utf-8", timeout=60, check=True,
            )
        except (OSError, subprocess.SubprocessError) as cli_error:
            raise RuntimeError(f"Ollama API ({api_error}) and CLI ({cli_error}) both failed") from cli_error
        return OllamaTemplateInfo(model=name, template=done.stdout.rstrip("\n"), via="cli")


def classify_template(template: str) -> str:
    """
    Names the kind of an Ollama template.

    @param template the template text
    @return "jinja" (Ollama renders the GGUF's Hugging Face template), "go-messages" (Go template
            over .Messages), "go-legacy" (Go template over .System/.Prompt/.Response),
            "go-prompt-only" ({{ .Prompt }} alone: the raw user text) or "empty"
    """
    if "{%" in template:
        return "jinja"
    if ".Messages" in template:
        return "go-messages"
    if ".System" in template or ".Response" in template:
        return "go-legacy"
    if ".Prompt" in template:
        return "go-prompt-only"
    return "empty"


@dataclass
class TemplateComparison:
    """
    How the Hugging Face template and Ollama's template compare.

    @param verdict "match", "mismatch" or "unverified" (a Go template we can't render here)
    @param kind classify_template() of Ollama's template
    @param findings one sentence per finding, for the report
    @param hf_render the sample rendered by the Hugging Face template
    @param ollama_render the sample as Ollama renders it, or None if it can't be reproduced here
    """

    verdict: str
    kind: str
    findings: list[str]
    hf_render: str
    ollama_render: str | None


def compare_templates(
    renderer: ChatRenderer, info: OllamaTemplateInfo, sample: list[dict]
) -> TemplateComparison:
    """
    Compares the training template with Ollama's on system-prompt and thinking-block handling.

    @param renderer the Hugging Face template (the one we train with)
    @param info Ollama's template for the model we serve
    @param sample a system + user conversation to render
    @return the verdict, the findings and both renders where possible
    """
    kind = classify_template(info.template)
    hf_render = renderer.render(sample, add_generation_prompt=True)
    findings = _hf_template_findings(renderer.chat_template, sample, hf_render)
    ollama_render = None

    if kind == "jinja":
        same_text = info.template.strip() == renderer.chat_template.strip()
        render_with = getattr(renderer, "render", None)
        try:
            ollama_render = render_with(sample, add_generation_prompt=True, chat_template=info.template)
        except TypeError:  # a renderer without template override (test fakes)
            ollama_render = hf_render if same_text else None
        verdict = "match" if ollama_render == hf_render else "mismatch"
        findings.append(
            "Ollama renders the Jinja template stored in the GGUF "
            + ("and its text is identical to the Hugging Face one." if same_text
               else "but its text differs from the Hugging Face one.")
        )
    elif kind == "go-prompt-only":
        user_texts = [m["content"] for m in sample if m["role"] == "user"]
        ollama_render = user_texts[-1] if user_texts else ""
        verdict = "unverified"
        findings += [
            "Ollama reports the template `{{ .Prompt }}`, its default when the GGUF has no "
            "`tokenizer.chat_template`. Taken literally it would send only the last user message: "
            "no system prompt, no `<|im_start|>`/`<|im_end|>` markers, no assistant header.",
            "Whether this Ollama version really does that, or renders the model family's chat format "
            "itself, only the live check shows: compare the chat call's prompt tokens with the HF render "
            "and with the bare user message.",
        ]
    elif kind in ("go-messages", "go-legacy"):
        verdict = "unverified"
        findings.append(
            f"Ollama uses a Go template ({kind}); this script can't render Go templates, so only "
            "--live-ollama (same prompt tokens, same greedy output) can confirm a match."
        )
        if ".System" not in info.template and kind == "go-messages":
            findings.append("The Go template never reads `.System`; check that system messages render.")
        elif "<|im_start|>system" in info.template:
            findings.append("The Go template renders `.System` as its own `<|im_start|>system` turn.")
        if "<|im_start|>assistant" in info.template:
            findings.append("The Go template ends the prompt with `<|im_start|>assistant`"
                            + (" and adds no think block." if "<think>" not in info.template
                               else "; it also writes `<think>` blocks, check where."))
    else:
        verdict = "mismatch"
        findings.append("Ollama reports an empty template.")

    ollama_thinks = any(m in info.template for m in THINK_MARKERS) or "thinking" in info.capabilities
    findings.append(
        "Thinking on the Ollama side: "
        + ("the template or capabilities handle thinking blocks." if ollama_thinks
           else "no thinking capability and no `<think>` handling in the template.")
    )
    if "{%" not in info.template and not info.parameters:
        findings.append(
            "Ollama sets no stop parameters for this model; generation ends only at the GGUF's EOS "
            "token (for Typhoon `<|im_end|>`, id 151645)."
        )
    return TemplateComparison(verdict, kind, findings, hf_render, ollama_render)


def _hf_template_findings(template: str, sample: list[dict], hf_render: str) -> list[str]:
    """
    Describes how the Hugging Face template treats system prompts and thinking blocks.

    @param template the Hugging Face chat template text
    @param sample the conversation rendered
    @param hf_render its render with the generation prompt
    @return one sentence per finding
    """
    findings = []
    system = next((m["content"] for m in sample if m["role"] == "system"), None)
    if system is not None:
        findings.append(
            "System prompt on the Hugging Face side: rendered as its own turn "
            "(`<|im_start|>system ... <|im_end|>`)." if f"system\n{system}" in hf_render
            else "System prompt on the Hugging Face side: not rendered as its own turn."
        )
    if any(m in template for m in THINK_MARKERS):
        findings.append(
            "Thinking on the Hugging Face side: the template handles `<think>` blocks; check the "
            "check_row warnings for an empty think block inserted before each completion."
        )
    else:
        findings.append(
            "Thinking on the Hugging Face side: the template has no `<think>` handling at all "
            "(a non-thinking instruct template): it neither adds nor strips think blocks, and the "
            "generation prompt is just `<|im_start|>assistant\\n`."
        )
    if "Tools" in template or "tools" in template:
        findings.append("Tools: only rendered when tools are passed; we never pass tools.")
    return findings


@dataclass
class LiveCheck:
    """
    Two short Ollama calls that show whether Ollama formats our messages like Hugging Face does.

    Ollama reports the full prompt length in prompt_eval_count even when part of the prompt is
    cached (we measured it: a repeated prompt still reports its full length).

    @param hf_prompt_tokens tokens in the Hugging Face prompt render (system + user + assistant header)
    @param hf_user_only_tokens tokens in the bare last user message: what `{{ .Prompt }}` would send
    @param chat_prompt_tokens prompt_eval_count of /api/chat with the messages
    @param raw_prompt_tokens prompt_eval_count of /api/generate with raw=true and the HF render
    @param chat_output greedy output of /api/chat
    @param raw_output greedy output of the raw call
    """

    hf_prompt_tokens: int
    hf_user_only_tokens: int | None
    chat_prompt_tokens: int | None
    raw_prompt_tokens: int | None
    chat_output: str
    raw_output: str

    @property
    def verdict(self) -> str:
        """
        Greedy outputs can differ by GPU nondeterminism when other requests share the batch, so equal
        lengths with different outputs are reported separately rather than as a mismatch.

        @return "match" (same prompt length as the HF render and the same greedy output),
                "length-match" (same length, different output) or "mismatch" (different length)
        """
        if self.chat_prompt_tokens != self.hf_prompt_tokens:
            return "mismatch"
        return "match" if self.chat_output == self.raw_output else "length-match"


def live_render_check(
    model: str,
    sample: list[dict],
    renderer: ChatRenderer,
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    num_predict: int = LIVE_NUM_PREDICT,
    transport: Any = None,
) -> LiveCheck:
    """
    Sends the sample through Ollama's chat template and, separately, pre-rendered by Hugging Face.

    @param model Ollama model name or qgen.llm alias
    @param sample the conversation; give it a unique nonce so no cached prefix skews the counts
    @param renderer the Hugging Face template
    @param base_url where the Ollama server listens
    @param num_predict tokens to generate per call
    @param transport replacement httpx transport, used by tests
    @return token counts and outputs of both calls
    @throws RuntimeError if Ollama answers with an error
    """
    import httpx

    from qgen.llm import MODEL_ALIASES

    name = MODEL_ALIASES.get(model, model)
    options = {"temperature": 0, "seed": 0, "num_predict": num_predict, "num_ctx": LIVE_NUM_CTX}
    hf_text = renderer.render(sample, add_generation_prompt=True)
    with httpx.Client(base_url=base_url, timeout=600.0, transport=transport) as http:
        chat = http.post("/api/chat", json={
            "model": name, "messages": sample, "stream": False, "options": options,
            "keep_alive": LIVE_KEEP_ALIVE,
        })
        raw = http.post("/api/generate", json={
            "model": name, "prompt": hf_text, "raw": True, "stream": False, "options": options,
            "keep_alive": LIVE_KEEP_ALIVE,
        })
    for resp in (chat, raw):
        if not resp.is_success:
            raise RuntimeError(f"Ollama {resp.request.url.path} -> {resp.status_code}: {resp.text[:300]}")
    chat_data, raw_data = chat.json(), raw.json()
    user_texts = [m["content"] for m in sample if m["role"] == "user"]
    count_text = getattr(renderer, "count_text_tokens", None)
    return LiveCheck(
        hf_prompt_tokens=len(renderer.token_ids(sample, add_generation_prompt=True)),
        hf_user_only_tokens=count_text(user_texts[-1]) if count_text and user_texts else None,
        chat_prompt_tokens=chat_data.get("prompt_eval_count"),
        raw_prompt_tokens=raw_data.get("prompt_eval_count"),
        chat_output=chat_data.get("message", {}).get("content", ""),
        raw_output=raw_data.get("response", ""),
    )


SAMPLE_PASSAGE = (
    "การสังเคราะห์ด้วยแสงเกิดขึ้นในคลอโรพลาสต์ของเซลล์พืช คลอโรฟิลล์ดูดกลืนแสงสีแดงและสีน้ำเงิน "
    "แล้วใช้พลังงานนั้นเปลี่ยนน้ำและคาร์บอนไดออกไซด์เป็นน้ำตาลกลูโคส โดยปล่อยแก๊สออกซิเจนออกมา"
)
"""Excerpt of the built-in live sample, used when no train row is given (--template-only)."""


def sample_conversation(nonce: str | None = None, prompt: list[dict] | None = None) -> list[dict]:
    """
    Builds the system + user conversation used for the template comparison: a real short-style
    generation prompt, so the check covers the excerpt block and the slot lines.

    @param nonce text that makes the prompt unique, so Ollama's prompt cache can't shorten counts
    @param prompt a training row's prompt messages, or None for a built-in Thai prompt
    @return the messages, with the nonce in front of the system message
    """
    nonce = nonce or secrets.token_hex(4)
    if prompt is None:
        chunk = Chunk("sample", 0, 0, len(SAMPLE_PASSAGE), SAMPLE_PASSAGE, None,
                      estimate_tokens(SAMPLE_PASSAGE, "th"))
        slots = [Slot(0, 0, Bloom.REMEMBER, Difficulty.EASY),
                 Slot(1, 0, Bloom.UNDERSTAND, Difficulty.MEDIUM)]
        prompt = generation_messages(chunk, slots, "th", style="short",
                                     lesson_title="การสังเคราะห์ด้วยแสง")
    messages = [dict(m) for m in prompt]
    messages[0]["content"] = f"[{nonce}] {messages[0]['content']}"
    return messages


def first_prompt(path: Path | None) -> list[dict] | None:
    """
    @param path a training file, or None
    @return the prompt of its first valid row, or None if there is none
    """
    if path is None or not path.is_file():
        return None
    for _, value, error in iter_jsonl(path):
        if error is None and isinstance(value, dict) and isinstance(value.get("prompt"), list):
            return value["prompt"]
    return None


@dataclass
class ModelCheck:
    """
    Everything we learned about one Ollama model's template.

    @param info Ollama's template and metadata
    @param comparison compare_templates() result
    @param live live_render_check() result, or None if not run
    @param live_error why the live check failed, if it did
    """

    info: OllamaTemplateInfo
    comparison: TemplateComparison
    live: LiveCheck | None = None
    live_error: str | None = None

    @property
    def verdict(self) -> str:
        """
        @return the live verdict when there is one (it is the stronger evidence), else the offline one
        """
        return self.live.verdict if self.live is not None else self.comparison.verdict


def write_template_report(path: Path, *, base: str, renderer: ChatRenderer, checks: list[ModelCheck]) -> None:
    """
    Writes the template comparison for one or more Ollama models as Markdown.

    @param path where to write (parent directories are created)
    @param base the Hugging Face base model
    @param renderer the Hugging Face template
    @param checks one entry per Ollama model compared
    @throws OSError if the file can't be written
    """
    template_sha = hashlib.sha256(renderer.chat_template.encode("utf-8")).hexdigest()[:16]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Chat template: training (Hugging Face) vs inference (Ollama)",
        "",
        f"Generated by `training/check_sft_data.py` on {now}. Re-run it after every `ollama create`.",
        f"Training template: `{base}` tokenizer, sha256 `{template_sha}…`.",
        "",
        "| Ollama model | Template kind | Offline verdict | Live verdict |",
        "|---|---|---|---|",
    ]
    for check in checks:
        live = check.live.verdict if check.live else ("failed" if check.live_error else "not run")
        lines.append(f"| `{check.info.model}` | `{check.comparison.kind}` | {check.comparison.verdict} | **{live}** |")
    hf_render = checks[0].comparison.hf_render if checks else ""
    lines += [
        "",
        "Hugging Face render of the sample conversation (what we train on, with the generation prompt):",
        "",
        "```text",
        hf_render,
        "```",
    ]
    for check in checks:
        lines += _model_section(check)
    lines += [
        "",
        "<details><summary>Hugging Face chat_template</summary>",
        "",
        "```jinja",
        renderer.chat_template,
        "```",
        "</details>",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _conclusion(check: ModelCheck) -> str:
    """
    @param check one model's results
    @return one sentence saying whether the model gets the prompt it was (or will be) trained on
    """
    live = check.live
    if live is None:
        return {"match": "the templates are identical; run --live-ollama to confirm on the server.",
                "mismatch": "the templates differ: the model does not get the training prompt."}.get(
            check.comparison.verdict, "not decided offline; run --live-ollama.")
    if live.verdict == "mismatch":
        sent = ("only the bare user message" if live.chat_prompt_tokens == live.hf_user_only_tokens
                else f"{live.chat_prompt_tokens} tokens")
        return (f"Ollama does NOT send the training prompt: it sent {sent} where the Hugging Face "
                f"render has {live.hf_prompt_tokens}.")
    exact = "and the same greedy output" if live.verdict == "match" else "but a different greedy output"
    note = (" This despite the reported `{{ .Prompt }}` template: this Ollama version formats the chat "
            "itself, system prompt included." if check.comparison.kind == "go-prompt-only" else "")
    return (f"Ollama sends the training prompt: {live.chat_prompt_tokens} prompt tokens, as in the "
            f"Hugging Face render, {exact}.{note}")


def _model_section(check: ModelCheck) -> list[str]:
    """
    @param check one model's results
    @return the report lines for that model
    """
    info, comparison, live = check.info, check.comparison, check.live
    lines = [
        "",
        f"## `{info.model}`",
        "",
        f"**Conclusion:** {_conclusion(check)}",
        "",
        f"Template kind `{comparison.kind}`, template_source `{info.template_source}`, "
        f"capabilities: {', '.join(info.capabilities) or 'not reported'}.",
        "",
    ] + [f"- {f}" for f in comparison.findings]
    render_title = {
        "go-prompt-only": "What the reported template would send, taken literally (the live check shows "
                          "what Ollama actually sends):",
        "jinja": "Ollama's Jinja template rendered here with the Hugging Face engine:",
    }.get(comparison.kind, "Ollama's render of the same conversation:")
    lines += [
        "",
        render_title,
        "",
        "```text",
        comparison.ollama_render if comparison.ollama_render is not None
        else "(Go template: not reproducible offline; see the live check)",
        "```",
    ]
    if check.live_error:
        lines += ["", f"Live check failed: {check.live_error}"]
    elif live is not None:
        lines += [
            "",
            "| Live check | prompt tokens | greedy output (16 tokens) |",
            "|---|---|---|",
            f"| Hugging Face render (tokenizer) | {live.hf_prompt_tokens} | |",
            f"| Bare last user message (what `{{{{ .Prompt }}}}` would send) | {live.hf_user_only_tokens} | |",
            f"| `/api/chat` (Ollama's template) | {live.chat_prompt_tokens} | `{live.chat_output!r}` |",
            f"| `/api/generate` raw (HF render) | {live.raw_prompt_tokens} | `{live.raw_output!r}` |",
            "",
            "If Ollama formats the messages like Hugging Face, the chat call sees as many prompt tokens "
            "as the Hugging Face render and both greedy outputs are identical (temperature 0, same "
            "seed). The raw call's count also shows that llama.cpp tokenizes the HF render like the HF "
            "tokenizer. Outputs can differ by GPU nondeterminism when other requests share the batch "
            "(verdict `length-match`); the token counts are the firmer evidence.",
        ]
    lines += [
        "",
        f"<details><summary>Ollama template of {info.model}</summary>",
        "",
        "```text",
        info.template,
        "```",
        "</details>",
    ]
    return lines


def print_file_summary(report: FileReport, max_length: int) -> None:
    """
    Prints one file's problems, length distribution and histogram.

    @param report the file report
    @param max_length the length limit, shown for reference
    """
    rows = report.rows
    print(f"\n== {report.path}: {len(rows)} records, {report.n_failed} failed")
    shown = 0
    for row in rows:
        if row.errors and shown < MAX_PROBLEMS_SHOWN:
            print(f"  line {row.line_no}: " + "; ".join(row.errors))
            shown += 1
    if report.n_failed > shown:
        print(f"  ... and {report.n_failed - shown} more failing records")
    warnings = Counter(w for r in rows for w in r.warnings)
    for text, count in warnings.most_common(5):
        print(f"  warning x{count}: {text}")
    for kind in ("total", "prompt", "completion"):
        print(f"  {kind:>10} tokens: {length_stats(report.lengths(kind))}")
    print(f"  histogram (total, limit {max_length}): {length_histogram(report.lengths('total'))}")
    sources = Counter(r.source for r in rows)
    print(f"  sources: {dict(sources)}; items: {sum(r.n_items or 0 for r in rows)}")


def make_renderer(base: str, revision: str | None) -> ChatRenderer:
    """
    Builds the real renderer; tests replace this function with a fake.

    The tokenizer download goes to the Hugging Face cache (HF_HOME if set).

    @param base Hugging Face repo id or local directory
    @param revision repo revision or None
    @return the renderer
    @throws RuntimeError if jinja2 is missing
    """
    return HFChatRenderer(base, revision=revision)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", type=Path, help="train JSONL (e.g. data/sft/train.jsonl)")
    parser.add_argument("--val", type=Path, help="val JSONL (e.g. data/sft/val.jsonl)")
    parser.add_argument("--base", default=DEFAULT_BASE, help="HF repo or directory with the chat template")
    parser.add_argument("--revision", default=None, help="HF revision of --base")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--ollama-model", action="append",
                        help=f'Ollama model or alias (repeatable; default {DEFAULT_OLLAMA_MODEL}); "none" skips')
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--ollama-exe", default=DEFAULT_OLLAMA_EXE)
    parser.add_argument("--live-ollama", action="store_true", help="2 short Ollama calls (loads the model)")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="template comparison output")
    parser.add_argument("--no-report", action="store_true", help="don't write the template report")
    parser.add_argument("--template-only", action="store_true", help="skip the data files")
    parser.add_argument("--require-template-match", action="store_true",
                        help='exit 1 unless every live verdict is "match"')
    parser.add_argument("--allow-not-ready", action="store_true",
                        help="don't fail on build_sft.py's readiness rules (plumbing runs)")
    parser.add_argument("--stats-out", type=Path, help="write the length statistics as JSON here")
    args = parser.parse_args(argv)
    if not args.template_only and not (args.train or args.val):
        parser.error("give --train and/or --val, or --template-only")
    return args


def run_model_check(model: str, renderer: ChatRenderer, args: argparse.Namespace) -> ModelCheck | None:
    """
    Compares one Ollama model's template with the training template and prints the findings.

    The sample is the first train row's prompt when --train is given. A live "length-match" (same
    prompt length, different greedy output) is retried once with a new nonce when
    --require-template-match asks for a firm "match".

    @param model Ollama model name or qgen.llm alias
    @param renderer the Hugging Face template
    @param args parsed arguments (Ollama address, --live-ollama, --train)
    @return the results, or None if Ollama couldn't be asked
    """
    try:
        info = fetch_ollama_template(model, base_url=args.ollama_url, ollama_exe=args.ollama_exe)
    except RuntimeError as e:
        print(f"\ntemplate comparison for {model} skipped: {e}")
        return None
    row_prompt = first_prompt(args.train)
    sample = sample_conversation(prompt=row_prompt)
    check = ModelCheck(info=info, comparison=compare_templates(renderer, info, sample))
    if args.live_ollama:
        try:
            check.live = live_render_check(model, sample, renderer, base_url=args.ollama_url)
            if check.live.verdict == "length-match" and args.require_template_match:
                retry = sample_conversation(prompt=row_prompt)
                check.live = live_render_check(model, retry, renderer, base_url=args.ollama_url)
        except Exception as e:  # report any server or network failure; the offline verdict still stands
            check.live_error = f"{type(e).__name__}: {e}"
    print(f"\nchat template vs Ollama ({info.model}): {check.comparison.verdict} [{check.comparison.kind}]")
    for finding in check.comparison.findings:
        print(f"  - {finding}")
    if check.live is not None:
        print(f"  live: {check.live.verdict} (prompt tokens HF {check.live.hf_prompt_tokens}, "
              f"chat {check.live.chat_prompt_tokens}, raw {check.live.raw_prompt_tokens})")
    if check.live_error:
        print(f"  live check failed: {check.live_error}")
    return check


def main(argv: list[str] | None = None, *, renderer_factory: Callable[..., ChatRenderer] | None = None) -> int:
    """
    Runs the data checks and the template comparison.

    @param argv command-line arguments, or None for sys.argv
    @param renderer_factory replacement for make_renderer, used by tests
    @return the exit status: 0 if everything required passed, 1 otherwise
    """
    args = parse_args(argv)
    renderer = (renderer_factory or make_renderer)(args.base, args.revision)
    failed = False
    stats: dict[str, Any] = {"base": args.base, "max_length": args.max_length}

    reports = {}
    if not args.template_only:
        for split, path in (("train", args.train), ("val", args.val)):
            if path is None:
                continue
            reports[split] = check_file(path, renderer, args.max_length)
            print_file_summary(reports[split], args.max_length)
            failed |= reports[split].n_failed > 0
            stats[split] = {kind: length_stats(reports[split].lengths(kind))
                            for kind in ("total", "prompt", "completion")}
        if "train" in reports and "val" in reports:
            overlap = split_overlap(reports["train"], reports["val"])
            print(f"\npassages or split groups in both train and val: {len(overlap)}"
                  + (f" (e.g. {sorted(overlap)[:5]})" if overlap else ""))
            failed |= bool(overlap)
        if "train" in reports:
            empty = Counter()
            problems = load_build_sft().readiness_problems(
                reports["train"].strata(), reports["val"].strata() if "val" in reports else empty,
                reports["train"].types())
            stats["ready_to_train"] = not problems
            stats["not_ready_reasons"] = problems
            for problem in problems:
                print(f"NOT READY: {problem}")
            failed |= bool(problems) and not args.allow_not_ready
        total = sum(sum(r.lengths("total")) for r in reports.values())
        print(f"\ntokens per epoch (all files): {total:,}")
        stats["tokens_per_epoch_all_files"] = total

    models = [m for m in (args.ollama_model or [DEFAULT_OLLAMA_MODEL]) if m.lower() != "none"]
    checks = []
    for model in models:
        check = run_model_check(model, renderer, args)
        if check is None:
            failed |= args.require_template_match
            continue
        checks.append(check)
        failed |= args.require_template_match and check.verdict != "match"
        stats.setdefault("templates", {})[check.info.model] = {
            "offline": check.comparison.verdict, "live": check.live.verdict if check.live else None,
        }
    if checks and not args.no_report:
        write_template_report(args.report, base=args.base, renderer=renderer, checks=checks)
        print(f"\nwrote {args.report}")

    if args.stats_out:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\nFAILED" if failed else "\nOK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
