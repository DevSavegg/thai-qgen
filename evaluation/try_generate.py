"""
Live check of the generation stage: planner -> prompts -> generate, on real lessons and a real model.

    uv run python evaluation/try_generate.py --label r1
    uv run python evaluation/try_generate.py --label r2 --model qwen --th-chunks 2,3
    uv run python evaluation/try_generate.py --label dna --topic dna --th-chunks 1,3 --en-chunks 0,2

By default it runs two chunks of th-photosynthesis and two of en-photosynthesis (data/test/lessons;
--topic picks another pair) through Typhoon with the "full" prompt, three items per chunk, then one
Thai chunk with the "short" prompt. For every call it prints the token counts and Ollama's timings;
for every item, cheap code-level quality signals (not the real checks in backend/qgen/checks.py):

- verbatim: the evidence occurs in the chunk exactly (whitespace collapsed); near_verbatim:
  rapidfuzz partial_ratio of at least 95 (a changed capital or one wrong character still passes).
- key/distractor length: visible length of the key over the mean of the distractors, and whether
  the key is the longest option (no cue: about 1 time in 4).
- labels: the item's Bloom's level and difficulty equal the slot's.
- language: detect_language() of the stem and options equals the lesson's.

Everything (messages, raw replies, items, metrics) is written to runs/try_generate/<label>.json.
Set PYTHONIOENCODING=utf-8 on Windows to print Thai.

The defaults are dev lessons (DEV_LESSON_IDS): prompt revisions r1-r4 were measured on them, so a
scorecard on the 40 test lessons must also be reported without them. Tune future prompt changes on
Wikipedia passages (data/sft/passages) instead. The model runs at qgen.pipeline's address and
GENERATOR_NUM_CTX, so these calls never make Ollama reload a generator the pipeline loaded.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time

from rapidfuzz import fuzz
from pathlib import Path

from qgen.generate import GenerationCall, generate
from qgen.llm import OllamaClient
from qgen.pipeline import DEFAULT_OLLAMA_URL, GENERATOR_NUM_CTX
from qgen.planner import plan_slots
from qgen.prompts import PROMPT_VERSION
from qgen.schema import GeneratedMCQ
from qgen.text import Chunk, chunk_lesson, detect_language, normalize, visible_length

REPO = Path(__file__).resolve().parents[1]
"""The repository root."""
LESSONS = REPO / "data" / "test" / "lessons"
"""The frozen test lessons."""
OUT_DIR = REPO / "runs" / "try_generate"
"""Where each run's JSON goes."""
TOKENIZER_REPO = "typhoon-ai/typhoon2.5-qwen3-4b"
"""Tokenizer used to count whole prompts (Ollama's counts leave out cached tokens)."""

DEV_LESSON_IDS = ("th-photosynthesis", "en-photosynthesis", "th-cell", "en-cell")
"""
Test lessons we tuned on, so they are dev lessons, not held out: prompt revisions r1-r4 were
measured on the photosynthesis pair and checked on the cell pair (this script), and
evaluation/try_checks.py set the duplicate thresholds on th-photosynthesis#2 and
en-photosynthesis#1. The generation scorecard reports the 40 test lessons with and without them.
(qgen.ground.EVIDENCE_MIN_SCORE was calibrated on synthetic edits of all 40 lessons' sentences, not
on generated items.)
"""

BANNED_OPTION = re.compile(
    r"all of the above|none of the above|both .+ and|ถูกทุกข้อ|ไม่มีข้อใดถูก|ผิดทุกข้อ|ถูกทั้ง",
    re.IGNORECASE,
)


def load_lesson(lesson_id: str) -> tuple[str, str, str]:
    """
    Loads a frozen test lesson.

    @param lesson_id e.g. "th-photosynthesis"
    @return the normalized text, the language and the title
    @throws FileNotFoundError if there is no such lesson
    """
    data = json.loads((LESSONS / f"{lesson_id}.json").read_text(encoding="utf-8"))
    return normalize(data["text"]), data["lang"], data["title"]


def load_tokenizer():
    """
    Loads the generator's tokenizer from the local Hugging Face cache, to count whole prompts.

    Ollama's prompt_eval_count leaves out tokens it reused from the prompt cache, so it can't tell
    how long a prompt really is.

    @return a transformers tokenizer, or None if it isn't in the cache
    """
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(TOKENIZER_REPO, local_files_only=True)
    except Exception as e:  # noqa: BLE001 - the count is optional; report and carry on
        print(f"(no tokenizer, prompt sizes unavailable: {type(e).__name__})")
        return None


def count_prompt_tokens(tokenizer, messages: list[dict]) -> int | None:
    """
    Counts the tokens of a chat prompt as the model sees it, generation prompt included.

    The prompt is rendered in ChatML (the Qwen3 / Typhoon 2.5 format) by hand, because
    apply_chat_template needs jinja2, which the project doesn't install.

    @param tokenizer a transformers tokenizer, or None
    @param messages the chat messages
    @return the token count, or None without a tokenizer
    """
    if tokenizer is None:
        return None
    rendered = "".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
    ) + "<|im_start|>assistant\n"
    return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def collapse(text: str) -> str:
    """
    @param text any text
    @return the text with whitespace runs collapsed to one space
    """
    return " ".join(text.split())


def item_signals(item: GeneratedMCQ, slot, chunk: Chunk, lang: str) -> dict:
    """
    Computes cheap code-level quality signals for one item.

    @param item the validated item
    @param slot the slot it was generated for
    @param chunk the chunk it was generated from
    @param lang the lesson's language
    @return a dict of signals (see the module docstring)
    """
    key_len = visible_length(item.correct_answer)
    distractor_lens = [visible_length(d) for d in item.distractors]
    options = [item.correct_answer, *item.distractors]
    return {
        "verbatim": collapse(item.evidence) in collapse(chunk.text),
        "near_verbatim": fuzz.partial_ratio(collapse(item.evidence), collapse(chunk.text)) >= 95,
        "evidence_chars": len(item.evidence),
        "key_len": key_len,
        "distractor_lens": distractor_lens,
        "key_over_mean": round(key_len / statistics.mean(distractor_lens), 2),
        "key_longest": key_len > max(distractor_lens),
        "key_shortest": key_len < min(distractor_lens),
        "labels_followed": item.bloom == slot.bloom and item.difficulty == slot.difficulty,
        "language_ok": detect_language(" ".join([item.stem, *options])) == lang,
        "banned_option": any(BANNED_OPTION.search(o) for o in options),
    }


def run_case(client, tokenizer, lesson_id: str, chunk_positions: list[int], style: str,
             n_per_chunk: int, seed: int, temperature: float) -> dict:
    """
    Generates n_per_chunk items for each chosen chunk of one lesson and measures the calls.

    @param client the generator client
    @param tokenizer tokenizer for whole-prompt counts, or None
    @param lesson_id the test lesson
    @param chunk_positions which chunks of the lesson to use
    @param style "full" or "short"
    @param n_per_chunk items per chunk
    @param seed planner and sampling seed
    @param temperature sampling temperature
    @return the case record: calls, items with signals, timings
    """
    text, lang, title = load_lesson(lesson_id)
    chunks = chunk_lesson(text, lesson_id, lang)
    chosen = [chunks[i] for i in chunk_positions]
    slots = plan_slots(chosen, n_per_chunk * len(chosen), max_per_chunk=n_per_chunk, seed=seed)
    print(f"\n=== {lesson_id} | style {style} | chunks {chunk_positions} | {len(slots)} items ===")

    started = time.perf_counter()
    calls = generate(
        client, chosen, slots, lang, style=style, temperature=temperature, seed=seed,
        lesson_title=title,
        on_progress=lambda done, total: print(f"  progress {done}/{total}", flush=True),
    )
    wall_s = time.perf_counter() - started
    return {
        "lesson_id": lesson_id,
        "lang": lang,
        "style": style,
        "chunk_positions": chunk_positions,
        "wall_s": round(wall_s, 2),
        "calls": [describe_call(call, chosen, lang, tokenizer) for call in calls],
    }


def describe_call(call: GenerationCall, chosen: list[Chunk], lang: str, tokenizer) -> dict:
    """
    Turns one call into a JSON-ready record with timings and per-item signals.

    @param call the generation call
    @param chosen the chunk list the call's chunk_index refers to
    @param lang the lesson's language
    @param tokenizer tokenizer for the whole-prompt count, or None
    @return the record
    """
    chunk = chosen[call.chunk_index]
    result = call.result
    record = {
        "chunk_id": chunk.id,
        "chunk_tokens_est": chunk.n_tokens,
        "error": call.error,
        "prompt_tokens_total": count_prompt_tokens(tokenizer, call.messages),
        "prompt_tokens_evaluated": result.prompt_tokens if result else None,
        "completion_tokens": result.completion_tokens if result else None,
        "timings": result.timings if result else {},
        "wall_s": round(result.wall_s, 2) if result else None,
        "tokens_per_s": round(result.tokens_per_s, 1) if result and result.tokens_per_s else None,
        "messages": call.messages,
        "raw": result.text if result else None,
        "items": [],
    }
    for slot, item, item_error in zip(call.slots, call.items, call.item_errors, strict=True):
        entry = {"slot": {"bloom": slot.bloom.value, "difficulty": slot.difficulty.value},
                 "error": item_error}
        if item is not None:
            entry["item"] = item.model_dump(mode="json")
            entry["signals"] = item_signals(item, slot, chunk, lang)
        record["items"].append(entry)
    return record


def summarize(case: dict) -> dict:
    """
    Aggregates one case's calls and items.

    @param case a record from run_case
    @return pass rates, length-cue rates and timing totals
    """
    entries = [e for call in case["calls"] for e in call["items"]]
    signals = [e["signals"] for e in entries if "signals" in e]
    calls = case["calls"]

    def rate(key: str) -> str:
        return f"{sum(s[key] for s in signals)}/{len(signals)}" if signals else "0/0"

    return {
        "case": f"{case['lesson_id']} {case['style']}",
        "schema_pass": f"{len(signals)}/{len(entries)}",
        "verbatim": rate("verbatim"),
        "near_verbatim": rate("near_verbatim"),
        "key_longest": rate("key_longest"),
        "key_shortest": rate("key_shortest"),
        "key_over_mean": round(statistics.mean(s["key_over_mean"] for s in signals), 2)
        if signals else None,
        "labels_followed": rate("labels_followed"),
        "language_ok": rate("language_ok"),
        "banned": rate("banned_option"),
        "prompt_tokens_total": [c["prompt_tokens_total"] for c in calls],
        "prompt_tokens_evaluated": [c["prompt_tokens_evaluated"] for c in calls],
        "prompt_s": [round(c["timings"].get("prompt_s", 0), 2) for c in calls],
        "generate_s": [round(c["timings"].get("generate_s", 0), 2) for c in calls],
        "load_s": [round(c["timings"].get("load_s", 0), 2) for c in calls],
        "completion_tokens": [c["completion_tokens"] for c in calls],
        "tokens_per_s": [c["tokens_per_s"] for c in calls],
    }


def print_items(case: dict) -> None:
    """
    Prints every item of a case in full, with its signals.

    @param case a record from run_case
    """
    for call in case["calls"]:
        print(f"\n--- {call['chunk_id']} ({case['style']}) error={call['error']}")
        for number, entry in enumerate(call["items"], 1):
            slot = entry["slot"]
            if "item" not in entry:
                print(f"{number}. [asked {slot['bloom']}/{slot['difficulty']}] INVALID: {entry['error']}")
                continue
            item, s = entry["item"], entry["signals"]
            print(f"{number}. [asked {slot['bloom']}/{slot['difficulty']}, "
                  f"got {item['bloom']}/{item['difficulty']}] {item['stem']}")
            print(f"   KEY  {item['correct_answer']}")
            for distractor in item["distractors"]:
                print(f"   -    {distractor}")
            print(f"   evidence: {item['evidence']}")
            print(f"   rationale: {item['rationale']}")
            print(f"   signals: verbatim={s['verbatim']}/{s['near_verbatim']} key/mean={s['key_over_mean']} "
                  f"lens={s['key_len']}|{s['distractor_lens']} lang_ok={s['language_ok']} "
                  f"banned={s['banned_option']}")


def parse_positions(text: str) -> list[int]:
    """
    @param text comma-separated chunk positions, e.g. "1,5"
    @return the positions as ints
    """
    return [int(part) for part in text.split(",") if part.strip()]


def main() -> int:
    """
    Runs the live check and writes runs/try_generate/<label>.json.

    @return the process exit code: 0, or 1 if every call failed
    """
    ap = argparse.ArgumentParser(description="Live check of planner + prompts + generate.")
    ap.add_argument("--label", default="run", help="name of the output file under runs/try_generate")
    ap.add_argument("--model", default="typhoon", help="alias or Ollama model name")
    ap.add_argument("--topic", default="photosynthesis",
                    help="test lesson pair to use: th-<topic> and en-<topic>")
    ap.add_argument("--th-chunks", default="1,5", help="Thai lesson chunk positions")
    ap.add_argument("--en-chunks", default="0,1", help="English lesson chunk positions")
    ap.add_argument("--short-chunk", type=int, default=1, help="Thai chunk for the short style")
    ap.add_argument("--items", type=int, default=3, help="items per chunk")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--skip-short", action="store_true")
    ap.add_argument("--num-ctx", type=int, default=GENERATOR_NUM_CTX,
                    help="context window; the pipeline's GENERATOR_NUM_CTX by default, since "
                         "another value makes Ollama reload the model")
    ap.add_argument("--base-url", default=DEFAULT_OLLAMA_URL, help="Ollama address")
    args = ap.parse_args()

    client = OllamaClient(args.model, args.base_url, num_ctx=args.num_ctx)
    tokenizer = load_tokenizer()
    plan = [
        (f"th-{args.topic}", parse_positions(args.th_chunks), "full"),
        (f"en-{args.topic}", parse_positions(args.en_chunks), "full"),
    ]
    if not args.skip_short:
        plan.append((f"th-{args.topic}", [args.short_chunk], "short"))

    cases = [
        run_case(client, tokenizer, lesson_id, positions, style, args.items, args.seed,
                 args.temperature)
        for lesson_id, positions, style in plan
    ]
    for case in cases:
        print_items(case)

    summaries = [summarize(case) for case in cases]
    print(f"\n=== summary ({args.model}, prompt {PROMPT_VERSION}) ===")
    for summary in summaries:
        print(json.dumps(summary, ensure_ascii=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.label}.json"
    out.write_text(
        json.dumps(
            {"label": args.label, "model": client.model, "prompt_version": PROMPT_VERSION,
             "args": vars(args), "summaries": summaries, "cases": cases},
            ensure_ascii=False, indent=1,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out.relative_to(REPO)}")
    all_failed = all(call["error"] for case in cases for call in case["calls"])
    return 1 if all_failed else 0


if __name__ == "__main__":
    sys.exit(main())
