"""Smoke-test JSON-schema-constrained output from a local Ollama model.

    uv run python evaluation/smoke_ollama.py --raw              # do Ollama + a JSON schema work at all?
    uv run python evaluation/smoke_ollama.py --model typhoon    # your schema: one paragraph -> 3 questions
    uv run python evaluation/smoke_ollama.py --model qwen --lang en --n 5

Prints the questions and where the time went (model load, prompt, generation).
The full prompt template and planner live in backend/qgen/prompts.py and backend/qgen/planner.py;
this script is only enough to see the schema at work.
"""

from __future__ import annotations

import argparse
import json
import random
import sys

from pydantic import ValidationError

from qgen.llm import LLMError, LLMResult, OllamaClient
from qgen.pipeline import DEFAULT_OLLAMA_URL, GENERATOR_NUM_CTX

PARAGRAPH = {
    "th": (
        "การสังเคราะห์ด้วยแสงเป็นกระบวนการที่พืชสีเขียว สาหร่าย และแบคทีเรียบางชนิดใช้พลังงานแสง"
        "เปลี่ยนคาร์บอนไดออกไซด์และน้ำให้เป็นน้ำตาลกลูโคส โดยปล่อยแก๊สออกซิเจนออกมา "
        "กระบวนการนี้เกิดขึ้นในคลอโรพลาสต์ ซึ่งมีคลอโรฟิลล์ทำหน้าที่ดูดกลืนแสง "
        "ปฏิกิริยาแบ่งเป็นสองช่วง คือ ปฏิกิริยาที่ต้องใช้แสงซึ่งเกิดที่เยื่อไทลาคอยด์ "
        "และวัฏจักรคัลวินซึ่งเกิดที่สโตรมา "
        "ปัจจัยที่มีผลต่ออัตราการสังเคราะห์ด้วยแสง ได้แก่ ความเข้มของแสง ความเข้มข้นของคาร์บอนไดออกไซด์ และอุณหภูมิ"
    ),
    "en": (
        "Photosynthesis is the process by which green plants, algae and some bacteria use light energy "
        "to turn carbon dioxide and water into glucose, releasing oxygen. It takes place in chloroplasts, "
        "where chlorophyll absorbs mainly red and blue light and reflects green light. The process has two "
        "stages: the light-dependent reactions in the thylakoid membranes, and the Calvin cycle in the stroma. "
        "The rate of photosynthesis depends on light intensity, carbon dioxide concentration and temperature."
    ),
}

SYSTEM = (
    "You write multiple-choice exam questions from a lesson. Use only facts stated in the lesson. "
    "Write in the same language as the lesson."
)

RAW_SCHEMA = {
    "type": "object",
    "properties": {"capital": {"type": "string"}, "population_millions": {"type": "number"}},
    "required": ["capital", "population_millions"],
    "additionalProperties": False,
}


def question_prompt(paragraph: str, n: int, schema: dict) -> str:
    """
    Builds the smoke test's question-writing request.

    @param paragraph the lesson text to ask about
    @param n how many questions to ask for
    @param schema the JSON schema the reply must follow (unused in the text; sent separately)
    @return the user message
    """
    return (
        f"Lesson:\n<<<\n{paragraph}\n>>>\n\n"
        f"Write {n} questions. For each one: choose `bloom` and `difficulty`, copy the lesson sentence "
        "the question is based on into `evidence` word for word, then write the `stem`, the "
        "`correct_answer`, three wrong but plausible `distractors`, and a one-sentence `rationale`.\n\n"
        f"Answer with JSON matching this schema:\n{json.dumps(schema, ensure_ascii=False)}"
    )


def report_timing(result: LLMResult) -> None:
    """
    Prints a call's load, prompt and output timings.

    @param result the model's reply with its timings
    """
    t = result.timings
    tps = f"{result.tokens_per_s:.1f} tok/s" if result.tokens_per_s else "n/a"
    print(
        f"\nmodel {result.model}\n"
        f"  load {t.get('load_s', 0):.1f}s | prompt {result.prompt_tokens} tok in {t.get('prompt_s', 0):.1f}s | "
        f"output {result.completion_tokens} tok in {t.get('generate_s', 0):.1f}s ({tps}) | wall {result.wall_s:.1f}s"
    )


def main() -> int:
    """
    Sends one schema-constrained request and checks the reply.

    @return the process exit status
    """
    ap = argparse.ArgumentParser(description="Smoke-test structured output from Ollama.")
    ap.add_argument("--model", default="typhoon", help="alias (typhoon, qwen) or any Ollama model name")
    ap.add_argument("--lang", choices=["th", "en"], default="th")
    ap.add_argument("--n", type=int, default=3, help="number of questions")
    ap.add_argument("--raw", action="store_true", help="skip your schema; only check structured output works")
    args = ap.parse_args()

    client = OllamaClient(args.model, DEFAULT_OLLAMA_URL, num_ctx=GENERATOR_NUM_CTX)

    if args.raw:
        messages = [{"role": "user", "content": "Capital city of Thailand and its population in millions, as JSON."}]
        schema = RAW_SCHEMA
    else:
        from qgen.schema import GeneratedSet, generated_set_schema, to_mcq_item

        try:
            schema = generated_set_schema(args.n)
        except NotImplementedError:
            sys.exit("backend/qgen/schema.py isn't finished yet. Make backend/tests/test_schema.py pass, or run with --raw.")
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question_prompt(PARAGRAPH[args.lang], args.n, schema)},
        ]

    try:
        result = client.chat(messages, schema=schema, temperature=0.7, seed=0)
    except LLMError as e:
        sys.exit(f"Ollama call failed: {e}")
    report_timing(result)

    if args.raw:
        print(json.dumps(result.json(), ensure_ascii=False, indent=2))
        return 0

    try:
        generated = GeneratedSet.model_validate_json(result.text)
    except ValidationError as e:
        # The grammar guarantees the shape; your validators catch what it can't (e.g. duplicate options).
        print(f"\nRaw output:\n{result.text}\n\nRejected by your schema:\n{e}")
        return 1

    for i, gen in enumerate(generated.items, 1):
        item = to_mcq_item(gen, random.Random(i))
        verbatim = "yes" if gen.evidence in PARAGRAPH[args.lang] else "NO"
        print(f"\n{i}. [{item.bloom}, {item.difficulty}] {item.stem}")
        for j, option in enumerate(item.options):
            print(f"   {'ABCD'[j]}) {option}{'  <- key' if j == item.answer_index else ''}")
        print(f"   evidence (verbatim in lesson: {verbatim}): {gen.evidence}")
        print(f"   rationale: {gen.rationale}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
