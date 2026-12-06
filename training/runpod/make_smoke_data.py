"""
Writes a tiny synthetic dataset in the training format, for smoke-testing train_lora.py.

    python training/runpod/make_smoke_data.py --out runs/smoke          # writes train.jsonl and val.jsonl

The records follow docs/design/design.md ("Training data"): TRL conversational prompt-completion, with
the completion a GeneratedSet JSON whose items match the slots the prompt asks for. The passages
are short made-up Thai and English paragraphs, not from data/test/. The prompt wording is a
stand-in for qgen.prompts (style="short"); only the record shape matters here.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM = {
    "en": "You write multiple-choice exam questions from a lesson excerpt. Answer with JSON only.",
    "th": "คุณเขียนข้อสอบปรนัยจากเนื้อหาบทเรียน ตอบเป็น JSON เท่านั้น",
}

PASSAGES = [
    ("en", "Water boils at 100 degrees Celsius at sea level. At higher altitudes the air pressure is lower, "
           "so water boils at a lower temperature.",
     [("remember", "easy", "Water boils at 100 degrees Celsius at sea level.",
       "At what temperature does water boil at sea level?", "100 degrees Celsius",
       ["90 degrees Celsius", "110 degrees Celsius", "120 degrees Celsius"]),
      ("understand", "medium", "At higher altitudes the air pressure is lower, so water boils at a lower temperature.",
       "Why does water boil at a lower temperature on a mountain?", "The air pressure is lower",
       ["The air is colder", "The water is purer", "The sunlight is stronger"])]),
    ("en", "Bees carry pollen from one flower to another. This transfer of pollen lets many plants make seeds.",
     [("remember", "easy", "Bees carry pollen from one flower to another.",
       "What do bees carry from one flower to another?", "Pollen", ["Nectar", "Seeds", "Water"]),
      ("apply", "medium", "This transfer of pollen lets many plants make seeds.",
       "A farm loses most of its bees. What is the most likely effect on its plants?",
       "Fewer seeds are made", ["More flowers open", "Leaves grow larger", "Roots grow deeper"])]),
    ("th", "ดวงจันทร์โคจรรอบโลกใช้เวลาประมาณ 27 วัน แสงจากดวงจันทร์คือแสงอาทิตย์ที่สะท้อนจากพื้นผิว",
     [("remember", "easy", "ดวงจันทร์โคจรรอบโลกใช้เวลาประมาณ 27 วัน",
       "ดวงจันทร์ใช้เวลาโคจรรอบโลกประมาณกี่วัน", "ประมาณ 27 วัน", ["ประมาณ 7 วัน", "ประมาณ 14 วัน", "ประมาณ 365 วัน"]),
      ("understand", "medium", "แสงจากดวงจันทร์คือแสงอาทิตย์ที่สะท้อนจากพื้นผิว",
       "เหตุใดเราจึงมองเห็นดวงจันทร์สว่างในเวลากลางคืน", "ดวงจันทร์สะท้อนแสงอาทิตย์",
       ["ดวงจันทร์ผลิตแสงเอง", "ดวงจันทร์สะท้อนแสงจากโลก", "ดวงจันทร์มีภูเขาไฟปล่อยแสง"])]),
    ("th", "พืชดูดน้ำทางราก แล้วลำเลียงน้ำผ่านท่อลำเลียงน้ำไปยังใบ น้ำส่วนหนึ่งระเหยออกทางปากใบ",
     [("remember", "easy", "พืชดูดน้ำทางราก",
       "พืชดูดน้ำเข้าสู่ลำต้นทางส่วนใด", "ราก", ["ใบ", "ดอก", "ผล"]),
      ("analyze", "hard", "น้ำส่วนหนึ่งระเหยออกทางปากใบ",
       "ถ้าปากใบของพืชปิดเกือบทั้งหมด ผลใดน่าจะเกิดขึ้นมากที่สุด", "น้ำระเหยออกจากใบน้อยลง",
       ["รากดูดน้ำได้มากขึ้น", "ท่อลำเลียงน้ำหายไป", "ใบสร้างดอกมากขึ้น"])]),
]


def make_record(lang: str, passage: str, items: list[tuple], passage_id: str) -> dict:
    """
    Builds one prompt-completion record.

    @param lang "th" or "en"
    @param passage the excerpt the questions are about
    @param items (bloom, difficulty, evidence, stem, correct_answer, distractors) per question
    @param passage_id the record's passage id
    @return the record
    """
    slots = "\n".join(f"{i}. bloom: {b}, difficulty: {d}" for i, (b, d, *_) in enumerate(items, start=1))
    user = f"Excerpt:\n<<<\n{passage}\n>>>\n\nWrite {len(items)} questions:\n{slots}"
    generated = [
        {"bloom": b, "difficulty": d, "evidence": ev, "stem": stem, "correct_answer": key,
         "distractors": distractors, "rationale": f"{ev}"}
        for b, d, ev, stem, key, distractors in items
    ]
    return {
        "prompt": [{"role": "system", "content": SYSTEM[lang]}, {"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": json.dumps({"items": generated}, ensure_ascii=False)}],
        "source": "smoke",
        "lang": lang,
        "passage_id": passage_id,
    }


def build(n_train: int, n_val: int, seed: int) -> tuple[list[dict], list[dict]]:
    """
    Builds train and val records from the passages, one or two questions per record.

    Train and val use different passage ids, as the real split does.

    @param n_train train records
    @param n_val val records
    @param seed shuffling seed
    @return (train, val)
    """
    rng = random.Random(seed)
    rows = []
    for i in range(n_train + n_val):
        lang, passage, items = PASSAGES[i % len(PASSAGES)]
        chosen = items if i % 3 else items[:1]
        rows.append(make_record(lang, passage, chosen, f"smoke-{i}"))
    rng.shuffle(rows)
    return rows[:n_train], rows[n_train:]


def main(argv: list[str] | None = None) -> int:
    """
    @param argv command-line arguments, or None for sys.argv
    @return 0
    """
    p = argparse.ArgumentParser(description="Write a tiny synthetic SFT dataset.")
    p.add_argument("--out", type=Path, default=Path("runs/smoke"))
    p.add_argument("--train", type=int, default=24)
    p.add_argument("--val", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    train, val = build(args.train, args.val, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        path = args.out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"wrote {path} ({len(rows)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
