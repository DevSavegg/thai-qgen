"""
Live check of qgen.checks: hand-written items with known faults, run through every check.

    uv run python evaluation/try_checks.py                 # verifier typhoon + embedder bge-m3
    uv run python evaluation/try_checks.py --offline       # code checks only, no models
    uv run python evaluation/try_checks.py --skip-verifier # code checks + embedder only
    uv run python evaluation/try_checks.py --calibrate     # evidence-score calibration, no models

For one Thai chunk and one English chunk of the test lessons, six items each:

    good           a sound item                       expect: everything passes
    wrong_key      the key is false per the lesson    expect: answerable (and single_answer)
    two_correct    a distractor is also true          expect: single_answer
    long_key       key far longer than distractors    expect: length_cue
    banned_option  "ไม่มีข้อใดถูก" / "All of the above"  expect: banned_option
    near_duplicate the good item, reworded            expect: duplicate

It prints which checks fired per item, whether the verifier caught the planted errors, cosine
similarities between items (to judge DUPLICATE_THRESHOLD), and seconds per item for each check
phase. Results go to runs/try_checks.json.

--calibrate measures the fuzzy evidence score on the 40 test lessons: exact sentences, sentences
with words dropped or replaced, half-invented sentences, and sentences from another chunk or
lesson. That is where EVIDENCE_MIN_SCORE in backend/qgen/ground.py comes from.

Set PYTHONIOENCODING=utf-8 on Windows to print Thai.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from qgen import checks, ground
from qgen.checks import CheckStats, ItemReport, duplicate_text, run_checks
from qgen.embed import Embedder, cosine_matrix
from qgen.llm import LLMError, OllamaClient
from qgen.pipeline import DEFAULT_OLLAMA_URL
from qgen.pipeline import VERIFIER_NUM_CTX as PIPELINE_VERIFIER_NUM_CTX
from qgen.schema import MCQItem
from qgen.text import Chunk, chunk_lesson, normalize, sentence_spans, words

ROOT = Path(__file__).resolve().parent.parent
LESSONS = ROOT / "data" / "test" / "lessons"

CHECK_KEEP_ALIVE = "2m"
"""Short, so the shared GPU gets its memory back soon after the check."""

VERIFIER_NUM_CTX = PIPELINE_VERIFIER_NUM_CTX
"""Context for the verifier: qgen.pipeline's fixed value, so this check never makes Ollama reload it."""

EXPECTED = {
    "good": set(),
    "wrong_key": {"answerable"},
    "two_correct": {"single_answer"},
    "long_key": {"length_cue"},
    "banned_option": {"banned_option"},
    "near_duplicate": {"duplicate"},
}
"""The reject check each planted fault should trip (wrong_key may also trip single_answer)."""


def item(stem, options, answer_index, evidence, rationale) -> MCQItem:
    """
    Builds one planted test item at Bloom's "remember", medium difficulty.

    @param stem the question
    @param options the four options, in display order
    @param answer_index position of the key in options
    @param evidence the evidence the item cites
    @param rationale why the key is right
    @return the MCQItem
    """
    return MCQItem(
        bloom="remember", difficulty="medium", evidence=evidence, stem=stem, options=options,
        answer_index=answer_index, rationale=rationale,
    )


def thai_items() -> dict[str, MCQItem]:
    """
    @return the six Thai items, written for th-photosynthesis chunk 2 (carbon dioxide)
    """
    greenhouse = (
        "นักชีววิทยาจึงมักเลี้ยงพืชบางชนิดไว้ในเรือนกระจกที่แสงผ่านเข้าได้มาก ๆ "
        "แล้วให้คาร์บอนไดออกไซด์มากขึ้นเป็นพิเศษ ซึ่งมีผลทำให้พืชมีกระบวนการสังเคราะห์ด้วยแสงเพิ่มมากขึ้น "
        "อาหารเกิดมากขึ้น จึงเจริญเติบโตอย่างรวดเร็ว"
    )
    return {
        "good": item(
            "นักชีววิทยาเลี้ยงพืชในเรือนกระจกที่แสงผ่านเข้าได้มากและเพิ่มคาร์บอนไดออกไซด์เป็นพิเศษเพื่อผลใด",
            ["ทำให้พืชทนต่ออากาศหนาวได้ดีกว่าเดิม", "ทำให้พืชเจริญเติบโตเร็วและออกดอกออกผลเร็ว",
             "ทำให้ใบพืชมีคลอโรฟิลล์ลดน้อยลงกว่าเดิม", "ทำให้พืชต้องการน้ำน้อยลงกว่าเดิม"],
            1,
            greenhouse,
            "บทเรียนระบุว่าการเพิ่มคาร์บอนไดออกไซด์ในเรือนกระจกที่มีแสงมากทำให้พืชสังเคราะห์ด้วยแสงมากขึ้น "
            "จึงเจริญเติบโตอย่างรวดเร็วและออกดอกออกผลเร็ว",
        ),
        "wrong_key": item(
            "ถ้าพืชได้รับคาร์บอนไดออกไซด์ที่มีความเข้มข้นสูงมากเป็นเวลานาน อัตราการสังเคราะห์ด้วยแสงจะเป็นอย่างไร",
            ["เพิ่มขึ้นเรื่อย ๆ ไม่มีขีดจำกัด", "คงที่ไม่เปลี่ยนแปลง", "ลดต่ำลงได้", "เปลี่ยนไปตามฤดูกาล"],
            0,  # the lesson says it can drop (option C)
            "และถ้าหากว่าพืชได้รับคาร์บอนไดออกไซด์ ที่มีความเข้มข้นสูงกว่าระดับน้ำแล้วเป็นเวลานาน ๆ "
            "จะมีผลทำให้อัตราการสังเคราะห์ด้วยแสงลดต่ำลงได้",
            "บทเรียนระบุว่าอัตราการสังเคราะห์ด้วยแสงจะเพิ่มขึ้นเรื่อย ๆ",
        ),
        "two_correct": item(
            "ถ้าความเข้มข้นของคาร์บอนไดออกไซด์สูงขึ้น แต่ความเข้มของแสงน้อยและอุณหภูมิของอากาศต่ำ จะเกิดผลอย่างไร",
            ["อัตราการสังเคราะห์ด้วยแสงสูงขึ้นมาก", "พืชออกดอกออกผลนอกฤดูกาล",
             "อัตราการสังเคราะห์ด้วยแสงลดต่ำลง", "พืชสังเคราะห์ด้วยแสงได้น้อยลง"],
            2,  # option D says the same thing in other words
            "เช่น ความเข้มข้นสูงขึ้น แต่ความเข้มของแสงน้อย และอุณหภูมิของอากาศก็ต่ำ กรณีเช่นนี้ "
            "อัตราการสังเคราะห์ด้วยแสงจะลดต่ำลงตามไปด้วย",
            "บทเรียนระบุว่าในกรณีนี้อัตราการสังเคราะห์ด้วยแสงจะลดต่ำลง",
        ),
        "long_key": item(
            "เมื่อความเข้มข้นของคาร์บอนไดออกไซด์เพิ่มขึ้นจากระดับปกติในอากาศ อัตราการสังเคราะห์ด้วยแสงจะเป็นอย่างไร",
            ["อัตราลดลงทันที", "อัตราคงที่เสมอ",
             "อัตราเพิ่มขึ้นตามไปด้วยจนถึงระดับหนึ่ง หลังจากนั้นแม้คาร์บอนไดออกไซด์จะสูงขึ้นอีก อัตราก็ไม่สูงขึ้นตาม",
             "อัตราผันผวนขึ้นลง"],
            2,
            "ถ้าความเข้มข้นของคาร์บอนไดออกไซด์ (CO2) เพิ่มขึ้นจากระดับปกติที่มีในอากาศ "
            "อัตราการสังเคราะห์ด้วยแสงจะเพิ่มสูงขึ้นตามไปด้วย",
            "บทเรียนระบุว่าอัตราจะเพิ่มขึ้นตามไปด้วยจนถึงระดับหนึ่งแล้วจะไม่สูงขึ้นอีก",
        ),
        "banned_option": item(
            "ถ้าคาร์บอนไดออกไซด์มีความเข้มข้นสูงขึ้น และความเข้มของแสงกับอุณหภูมิของอากาศก็เพิ่มขึ้นด้วย "
            "อัตราการสังเคราะห์ด้วยแสงจะเป็นอย่างไร",
            ["ลดต่ำลง", "สูงขึ้นตามไปด้วย", "ไม่มีข้อใดถูก", "สูงขึ้นช่วงสั้น ๆ แล้วหยุด"],
            1,
            "ในทางตรงกันข้าม ถ้าคาร์บอนไดออกไซด์มีความเข้มข้นสูงขึ้น ความเข้มของแสงและอุณหภูมิของอากาศก็เพิ่มขึ้น "
            "กรณีเช่นนี้อัตราการสังเคราะห์ด้วยแสงก็จะสูงขึ้นตามไปด้วย",
            "บทเรียนระบุว่าเมื่อปัจจัยทั้งสามเพิ่มขึ้น อัตราการสังเคราะห์ด้วยแสงก็จะสูงขึ้นตามไปด้วย",
        ),
        "near_duplicate": item(
            "การเพิ่มคาร์บอนไดออกไซด์ให้พืชในเรือนกระจกที่มีแสงมากส่งผลต่อพืชอย่างไร",
            ["พืชเจริญเติบโตเร็วและออกดอกออกผลเร็ว", "พืชทนต่ออากาศหนาวได้ดีกว่าเดิม",
             "ใบพืชมีคลอโรฟิลล์ลดน้อยลงกว่าเดิม", "พืชต้องการน้ำน้อยลงกว่าเดิมมาก"],
            0,
            greenhouse,
            "บทเรียนระบุว่าพืชในเรือนกระจกที่ได้รับคาร์บอนไดออกไซด์มากขึ้นจะเจริญเติบโตอย่างรวดเร็ว",
        ),
    }


def english_items() -> dict[str, MCQItem]:
    """
    @return the six English items, written for en-photosynthesis chunk 1 (Overview)
    """
    carbon_source = (
        "photoheterotrophs use organic compounds, rather than carbon dioxide, as a source of carbon."
    )
    return {
        "good": item(
            "According to the lesson, what do photoheterotrophs use as their source of carbon?",
            ["Carbon dioxide", "Organic compounds", "Elemental sulfur", "Atmospheric oxygen"],
            1,
            carbon_source,
            "The lesson says photoheterotrophs use organic compounds rather than carbon dioxide "
            "as their carbon source.",
        ),
        "wrong_key": item(
            "Who first proposed the general equation for photosynthesis given in the lesson?",
            ["Melvin Calvin", "Jan Ingenhousz", "Cornelis van Niel", "Joseph Priestley"],
            1,  # the lesson names Cornelis van Niel (option C)
            "The general equation for photosynthesis as first proposed by Cornelis van Niel is:",
            "The lesson credits Jan Ingenhousz with the general equation.",
        ),
        "two_correct": item(
            "Which organisms release oxygen during photosynthesis, according to the lesson?",
            ["Fungi", "Cyanobacteria", "Algae", "Viruses"],
            1,  # algae (option C) are named too
            "In plants, algae, and cyanobacteria, photosynthesis releases oxygen.",
            "The lesson lists cyanobacteria among the organisms whose photosynthesis releases oxygen.",
        ),
        "long_key": item(
            "Why do some shade-loving plants release little or no oxygen to the atmosphere?",
            ["Their plant cells lack chlorophyll", "They absorb only green light",
             "They produce so little oxygen during photosynthesis that they use all of it themselves",
             "They live underwater"],
            2,
            "Some shade-loving plants (sciophytes) produce such low levels of oxygen during "
            "photosynthesis that they use all of it themselves instead of releasing it to the atmosphere.",
            "The lesson says sciophytes use all the oxygen they produce themselves.",
        ),
        "banned_option": item(
            "In which cellular compartment does cellular respiration take place?",
            ["Chloroplasts", "Thylakoids", "Mitochondria", "All of the above"],
            2,
            "Photosynthesis and cellular respiration are distinct processes, as they take place "
            "through different sequences of chemical reactions and in different cellular "
            "compartments (cellular respiration in mitochondria).",
            "The lesson says cellular respiration takes place in mitochondria.",
        ),
        "near_duplicate": item(
            "Instead of carbon dioxide, which carbon source do photoheterotrophs rely on?",
            ["Organic compounds", "Carbon monoxide", "Sulfur compounds", "Oxygen gas"],
            0,
            carbon_source,
            "Photoheterotrophs take their carbon from organic compounds, not carbon dioxide.",
        ),
    }


CASES = [
    ("th", "th-photosynthesis", 2, thai_items),
    ("en", "en-photosynthesis", 1, english_items),
]


def load_chunks(lesson_id: str, lang: str) -> tuple[str, list[Chunk]]:
    """
    @param lesson_id a test lesson's id
    @param lang its language
    @return the normalized lesson text and its chunks (default sizes)
    """
    data = json.loads((LESSONS / f"{lesson_id}.json").read_text(encoding="utf-8"))
    text = normalize(data["text"])
    return text, chunk_lesson(text, lesson_id, lang)


def pair_similarities(embedder: Embedder, names: list[str], items: list[MCQItem]) -> dict:
    """
    Cosine similarity of every item pair: stem + key (what the duplicate check uses, cached from
    run_checks), and stems and keys embedded on their own, to see which signal separates a
    reworded duplicate from distinct items on the same chunk.

    @param embedder the embedder run_checks used
    @param names the item names
    @param items the items
    @return {"a~b": {"stem_key": ..., "stem": ..., "key": ...}} for each pair
    """
    matrices = {
        "stem_key": embedder.embed_documents([duplicate_text(i) for i in items]),
        "stem": embedder.embed_documents([i.stem for i in items]),
        "key": embedder.embed_documents([i.correct_answer for i in items]),
    }
    matrices = {kind: cosine_matrix(vectors, vectors) for kind, vectors in matrices.items()}
    return {
        f"{names[i]}~{names[j]}": {kind: round(float(m[i, j]), 4) for kind, m in matrices.items()}
        for i in range(len(items)) for j in range(i + 1, len(items))
    }


def show_progress(phase: str, done: int, total: int) -> None:
    """
    Prints run_checks progress on one terminal line.

    @param phase the check phase
    @param done steps finished in this phase
    @param total steps in this phase
    """
    end = "\n" if phase == "duplicate" else "\r"
    print(f"  {phase} {done}/{total}".ljust(30), end=end, flush=True)


def fired(report: ItemReport) -> list[str]:
    """
    @param report an item's report
    @return failed checks; warnings are marked "(warn)"
    """
    return [c.name + ("" if c.severity == checks.REJECT else " (warn)") for c in report.checks if not c.passed]


def run_live(args) -> int:
    """
    Runs every check, with the verifier and embedder, on the hand-written items.

    @param args the parsed command line
    @return the exit code
    """
    verifier = None
    embedder = None
    if not args.offline and not args.skip_verifier:
        verifier = OllamaClient(
            args.verifier, args.base_url, num_ctx=VERIFIER_NUM_CTX, keep_alive=CHECK_KEEP_ALIVE
        )
    if not args.offline:
        embedder = Embedder(args.embedder, args.base_url, keep_alive=CHECK_KEEP_ALIVE)

    output = {"verifier": args.verifier if verifier else None,
              "embedder": args.embedder if embedder else None,
              "prompt_version": checks.VERIFIER_PROMPT_VERSION, "languages": {}}
    for lang, lesson_id, chunk_index, build in CASES:
        lesson, chunks = load_chunks(lesson_id, lang)
        chunk = chunks[chunk_index]
        named = build()
        names, items = list(named), list(named.values())
        stats = CheckStats()
        print(f"\n=== {lang}: {chunk.id} ({chunk.n_tokens} est. tokens, heading {chunk.heading!r})")
        started = time.perf_counter()
        try:
            reports = run_checks(
                items, [chunk_index] * len(items), chunks, lang,
                verifier=verifier, embedder=embedder, closed_book=True, stats=stats,
                on_progress=show_progress if sys.stdout.isatty() else None,
            )
        except LLMError as e:
            print(f"\nmodel server failed: {e}", file=sys.stderr)
            return 1
        wall = time.perf_counter() - started

        rows = []
        for name, report in zip(names, reports):
            got = fired(report)
            rejected = {f.name for f in report.failures}
            expected = EXPECTED[name]
            caught = expected <= rejected
            extra = sorted(rejected - expected - ({"single_answer"} if name == "wrong_key" else set()))
            span = report.evidence_span
            print(f"  {name:15s} fired: {', '.join(got) or '-'}")
            print(f"  {'':15s} expected {sorted(expected) or '-'}: {'caught' if caught else 'MISSED'}"
                  f"{'; also ' + ', '.join(extra) if extra else ''}")
            for check_name in ("answerable", "single_answer", "needs_lesson", "duplicate"):
                result = report.check(check_name)
                if result is not None:
                    print(f"  {'':15s}   {check_name}: {result.detail}")
            rows.append({
                "name": name, "expected": sorted(expected), "fired": got, "caught": caught,
                "unexpected_rejects": extra,
                "cited": None if span is None else lesson[span.start : span.end],
                "report": report.to_dict(),
            })

        similarities = None
        if embedder is not None:
            similarities = pair_similarities(embedder, names, items)
            print(f"  cosine (stem+key / stem only / key only), threshold {checks.DUPLICATE_THRESHOLD} "
                  "on stem+key:")
            ranked = sorted(similarities.items(), key=lambda kv: -kv[1]["stem_key"])
            for pair, values in ranked[:4]:
                print(f"    {pair:30s} {values['stem_key']:.3f} / {values['stem']:.3f} / {values['key']:.3f}")
            print(f"    median of {len(ranked)} pairs: "
                  f"{float(np.median([v['stem_key'] for v in similarities.values()])):.3f}")

        n = len(items)
        per_item = {phase: round(seconds / n, 4) for phase, seconds in stats.seconds.items()}
        print(f"  seconds per item: " + ", ".join(f"{k} {v:.3f}" for k, v in per_item.items()))
        print(f"  verifier: {stats.verifier_calls} calls, {stats.verifier_prompt_tokens} prompt + "
              f"{stats.verifier_completion_tokens} generated tokens; wall {stats.verifier_wall_s:.1f} s "
              f"= server {stats.verifier_server_s:.1f} s (load {stats.verifier_load_s:.1f}, generate "
              f"{stats.verifier_generate_s:.1f}) + waiting {stats.verifier_wall_s - stats.verifier_server_s:.1f} s; "
              f"{stats.unusable_replies} unusable; total wall {wall:.1f} s")
        output["languages"][lang] = {
            "chunk": chunk.id, "chunk_tokens": chunk.n_tokens, "items": rows,
            "similarities": similarities, "seconds_per_item": per_item,
            "stats": asdict(stats), "wall_s": round(wall, 3),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def run_calibration(args) -> int:
    """
    Measures fuzzy evidence scores on the test lessons, for EVIDENCE_MIN_SCORE.

    For up to 15 sentences (40+ characters, not headings) per lesson, scores against the
    sentence's own chunk: the exact sentence; with one or three words dropped; with two words
    replaced by words from other sentences; the first half followed by half of another sentence;
    and, as negatives, a sentence from another chunk of the lesson and one from another lesson.

    @param args the parsed command line
    @return the exit code
    """
    rng = random.Random(args.seed)
    results: dict[str, dict[str, list[float]]] = {}
    for lang in ("th", "en"):
        per_lesson = []
        every_sentence: list[str] = []
        for path in sorted(LESSONS.glob(f"{lang}-*.json")):
            text, chunks = load_chunks(path.stem, lang)
            sentences = [
                (index, chunk.text[s.start : s.end])
                for index, chunk in enumerate(chunks)
                for s in sentence_spans(chunk.text, lang)
                if s.end - s.start >= 40 and not chunk.text[s.start : s.end].startswith("#")
            ]
            per_lesson.append((chunks, sentences))
            every_sentence += [s for _, s in sentences]

        def score(evidence: str, chunk: Chunk) -> float:
            """
            @param evidence candidate evidence text
            @param chunk the chunk to find it in
            @return the fuzzy-match score, 0 when nothing could be matched
            """
            match = ground.locate_evidence(evidence, chunk, lang)
            return 0.0 if match is None else match.score

        joiner = " " if lang == "en" else ""
        scores: dict[str, list[float]] = {k: [] for k in (
            "exact", "drop_1_word", "drop_3_words", "replace_2_words", "half_invented",
            "other_chunk", "other_lesson")}
        for chunks, sentences in per_lesson:
            for chunk_index, sentence in rng.sample(sentences, min(15, len(sentences))):
                chunk = chunks[chunk_index]
                tokens = sentence.split(" ") if lang == "en" else words(sentence, lang)
                scores["exact"].append(score(sentence, chunk))
                if len(tokens) > 4:
                    i = rng.randrange(len(tokens))
                    scores["drop_1_word"].append(score(joiner.join(tokens[:i] + tokens[i + 1:]), chunk))
                    kept = list(tokens)
                    for _ in range(3):
                        kept.pop(rng.randrange(len(kept)))
                    scores["drop_3_words"].append(score(joiner.join(kept), chunk))
                    replaced = list(tokens)
                    for _ in range(2):
                        donor = rng.choice(every_sentence)
                        donor_tokens = donor.split(" ") if lang == "en" else words(donor, lang)
                        replaced[rng.randrange(len(replaced))] = rng.choice(donor_tokens)
                    scores["replace_2_words"].append(score(joiner.join(replaced), chunk))
                    other = rng.choice(every_sentence)
                    scores["half_invented"].append(
                        score(joiner.join(tokens[: len(tokens) // 2]) + " " + other[len(other) // 2 :], chunk))
                elsewhere = [s for j, s in sentences if j != chunk_index]
                if elsewhere:
                    scores["other_chunk"].append(score(rng.choice(elsewhere), chunk))
                scores["other_lesson"].append(score(rng.choice(every_sentence), chunk))
        results[lang] = scores

    summary: dict[str, dict[str, dict[str, float]]] = {}
    print(f"evidence score (partial ratio / 100); threshold EVIDENCE_MIN_SCORE = {ground.EVIDENCE_MIN_SCORE}")
    for lang, scores in results.items():
        print(f"\n{lang}            n    p05    p50    p95    max   share >= threshold")
        summary[lang] = {}
        for case, values in scores.items():
            array = np.array(values)
            row = {
                "n": len(values),
                "p05": float(np.percentile(array, 5)), "p50": float(np.percentile(array, 50)),
                "p95": float(np.percentile(array, 95)), "max": float(array.max()),
                "accepted": float((array >= ground.EVIDENCE_MIN_SCORE).mean()),
            }
            summary[lang][case] = row
            print(f"  {case:15s} {row['n']:4d}  {row['p05']:.2f}   {row['p50']:.2f}   "
                  f"{row['p95']:.2f}   {row['max']:.2f}   {row['accepted']:.0%}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def main() -> int:
    """
    @return the exit code
    """
    parser = argparse.ArgumentParser(description="Live check of the item checks.")
    parser.add_argument("--verifier", default="typhoon", help="verifier alias or Ollama model")
    parser.add_argument("--embedder", default="bge-m3", help="embedder alias or Ollama model")
    parser.add_argument("--base-url", default=DEFAULT_OLLAMA_URL,
                        help="Ollama address (127.0.0.1 skips the slow IPv6 attempt of localhost)")
    parser.add_argument("--offline", action="store_true", help="code checks only, no models")
    parser.add_argument("--skip-verifier", action="store_true", help="code checks and embedder only")
    parser.add_argument("--calibrate", action="store_true", help="evidence-score calibration only")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed for --calibrate")
    parser.add_argument("--out", default=None, help="where to write the JSON results")
    args = parser.parse_args()
    if args.calibrate:
        args.out = args.out or str(ROOT / "runs" / "evidence_calibration.json")
        return run_calibration(args)
    name = "try_checks_offline" if args.offline else "try_checks_no_verifier" if args.skip_verifier else "try_checks"
    args.out = args.out or str(ROOT / "runs" / f"{name}.json")
    return run_live(args)


if __name__ == "__main__":
    sys.exit(main())
