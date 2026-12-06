"""
Live check of the embedders through Ollama: size, speed, and whether similar texts score higher.

    uv run python evaluation/check_embed.py
    uv run python evaluation/check_embed.py --models bge-m3 --out runs/check_embed_bge.json

For each model it prints:
- the vector size, the first pass (with any model load), and warm milliseconds per text, batched
  and one text per request, so the batch-size knob has a number next to it;
- the cost of opening a new connection (on Windows, "localhost" tries IPv6 first; the default
  is the pipeline's 127.0.0.1, so compare with --base-url http://localhost:11434);
- for each paraphrase triplet, whether sim(anchor, paraphrase) beats sim(anchor, unrelated);
- for each question, whether its answer sentence beats a same-topic sentence and an unrelated
  one, with the question embedded as a query (Qwen3-Embedding adds its instruction there) and,
  for comparison, as a plain document.

This is a smoke test with a handful of hand-written sentences, not a benchmark; recall@k on
labelled pairs is the real measure. Set PYTHONIOENCODING=utf-8 on Windows to print Thai.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from qgen.embed import EMBED_ALIASES, EmbeddingCache, Embedder, cosine_matrix
from qgen.llm import LLMError
from qgen.pipeline import DEFAULT_OLLAMA_URL

CHECK_KEEP_ALIVE = "2m"
"""How long Ollama keeps the embedder after the check: short, so the shared GPU gets it back soon."""

TRIPLETS = [
    {
        "name": "th paraphrase: photosynthesis",
        "anchor": "การสังเคราะห์ด้วยแสงเกิดขึ้นในคลอโรพลาสต์ของเซลล์พืช",
        "paraphrase": "พืชสร้างอาหารโดยใช้พลังงานแสงภายในคลอโรพลาสต์ที่อยู่ในเซลล์",
        "unrelated": "กรุงเทพมหานครเป็นเมืองหลวงและเมืองที่มีประชากรมากที่สุดของประเทศไทย",
    },
    {
        "name": "th paraphrase: end of WW2 (BE vs CE year)",
        "anchor": "สงครามโลกครั้งที่สองสิ้นสุดลงในปี พ.ศ. 2488",
        "paraphrase": "ในปี ค.ศ. 1945 สงครามโลกครั้งที่สองได้ยุติลง",
        "unrelated": "แมวเป็นสัตว์เลี้ยงที่ชอบนอนหลับในเวลากลางวัน",
    },
    {
        "name": "en paraphrase: photosynthesis",
        "anchor": "Photosynthesis takes place in the chloroplasts of plant cells.",
        "paraphrase": "Plant cells carry out photosynthesis inside their chloroplasts.",
        "unrelated": "The stock market fell sharply after the interest rate announcement.",
    },
    {
        "name": "en paraphrase: French Revolution",
        "anchor": "The French Revolution began in 1789 with the storming of the Bastille.",
        "paraphrase": "In 1789, the attack on the Bastille marked the start of the French Revolution.",
        "unrelated": "Bananas are a good source of potassium.",
    },
    {
        "name": "th->en translation: boiling point",
        "anchor": "น้ำเดือดที่อุณหภูมิ 100 องศาเซลเซียสที่ระดับน้ำทะเล",
        "paraphrase": "Water boils at 100 degrees Celsius at sea level.",
        "unrelated": "The library opens at nine o'clock every morning.",
    },
]

QUESTIONS = [
    {
        "name": "th question: which organelle",
        "question": "พืชใช้ส่วนใดของเซลล์ในการสังเคราะห์ด้วยแสง",
        "answer": "คลอโรพลาสต์เป็นออร์แกเนลล์ที่พืชใช้สร้างอาหารโดยอาศัยพลังงานแสง",
        "same_topic": "ไมโทคอนเดรียเป็นแหล่งผลิตพลังงานของเซลล์ผ่านกระบวนการหายใจระดับเซลล์",
        "unrelated": "กรุงเทพมหานครเป็นเมืองหลวงและเมืองที่มีประชากรมากที่สุดของประเทศไทย",
    },
    {
        "name": "th question: when did WW2 end",
        "question": "สงครามโลกครั้งที่สองยุติลงเมื่อใด",
        "answer": "ญี่ปุ่นประกาศยอมแพ้อย่างเป็นทางการในเดือนกันยายน พ.ศ. 2488 ทำให้สงครามโลกครั้งที่สองสิ้นสุดลง",
        "same_topic": "สงครามโลกครั้งที่สองเริ่มต้นขึ้นเมื่อเยอรมนีบุกโปแลนด์ในปี พ.ศ. 2482",
        "unrelated": "แมวเป็นสัตว์เลี้ยงที่ชอบนอนหลับในเวลากลางวัน",
    },
    {
        "name": "en question: which organelle",
        "question": "Which organelle do plants use to make food from light?",
        "answer": "Chloroplasts are the organelles where plants convert light energy into sugar.",
        "same_topic": "Mitochondria release energy from glucose through cellular respiration.",
        "unrelated": "The stock market fell sharply after the interest rate announcement.",
    },
]


def document_texts() -> list[str]:
    """
    Collects every sentence embedded as a document, each once, in a stable order.

    @return the distinct document texts
    """
    texts: list[str] = []
    for t in TRIPLETS:
        texts += [t["anchor"], t["paraphrase"], t["unrelated"]]
    for q in QUESTIONS:
        texts += [q["answer"], q["same_topic"], q["unrelated"]]
    return list(dict.fromkeys(texts))


def timed_embed(embedder: Embedder, texts: list[str], batch_size: int) -> dict:
    """
    Embeds texts with the cache emptied first, so every text goes to the server.

    @param embedder the embedder to time; its HTTP connection stays open between calls
    @param texts the texts to embed
    @param batch_size texts per request for this pass
    @return wall-clock and server-reported seconds, model-load seconds and request count
    @throws LLMError if the server fails
    """
    embedder.cache.clear()
    embedder.batch_size = batch_size
    before = replace(embedder.stats)
    start = time.perf_counter()
    embedder.embed_documents(texts)
    return {
        "wall_s": time.perf_counter() - start,
        "server_s": embedder.stats.server_s - before.server_s,
        "load_s": embedder.stats.load_s - before.load_s,
        "requests": embedder.stats.requests - before.requests,
    }


def check_model(model: str, base_url: str) -> dict:
    """
    Runs the timing, cache and similarity checks for one model.

    @param model the model name or alias
    @param base_url where the Ollama server listens
    @return everything measured, ready to print and save as JSON
    @throws LLMError if the server fails
    """
    docs = document_texts()
    embedder = Embedder(model, base_url, keep_alive=CHECK_KEEP_ALIVE, cache=EmbeddingCache())
    first = timed_embed(embedder, docs, batch_size=32)  # new connection, maybe a model load
    batched = timed_embed(embedder, docs, batch_size=32)
    single = timed_embed(embedder, docs, batch_size=1)
    embedder.batch_size = 32

    # One short text on a brand-new client, then again over the connection it just opened.
    probe = Embedder(model, base_url, keep_alive=CHECK_KEEP_ALIVE, cache=EmbeddingCache())
    new_connection = timed_embed(probe, docs[:1], batch_size=1)
    open_connection = timed_embed(probe, docs[:1], batch_size=1)
    probe.close()

    requests_before = embedder.stats.requests
    start = time.perf_counter()
    doc_vectors = embedder.embed_documents(docs)
    cached_s = time.perf_counter() - start
    cached_requests = embedder.stats.requests - requests_before
    vector_of = dict(zip(docs, doc_vectors))

    def sim(a: np.ndarray, b: str) -> float:
        return float(cosine_matrix(a[None, :], vector_of[b][None, :])[0, 0])

    triplets = []
    for t in TRIPLETS:
        anchor = vector_of[t["anchor"]]
        para, unrel = sim(anchor, t["paraphrase"]), sim(anchor, t["unrelated"])
        triplets.append(
            {"name": t["name"], "paraphrase": para, "unrelated": unrel, "passed": para > unrel}
        )

    questions_as_queries = embedder.embed_queries([q["question"] for q in QUESTIONS])
    questions_as_docs = embedder.embed_documents([q["question"] for q in QUESTIONS])
    questions = []
    for q, as_query, as_doc in zip(QUESTIONS, questions_as_queries, questions_as_docs):
        row: dict = {"name": q["name"]}
        for mode, vector in (("query", as_query), ("plain", as_doc)):
            scores = {k: sim(vector, q[k]) for k in ("answer", "same_topic", "unrelated")}
            row[mode] = {
                **scores,
                "passed": scores["answer"] > max(scores["same_topic"], scores["unrelated"]),
            }
        questions.append(row)
    embedder.close()

    return {
        "model": embedder.model,
        "base_url": base_url,
        "query_instruction": embedder.query_instruction,
        "dimension": embedder.dimension,
        "n_texts": len(docs),
        "first_pass": first,
        "batched_pass": batched,
        "single_pass": single,
        "new_connection": new_connection,
        "open_connection": open_connection,
        "cached_s": cached_s,
        "cached_requests": cached_requests,
        "stats": asdict(embedder.stats),
        "triplets": triplets,
        "questions": questions,
    }


def print_report(result: dict) -> None:
    """
    Prints one model's results as a short table.

    @param result what check_model() returned
    """
    n = result["n_texts"]
    instructed = "yes" if result["query_instruction"] else "no"
    print(f"\n== {result['model']}  (query instruction: {instructed})")
    print(f"dimension {result['dimension']}, {n} texts, {result['base_url']}")
    first = result["first_pass"]
    print(
        f"first pass {first['wall_s']:.2f} s (server {first['server_s']:.2f} s, "
        f"of which model load {first['load_s']:.2f} s)"
    )
    for label, key in (("batched (32)", "batched_pass"), ("one per request", "single_pass")):
        p = result[key]
        print(
            f"warm, {label}: {p['wall_s'] / n * 1000:.1f} ms/text wall, "
            f"{p['server_s'] / n * 1000:.1f} ms/text server, {p['requests']} requests"
        )
    new, open_ = result["new_connection"], result["open_connection"]
    print(
        f"one text on a new connection {new['wall_s'] * 1000:.0f} ms "
        f"(server {new['server_s'] * 1000:.0f} ms); "
        f"on the open connection {open_['wall_s'] * 1000:.0f} ms"
    )
    print(
        f"cache: repeat of all texts took {result['cached_s'] * 1000:.2f} ms "
        f"with {result['cached_requests']} requests"
    )
    passed = sum(t["passed"] for t in result["triplets"])
    print(f"paraphrase beats unrelated: {passed}/{len(result['triplets'])}")
    for t in result["triplets"]:
        mark = "ok  " if t["passed"] else "FAIL"
        print(f"  {mark} {t['paraphrase']:.3f} vs {t['unrelated']:.3f}  {t['name']}")
    for mode in ("query", "plain"):
        passed = sum(q[mode]["passed"] for q in result["questions"])
        label = "as query" if mode == "query" else "as plain text"
        print(f"answer ranks first, question {label}: {passed}/{len(result['questions'])}")
        for q in result["questions"]:
            s = q[mode]
            mark = "ok  " if s["passed"] else "FAIL"
            print(
                f"  {mark} answer {s['answer']:.3f}  same-topic {s['same_topic']:.3f}  "
                f"unrelated {s['unrelated']:.3f}  {q['name']}"
            )


def main() -> int:
    """
    Parses arguments, checks each model and saves the results.

    @return the process exit code: 0 if every model answered, 1 otherwise
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=list(EMBED_ALIASES))
    parser.add_argument("--base-url", default=DEFAULT_OLLAMA_URL,
                        help="Ollama address (default qgen.pipeline.DEFAULT_OLLAMA_URL; pass "
                             "http://localhost:11434 to measure the IPv6 fallback)")
    parser.add_argument("--out", type=Path, default=Path("runs/check_embed.json"))
    args = parser.parse_args()

    results, failed = [], False
    for model in args.models:
        try:
            result = check_model(model, args.base_url)
        except LLMError as e:
            print(f"\n== {model}: {e}", file=sys.stderr)
            failed = True
            continue
        print_report(result)
        results.append(result)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
