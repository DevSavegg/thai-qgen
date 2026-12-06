"""
Tests for evaluation/bench_retrieval.py: reading SQuAD-style parquet files, the question cap, the
metrics, BM25 / dense / hybrid runs and the report, on a tiny corpus. Dense vectors come from a
pre-filled cache, so no embedding request is made (the Ollama address points at a closed port).

    uv run pytest evaluation/tests/test_bench_retrieval.py -q -p no:cacheprovider
"""

from __future__ import annotations

import importlib.util
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qgen.retrieve import collection_name

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("bench_retrieval",
                                               ROOT / "evaluation" / "bench_retrieval.py")
bench = importlib.util.module_from_spec(_spec)
sys.modules["bench_retrieval"] = bench
_spec.loader.exec_module(bench)

CLOSED_PORT = "http://127.0.0.1:9"

CONTEXTS = [
    "Roots absorb water and minerals from the soil.",
    "Fish breathe through gills that take oxygen from the water.",
    "Birds have feathers and hollow bones.",
    "Volcanoes erupt molten rock called lava.",
]
QUESTIONS = [
    ("What do roots absorb from the soil?", 0),
    ("How do fish breathe?", 1),
    ("What do birds have?", 2),
    ("What do volcanoes erupt?", 3),
    ("What do roots take from the soil?", 0),
]


def bag_of_words(text: str) -> np.ndarray:
    vector = np.zeros(64, dtype=np.float32)
    for word in re.findall(r"\w+", text.lower()):
        vector[zlib.crc32(word.encode()) % 64] += 1
    return vector / max(np.linalg.norm(vector), 1e-9)


def write_parquet(path: Path, rows: list[tuple[str, str]]) -> Path:
    pq.write_table(pa.table({"context": [c for c, _ in rows], "question": [q for _, q in rows],
                             "id": [str(i) for i in range(len(rows))]}), path)
    return path


@pytest.fixture
def qa():
    return bench.QASet("en", list(CONTEXTS), [q for q, _ in QUESTIONS], [g for _, g in QUESTIONS],
                       n_questions_total=len(QUESTIONS))


def fill_cache(cache_dir: Path, qa, model: str = "bge-m3") -> None:
    """Writes the passage and question caches run_dense reads, so it never calls the server."""
    slug = collection_name(model)
    for kind, texts in (("passages", qa.contexts), ("questions", qa.questions)):
        cache = bench.VectorCache(cache_dir / f"{qa.lang}-{slug}-{kind}.npz")
        for text in texts:
            cache.vectors[cache.key(text)] = bag_of_words(text)
            cache.seconds[cache.key(text)] = 0.02
        cache.save()


def test_read_qa_dedupes_contexts_and_adds_extra_corpus_files(tmp_path):
    questions = write_parquet(tmp_path / "val.parquet", [
        (CONTEXTS[0], "Q one?"), (CONTEXTS[0] + "  ", "Q two?"), (CONTEXTS[1], "Q three?"),
        ("", "orphan?"),
    ])
    extra = write_parquet(tmp_path / "train.parquet", [(CONTEXTS[2], "not used?"),
                                                       (CONTEXTS[1], "dup context?")])
    qa = bench.read_qa(questions, "en", [extra])
    assert qa.contexts == CONTEXTS[:3] and qa.questions == ["Q one?", "Q two?", "Q three?"]
    assert qa.gold == [0, 0, 1] and qa.n_questions_total == 3 and not qa.capped
    with pytest.raises(ValueError):
        pq.write_table(pa.table({"text": ["x"]}), tmp_path / "bad.parquet")
        bench.read_qa(tmp_path / "bad.parquet", "en")


def test_the_cap_samples_questions_only_when_the_split_is_much_larger():
    qa = bench.QASet("en", ["c"], [f"q{i}?" for i in range(100)], [0] * 100, 100)
    capped = bench.cap_questions(qa, 10, seed=3)
    assert capped.capped and len(capped.questions) == 10 and capped.n_questions_total == 100
    assert capped.questions == sorted(capped.questions, key=lambda q: int(q[1:-1]))
    assert bench.cap_questions(qa, 10, seed=3).questions == capped.questions
    assert bench.cap_questions(qa, 90, seed=3) is qa


def test_metrics_from_gold_ranks():
    ranks = bench.gold_ranks([[2, 1, 0], [0], [5, 6]], [1, 0, 3])
    assert ranks == [2, 1, None]
    m = bench.metrics(ranks)
    assert m["recall@1"] == pytest.approx(1 / 3) and m["recall@5"] == pytest.approx(2 / 3)
    assert m["mrr@10"] == pytest.approx((0.5 + 1) / 3)


def test_bm25_dense_and_hybrid_runs_and_the_report(tmp_path, qa):
    fill_cache(tmp_path, qa)
    bm25 = bench.run_bm25(qa)
    assert bench.metrics(bench.gold_ranks(bm25.ranked, qa.gold))["recall@1"] == 1.0
    dense = bench.run_dense(qa, "bge-m3", CLOSED_PORT, tmp_path, tmp_path, lambda message: None)
    assert dense.embedder == "bge-m3" and dense.detail["embedded_now"] == 0
    assert dense.detail["embed_s"] == pytest.approx(0.02 * len(CONTEXTS))
    assert dense.build_s >= dense.detail["embed_s"] and len(dense.ranked) == len(QUESTIONS)
    assert [ranked[0] for ranked in dense.ranked] == qa.gold
    hybrid = bench.fuse(bm25, dense)
    assert hybrid.method == "hybrid" and [ranked[0] for ranked in hybrid.ranked] == qa.gold
    assert hybrid.query_ms[0] >= dense.query_ms[0]

    sweeps = bench.sweeps(qa, bm25, [dense])
    assert len(sweeps["rrf_k"]) == len(bench.RRF_SWEEP)
    assert len(sweeps["bm25"]) == len(bench.BM25_SWEEP)
    results = {"en": {
        "setup": {**bench.DATASETS["en"], "revision": "abcdef1234", "n_contexts": len(CONTEXTS),
                  "context_chars": 40.0, "n_questions": len(QUESTIONS),
                  "n_questions_total": 10_570, "capped": True},
        "rows": [bench.summarize(run, qa.gold) for run in (bm25, dense, hybrid)],
        "sweeps": sweeps,
    }}
    meta = {"date": "2026-11-08", "ollama": "0.0-test", "base_url": CLOSED_PORT, "seed": 0,
            "max_questions": 1000, "defaults_note": bench.defaults_note()}
    report = tmp_path / "retrieval.md"
    bench.write_report(report, results, meta)
    text = report.read_text(encoding="utf-8")
    assert "## English: SQuAD v1.1" in text and "| hybrid | bge-m3 |" in text
    assert "sampled with seed 0 (capped)" in text and "## Sweeps" in text
    assert "## What this means for our defaults" in text and "Hybrid with bge-m3 has" in text
    assert "Defaults in the code: library search mode `hybrid`" in text


def test_a_cache_miss_asks_the_server_and_a_closed_port_fails_fast(tmp_path, qa):
    from qgen.llm import LLMError

    with pytest.raises(LLMError):
        bench.run_dense(qa, "bge-m3", CLOSED_PORT, tmp_path, tmp_path, lambda message: None)


def test_held_out_rrf_picks_k_on_one_half_and_scores_the_other():
    # 8 questions over 4 passages; BM25 ranks the gold first for even questions, dense for odd ones,
    # so hybrid beats either retriever alone on every held-out half.
    n = 8
    qa_set = bench.QASet("en", ["a", "b", "c", "d"], [f"q{i}" for i in range(n)], [i % 4 for i in range(n)], n)
    others = lambda gold: [p for p in range(4) if p != gold]  # noqa: E731
    bm25_ranked = [[g] + others(g) if i % 2 == 0 else others(g)[:2] + [g] + others(g)[2:]
                   for i, g in enumerate(qa_set.gold)]
    dense_ranked = [others(g)[:1] + [g] + others(g)[1:] if i % 2 == 0 else [g] + others(g)
                    for i, g in enumerate(qa_set.gold)]
    bm25_run = bench.Run("bm25", None, bm25_ranked, 0.0, [0.0] * n)
    dense_run = bench.Run("dense", "fake", dense_ranked, 0.0, [0.0] * n)
    rows = bench.held_out_rrf(qa_set, bm25_run, [dense_run], seed=0)
    assert [row["fold"] for row in rows] == [0, 1]
    assert all(row["chosen_k"] in bench.RRF_SWEEP and row["n_test"] == 4 for row in rows)
    assert all(row["hybrid_chosen"] >= max(row["bm25"], row["dense"]) for row in rows)
    lines = bench.held_out_lines({"en": {"held_out": rows}}, {"en": "English"})
    assert any(line.startswith("| English | fake |") for line in lines)
