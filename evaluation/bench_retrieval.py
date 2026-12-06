"""
Retrieval benchmark: BM25 vs dense vs hybrid (RRF), BGE-M3 vs Qwen3-Embedding, Thai and English.

    uv run python evaluation/bench_retrieval.py
    uv run python evaluation/bench_retrieval.py --sets th --models bge-m3 --quick

Each set is a question-answering split with a known answer passage per question:

- th: iapp/iapp_wiki_qa_squad (MIT), validation split.
- th-large: the same Thai validation questions, but the corpus also holds the train and test
  splits' contexts (1,904 passages instead of 190), so the Thai numbers are not saturated by a
  tiny corpus; the gold passage is still the validation context.
- en: rajpurkar/squad (SQuAD v1.1, CC BY-SA 4.0), validation split.

The corpus is the split's unique contexts, each query is a question, and the gold passage is the
context the question was written on. A split with more than --max-questions questions (by more
than CAP_SLACK) is sampled down to --max-questions with --seed, and the report says so.
Texts go through qgen.text.normalize first, as lessons do.

Per language it runs BM25 (qgen.retrieve.BM25Index over qgen.text.words), dense search (Ollama
embeddings in a qgen.retrieve.VectorIndex, Qdrant local mode on disk, no lesson filter) for each
embedder, and hybrid (qgen.retrieve.rrf_fuse of the two top-FUSION_DEPTH lists). Metrics:
recall@1/5/10, MRR@10, index build seconds (tokenize + BM25 build; or embed every passage +
Qdrant upsert) and mean query milliseconds (tokenize + score; or embed one question in one request
+ Qdrant search; hybrid adds both plus fusion). --sweep (on by default) adds RRF_K, fusion depth
and BM25 k1/b tables, computed from the stored candidate lists without new embeddings.

Vectors are cached in data/cache/retrieval/ (git-ignored) with the seconds each one took when it
was made, so a re-run needs no GPU and still reports the measured embedding time. Raw numbers go
to runs/bench_retrieval.json, the tables to evaluation/reports/retrieval.md. Ollama is reached at
qgen.pipeline.DEFAULT_OLLAMA_URL; models are kept loaded only briefly (EMBED_KEEP_ALIVE).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from qgen import retrieve
from qgen.embed import EMBED_ALIASES, EmbeddingCache, Embedder, resolve_model
from qgen.pipeline import DEFAULT_OLLAMA_URL
from qgen.retrieve import BM25Index, VectorIndex, rrf_fuse
from qgen.text import Chunk, normalize, words

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "th": {
        "lang": "th",
        "repo": "iapp/iapp_wiki_qa_squad",
        "revision": "c4e4341d5dca5bbf29e5c00f53e8391050050cd1",
        "file": "data/validation-00000-of-00001.parquet",
        "split": "validation",
        "license": "MIT",
        "name": "iapp_wiki_qa_squad",
        "label": "Thai",
    },
    "th-large": {
        "lang": "th",
        "repo": "iapp/iapp_wiki_qa_squad",
        "revision": "c4e4341d5dca5bbf29e5c00f53e8391050050cd1",
        "file": "data/validation-00000-of-00001.parquet",
        "corpus_files": ["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"],
        "split": "validation",
        "license": "MIT",
        "name": "iapp_wiki_qa_squad, all-splits corpus",
        "label": "Thai, all-splits corpus",
    },
    "en": {
        "lang": "en",
        "repo": "rajpurkar/squad",
        "revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
        "file": "plain_text/validation-00000-of-00001.parquet",
        "split": "validation",
        "license": "CC BY-SA 4.0",
        "name": "SQuAD v1.1",
        "label": "English",
    },
}
"""
Benchmark sets: where the questions come from (Hugging Face dataset repos, pinned to a commit so a
re-run reads the same rows, also offline from the cache) and, for th-large, the extra files whose
contexts join the corpus.
"""

DEFAULT_MODELS = ("bge-m3", "qwen3-embedding")
"""Embedders compared (qgen.embed.EMBED_ALIASES)."""

DEFAULT_MAX_QUESTIONS = 1000
"""Questions per language at most; a larger split is sampled down (and the report says so)."""

CAP_SLACK = 1.2
"""A split is capped only if it has more than CAP_SLACK * max_questions questions."""

CANDIDATE_DEPTH = 100
"""How deep each retriever's stored list goes; the sweeps fuse at most this many per list."""

EMBED_BATCH_SIZE = 32
"""Passages per /api/embed request when building the index (qgen.embed default)."""

EMBED_KEEP_ALIVE = "1m"
"""How long Ollama keeps an embedder loaded after the benchmark's last request (shared GPU)."""

RRF_SWEEP = (0, 1, 3, 10, 30, 60, 100)
"""RRF constants tried in the sweep (0 is a plain sum of reciprocal ranks)."""

DEPTH_SWEEP = (10, 20, 50, 100)
"""Fusion depths tried in the sweep."""

BM25_SWEEP = ((0.9, 0.75), (1.2, 0.4), (1.2, 0.75), (1.2, 0.9), (1.5, 0.75), (2.0, 0.75))
"""(k1, b) pairs tried in the BM25 sweep."""


@dataclass
class QASet:
    """
    One language's benchmark data.

    @param lang "th" or "en"
    @param contexts the corpus: unique normalized contexts, in first-seen order
    @param questions the normalized questions used
    @param gold for each question, the position of its context in contexts
    @param n_questions_total how many questions the split has before any cap
    @param capped true if the questions were sampled down
    """

    lang: str
    contexts: list[str]
    questions: list[str]
    gold: list[int]
    n_questions_total: int
    capped: bool = False


@dataclass
class Run:
    """
    One retriever's results on one language.

    @param method "bm25", "dense" or "hybrid"
    @param embedder the embedding model, None for BM25
    @param ranked per question, candidate positions best first (up to CANDIDATE_DEPTH)
    @param build_s seconds to build the index
    @param query_ms per question, milliseconds to answer it
    @param detail extra timings (embed vs upsert, embed vs search)
    """

    method: str
    embedder: str | None
    ranked: list[list[int]]
    build_s: float
    query_ms: list[float]
    detail: dict[str, float] = field(default_factory=dict)


def download_set(name: str) -> tuple[Path, list[Path], str]:
    """
    Downloads one benchmark set's parquet files into the Hugging Face cache (HF_HOME).

    @param name a DATASETS key
    @return the questions file, the extra corpus files, and the dataset revision (pinned commit)
    """
    from huggingface_hub import hf_hub_download

    spec = DATASETS[name]
    revision = spec["revision"]
    fetch = lambda file: Path(hf_hub_download(  # noqa: E731
        spec["repo"], file, repo_type="dataset", revision=revision))
    return fetch(spec["file"]), [fetch(file) for file in spec.get("corpus_files", [])], revision


def read_qa(path: Path, lang: str, corpus_paths: list[Path] = ()) -> QASet:
    """
    Reads a SQuAD-style parquet file (context, question columns) into a benchmark set.

    @param path the parquet file with the questions
    @param lang "th" or "en"
    @param corpus_paths more parquet files whose contexts join the corpus (after the question
           file's own, so gold positions don't move); their questions are not used
    @return the unique contexts, every question and its gold context position
    @throws ValueError if a file lacks a context or question column
    """
    import pyarrow.parquet as pq

    contexts: list[str] = []
    position: dict[str, int] = {}
    questions: list[str] = []
    gold: list[int] = []
    for file_number, file in enumerate([path, *corpus_paths]):
        table = pq.read_table(file)
        if not {"context", "question"} <= set(table.column_names):
            raise ValueError(f"{file} has no context/question columns: {table.column_names}")
        for context, question in zip(table.column("context").to_pylist(),
                                     table.column("question").to_pylist()):
            context, question = normalize(context or ""), normalize(question or "")
            if not context.strip() or not question.strip():
                continue
            if context not in position:
                position[context] = len(contexts)
                contexts.append(context)
            if file_number == 0:
                questions.append(question)
                gold.append(position[context])
    return QASet(lang, contexts, questions, gold, n_questions_total=len(questions))


def cap_questions(qa: QASet, max_questions: int, seed: int) -> QASet:
    """
    Samples a split's questions down when it has many more than max_questions.

    The corpus is kept whole: only the questions are sampled, in their original order.

    @param qa the full set
    @param max_questions the cap
    @param seed the sampling seed
    @return the same set, or one with max_questions questions and capped=True
    """
    if len(qa.questions) <= max_questions * CAP_SLACK:
        return qa
    keep = sorted(random.Random(seed).sample(range(len(qa.questions)), max_questions))
    return QASet(qa.lang, qa.contexts, [qa.questions[i] for i in keep], [qa.gold[i] for i in keep],
                 qa.n_questions_total, capped=True)


def gold_ranks(ranked: list[list[int]], gold: list[int]) -> list[int | None]:
    """
    @param ranked per question, candidate positions best first
    @param gold per question, the gold position
    @return per question, the 1-based rank of the gold passage, or None if it is not listed
    """
    ranks: list[int | None] = []
    for candidates, answer in zip(ranked, gold, strict=True):
        ranks.append(candidates.index(answer) + 1 if answer in candidates else None)
    return ranks


def metrics(ranks: list[int | None]) -> dict[str, float]:
    """
    @param ranks per question, the gold rank or None
    @return recall@1, @5, @10 and MRR@10 (reciprocal rank, 0 beyond rank 10)
    """
    n = len(ranks) or 1
    hit = lambda k: sum(r is not None and r <= k for r in ranks) / n  # noqa: E731
    return {
        "recall@1": hit(1),
        "recall@5": hit(5),
        "recall@10": hit(10),
        "mrr@10": sum(1 / r for r in ranks if r is not None and r <= 10) / n,
    }


def run_bm25(qa: QASet, *, k1: float = retrieve.BM25_K1, b: float = retrieve.BM25_B,
             corpus_tokens: list[list[str]] | None = None,
             query_tokens: list[list[str]] | None = None) -> Run:
    """
    Runs BM25 on one language.

    @param qa the benchmark set
    @param k1 BM25 k1
    @param b BM25 b
    @param corpus_tokens pre-tokenized contexts (the sweep reuses them), or None to tokenize
    @param query_tokens pre-tokenized questions, or None to tokenize per query (timed)
    @return the candidate lists, build seconds (tokenize + build) and per-query milliseconds
    """
    started = time.perf_counter()
    tokens = corpus_tokens or [words(context, qa.lang) for context in qa.contexts]
    index = BM25Index(tokens, k1=k1, b=b)
    build_s = time.perf_counter() - started
    ranked, query_ms = [], []
    for i, question in enumerate(qa.questions):
        started = time.perf_counter()
        query = query_tokens[i] if query_tokens is not None else words(question, qa.lang)
        ranked.append([position for position, _ in index.top(query, CANDIDATE_DEPTH)])
        query_ms.append((time.perf_counter() - started) * 1000)
    return Run("bm25", None, ranked, build_s, query_ms)


class VectorCache:
    """
    Embeddings on disk, keyed by model, kind and text hash, with the seconds each one took.

    @param path the .npz file
    """

    def __init__(self, path: Path):
        self.path = path
        self.vectors: dict[str, np.ndarray] = {}
        self.seconds: dict[str, float] = {}
        if path.exists():
            data = np.load(path, allow_pickle=False)
            for key, vector, seconds in zip(data["keys"], data["vectors"], data["seconds"]):
                self.vectors[str(key)] = vector
                self.seconds[str(key)] = float(seconds)

    @staticmethod
    def key(text: str) -> str:
        """
        @param text an embedded text
        @return its cache key (SHA-256 hex)
        """
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def save(self) -> None:
        """Writes the cache file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self.vectors)
        np.savez(self.path, keys=np.array(keys), vectors=np.stack([self.vectors[k] for k in keys]),
                 seconds=np.array([self.seconds[k] for k in keys], dtype=np.float64))


class PrecomputedEmbedder:
    """
    Hands VectorIndex.index_chunks vectors that were embedded (and timed) before.

    @param model the model name the vectors come from
    @param vectors text -> vector
    """

    def __init__(self, model: str, vectors: dict[str, np.ndarray]):
        self.model = model
        self._vectors = vectors

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """
        @param texts the texts
        @return their stored vectors
        """
        return np.stack([self._vectors[text] for text in texts])


def embed_passages(embedder: Embedder, texts: list[str], cache: VectorCache,
                   log) -> tuple[dict[str, np.ndarray], float, int]:
    """
    Embeds passages in batches, taking what the cache already has.

    @param embedder the live embedder
    @param texts the passages
    @param cache the passage cache for this model and language
    @param log progress printer
    @return text -> vector, the summed measured seconds, and how many were embedded now
    """
    missing = [t for t in dict.fromkeys(texts) if cache.key(t) not in cache.vectors]
    for start in range(0, len(missing), EMBED_BATCH_SIZE):
        batch = missing[start:start + EMBED_BATCH_SIZE]
        started = time.perf_counter()
        vectors = embedder.embed_documents(batch)
        per_text = (time.perf_counter() - started) / len(batch)
        for text, vector in zip(batch, vectors):
            cache.vectors[cache.key(text)] = vector
            cache.seconds[cache.key(text)] = per_text
        if (start // EMBED_BATCH_SIZE) % 10 == 0:
            log(f"    passages {start + len(batch)}/{len(missing)}")
    if missing:
        cache.save()
    found = {t: cache.vectors[cache.key(t)] for t in texts}
    return found, sum(cache.seconds[cache.key(t)] for t in dict.fromkeys(texts)), len(missing)


def embed_questions(embedder: Embedder, texts: list[str], cache: VectorCache,
                    log) -> tuple[np.ndarray, list[float], int]:
    """
    Embeds each question in its own request, as the app embeds a query, and times each one.

    @param embedder the live embedder
    @param texts the questions
    @param cache the question cache for this model and language
    @param log progress printer
    @return the (n, dim) vectors, milliseconds per question, and how many were embedded now
    """
    embedded = 0
    for i, text in enumerate(texts):
        key = cache.key(text)
        if key in cache.vectors:
            continue
        started = time.perf_counter()
        cache.vectors[key] = embedder.embed_queries([text])[0]
        cache.seconds[key] = time.perf_counter() - started
        embedded += 1
        if embedded % 200 == 0:
            log(f"    questions {i + 1}/{len(texts)}")
            cache.save()
    if embedded:
        cache.save()
    vectors = np.stack([cache.vectors[cache.key(t)] for t in texts])
    return vectors, [cache.seconds[cache.key(t)] * 1000 for t in texts], embedded


def run_dense(qa: QASet, model: str, base_url: str, cache_dir: Path, work_dir: Path, log) -> Run:
    """
    Runs dense retrieval for one embedder on one language, through Qdrant local mode on disk.

    @param qa the benchmark set
    @param model the embedder alias or name
    @param base_url the Ollama address
    @param cache_dir where vector caches live
    @param work_dir where the temporary Qdrant folder goes
    @param log progress printer
    @return the candidate lists; build seconds = measured embedding seconds + upsert seconds;
            query milliseconds = one-request embedding + Qdrant search
    """
    name = resolve_model(model)
    slug = retrieve.collection_name(name)
    passage_cache = VectorCache(cache_dir / f"{qa.lang}-{slug}-passages.npz")
    question_cache = VectorCache(cache_dir / f"{qa.lang}-{slug}-questions.npz")
    embedder = Embedder(name, base_url, keep_alive=EMBED_KEEP_ALIVE, cache=EmbeddingCache(0))
    try:
        log(f"  {name}: embedding {len(qa.contexts)} passages")
        vectors, embed_s, new_passages = embed_passages(embedder, qa.contexts, passage_cache, log)
        log(f"  {name}: embedding {len(qa.questions)} questions, one request each")
        query_vectors, embed_ms, new_questions = embed_questions(
            embedder, qa.questions, question_cache, log)
    finally:
        embedder.close()

    chunks = [Chunk(f"bench-{qa.lang}", i, 0, len(text), text, None, 0)
              for i, text in enumerate(qa.contexts)]
    with tempfile.TemporaryDirectory(dir=work_dir) as folder:
        index = VectorIndex(Path(folder) / "qdrant")
        try:
            report = index.index_chunks(chunks, PrecomputedEmbedder(name, vectors))
            ranked, search_ms = [], []
            for vector in query_vectors:
                started = time.perf_counter()
                found = index.search(name, vector, limit=CANDIDATE_DEPTH)
                search_ms.append((time.perf_counter() - started) * 1000)
                ranked.append([chunk_index for _, chunk_index, _ in found])
        finally:
            index.close()
    query_ms = [e + s for e, s in zip(embed_ms, search_ms)]
    return Run("dense", name, ranked, embed_s + report.upsert_s, query_ms, {
        "embed_s": embed_s, "upsert_s": report.upsert_s,
        "embed_ms": statistics.fmean(embed_ms), "search_ms": statistics.fmean(search_ms),
        "embedded_now": new_passages + new_questions,
    })


def fuse(bm25: Run, dense: Run, *, rrf_k: int = retrieve.RRF_K,
         depth: int = retrieve.FUSION_DEPTH) -> Run:
    """
    Fuses BM25 and dense lists per question with RRF, as qgen.retrieve.Retriever does.

    @param bm25 the BM25 run
    @param dense the dense run
    @param rrf_k the RRF constant
    @param depth candidates taken from each list
    @return the hybrid run; build seconds and query milliseconds are the two runs' sums plus the
            fusion time
    """
    ranked, query_ms = [], []
    for b_list, d_list, b_ms, d_ms in zip(bm25.ranked, dense.ranked, bm25.query_ms, dense.query_ms):
        started = time.perf_counter()
        fused = rrf_fuse({"bm25": b_list[:depth], "dense": d_list[:depth]}, k=rrf_k)
        ranked.append([position for position, _ in fused[:CANDIDATE_DEPTH]])
        query_ms.append(b_ms + d_ms + (time.perf_counter() - started) * 1000)
    return Run("hybrid", dense.embedder, ranked, bm25.build_s + dense.build_s, query_ms)


def ollama_version(base_url: str) -> str | None:
    """
    @param base_url the Ollama address
    @return the server's version string, or None if it can't be read
    """
    import httpx

    try:
        return httpx.get(f"{base_url}/api/version", timeout=5).json().get("version")
    except (httpx.HTTPError, ValueError):
        return None


def summarize(run: Run, gold: list[int]) -> dict[str, Any]:
    """
    @param run a run
    @param gold the gold positions
    @return its metrics and costs, JSON-ready
    """
    return {"method": run.method, "embedder": run.embedder, **metrics(gold_ranks(run.ranked, gold)),
            "build_s": run.build_s, "query_ms": statistics.fmean(run.query_ms) if run.query_ms else 0,
            "detail": run.detail}


def sweeps(qa: QASet, bm25: Run, dense_runs: list[Run]) -> dict[str, Any]:
    """
    The tuning tables: RRF_K and fusion depth for each embedder, BM25 k1/b.

    @param qa the benchmark set
    @param bm25 the default BM25 run
    @param dense_runs the dense runs
    @return {"rrf_k": [...], "depth": [...], "bm25": [...]} rows with MRR@10 and recall@10
    """
    out: dict[str, Any] = {"rrf_k": [], "depth": [], "bm25": []}
    for dense in dense_runs:
        for k in RRF_SWEEP:
            m = metrics(gold_ranks(fuse(bm25, dense, rrf_k=k).ranked, qa.gold))
            out["rrf_k"].append({"embedder": dense.embedder, "rrf_k": k, **m})
        for depth in DEPTH_SWEEP:
            m = metrics(gold_ranks(fuse(bm25, dense, depth=depth).ranked, qa.gold))
            out["depth"].append({"embedder": dense.embedder, "depth": depth, **m})
    corpus = [words(context, qa.lang) for context in qa.contexts]
    queries = [words(question, qa.lang) for question in qa.questions]
    for k1, b in BM25_SWEEP:
        m = metrics(gold_ranks(run_bm25(qa, k1=k1, b=b, corpus_tokens=corpus,
                                        query_tokens=queries).ranked, qa.gold))
        out["bm25"].append({"k1": k1, "b": b, **m})
    return out


def held_out_rrf(qa: QASet, bm25: Run, dense_runs: list[Run], seed: int) -> list[dict[str, Any]]:
    """
    Two-fold check of the RRF constant: k is picked on one half of the questions, scored on the other.

    The RRF sweep picks k on the same questions it reports, which flatters the winner. Here the
    questions are split in two at random; k is chosen by MRR@10 on one half (ties go to the larger,
    more conventional k) and measured on the other half, then the halves swap. Each row also gives
    k = 60 and each retriever alone on the same held-out half, so the hybrid's advantage is
    measured without tuning on the answers.

    @param qa the benchmark set
    @param bm25 the default BM25 run
    @param dense_runs the dense runs
    @param seed seed of the random split
    @return one row per embedder and fold: the chosen k and the held-out MRR@10 of hybrid with it,
            of hybrid with k = 60, of BM25 alone and of dense alone
    """
    order = list(range(len(qa.questions)))
    random.Random(seed).shuffle(order)
    halves = (sorted(order[: len(order) // 2]), sorted(order[len(order) // 2:]))

    def mrr(ranks: list[int | None], positions: list[int]) -> float:
        return metrics([ranks[i] for i in positions])["mrr@10"]

    bm25_ranks = gold_ranks(bm25.ranked, qa.gold)
    rows = []
    for dense in dense_runs:
        dense_ranks = gold_ranks(dense.ranked, qa.gold)
        by_k = {k: gold_ranks(fuse(bm25, dense, rrf_k=k).ranked, qa.gold) for k in RRF_SWEEP}
        for fold, (tune, test) in enumerate((halves, halves[::-1])):
            chosen = max(RRF_SWEEP, key=lambda k: (mrr(by_k[k], tune), k))
            rows.append({"embedder": dense.embedder, "fold": fold, "chosen_k": chosen,
                         "n_test": len(test), "hybrid_chosen": mrr(by_k[chosen], test),
                         "hybrid_k60": mrr(by_k[60], test), "bm25": mrr(bm25_ranks, test),
                         "dense": mrr(dense_ranks, test)})
    return rows


def held_out_lines(results: dict[str, Any], label: dict[str, str]) -> list[str]:
    """
    The report section for held_out_rrf: per set and embedder, the k each fold chose and the
    held-out MRR@10 averaged over the two folds.

    @param results per benchmark set, with "held_out" rows
    @param label display name per set
    @return Markdown lines (empty when no set has the check)
    """
    sets = [name for name in results if results[name].get("held_out")]
    if not sets:
        return []
    lines = ["", "## Held-out check of the RRF constant", "",
             "The questions of each set are split in two at random; RRF k is chosen on one half by "
             "MRR@10 and scored on the other half, then the halves swap. The numbers are held-out "
             "MRR@10, averaged over the two folds, so no figure here was tuned on its own questions.",
             "", "| Set | Embedder | k chosen (fold 1, fold 2) | Hybrid, chosen k | Hybrid, k = 60 "
             "| BM25 | Dense |", "|---|---|---|---:|---:|---:|---:|"]
    wins_vs_bm25 = wins_vs_60 = cells = 0
    for name in sets:
        for model in sorted({row["embedder"] for row in results[name]["held_out"]}):
            folds = [row for row in results[name]["held_out"] if row["embedder"] == model]
            mean = {key: statistics.fmean(row[key] for row in folds)
                    for key in ("hybrid_chosen", "hybrid_k60", "bm25", "dense")}
            cells += 1
            wins_vs_bm25 += mean["hybrid_chosen"] > mean["bm25"]
            wins_vs_60 += mean["hybrid_chosen"] > mean["hybrid_k60"]
            lines.append(f"| {label[name]} | {model} | {', '.join(str(row['chosen_k']) for row in folds)} "
                         f"| {mean['hybrid_chosen']:.3f} | {mean['hybrid_k60']:.3f} | {mean['bm25']:.3f} "
                         f"| {mean['dense']:.3f} |")
    lines += ["", f"With k chosen on the other half, hybrid beats BM25 alone in {wins_vs_bm25} of "
              f"{cells} (set, embedder) cells and beats hybrid with k = 60 in {wins_vs_60} of {cells}."]
    return lines


def _f(value: float) -> str:
    """
    @param value a metric in [0, 1]
    @return it with three decimals
    """
    return f"{value:.3f}"


def results_table(rows: list[dict[str, Any]]) -> list[str]:
    """
    @param rows summarize() rows of one language
    @return Markdown table lines, best MRR@10 in bold
    """
    best = max(row["mrr@10"] for row in rows)
    lines = ["| method | embedder | R@1 | R@5 | R@10 | MRR@10 | index build s | query ms |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        mrr = _f(row["mrr@10"])
        mrr = f"**{mrr}**" if row["mrr@10"] == best else mrr
        lines.append(f"| {row['method']} | {row['embedder'] or '-'} | {_f(row['recall@1'])} | "
                     f"{_f(row['recall@5'])} | {_f(row['recall@10'])} | {mrr} | "
                     f"{row['build_s']:.1f} | {row['query_ms']:.1f} |")
    return lines


def findings(results: dict[str, Any]) -> list[str]:
    """
    Writes the "what this means" sentences from the numbers, so a re-run keeps them true.

    @param results the benchmark results per set
    @return about five sentences: the winner per set, hybrid against each retriever on its own, the
            embedder comparison, the RRF k sweep, and where a query's time goes
    """
    sets = [name for name in DATASETS if name in results]
    label = {name: spec["label"] for name, spec in DATASETS.items()}
    default = resolve_model("bge-m3")
    other = [m for m in {r["embedder"] for name in sets for r in results[name]["rows"]}
             if m not in (None, default)]
    metric_names = ("recall@1", "recall@5", "recall@10", "mrr@10")

    def row(name: str, method: str, model: str | None) -> dict[str, Any] | None:
        """
        @param name a benchmark set
        @param method "bm25", "dense" or "hybrid"
        @param model the embedder, None for BM25
        @return that row of the set's results, or None
        """
        return next((r for r in results[name]["rows"] if r["method"] == method
                     and r["embedder"] == model), None)

    triples = [(name, row(name, "hybrid", default), row(name, "dense", default),
                row(name, "bm25", None)) for name in sets]
    triples = [t for t in triples if all(t[1:])]
    sentences = []
    if triples:
        best_everywhere = all(h["mrr@10"] >= max(d["mrr@10"], b["mrr@10"])
                              for _, h, d, b in triples)
        numbers = "; ".join(f"{label[n]} {h['mrr@10']:.3f} vs {d['mrr@10']:.3f} dense and "
                            f"{b['mrr@10']:.3f} BM25" for n, h, d, b in triples)
        verdict = ("the best MRR@10 of the three methods in every set" if best_everywhere else
                   "this MRR@10, not the best of the three methods in every set")
        sentences.append(f"Hybrid with {default} has {verdict} ({numbers}).")
        not_below_dense = all(h[m] >= d[m] for _, h, d, _ in triples for m in metric_names)
        bm25_gaps = [h["mrr@10"] - b["mrr@10"] for _, h, _, b in triples]
        dense_text = ("is at least as good as dense by itself on every metric in every set, which is "
                      "why single-lesson topic mode now ranks with hybrid instead of the dense "
                      "rank_chunks" if not_below_dense else
                      "is below dense by itself on some metric, so single-lesson topic mode should "
                      "keep the dense rank_chunks")
        sentences.append(
            f"Hybrid {dense_text}; BM25 by itself trails it by {min(bm25_gaps):.3f} to "
            f"{max(bm25_gaps):.3f} MRR@10, and dense by itself is below BM25 in "
            f"{sum(d['mrr@10'] < b['mrr@10'] for _, _, d, b in triples)} of {len(triples)} "
            "sets, so neither single retriever is safe in both languages.")
    for model in other:
        pairs = [(row(n, method, default), row(n, method, model)) for n in sets
                 for method in ("dense", "hybrid")]
        pairs = [(a, b) for a, b in pairs if a and b]
        wins = sum(a["mrr@10"] > b["mrr@10"] for a, b in pairs)
        ties = sum(a["mrr@10"] == b["mrr@10"] for a, b in pairs)
        losses = [f"{label[n]} {method} {b['mrr@10']:.3f} vs {a['mrr@10']:.3f}"
                  for n in sets for method in ("dense", "hybrid")
                  for a, b in [(row(n, method, default), row(n, method, model))]
                  if a and b and b["mrr@10"] > a["mrr@10"]]
        build = [(n, row(n, "dense", default), row(n, "dense", model)) for n in sets]
        build = [(n, a, b) for n, a, b in build if a and b]
        slowest = max(build, key=lambda t: t[1]["detail"].get("embed_s", 0)) if build else None
        speed = (f"; embedding the {results[slowest[0]]['setup']['n_contexts']:,} passages of "
                 f"{label[slowest[0]]} took {slowest[1]['detail']['embed_s']:.0f} s with {default} "
                 f"and {slowest[2]['detail']['embed_s']:.0f} s with {model}") if slowest else ""
        exceptions = f" (the exception: {'; '.join(losses)})" if losses else ""
        sentences.append(
            f"{default} beats {model} on MRR@10 in {wins} of {len(pairs)} (set, method) pairs"
            f"{f' and ties {ties}' if ties else ''}{exceptions}{speed}, so {default} stays the job "
            "embedder; it is also the model the duplicate-check thresholds were set with.")
    rrf_rows = [results[n]["sweeps"]["rrf_k"] for n in sets if "sweeps" in results[n]]
    if rrf_rows:
        means = {}
        for k in RRF_SWEEP:
            values = [r["mrr@10"] for rows in rrf_rows for r in rows if r["rrf_k"] == k]
            means[k] = statistics.fmean(values)
        best_k = max(means, key=lambda k: (round(means[k], 6), -k))
        near = [k for k in RRF_SWEEP if means[best_k] - means[k] <= 0.001]
        gains = []
        for n in sets:
            if "sweeps" not in results[n]:
                continue
            at = {r["rrf_k"]: r["mrr@10"] for r in results[n]["sweeps"]["rrf_k"]
                  if r["embedder"] == default}
            if retrieve.RRF_K in at and 60 in at:
                gains.append(f"{at[retrieve.RRF_K] - at[60]:+.3f} {label[n]}")
        near_text = ", ".join(str(k) for k in near)
        sentences.append(
            f"Small RRF constants work best here: over the sweep's {len(rrf_rows) * 2} columns, "
            f"k = {near_text} {'are' if len(near) > 1 else 'is'} within 0.001 of the best mean "
            f"MRR@10 ({means[best_k]:.3f}, against {means[60]:.3f} for the usual 60), and the "
            f"code's k = {retrieve.RRF_K} moves {default} hybrid by {', '.join(gains)} against 60; "
            "k was picked on these same questions, so the hybrid rows are slightly optimistic.")
    costs = [(n, row(n, "hybrid", default), row(n, "dense", default), row(n, "bm25", None))
             for n in sets]
    costs = [c for c in costs if all(c[1:])]
    if costs:
        query = [c[1]["query_ms"] for c in costs]
        embed = [c[2]["detail"].get("embed_ms", 0) for c in costs]
        biggest = max(costs, key=lambda c: c[2]["build_s"])
        span = lambda values: (f"{min(values):.0f}" if round(min(values)) == round(max(values))  # noqa: E731
                               else f"{min(values):.0f}-{max(values):.0f}")
        sentences.append(
            f"A hybrid query takes {span(query)} ms, of which {span(embed)} ms is embedding the "
            f"question (BM25 by itself: "
            f"{max(c[3]['query_ms'] for c in costs):.1f} ms), and embedding is most of building "
            f"the dense index ({biggest[2]['detail']['embed_s']:.0f} of "
            f"{biggest[2]['build_s']:.0f} s for {label[biggest[0]]}), so the embedder call is "
            "what to cut when retrieval is slow.")
    return sentences


def write_report(path: Path, results: dict[str, Any], meta: dict[str, Any]) -> None:
    """
    Writes evaluation/reports/retrieval.md.

    @param path the report file
    @param results per benchmark set: setup, rows and sweeps
    @param meta run facts: date, Ollama version, models, options
    """
    label = {name: spec["label"] for name, spec in DATASETS.items()}
    lines = [
        "# Retrieval benchmark: BM25 vs dense vs hybrid",
        "",
        f"Made by `evaluation/bench_retrieval.py` on {meta['date']}; raw numbers in "
        "`runs/bench_retrieval.json`. docs/architecture.md stage 5 (retrieve) is measured by recall@k and MRR;"
        " this is that measurement.",
        "",
        "## Setup",
        "",
        "| | " + " | ".join(label[lang] for lang in results) + " |",
        "|---|" + "---|" * len(results),
    ]
    setup_rows = [
        ("dataset", lambda s: f"`{s['repo']}` ({s['license']}), {s['split']} questions, "
                              f"revision `{s['revision'][:7]}`"),
        ("corpus (passages)", lambda s: f"{s['n_contexts']:,} unique contexts"
                                        f"{' of all splits' if s.get('corpus_files') else ''}, "
                                        f"mean {s['context_chars']:.0f} characters"),
        ("questions", lambda s: (f"{s['n_questions']:,} of {s['n_questions_total']:,}, sampled "
                                 f"with seed {meta['seed']} (capped)" if s["capped"] else
                                 f"all {s['n_questions']:,}")),
    ]
    for name, cell in setup_rows:
        lines.append(f"| {name} | " + " | ".join(cell(results[lang]["setup"]) for lang in results)
                     + " |")
    lines += [
        "",
        "- Gold = the context the question was written on; recall@k = share of questions whose "
        "gold passage is in the top k; MRR@10 = mean of 1/rank, 0 beyond rank 10.",
        "- Texts go through `qgen.text.normalize` first. BM25 tokens are `qgen.text.words` (Thai: "
        f"newmm words; English: lower-cased words), k1 = {retrieve.BM25_K1}, b = {retrieve.BM25_B}.",
        f"- Dense: Ollama {meta['ollama'] or '(version unknown)'} at `{meta['base_url']}`; "
        f"passages through `embed_documents` in batches of {EMBED_BATCH_SIZE}, each question "
        "through `embed_queries` in its own request (Qwen3-Embedding gets its query instruction, "
        "BGE-M3 none). Vectors in Qdrant local mode on disk, searched without a lesson filter.",
        f"- Hybrid: reciprocal rank fusion, k = {retrieve.RRF_K}, of each retriever's top "
        f"{retrieve.FUSION_DEPTH}.",
        "- Index build s: BM25 = tokenize + build; dense = embed every passage (measured when the "
        "vectors were made; they are cached) + Qdrant upsert; hybrid = both. Query ms: mean per "
        "question; dense = one embedding request + Qdrant search; hybrid = BM25 + dense + fusion.",
        "- Hardware: RTX 4060 8 GB shared with other processes, so milliseconds vary between "
        "runs; recall and MRR do not.",
    ]
    if "th-large" in results:
        lines.append("- Thai, all-splits corpus: the same validation questions, searched among the "
                     "contexts of the train, validation and test splits, because 190 passages "
                     "leave every method near the ceiling. The task's split-only Thai set is "
                     "reported too.")
    if any(results[lang]["setup"]["capped"] for lang in results):
        lines.append(f"- Cap: a split with more than {CAP_SLACK:g} x {meta['max_questions']:,} "
                     f"questions is sampled down to {meta['max_questions']:,} questions; the "
                     "corpus stays whole.")
    for lang in results:
        setup = results[lang]["setup"]
        lines += ["", f"## {label[lang]}: {setup['name']} ({setup['n_questions']:,} questions, "
                      f"{setup['n_contexts']:,} passages)", ""]
        lines += results_table(results[lang]["rows"])
        detail = [r for r in results[lang]["rows"] if r["method"] == "dense"]
        if detail:
            lines.append("")
            lines.append("Dense cost split: " + "; ".join(
                f"{r['embedder']} embed {r['detail']['embed_s']:.1f} s + upsert "
                f"{r['detail']['upsert_s']:.1f} s, query = embed {r['detail']['embed_ms']:.1f} ms + "
                f"search {r['detail']['search_ms']:.1f} ms" for r in detail) + ".")
    if all("sweeps" in results[lang] for lang in results):
        lines += ["", "## Sweeps (MRR@10 / recall@10)", "",
                  "Computed from the stored candidate lists; no new embeddings.", ""]
        models = sorted({row["embedder"] for lang in results
                         for row in results[lang]["sweeps"]["rrf_k"]})
        header = "| " + " | ".join(f"{label[lang]} {m}" for lang in results for m in models) + " |"
        for title, key, values in (("RRF k", "rrf_k", RRF_SWEEP),
                                   ("fusion depth", "depth", DEPTH_SWEEP)):
            lines += [f"| {title} " + header, "|---:|" + "---:|" * (len(results) * len(models))]
            for value in values:
                cells = []
                for lang in results:
                    for m in models:
                        r = next(x for x in results[lang]["sweeps"][key]
                                 if x["embedder"] == m and x[key] == value)
                        cells.append(f"{r['mrr@10']:.3f} / {r['recall@10']:.3f}")
                lines.append(f"| {value} | " + " | ".join(cells) + " |")
            lines.append("")
        lines += ["| BM25 k1, b | " + " | ".join(label[lang] for lang in results) + " |",
                  "|---|" + "---:|" * len(results)]
        for k1, b in BM25_SWEEP:
            cells = []
            for lang in results:
                r = next(x for x in results[lang]["sweeps"]["bm25"] if x["k1"] == k1 and x["b"] == b)
                cells.append(f"{r['mrr@10']:.3f} / {r['recall@10']:.3f}")
            lines.append(f"| {k1}, {b} | " + " | ".join(cells) + " |")
    lines += held_out_lines(results, label)
    lines += ["", "## What this means for our defaults", ""]
    lines.append(" ".join(findings(results)))
    lines += [""] + [f"Defaults in the code: {note}" for note in meta.get("defaults_note", [])]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sets", nargs="+", default=list(DATASETS), choices=list(DATASETS),
                        help="benchmark sets (th, th-large, en)")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS),
                        help=f"embedders (aliases: {', '.join(EMBED_ALIASES)})")
    parser.add_argument("--max-questions", type=int, default=DEFAULT_MAX_QUESTIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="50 questions per language (smoke)")
    parser.add_argument("--no-sweep", action="store_true", help="skip the tuning tables")
    parser.add_argument("--base-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "cache" / "retrieval")
    parser.add_argument("--out", type=Path, default=ROOT / "evaluation" / "reports" / "retrieval.md")
    parser.add_argument("--json", type=Path, default=ROOT / "runs" / "bench_retrieval.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Runs the benchmark and writes the report.

    @param argv command-line arguments, or None for sys.argv
    @return the exit status
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    max_questions = 50 if args.quick else args.max_questions
    log = lambda message: print(message, file=sys.stderr, flush=True)  # noqa: E731
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for name in args.sets:
        spec = DATASETS[name]
        path, corpus_paths, revision = download_set(name)
        qa = cap_questions(read_qa(path, spec["lang"], corpus_paths), max_questions, args.seed)
        log(f"{name}: {len(qa.questions)} questions ({qa.n_questions_total} in the split), "
            f"{len(qa.contexts)} passages")
        bm25 = run_bm25(qa)
        runs = [bm25]
        dense_runs = []
        for model in args.models:
            dense = run_dense(qa, model, args.base_url, args.cache_dir, args.cache_dir, log)
            dense_runs.append(dense)
            runs += [dense, fuse(bm25, dense)]
        results[name] = {
            "setup": {**spec, "revision": revision, "n_contexts": len(qa.contexts),
                      "context_chars": statistics.fmean(len(c) for c in qa.contexts),
                      "n_questions": len(qa.questions), "n_questions_total": qa.n_questions_total,
                      "capped": qa.capped},
            "rows": [summarize(run, qa.gold) for run in runs],
        }
        if not args.no_sweep:
            results[name]["sweeps"] = sweeps(qa, bm25, dense_runs)
            results[name]["held_out"] = held_out_rrf(qa, bm25, dense_runs, args.seed)
        for row in results[name]["rows"]:
            log(f"  {row['method']:<6} {row['embedder'] or '-':<22} R@1 {row['recall@1']:.3f} "
                f"R@5 {row['recall@5']:.3f} R@10 {row['recall@10']:.3f} MRR {row['mrr@10']:.3f} "
                f"build {row['build_s']:.1f}s query {row['query_ms']:.1f}ms")
    meta = {"date": date.today().isoformat(), "ollama": ollama_version(args.base_url),
            "base_url": args.base_url, "seed": args.seed, "max_questions": max_questions,
            "models": [resolve_model(m) for m in args.models],
            "rrf_k": retrieve.RRF_K, "fusion_depth": retrieve.FUSION_DEPTH,
            "bm25": {"k1": retrieve.BM25_K1, "b": retrieve.BM25_B}}
    meta["defaults_note"] = defaults_note()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"meta": meta, "results": results}, ensure_ascii=False,
                                    indent=1), encoding="utf-8")
    write_report(args.out, results, meta)
    log(f"wrote {args.out} and {args.json}")
    return 0


def defaults_note() -> list[str]:
    """
    @return the sentences that say which defaults the code uses, read from the code itself
    """
    from qgen import pipeline

    return [f"library search mode `{retrieve.DEFAULT_MODE}` with RRF k = "
            f"{retrieve.RRF_K} over the top {retrieve.FUSION_DEPTH} of each retriever, "
            f"single-lesson topic ranking `{pipeline.TOPIC_RETRIEVAL}`, and the job embedder "
            f"`{pipeline.JobRequest.__dataclass_fields__['embedder'].default}`."]


if __name__ == "__main__":
    sys.exit(main())
