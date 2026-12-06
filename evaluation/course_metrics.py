"""
Course-metric extensions: ranking, classification, tokenizer and parameter-count metrics computed
from results the project already stores. No model is asked for anything and no GPU is used.

    uv run python evaluation/course_metrics.py
    uv run python evaluation/course_metrics.py --sections retrieval checker
    uv run python evaluation/course_metrics.py --adapter-config <adapter folder>/adapter_config.json

Sections:

- retrieval: nDCG@10, MAP@10, P@5 next to recall@K and MRR@10 for BM25, dense and hybrid on each
  benchmark set. The per-query ranks are recomputed with evaluation/bench_retrieval.py's own
  functions from the cached vectors in the retrieval cache (data/cache/retrieval/ by default); if
  a vector is missing the section stops and says so (the embedder is never called). Also the gain
  per added candidate, delta M / (b - a), over the fusion-depth sweep.
- checker: confusion matrix per check and language with precision, recall and F1 for "fail" as
  the positive class, against the DeepSeek V4 Pro labels stored by the checker calibration
  (runs/calibration/) and the checker comparison (runs/checker_comparison/). The sample, the subset
  and the weights back to the scorecard pool come from calibrate_checker.py and
  compare_checkers.py themselves.
- tokens: fertility (Qwen3 BPE tokens per word: PyThaiNLP words for Thai, whitespace words for
  English) and compression (characters per token) over the 40 frozen test lessons, with
  measure_tokens.py's normalization and token count.
- lora: LoRA trainable parameters from the adapter config (or the fine-tune card's values) and the
  base model config, checked against the card's figure; perplexity = e^loss from the card's losses.

Inputs: the evaluation scripts, the test lessons and the fine-tune card are read from this
repository. The stored results (runs/bench_retrieval.json, runs/calibration/,
runs/checker_comparison/ and the scorecard runs the checker sample was drawn from) are read from
the run folder: --runs-dir or QGEN_COURSE_METRICS_RUNS, default runs/ in the repository. The
retrieval vectors are read from --retrieval-cache or QGEN_RETRIEVAL_CACHE, default
data/cache/retrieval/ in the repository. Both are git-ignored and only read, so they can point at a
checkout that already holds the results. HF_HOME chooses the Hugging Face cache (benchmark parquet
files, tokenizer and config files). Set HF_HUB_OFFLINE=1 to read only what is cached.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import statistics
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
"""The repository root: the evaluation scripts, test lessons and fine-tune card are read here."""

RUNS_ENV = "QGEN_COURSE_METRICS_RUNS"
"""Environment variable that moves the run folder the stored results are read from."""

RETRIEVAL_CACHE_ENV = "QGEN_RETRIEVAL_CACHE"
"""Environment variable that moves the retrieval vector cache."""

DEFAULT_RUNS_DIR = ROOT / "runs"
"""Default run folder (git-ignored)."""

DEFAULT_RETRIEVAL_CACHE = ROOT / "data" / "cache" / "retrieval"
"""Default retrieval vector cache (git-ignored; evaluation/bench_retrieval.py writes it)."""

SECTIONS = ("retrieval", "checker", "tokens", "lora")
"""Report sections, in report order."""

RANK_CUTOFF = 10
"""K of nDCG@K, MAP@K and MRR@K."""

PRECISION_K = 5
"""K of P@K."""

RECALL_KS = (1, 5, 10)
"""K values of recall@K (the retrieval benchmark's own)."""

SMALL_GAIN = 0.01
"""A depth-sweep MRR@10 change at most this large is called negligible in the report."""

COMPARISON_TARGET = 300
"""Subset size the checker comparison was run with (its report: 300 items of 560)."""

COMPARISON_CHECKERS = ("gemma-stored", "gemma-rerun", "qwen3", "typhoon")
"""Checker labels of the comparison, in report order (the stored verdicts first)."""

TOKENIZER_REPO = "typhoon-ai/typhoon2.5-qwen3-4b"
"""The generator's tokenizer (measure_tokens.GENERATOR_TOKENIZER)."""

TOKENIZER_REVISION = "ce0a7416fe82d4404b2b4a253ce3ac095ab1252c"
"""
Pinned revision of TOKENIZER_REPO: the base revision the fine-tune card names. measure_tokens.py
itself pins none, so this one is used for both the tokenizer and the base config.
"""

ALL_LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
"""The linear layers of a Qwen3 decoder block ("all linear layers" in the fine-tune card)."""

SOURCE_NAMES = {
    "bench_script": "evaluation/bench_retrieval.py",
    "bench_json": "runs/bench_retrieval.json",
    "vector_cache": "data/cache/retrieval/",
    "calibration": "runs/calibration/progress.jsonl",
    "calibration_script": "evaluation/calibrate_checker.py",
    "calibration_report": "evaluation/reports/checker_calibration.md",
    "comparison": "runs/checker_comparison/<checker>.jsonl",
    "comparison_script": "evaluation/compare_checkers.py",
    "comparison_report": "evaluation/reports/checker_comparison.md",
    "lessons": "data/test/lessons/",
    "token_script": "evaluation/measure_tokens.py",
    "token_report": "evaluation/reports/token_ratio.md",
    "finetune_card": "training/cards/finetune_run.md",
}
"""How the report names each source: repository-relative, in the repository's layout."""

SCRIPT_DIR = ROOT / "evaluation"
"""Folder of the evaluation scripts this module reuses."""

FINETUNE_CARD = ROOT / "training" / "cards" / "finetune_run.md"
"""The fine-tune card: LoRA settings, losses and the trainable-parameter figure."""


# ---------------------------------------------------------------------------------------------
# Ranking metrics


def precision_at_k(relevant_ranks: Sequence[int], k: int) -> float:
    """
    Computes precision at a cut-off.

    @param relevant_ranks the 1-based ranks of a query's relevant passages that were retrieved
    @param k the cut-off
    @return the share of the top k that is relevant
    @throws ValueError if k < 1
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    return sum(1 for r in relevant_ranks if r <= k) / k


def average_precision_at_k(relevant_ranks: Sequence[int], n_relevant: int, k: int) -> float:
    """
    AP@k: the mean of precision@rank over the relevant passages found in the top k, divided by
    min(n_relevant, k).

    @param relevant_ranks the 1-based ranks of a query's relevant passages that were retrieved
    @param n_relevant how many relevant passages the query has
    @param k the cut-off
    @return AP@k in [0, 1]; 0 when the query has no relevant passage
    """
    hits = sorted(r for r in relevant_ranks if r <= k)
    if n_relevant <= 0:
        return 0.0
    total = sum((i + 1) / r for i, r in enumerate(hits))
    return total / min(n_relevant, k)


def ndcg_at_k(relevant_ranks: Sequence[int], n_relevant: int, k: int) -> float:
    """
    Binary-relevance nDCG@k: DCG = sum of 1 / log2(rank + 1) over the relevant passages in the
    top k, divided by the DCG of an ideal ranking.

    @param relevant_ranks the 1-based ranks of a query's relevant passages that were retrieved
    @param n_relevant how many relevant passages the query has
    @param k the cut-off
    @return nDCG@k in [0, 1]; 0 when the query has no relevant passage
    """
    if n_relevant <= 0:
        return 0.0
    dcg = sum(1 / math.log2(r + 1) for r in relevant_ranks if r <= k)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg / ideal


def rank_metrics(ranks: Sequence[int | None]) -> dict[str, float]:
    """
    All ranking metrics for queries with exactly one relevant passage each.

    @param ranks per query, the 1-based rank of its relevant passage, or None if not retrieved
    @return recall@1/5/10, mrr@10, map@10, ndcg@10, p@5 and p@5_ceiling (1/K, the most P@K can
            reach with one relevant passage per query); every value is 0 for no queries
    """
    n = len(ranks) or 1
    lists = [[] if r is None else [r] for r in ranks]
    out = {f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in RECALL_KS}
    out[f"mrr@{RANK_CUTOFF}"] = sum(1 / r for r in ranks
                                    if r is not None and r <= RANK_CUTOFF) / n
    out[f"map@{RANK_CUTOFF}"] = sum(average_precision_at_k(x, 1, RANK_CUTOFF) for x in lists) / n
    out[f"ndcg@{RANK_CUTOFF}"] = sum(ndcg_at_k(x, 1, RANK_CUTOFF) for x in lists) / n
    out[f"p@{PRECISION_K}"] = sum(precision_at_k(x, PRECISION_K) for x in lists) / n
    out[f"p@{PRECISION_K}_ceiling"] = 1 / PRECISION_K
    return out


def gain_per_candidate(points: Sequence[tuple[int, float]]) -> list[dict[str, float]]:
    """
    The gain per added candidate between neighbouring points of a depth sweep.

    @param points (depth, metric value) pairs
    @return per neighbouring pair, sorted by depth: from (a), to (b), delta (M(b) - M(a)) and
            per_candidate (delta / (b - a))
    @throws ValueError if two points share a depth
    """
    ordered = sorted(points)
    out = []
    for (a, ma), (b, mb) in zip(ordered, ordered[1:]):
        if a == b:
            raise ValueError(f"depth {a} appears twice")
        out.append({"from": a, "to": b, "delta": mb - ma, "per_candidate": (mb - ma) / (b - a)})
    return out


# ---------------------------------------------------------------------------------------------
# Classification metrics


@dataclass
class Confusion:
    """
    A weighted 2 x 2 table with "fail" as the positive class.

    @param tp checker fail, judge fail
    @param fp checker fail, judge pass
    @param fn checker pass, judge fail
    @param tn checker pass, judge pass
    @param n how many (unweighted) verdicts went in
    """

    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    tn: float = 0.0
    n: int = 0

    @property
    def total(self) -> float:
        """
        Returns the summed weight of the table.

        @return the weighted total
        """
        return self.tp + self.fp + self.fn + self.tn

    @property
    def precision(self) -> float | None:
        """
        Returns the precision of "fail".

        @return TP / (TP + FP), or None without a predicted fail
        """
        return self.tp / (self.tp + self.fp) if self.tp + self.fp > 0 else None

    @property
    def recall(self) -> float | None:
        """
        Returns the recall of "fail".

        @return TP / (TP + FN), or None without an actual fail
        """
        return self.tp / (self.tp + self.fn) if self.tp + self.fn > 0 else None

    @property
    def f1(self) -> float | None:
        """
        Returns the F1 of "fail".

        @return the harmonic mean of precision and recall, or None if either is undefined or
                both are 0
        """
        p, r = self.precision, self.recall
        if p is None or r is None or p + r == 0:
            return None
        return 2 * p * r / (p + r)

    @property
    def false_reject(self) -> float | None:
        """
        Returns the false-reject rate.

        @return FP / (FP + TP), the share of the checker's fails the judge passes (1 - precision)
        """
        return None if self.precision is None else 1 - self.precision

    @property
    def false_accept(self) -> float | None:
        """
        Returns the false-accept rate.

        @return FN / (FN + TN), the share of the checker's passes the judge fails
        """
        return self.fn / (self.fn + self.tn) if self.fn + self.tn > 0 else None

    @property
    def kappa(self) -> float | None:
        """
        Returns Cohen's kappa between checker and judge.

        @return Cohen's kappa, or None when chance agreement is total
        """
        total = self.total
        if total <= 0:
            return None
        observed = (self.tp + self.tn) / total
        c_fail = (self.tp + self.fp) / total
        j_fail = (self.tp + self.fn) / total
        chance = c_fail * j_fail + (1 - c_fail) * (1 - j_fail)
        if chance >= 1 - 1e-12:
            return None
        return (observed - chance) / (1 - chance)


def confusion(verdicts: Iterable[tuple[bool, bool, float]]) -> Confusion:
    """
    Builds a weighted confusion table from checker and judge verdicts.

    @param verdicts (checker passed, judge passed, weight) triples
    @return their weighted confusion table, "fail" positive
    """
    table = Confusion()
    for checker_pass, judge_pass, weight in verdicts:
        table.n += 1
        if not checker_pass and not judge_pass:
            table.tp += weight
        elif not checker_pass:
            table.fp += weight
        elif not judge_pass:
            table.fn += weight
        else:
            table.tn += weight
    return table


# ---------------------------------------------------------------------------------------------
# Parameter counting and perplexity


def lora_shapes(config: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """
    Gives the input and output size of every linear layer LoRA can target.

    @param config a Qwen3 config.json (hidden_size, intermediate_size, num_attention_heads,
           num_key_value_heads, head_dim)
    @return (d_in, d_out) of each linear layer of one decoder block
    """
    h, ffn = config["hidden_size"], config["intermediate_size"]
    head_dim = config.get("head_dim") or h // config["num_attention_heads"]
    q, kv = config["num_attention_heads"] * head_dim, config["num_key_value_heads"] * head_dim
    return {"q_proj": (h, q), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (q, h),
            "gate_proj": (h, ffn), "up_proj": (h, ffn), "down_proj": (ffn, h)}


def lora_parameters(config: dict[str, Any], r: int, targets: Iterable[str]) -> dict[str, Any]:
    """
    LoRA adds A (r x d_in) and B (d_out x r), so r * (d_in + d_out) parameters per adapted matrix.

    @param config the base model's config.json
    @param r the LoRA rank
    @param targets the adapted module names
    @return per_module (name -> parameters per layer), per_layer and total (times
            num_hidden_layers)
    @throws ValueError if a target is not a linear layer of the block
    """
    shapes = lora_shapes(config)
    unknown = sorted(set(targets) - set(shapes))
    if unknown:
        raise ValueError(f"not a linear layer of a Qwen3 block: {unknown}")
    per_module = {name: r * sum(shapes[name]) for name in ALL_LINEAR if name in set(targets)}
    per_layer = sum(per_module.values())
    return {"per_module": per_module, "per_layer": per_layer,
            "total": per_layer * config["num_hidden_layers"]}


def base_parameters(config: dict[str, Any]) -> int:
    """
    Parameters of a Qwen3 causal LM: embeddings (shared with the output layer when
    tie_word_embeddings), per block the seven linear layers, two RMSNorms and the per-head q/k
    norms, and the final norm. Qwen3 has no attention or MLP biases (attention_bias false).

    @param config the model's config.json
    @return the parameter count
    """
    h = config["hidden_size"]
    head_dim = config.get("head_dim") or h // config["num_attention_heads"]
    linear = sum(a * b for a, b in lora_shapes(config).values())
    norms = 2 * h + 2 * head_dim
    embeddings = config["vocab_size"] * h * (1 if config.get("tie_word_embeddings") else 2)
    return config["num_hidden_layers"] * (linear + norms) + embeddings + h


def perplexity(loss: float) -> float:
    """
    Converts a loss to a perplexity.

    @param loss mean token cross-entropy in nats
    @return e^loss
    """
    return math.exp(loss)


def parse_finetune_card(text: str) -> dict[str, Any]:
    """
    Reads the figures this script needs from the fine-tune card.

    @param text the card's markdown
    @return base_repo, base_revision, r, targets (ALL_LINEAR for "all linear layers"),
            claimed_trainable_m, claimed_total_b, eval_losses (column -> final held-out loss),
            train_loss and claimed_ppl (column -> perplexity the card states); a key is missing
            when the card does not have it
    """
    out: dict[str, Any] = {}
    base = re.search(r"\|\s*Base\s*\|\s*`([^`]+)`,\s*revision\s*`([0-9a-f]+)`", text)
    if base:
        out["base_repo"], out["base_revision"] = base.group(1), base.group(2)
    rank = re.search(r"LoRA r\s*=\s*(\d+)", text)
    if rank:
        out["r"] = int(rank.group(1))
    if re.search(r"all linear layers", text):
        out["targets"] = list(ALL_LINEAR)
    claim = re.search(r"([\d.]+)M trainable of ([\d.]+)B", text)
    if claim:
        out["claimed_trainable_m"] = float(claim.group(1))
        out["claimed_total_b"] = float(claim.group(2))
    section = text.split("## Losses", 1)[1] if "## Losses" in text else ""
    section = section.split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    if len(rows) >= 3:
        header = [c.strip() for c in rows[0].strip("|").split("|")]
        last = [c.strip().strip("*") for c in rows[-1].strip("|").split("|")]
        out["eval_losses"] = {name: float(value) for name, value in zip(header[1:], last[1:])}
        out["final_epoch"] = last[0]
    train = re.search(r"Training loss ended at\s*([\d.]+)", text)
    if train:
        out["train_loss"] = float(train.group(1))
    ppl = re.search(r"Final perplexity:\s*([^;\n]+)", text)
    if ppl:
        out["claimed_ppl"] = {m.group(1).strip(): float(m.group(2))
                              for m in re.finditer(r"([A-Za-z]+)\s+([\d.]+)", ppl.group(1))}
    return out


# ---------------------------------------------------------------------------------------------
# Loading the project's scripts and files


def runs_dir() -> Path:
    """
    Returns the default run folder for the stored results.

    @return $QGEN_COURSE_METRICS_RUNS, or runs/ in the repository
    """
    return Path(os.environ.get(RUNS_ENV) or DEFAULT_RUNS_DIR)


def retrieval_cache_dir() -> Path:
    """
    Returns the default retrieval vector cache.

    @return $QGEN_RETRIEVAL_CACHE, or data/cache/retrieval/ in the repository
    """
    return Path(os.environ.get(RETRIEVAL_CACHE_ENV) or DEFAULT_RETRIEVAL_CACHE)


def load_script(name: str) -> ModuleType:
    """
    Imports an evaluation script by file path, as the evaluation tests do.

    @param name the script's module name, e.g. "bench_retrieval"
    @return the module (registered in sys.modules under name)
    @throws FileNotFoundError if the script is not in SCRIPT_DIR
    """
    if name in sys.modules:
        return sys.modules[name]
    path = SCRIPT_DIR / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"evaluation/{name}.py is missing")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class MissingVectors(RuntimeError):
    """Raised when the vector cache lacks a passage or question; the embedder is not called."""


def dense_from_cache(br: ModuleType, qa: Any, model: str, cache_dir: Path) -> Any:
    """
    bench_retrieval.run_dense without the embedder: every vector must already be cached.

    @param br the bench_retrieval module
    @param qa a bench_retrieval.QASet
    @param model the embedder alias or name
    @param cache_dir the vector cache folder (read only)
    @return a bench_retrieval.Run with the dense candidate lists (timings zero)
    @throws MissingVectors if any passage or question vector is not cached
    """
    from qgen import retrieve
    from qgen.embed import resolve_model
    from qgen.text import Chunk

    name = resolve_model(model)
    slug = retrieve.collection_name(name)
    passages = br.VectorCache(cache_dir / f"{qa.lang}-{slug}-passages.npz")
    questions = br.VectorCache(cache_dir / f"{qa.lang}-{slug}-questions.npz")
    missing_p = sum(passages.key(t) not in passages.vectors for t in dict.fromkeys(qa.contexts))
    missing_q = sum(questions.key(t) not in questions.vectors for t in dict.fromkeys(qa.questions))
    if missing_p or missing_q:
        raise MissingVectors(f"{name} on {qa.lang}: {missing_p} passage and {missing_q} question "
                             "vectors are not cached")
    import numpy as np

    vectors = {t: passages.vectors[passages.key(t)] for t in qa.contexts}
    query_vectors = np.stack([questions.vectors[questions.key(t)] for t in qa.questions])
    chunks = [Chunk(f"bench-{qa.lang}", i, 0, len(text), text, None, 0)
              for i, text in enumerate(qa.contexts)]
    with tempfile.TemporaryDirectory() as folder:
        index = retrieve.VectorIndex(Path(folder) / "qdrant")
        try:
            index.index_chunks(chunks, br.PrecomputedEmbedder(name, vectors))
            ranked = [[chunk_index for _, chunk_index, _ in
                       index.search(name, vector, limit=br.CANDIDATE_DEPTH)]
                      for vector in query_vectors]
        finally:
            index.close()
    return br.Run("dense", name, ranked, 0.0, [0.0] * len(ranked))


# ---------------------------------------------------------------------------------------------
# Sections


def retrieval_section(runs: Path, cache_dir: Path, log) -> dict[str, Any]:
    """
    Recomputes the retrieval benchmark's per-query ranks from cached vectors and scores them.

    @param runs the run folder that holds bench_retrieval.json
    @param cache_dir the retrieval vector cache (read only)
    @param log progress printer
    @return per set: label, n_questions, n_contexts, rows (method, embedder, metrics, stored:
            the benchmark JSON's metrics for the same row), depth (embedder -> depth sweep rows
            with metrics), and status: "ok", or the reason the set stopped
    """
    br = load_script("bench_retrieval")
    stored = json.loads((runs / "bench_retrieval.json").read_text(encoding="utf-8"))
    meta = stored["meta"]
    out: dict[str, Any] = {}
    for name in stored["results"]:
        spec = br.DATASETS[name]
        path, corpus_paths, _ = br.download_set(name)
        qa = br.cap_questions(br.read_qa(path, spec["lang"], corpus_paths),
                              meta["max_questions"], meta["seed"])
        log(f"{name}: {len(qa.questions)} questions, {len(qa.contexts)} passages")
        entry: dict[str, Any] = {"label": spec["label"], "n_questions": len(qa.questions),
                                 "n_contexts": len(qa.contexts), "rows": [], "depth": {},
                                 "status": "ok"}
        out[name] = entry
        stored_rows = {(r["method"], r["embedder"]): r for r in stored["results"][name]["rows"]}
        bm25 = br.run_bm25(qa)
        runs = [bm25]
        try:
            dense_runs = [dense_from_cache(br, qa, model, cache_dir) for model in meta["models"]]
        except MissingVectors as error:
            entry["status"] = str(error)
            dense_runs = []
        for dense in dense_runs:
            runs += [dense, br.fuse(bm25, dense)]
            entry["depth"][dense.embedder] = [
                {"depth": depth,
                 **rank_metrics(br.gold_ranks(br.fuse(bm25, dense, depth=depth).ranked, qa.gold))}
                for depth in br.DEPTH_SWEEP]
        for run in runs:
            ranks = br.gold_ranks(run.ranked, qa.gold)
            entry["rows"].append({"method": run.method, "embedder": run.embedder,
                                  **rank_metrics(ranks),
                                  "stored": stored_rows.get((run.method, run.embedder))})
        entry["stored_depth"] = stored["results"][name].get("sweeps", {}).get("depth", [])
    return out


def checker_section(runs: Path) -> dict[str, Any]:
    """
    Confusion matrices of the checkers against the judge labels, weighted back to the pool.

    The scorecard runs, the calibration replies and the comparison replies are read from the run
    folder, at the same places under it as calibrate_checker.py and compare_checkers.py use under
    the repository's runs/.

    @param runs the run folder
    @return calibration (gemma against the judge on the full sample), comparison (each checker
            on the comparison subset), both keyed by (checker, check, lang) with a Confusion and
            the existing scripts' own kappa / false reject / false accept for the same group,
            plus sample sizes
    """
    cmp = load_script("compare_checkers")
    cc = cmp.cc
    default_runs = cc.ROOT / "runs"
    pool = cc.load_pool([(label, runs / Path(folder).relative_to(default_runs))
                         for label, folder in cc.RUN_SOURCES])
    sample = cc.stratified_sample(pool)
    rows = cc.done_rows(runs / cc.PROGRESS_FILE.relative_to(default_runs))

    calibration: dict[tuple, dict[str, Any]] = {}
    comps = cc.comparisons(sample, rows)
    for check in cc.CHECK_ROWS:
        for lang in ("th", "en"):
            group = [c for c in comps if c.check == check and c.lang == lang]
            if group:
                calibration[("gemma", check, lang)] = {
                    "table": confusion((c.gemma, c.judge, c.weight) for c in group),
                    "existing": cc.cell_metrics(group)}

    labels = cmp.judge_labels(sample, rows)
    kept, dropped = cmp.subset(sample, COMPARISON_TARGET)
    checkers = {cmp.STORED: cmp.stored_verdicts(kept)}
    for label, _ in cmp.MODELS:
        path = runs / cmp.OUT_DIR.relative_to(default_runs) / f"{label}.jsonl"
        if path.exists():
            checkers[label] = cmp.model_verdicts(cc.done_rows(path))
    comparison: dict[tuple, dict[str, Any]] = {}
    for label in COMPARISON_CHECKERS:
        if label not in checkers:
            continue
        verdicts = cmp.verdict_rows(kept, labels, checkers[label])
        groups = [(check, [v for v in verdicts if v.check == check]) for check in cc.CHECK_ROWS]
        groups.append(("item", cmp.item_rows(verdicts)))
        for check, group in groups:
            for lang in ("th", "en"):
                mine = [v for v in group if v.lang == lang]
                if mine:
                    comparison[(label, check, lang)] = {
                        "table": confusion((v.passed, v.judge, v.weight) for v in mine),
                        "existing": cmp.metrics(mine)}
    return {"calibration": calibration, "comparison": comparison, "pool": len(pool),
            "sample": len(sample), "kept": len(kept), "dropped": len(dropped),
            "missing_checkers": [x for x in COMPARISON_CHECKERS if x not in checkers]}


def token_section() -> dict[str, Any]:
    """
    Fertility and compression of the generator's tokenizer over the frozen test lessons.

    @return per language: lessons, chars, tokens, pythainlp_words (qgen.text.words),
            space_words (str.split), compression (chars / token), fertility_pythainlp and
            fertility_space (tokens / word, pooled), per-lesson fertility min / mean / max for the
            language's headline word unit, plus the tokenizer's repo, revision and vocabulary size
    """
    from transformers import AutoTokenizer

    from qgen.text import words

    mt = load_script("measure_tokens")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION)
    lessons = mt.load_lessons(tokenizer)
    out: dict[str, Any] = {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REVISION,
                           "vocab": len(tokenizer), "class": type(tokenizer).__name__, "langs": {}}
    for lang in ("th", "en"):
        mine = [c for c in lessons if c.lang == lang]
        thai_words = [len(words(c.text, lang)) for c in mine]
        space_words = [len(c.text.split()) for c in mine]
        tokens = [c.tokens for c in mine]
        headline = thai_words if lang == "th" else space_words
        per_lesson = [t / w for t, w in zip(tokens, headline)]
        out["langs"][lang] = {
            "lessons": len(mine), "chars": sum(c.chars for c in mine), "tokens": sum(tokens),
            "pythainlp_words": sum(thai_words), "space_words": sum(space_words),
            "compression": sum(c.chars for c in mine) / sum(tokens),
            "fertility_pythainlp": sum(tokens) / sum(thai_words),
            "fertility_space": sum(tokens) / sum(space_words),
            "per_lesson": (min(per_lesson), statistics.fmean(per_lesson), max(per_lesson)),
            "chars_per_word": sum(c.chars for c in mine) / sum(headline),
        }
    return out


def lora_section(adapter_config: Path | None, train_summary: Path | None) -> dict[str, Any]:
    """
    LoRA trainable parameters and perplexities.

    @param adapter_config the run's adapter_config.json, or None to use the card's values
    @param train_summary the run's train_summary.json for a cross-check, or None
    @return card (parsed figures), adapter_source, r, targets, lora (lora_parameters), base
            (base_parameters), shapes, config facts, summary (trainable and total from the
            train summary, if given) and perplexities (column -> loss, e^loss, card's value)
    @throws ValueError if neither an adapter config nor the card gives r and the targets
    """
    from huggingface_hub import hf_hub_download

    card = parse_finetune_card(FINETUNE_CARD.read_text(encoding="utf-8"))
    if adapter_config is not None and adapter_config.exists():
        adapter = json.loads(adapter_config.read_text(encoding="utf-8"))
        r, targets, source = adapter["r"], list(adapter["target_modules"]), "adapter_config.json"
        extra = {"lora_alpha": adapter.get("lora_alpha"), "use_dora": adapter.get("use_dora"),
                 "bias": adapter.get("bias"), "modules_to_save": adapter.get("modules_to_save")}
    elif "r" in card and "targets" in card:
        r, targets, source, extra = card["r"], card["targets"], "fine-tune card", {}
    else:
        raise ValueError("no adapter config and the fine-tune card gives no LoRA rank or targets")
    repo = card.get("base_repo", TOKENIZER_REPO)
    revision = card.get("base_revision", TOKENIZER_REVISION)
    config = json.loads(Path(hf_hub_download(repo, "config.json", revision=revision))
                        .read_text(encoding="utf-8"))
    lora = lora_parameters(config, r, targets)
    base = base_parameters(config)
    summary = None
    if train_summary is not None and train_summary.exists():
        effective = json.loads(train_summary.read_text(encoding="utf-8")).get("effective", {})
        summary = {"trainable": effective.get("trainable_params"),
                   "total": effective.get("total_params")}
    perplexities = []
    names = {"All": "all", "SciQ (en)": "SciQ", "Thai (selfgen)": "Thai"}
    for column, loss in card.get("eval_losses", {}).items():
        perplexities.append({"set": f"held-out, {column}", "loss": loss, "ppl": perplexity(loss),
                             "card": card.get("claimed_ppl", {}).get(names.get(column, column))})
    if "train_loss" in card:
        perplexities.append({"set": "training (mean over the run)", "loss": card["train_loss"],
                             "ppl": perplexity(card["train_loss"]), "card": None})
    return {"card": card, "adapter_source": source, "r": r, "targets": targets, "extra": extra,
            "lora": lora, "base": base, "shapes": lora_shapes(config), "repo": repo,
            "revision": revision,
            "config": {k: config.get(k) for k in ("hidden_size", "intermediate_size",
                                                  "num_attention_heads", "num_key_value_heads",
                                                  "head_dim", "num_hidden_layers", "vocab_size",
                                                  "tie_word_embeddings")},
            "summary": summary, "perplexities": perplexities}


# ---------------------------------------------------------------------------------------------
# Report


def _f(value: float | None, digits: int = 3) -> str:
    """
    Formats a number for the report.

    @param value a number or None
    @param digits decimals
    @return it formatted, "-" for None
    """
    return "-" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    """
    Formats a share as a percentage for the report.

    @param value a share or None
    @return it as a whole percentage, "-" for None
    """
    return "-" if value is None else f"{100 * value:.0f}%"


def retrieval_lines(result: dict[str, Any]) -> list[str]:
    """
    Renders the retrieval section of the report.

    @param result retrieval_section's output
    @return the report section
    """
    k, pk = RANK_CUTOFF, PRECISION_K
    lines = ["## 1. Retrieval: nDCG, MAP and P@K", "",
             f"Sources: `{SOURCE_NAMES['bench_script']}` (set loading, BM25, fusion and rank "
             f"functions), the cached vectors in `{SOURCE_NAMES['vector_cache']}` and the stored "
             f"results in `{SOURCE_NAMES['bench_json']}`. No embedding was requested.", "",
             "Every query has exactly one relevant passage (R = 1). Then recall@K is the hit rate, "
             f"AP@{k} = 1 / rank, so MAP@{k} equals MRR@{k}, P@{pk} = hit@{pk} / {pk} cannot pass "
             f"1/{pk} = {1 / pk:.2f}, and nDCG@{k} is the mean of 1 / log2(rank + 1).", ""]
    worst_stored = 0.0
    worst_map = 0.0
    for name, entry in result.items():
        lines += [f"### {entry['label']} ({entry['n_questions']:,} questions, "
                  f"{entry['n_contexts']:,} passages)", ""]
        if entry["status"] != "ok":
            lines += [f"Dense and hybrid rows stopped: {entry['status']}.", ""]
        lines += [f"| method | embedder | R@1 | R@5 | R@10 | MRR@{k} | MAP@{k} | nDCG@{k} | "
                  f"P@{pk} (ceiling {1 / pk:.2f}) | nDCG - MRR |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in entry["rows"]:
            lines.append(
                f"| {row['method']} | {row['embedder'] or '-'} | {_f(row['recall@1'])} | "
                f"{_f(row['recall@5'])} | {_f(row['recall@10'])} | {_f(row[f'mrr@{k}'])} | "
                f"{_f(row[f'map@{k}'])} | {_f(row[f'ndcg@{k}'])} | {_f(row[f'p@{pk}'])} | "
                f"{row[f'ndcg@{k}'] - row[f'mrr@{k}']:+.3f} |")
            worst_map = max(worst_map, abs(row[f"map@{k}"] - row[f"mrr@{k}"]))
            if row["stored"]:
                worst_stored = max(worst_stored, *(abs(row[m] - row["stored"][m]) for m in
                                                   ("recall@1", "recall@5", "recall@10",
                                                    f"mrr@{k}")))
        order_mrr = [f"{r['method']}/{r['embedder'] or '-'}" for r in
                     sorted(entry["rows"], key=lambda r: -r[f"mrr@{k}"])]
        order_ndcg = [f"{r['method']}/{r['embedder'] or '-'}" for r in
                      sorted(entry["rows"], key=lambda r: -r[f"ndcg@{k}"])]
        lines += ["", f"Order by MRR@{k}: {', '.join(order_mrr)}. Order by nDCG@{k}: "
                      f"{', '.join(order_ndcg)}"
                      f"{' (same order)' if order_mrr == order_ndcg else ''}.", ""]
    lines += [f"Checks: MAP@{k} - MRR@{k} is at most {worst_map:.1e} over every row (equal up to "
              "floating point). The recomputed recall@1/5/10 and MRR@10 differ from the stored "
              f"benchmark results by at most {worst_stored:.1e}.", ""]

    lines += ["### Gain per added candidate over the fusion depth", "",
              "Hybrid takes the top d of each retriever's list before fusion. Between two depths "
              "a < b, the gain per added candidate is (M(b) - M(a)) / (b - a), in units of "
              "10^-4 per candidate per list.", "",
              "| set | embedder | a -> b | delta MRR@10 | per candidate | delta nDCG@10 | "
              "per candidate | delta R@10 | per candidate |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    largest = 0.0
    for name, entry in result.items():
        for model, sweep in entry["depth"].items():
            gains = {m: gain_per_candidate([(r["depth"], r[m]) for r in sweep])
                     for m in (f"mrr@{k}", f"ndcg@{k}", "recall@10")}
            for i, step in enumerate(gains[f"mrr@{k}"]):
                cells = []
                for m in (f"mrr@{k}", f"ndcg@{k}", "recall@10"):
                    g = gains[m][i]
                    largest = max(largest, abs(g["delta"])) if m == f"mrr@{k}" else largest
                    cells += [f"{g['delta']:+.4f}", f"{1e4 * g['per_candidate']:+.2f}"]
                lines.append(f"| {entry['label']} | {model} | {step['from']} -> {step['to']} | "
                             + " | ".join(cells) + " |")
    depth_diff = [abs(row[m] - old[m])
                  for entry in result.values() for model, sweep in entry["depth"].items()
                  for row in sweep for old in entry.get("stored_depth", [])
                  if old["embedder"] == model and old["depth"] == row["depth"]
                  for m in (f"mrr@{k}", "recall@10")]
    if depth_diff:
        lines += ["", f"The recomputed sweep differs from the stored sweep by at most "
                      f"{max(depth_diff):.1e} ({len(depth_diff) // 2} points compared)."]
    lines += ["", f"The largest MRR@10 change between neighbouring depths is {largest:.4f}."
                  + (" Candidates past the first 10 per list add almost nothing."
                     if largest <= SMALL_GAIN else ""), ""]
    return lines


def _table_cells(t: Confusion) -> str:
    """
    Formats a confusion table as report cells.

    @param t a confusion table
    @return its report cells: weighted TP, FP, FN, TN, precision, recall, F1
    """
    return (f"{t.tp:.0f} | {t.fp:.0f} | {t.fn:.0f} | {t.tn:.0f} | {_f(t.precision, 2)} | "
            f"{_f(t.recall, 2)} | {_f(t.f1, 2)}")


def checker_lines(result: dict[str, Any]) -> list[str]:
    """
    Renders the checker section of the report.

    @param result checker_section's output
    @return the report section
    """
    lines = ["## 2. Checker as a classifier: confusion matrix, precision, recall, F1", "",
             f"Sources: the judge labels and gemma's stored verdicts through "
             f"`{SOURCE_NAMES['calibration_script']}` (`{SOURCE_NAMES['calibration']}`), the "
             f"local checkers' verdicts through `{SOURCE_NAMES['comparison_script']}` "
             f"(`{SOURCE_NAMES['comparison']}`). Reference label: DeepSeek V4 Pro's plain "
             "verdict; unusable judge replies are left out, as in those scripts.", "",
             "Positive class = fail. TP: checker and judge fail; FP: checker fails, judge "
             "passes; FN: checker passes, judge fails; TN: both pass. Precision = TP / (TP + FP), "
             "recall = TP / (TP + FN), F1 = 2PR / (P + R). The calibration report's false reject "
             "is FP / (FP + TP) = 1 - precision; its false accept is FN / (FN + TN).", "",
             "Weighting: the calibration sample over-sampled items the checker rejected. Each "
             "verdict counts its sampling stratum's pool size over its sample size (the scripts' "
             "own weights; the comparison subset scales them again), so the matrix cells are "
             "pool-equivalent counts and every rate stands for the scorecard pool. Kappa, false "
             "reject and false accept in the `existing` columns come from the scripts' own "
             "functions on the same rows.[^w]", "",
             f"[^w]: Calibration: {result['sample']} items sampled from a pool of "
             f"{result['pool']:,}. Comparison: {result['kept']} of those items "
             f"({result['dropped']} checker-passed items dropped, every reject kept).", ""]
    lines += ["### Calibration: gemma3:4b against the judge, full sample", "",
              "| check | lang | n | TP | FP | FN | TN | precision | recall | F1 | kappa "
              "(existing) | FR (existing) | FA (existing) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    worst = 0.0
    for (checker, check, lang), cell in result["calibration"].items():
        t, e = cell["table"], cell["existing"]
        worst = _track(worst, t, e)
        lines.append(f"| {check} | {lang} | {t.n} | {_table_cells(t)} | {_f(e['kappa'], 2)} | "
                     f"{_pct(e['false_reject'])} | {_pct(e['false_accept'])} |")
    lines += ["", "### Comparison subset: each checker against the judge", "",
              "`item` folds answerable, single_answer and standalone into one verdict per item. "
              "needs_lesson is a warning, not a reject check.", "",
              "| checker | check | lang | n | TP | FP | FN | TN | precision | recall | F1 | kappa "
              "(existing) | FR (existing) |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (checker, check, lang), cell in result["comparison"].items():
        t, e = cell["table"], cell["existing"]
        worst = _track(worst, t, e)
        lines.append(f"| {checker} | {check} | {lang} | {t.n} | {_table_cells(t)} | "
                     f"{_f(e['kappa'], 2)} | {_pct(e['false_reject'])} |")
    if result["missing_checkers"]:
        lines += ["", f"No stored verdicts for: {', '.join(result['missing_checkers'])}."]
    f1 = {key: cell["table"].f1 for key, cell in result["comparison"].items()
          if key[1] == "item" and cell["table"].f1 is not None}
    best = {lang: max((k for k in f1 if k[2] == lang), key=f1.get, default=None)
            for lang in ("th", "en")}
    summary = "; ".join(f"{'Thai' if lang == 'th' else 'English'} {key[0]} ({f1[key]:.2f})"
                        for lang, key in best.items() if key)
    lines += ["", f"Highest item-level F1 for fail: {summary}.",
              f"Check: kappa from the confusion table, 1 - precision and the false-accept rate "
              f"match the scripts' own values to within {worst:.1e} in every row.", ""]
    return lines


def _track(worst: float, t: Confusion, e: dict[str, Any]) -> float:
    """
    Keeps the largest difference between this module's and the existing scripts' figures.

    @param worst the largest difference so far
    @param t a confusion table
    @param e the scripts' own metrics for the same rows
    @return the largest absolute difference between this module's kappa, false reject and false
            accept and the scripts' values, including worst
    """
    for mine, theirs in ((t.kappa, e["kappa"]), (t.false_reject, e["false_reject"]),
                         (t.false_accept, e["false_accept"])):
        if mine is not None and theirs is not None:
            worst = max(worst, abs(mine - theirs))
    return worst


def token_lines(result: dict[str, Any]) -> list[str]:
    """
    Renders the tokenizer section of the report.

    @param result token_section's output
    @return the report section
    """
    th, en = result["langs"]["th"], result["langs"]["en"]
    lines = ["## 3. Tokenizer: fertility and compression", "",
             f"Sources: the {th['lessons'] + en['lessons']} frozen lessons in "
             f"`{SOURCE_NAMES['lessons']}`, normalized and tokenized with "
             f"`{SOURCE_NAMES['token_script']}` (`load_lessons`: `qgen.text.normalize`, then "
             "`encode(text, add_special_tokens=False)`). Tokenizer: "
             f"`{result['repo']}` at revision `{result['revision'][:8]}` ({result['class']}, "
             f"{result['vocab']:,} entries, byte-level BPE).", "",
             "Compression = characters / token. Fertility = BPE tokens / word. Thai words: "
             "`qgen.text.words` (PyThaiNLP newmm on Thai script, the BM25 tokenizer; punctuation "
             "dropped). English words: whitespace-separated (`str.split`). Both columns are "
             "given for both languages; the headline unit is in bold.", "",
             "| lang | lessons | characters | BPE tokens | chars / token | PyThaiNLP words "
             "| tokens / PyThaiNLP word | whitespace words | tokens / whitespace word | per-lesson "
             "fertility min / mean / max |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for lang, x in (("th", th), ("en", en)):
        f_py, f_sp = f"{x['fertility_pythainlp']:.2f}", f"{x['fertility_space']:.2f}"
        f_py, f_sp = (f"**{f_py}**", f_sp) if lang == "th" else (f_py, f"**{f_sp}**")
        lo, mean, hi = x["per_lesson"]
        lines.append(f"| {lang} | {x['lessons']} | {x['chars']:,} | {x['tokens']:,} | "
                     f"{x['compression']:.3f} | {x['pythainlp_words']:,} | {f_py} | "
                     f"{x['space_words']:,} | {f_sp} | {lo:.2f} / {mean:.2f} / {hi:.2f} |")
    lines += ["", f"A Thai word costs {th['fertility_pythainlp']:.2f} tokens against "
                  f"{en['fertility_space']:.2f} for an English word "
                  f"({th['fertility_pythainlp'] / en['fertility_space']:.2f} times), while a "
                  f"Thai character costs {en['compression'] / th['compression']:.2f} times as "
                  f"many tokens as an English one. Thai words are shorter "
                  f"({th['chars_per_word']:.2f} characters per PyThaiNLP word against "
                  f"{en['chars_per_word']:.2f} per English word), so per word the gap is "
                  "smaller than per character. Whitespace splitting does not find Thai words "
                  f"({th['space_words']:,} whitespace units for {th['pythainlp_words']:,} "
                  "PyThaiNLP words).", ""]
    return lines


def lora_lines(result: dict[str, Any]) -> list[str]:
    """
    Renders the LoRA section of the report.

    @param result lora_section's output
    @return the report section
    """
    c, lora, card = result["config"], result["lora"], result["card"]
    source = ("the run's `adapter_config.json` (kept outside git with the adapter)"
              if result["adapter_source"] == "adapter_config.json" else
              f"the LoRA values in `{SOURCE_NAMES['finetune_card']}`")
    total = result["base"] + lora["total"]
    lines = ["## 4. LoRA parameter count and perplexity", "",
             f"Sources: {source}; the base model's `config.json` from `{result['repo']}` at "
             f"revision `{result['revision'][:8]}`; claims and losses from "
             f"`{SOURCE_NAMES['finetune_card']}`.", "",
             f"LoRA adds A (r x d_in) and B (d_out x r) to each adapted matrix: r (d_in + d_out) "
             f"parameters. r = {result['r']}, targets: {', '.join(sorted(result['targets']))}. "
             f"Base: hidden {c['hidden_size']}, {c['num_attention_heads']} query heads and "
             f"{c['num_key_value_heads']} KV heads of dim {c['head_dim']}, FFN "
             f"{c['intermediate_size']}, {c['num_hidden_layers']} layers.", "",
             "| module | d_in | d_out | r (d_in + d_out) |", "|---|---:|---:|---:|"]
    for name, params in lora["per_module"].items():
        d_in, d_out = result["shapes"][name]
        lines.append(f"| {name} | {d_in:,} | {d_out:,} | {params:,} |")
    lines += [f"| per layer | | | {lora['per_layer']:,} |",
              f"| x {c['num_hidden_layers']} layers | | | **{lora['total']:,}** |", "",
              f"Base model parameters from the same config (tied embeddings "
              f"{c['vocab_size']:,} x {c['hidden_size']:,}, seven linear layers, RMSNorms and "
              f"q/k norms per layer, final norm): {result['base']:,}. Base plus adapter: "
              f"{total:,}. Trainable share: {100 * lora['total'] / total:.2f}% of the total.", ""]
    if "claimed_trainable_m" in card:
        ok = (round(lora["total"] / 1e6, 1) == card["claimed_trainable_m"]
              and round(total / 1e9, 2) == card["claimed_total_b"])
        lines.append(f"Card: \"{card['claimed_trainable_m']}M trainable of "
                     f"{card['claimed_total_b']}B\". Computed: {lora['total'] / 1e6:.1f}M of "
                     f"{total / 1e9:.2f}B ({'matches' if ok else 'does not match'}).")
    if result["summary"]:
        s = result["summary"]
        same = (s["trainable"], s["total"]) == (lora["total"], total)
        lines.append(f"The run's training summary reports trainable {s['trainable']:,} and total "
                     f"{s['total']:,}: {'identical' if same else 'different'} "
                     "to the computed values.")
    lines += ["", "Perplexity = e^loss, with the loss the mean token cross-entropy (nats) over "
                  "the completion tokens only.", "",
              "| loss | value | e^loss | card |", "|---|---:|---:|---:|"]
    for row in result["perplexities"]:
        lines.append(f"| {row['set']} | {row['loss']:.3f} | {row['ppl']:.3f} | "
                     f"{_f(row['card'], 2)} |")
    lines += ["", "The card's losses are rounded to three decimals, so e^loss here can differ from "
                  "the card's perplexity in the third decimal. A low loss on the held-out rows "
                  "shows the format was learned; the scorecard, not the loss, measures question "
                  "quality.", ""]
    return lines


def render_report(results: dict[str, Any], notes: list[str]) -> str:
    """
    Renders the whole report.

    @param results section name -> section output
    @param notes sections that could not run, with the reason
    @return the report markdown
    """
    lines = ["# Course metrics computed from stored results", "",
             "Made by `evaluation/course_metrics.py`. Numbers and aggregates only; every value "
             "is recomputed from files the project already stores, and no model was queried.", ""]
    renderers = {"retrieval": retrieval_lines, "checker": checker_lines, "tokens": token_lines,
                 "lora": lora_lines}
    for name in SECTIONS:
        if name in results:
            lines += renderers[name](results[name])
    if notes:
        lines += ["## Not computed", ""] + [f"- {note}" for note in notes] + [""]
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------------------------
# Command line


def public_text(text: str, folders: dict[Path, str]) -> str:
    """
    Replaces machine paths in a message with placeholders, so the report names no local folder.

    @param text the message
    OSError messages quote the path as a Python literal, with doubled backslashes on Windows, so
    that spelling is replaced as well.

    @param folders folder -> placeholder; longer paths are replaced first
    @return the message without those folders
    """
    for folder in sorted(folders, key=lambda f: len(str(f)), reverse=True):
        for spelling in (str(folder).replace("\\", "\\\\"), str(folder)):
            text = text.replace(spelling, folders[folder])
    return text


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    Parses the command line.

    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=SECTIONS)
    parser.add_argument("--runs-dir", type=Path, default=runs_dir(),
                        help="folder with the stored results (bench_retrieval.json, calibration/, "
                             f"checker_comparison/, the scorecard runs); env {RUNS_ENV}, "
                             "default runs/ in the repository")
    parser.add_argument("--retrieval-cache", type=Path, default=retrieval_cache_dir(),
                        help="retrieval vector cache written by evaluation/bench_retrieval.py; "
                             f"env {RETRIEVAL_CACHE_ENV}, default data/cache/retrieval/")
    parser.add_argument("--adapter-config", type=Path,
                        default=(Path(os.environ["QGEN_ADAPTER_CONFIG"])
                                 if os.environ.get("QGEN_ADAPTER_CONFIG") else None),
                        help="adapter_config.json of the fine-tune run (env QGEN_ADAPTER_CONFIG); "
                             "without it the fine-tune card's values are used")
    parser.add_argument("--train-summary", type=Path,
                        default=(Path(os.environ["QGEN_TRAIN_SUMMARY"])
                                 if os.environ.get("QGEN_TRAIN_SUMMARY") else None),
                        help="train_summary.json of the run, for a cross-check "
                             "(env QGEN_TRAIN_SUMMARY)")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "evaluation" / "reports" / "course_metrics.md")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Computes the chosen sections and writes the report.

    @param argv command-line arguments, or None for sys.argv
    @return the exit status: 0, or 1 if a section could not be computed
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    runs = args.runs_dir.resolve()
    cache_dir = args.retrieval_cache.resolve()
    log = lambda message: print(message, file=sys.stderr, flush=True)  # noqa: E731
    results: dict[str, Any] = {}
    notes: list[str] = []
    jobs = {"retrieval": lambda: retrieval_section(runs, cache_dir, log),
            "checker": lambda: checker_section(runs),
            "tokens": token_section,
            "lora": lambda: lora_section(args.adapter_config, args.train_summary)}
    for name in SECTIONS:
        if name not in args.sections:
            continue
        log(f"section {name}")
        try:
            results[name] = jobs[name]()
        except (FileNotFoundError, OSError, ValueError, KeyError) as error:
            notes.append(f"{name}: {type(error).__name__}: "
                         + public_text(str(error), {runs: "<runs>", cache_dir: "<retrieval cache>",
                                                    ROOT: "<repository root>"}))
            log(f"  {name} not computed: {error}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_report(results, notes), encoding="utf-8")
    log(f"wrote {args.out.name}")
    return 1 if notes else 0


if __name__ == "__main__":
    sys.exit(main())
