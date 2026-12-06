"""
Reference-overlap evaluation: generated questions against SciQ test questions (secondary metric).

The checks in qgen (schema, grounding, answerability, single answer, distractors) are the primary
quality measure. This script adds the overlap metrics a reader of the literature expects, against
the crowd-written questions of the SciQ test split:

- sacreBLEU corpus BLEU-4, multi-reference, with its signature;
- BLEU-3 (Papineni et al., 2002, with n = 3; own implementation): clipped n-gram precisions
  p1..p3, their geometric mean, and the brevity penalty BP = exp(1 - r/c) when c <= r;
- ROUGE-1, ROUGE-2 and ROUGE-L F1 (rouge-score), the maximum over a passage's references;
- BERTScore F1 with baseline rescaling (opt-in, `--bertscore`);
- bootstrap 95% confidence intervals over passages;
- a copy check: ROUGE-L precision of each stem against its own passage, next to the same figure
  for the reference questions, so that copying the passage cannot pass for quality.

Subcommands, in order:

    fetch     SciQ test parquet at the pinned revision; group by passage, drop empty passages and
              passages also in the train split, shuffle with a seed and keep the first --n.
    generate  one single-answer question per passage and setup, through qgen's library job API
              (qgen.rag.run_library_job, the path the web API uses), cached per passage.
    score     the metrics above, offline, from the cached generations.
    report    evaluation/reports/reference_overlap.md from the scores.

Data and caches: the SciQ files and the sample go to data/cache/reference_overlap/ (override with
QGEN_REFERENCE_OVERLAP_CACHE); generations, the job library and the scores go to
runs/reference_overlap/ (override with QGEN_REFERENCE_OVERLAP_RUNS). Both are git-ignored. SciQ is
CC BY-NC 3.0, so the report publishes aggregates only and quotes no SciQ text.

Thai: `--lang th` switches every tokenizer to PyThaiNLP words (qgen.text.words, the segmenter
BM25 uses). No Thai reference set exists, so it is there for a future set only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
"""The repository root."""

SCIQ_REPO = "allenai/sciq"
"""Hugging Face dataset id."""
SCIQ_REVISION = "2c94ad3e1aafab77146f384e23536f97a4849815"
"""Pinned dataset commit: the same one training/build_sciq.py reads the train split from."""
SCIQ_TEST_FILE = "data/test-00000-of-00001.parquet"
"""Test split file inside the dataset repo: the references."""
SCIQ_TRAIN_FILE = "data/train-00000-of-00001.parquet"
"""Train split file: read only to drop test passages that also appear in it."""
SCIQ_LICENSE = "CC BY-NC 3.0"
"""Licence from the dataset card. Only aggregates are published."""

CACHE_ENV = "QGEN_REFERENCE_OVERLAP_CACHE"
"""Environment variable that moves the data cache."""
RUNS_ENV = "QGEN_REFERENCE_OVERLAP_RUNS"
"""Environment variable that moves the generations, library and scores."""
DEFAULT_CACHE_DIR = ROOT / "data" / "cache" / "reference_overlap"
"""Default data cache (git-ignored)."""
DEFAULT_RUNS_DIR = ROOT / "runs" / "reference_overlap"
"""Default run folder (git-ignored)."""
REPORT_PATH = ROOT / "evaluation" / "reports" / "reference_overlap.md"
"""Where `report` writes."""

PASSAGES_FILE = "passages.json"
"""In the cache: every clean passage with its references, and the fetch counts."""
SAMPLE_FILE = "sample.json"
"""In the cache: the sampled passage ids, in shuffled order (a prefix is a smaller sample)."""
SCORES_FILE = "scores.json"
"""In the run folder: what `score` computed."""
SETUPS_FILE = "setups.json"
"""In the run folder: which setups `generate` ran and which it skipped."""
COMMANDS_FILE = "commands.jsonl"
"""In the run folder: the commands run, for the report."""
STOP_FILE = "STOP"
"""In the run folder: if present, `generate` stops before the next passage."""

DEFAULT_N = 100
"""Passages in the sample."""
DEFAULT_SEED = 0
"""Seed of the sample, of generation and of the bootstrap."""
FUZZY_PREFIX_CHARS = 300
"""Characters of a normalised passage compared by the fuzzy train-overlap test."""
FUZZY_MIN_RATIO = 90.0
"""rapidfuzz ratio (0-100) at or above which a test passage counts as also in the train split."""
BOOTSTRAP_RESAMPLES = 1000
"""Bootstrap resamples of the passages for each confidence interval."""
CI_LEVEL = 0.95
"""Confidence level of the intervals."""
BLEU3_ORDER = 3
"""Highest n-gram order of the BLEU-3 score."""
COPY_THRESHOLD = 0.9
"""Copy check: a stem whose ROUGE-L precision against its passage reaches this counts as copied."""
DEFAULT_BERTSCORE_MODEL = "roberta-large"
"""BERTScore model (English); bert-score's default for English, with a published baseline."""

DEFAULT_VERIFIER = "typhoon"
"""Verifier of every generation job: the web app's default."""
DEFAULT_EMBEDDER = "bge-m3"
"""Embedder of every generation job (duplicate check): the web app's."""
DEFAULT_REPAIR_ROUNDS = 1
"""Repair rounds of every generation job: the web app's default."""
DEFAULT_OPTIONS = 4
"""Options per generated question: the web app's default."""
RETRY_WAITS_S = (30, 90, 270)
"""Waits before the retries of a passage whose job failed (model server busy or erroring)."""


@dataclass(frozen=True)
class Setup:
    """
    A model setup of the web app's composer.

    @param key the setup's name in commands and the report
    @param generator the generator model or qgen.llm alias
    @param style the prompt style, "full" or "short"
    @param label its plain description for the report
    """

    key: str
    generator: str
    style: str
    label: str


SETUPS: tuple[Setup, ...] = (
    Setup("typhoon-full", "typhoon", "full", "Typhoon 2.5 4B, full prompt"),
    Setup("sft-short", "qgen-typhoon-sft", "short", "fine-tuned Typhoon (LoRA SFT), short prompt"),
    Setup("qwen-full", "qwen", "full", "Qwen3 4B Instruct (no Thai pretraining), full prompt"),
)
"""The composer's model setups (the same generator and prompt style per key as the web app)."""


# --- paths and bookkeeping ------------------------------------------------------------------


def cache_dir() -> Path:
    """
    Returns the folder that holds the SciQ files and the sample.

    @return the data cache folder ($QGEN_REFERENCE_OVERLAP_CACHE or the default)
    """
    return Path(os.environ.get(CACHE_ENV) or DEFAULT_CACHE_DIR)


def runs_dir() -> Path:
    """
    Returns the folder that holds the generations, the job library and the scores.

    @return the run folder ($QGEN_REFERENCE_OVERLAP_RUNS or the default)
    """
    return Path(os.environ.get(RUNS_ENV) or DEFAULT_RUNS_DIR)


def write_json(path: Path, data: Any) -> None:
    """
    Writes JSON atomically (temporary file, then rename), so an interrupted run leaves no half file.

    @param path the target file; its folder is created
    @param data a JSON-serialisable value
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    """
    Reads one JSON file.

    @param path a JSON file
    @return its value
    @throws FileNotFoundError if it does not exist
    """
    return json.loads(path.read_text(encoding="utf-8"))


def public_command(argv: Sequence[str]) -> str:
    """
    Formats a subcommand for the report without machine paths.

    @param argv a subcommand's arguments
    @return the command line as the report shows it; arguments that are file paths become
            "<path>" so no machine path is published
    """
    parts = ["uv run python evaluation/reference_overlap.py"]
    for arg in argv:
        looks_like_path = (os.sep in arg or "/" in arg or re.match(r"^[A-Za-z]:", arg)) \
            and not arg.startswith("--")
        parts.append("<path>" if looks_like_path else arg)
    return " ".join(parts)


def record_command(argv: Sequence[str], runs: Path) -> None:
    """
    Appends a command to the run folder's command log, once per distinct command line.

    @param argv the subcommand's arguments
    @param runs the run folder
    """
    path = runs / COMMANDS_FILE
    line = public_command(argv)
    seen = []
    if path.exists():
        seen = [json.loads(row)["command"] for row in path.read_text(encoding="utf-8").splitlines()
                if row.strip()]
    if line in seen:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"command": line}) + "\n")


# --- text normalisation and tokenizers ------------------------------------------------------


def normalise_passage(text: str) -> str:
    """
    The key of the train-overlap test: NFKC, lower case, every run of non-word characters one space.

    @param text a passage
    @return its normalised form
    """
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\W_]+", " ", text).strip()


def words(text: str, lang: str) -> list[str]:
    """
    The word tokens of BLEU-3 and of the Thai ROUGE path: qgen.text.words, lower case,
    punctuation dropped; Thai runs are segmented by PyThaiNLP (the segmenter BM25 uses).

    @param text any text
    @param lang "en" or "th"
    @return its tokens
    @throws ValueError if lang is unknown
    """
    from qgen.text import words as qgen_words

    return qgen_words(text, lang)


class ThaiRougeTokenizer:
    """
    A rouge-score tokenizer for Thai: rouge-score's default tokenizer keeps only [a-z0-9] and would
    drop every Thai character.
    """

    def tokenize(self, text: str) -> list[str]:
        """
        Splits a Thai question into PyThaiNLP words.

        @param text a question
        @return its PyThaiNLP word tokens (qgen.text.words with lang "th")
        """
        return words(text, "th")


# --- fetch: grouping, train overlap, sample -------------------------------------------------


@dataclass
class Passage:
    """
    A SciQ support passage and the questions written on it.

    @param id a stable id derived from the normalised passage
    @param text the passage
    @param references the questions on it, in split order
    """

    id: str
    text: str
    references: list[str] = field(default_factory=list)


def passage_id(text: str) -> str:
    """
    Derives a stable id for a passage from its text.

    @param text a passage
    @return "sciq-" and the first 12 hex digits of the SHA-1 of its normalised form
    """
    import hashlib

    return "sciq-" + hashlib.sha1(normalise_passage(text).encode("utf-8")).hexdigest()[:12]


def group_passages(rows: Iterable[Mapping[str, Any]]) -> tuple[list[Passage], int]:
    """
    Groups questions by identical support passage (identical after stripping outer whitespace).

    @param rows SciQ rows with "support" and "question"
    @return the passages in order of first appearance, and the number of rows dropped because
            their support was empty
    """
    by_text: dict[str, Passage] = {}
    empty = 0
    for row in rows:
        support = (row.get("support") or "").strip()
        question = (row.get("question") or "").strip()
        if not support:
            empty += 1
            continue
        passage = by_text.get(support)
        if passage is None:
            passage = by_text[support] = Passage(passage_id(support), support)
        if question:
            passage.references.append(question)
    return list(by_text.values()), empty


@dataclass(frozen=True)
class Overlap:
    """
    The train-overlap test result for the test passages.

    @param clean the passages not found in the train split
    @param exact passages dropped by normalised exact match
    @param fuzzy passages dropped by the fuzzy prefix test only
    """

    clean: list[Passage]
    exact: int
    fuzzy: int


def drop_train_overlap(passages: Sequence[Passage], train_supports: Iterable[str], *,
                       min_ratio: float = FUZZY_MIN_RATIO,
                       prefix_chars: int = FUZZY_PREFIX_CHARS) -> Overlap:
    """
    Drops test passages that also appear in the train split: a normalised exact match, or a
    rapidfuzz ratio of at least min_ratio between the first prefix_chars characters of the
    normalised passages.

    @param passages the test passages
    @param train_supports the train split's support passages (empty ones are ignored)
    @param min_ratio the fuzzy threshold, 0-100
    @param prefix_chars characters compared by the fuzzy test
    @return the clean passages and the counts dropped by each test
    """
    from rapidfuzz import fuzz, process

    train_norm = {normalise_passage(s) for s in train_supports if s and s.strip()}
    train_norm.discard("")
    train_prefixes = sorted({t[:prefix_chars] for t in train_norm})
    clean: list[Passage] = []
    exact = fuzzy = 0
    for passage in passages:
        norm = normalise_passage(passage.text)
        if norm in train_norm:
            exact += 1
            continue
        match = process.extractOne(norm[:prefix_chars], train_prefixes, scorer=fuzz.ratio,
                                   score_cutoff=min_ratio) if train_prefixes else None
        if match is not None:
            fuzzy += 1
            continue
        clean.append(passage)
    return Overlap(clean, exact, fuzzy)


def shuffled_ids(passages: Sequence[Passage], seed: int) -> list[str]:
    """
    Orders the passages for sampling, reproducibly.

    @param passages the clean passages
    @param seed the shuffle seed
    @return their ids, sorted and then shuffled with random.Random(seed); the first k ids are the
            sample of size k, so a smaller sample is a prefix of a larger one
    """
    ids = sorted(p.id for p in passages)
    random.Random(seed).shuffle(ids)
    return ids


def read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    """
    Reads every row of a parquet file.

    @param path a parquet file
    @return its rows
    """
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def download(filename: str, revision: str, cache: Path) -> Path:
    """
    Downloads one file of the SciQ dataset at a pinned commit, or reuses the cached copy.

    @param filename a file inside the SciQ dataset repo
    @param revision the dataset commit
    @param cache the data cache folder (the Hugging Face cache goes in its "hf" subfolder)
    @return the local path of the file
    @throws huggingface_hub.errors.HfHubHTTPError if the download fails
    """
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(SCIQ_REPO, filename, repo_type="dataset", revision=revision,
                                cache_dir=str(cache / "hf")))


def run_fetch(args: argparse.Namespace) -> int:
    """
    The fetch subcommand.

    @param args parsed arguments (n, seed, revision, test_parquet, train_parquet)
    @return the exit code
    """
    cache = cache_dir()
    test_path = args.test_parquet or download(SCIQ_TEST_FILE, args.revision, cache)
    train_path = args.train_parquet or download(SCIQ_TRAIN_FILE, args.revision, cache)
    test_rows = read_parquet_rows(test_path)
    train_rows = read_parquet_rows(train_path)
    passages, empty = group_passages(test_rows)
    overlap = drop_train_overlap(passages, (r.get("support") or "" for r in train_rows))
    ids = shuffled_ids(overlap.clean, args.seed)
    if args.n > len(ids):
        print(f"only {len(ids)} clean passages, fewer than --n {args.n}", file=sys.stderr)
        return 1
    refs_per_passage = Counter(len(p.references) for p in overlap.clean)
    sample = ids[: args.n]
    by_id = {p.id: p for p in overlap.clean}
    counts = {
        "revision": args.revision,
        "test_rows": len(test_rows),
        "train_rows": len(train_rows),
        "empty_support_rows": empty,
        "test_passages": len(passages),
        "dropped_exact": overlap.exact,
        "dropped_fuzzy": overlap.fuzzy,
        "clean_passages": len(overlap.clean),
        "clean_references": sum(len(p.references) for p in overlap.clean),
        "references_per_passage": {str(k): v for k, v in sorted(refs_per_passage.items())},
        "sample_n": len(sample),
        "sample_seed": args.seed,
        "sample_references": sum(len(by_id[i].references) for i in sample),
        "fuzzy_rule": f"rapidfuzz ratio >= {FUZZY_MIN_RATIO:g} on the first "
                      f"{FUZZY_PREFIX_CHARS} normalised characters",
    }
    write_json(cache / PASSAGES_FILE, {
        "counts": counts,
        "passages": [{"id": p.id, "text": p.text, "references": p.references}
                     for p in overlap.clean],
    })
    write_json(cache / SAMPLE_FILE, {"n": len(sample), "seed": args.seed, "ids": sample})
    print(json.dumps(counts, indent=1))
    return 0


def load_sample(n: int | None = None, cache: Path | None = None) -> list[Passage]:
    """
    Loads the sampled passages that fetch saved.

    @param n how many sampled passages to return (a prefix of the sample), or None for all
    @param cache the data cache folder, or None for cache_dir()
    @return the sampled passages, in sample order
    @throws FileNotFoundError if fetch has not run
    @throws ValueError if n is larger than the sample
    """
    cache = cache or cache_dir()
    data = read_json(cache / PASSAGES_FILE)
    sample = read_json(cache / SAMPLE_FILE)["ids"]
    if n is not None and n > len(sample):
        raise ValueError(f"--n {n} is larger than the fetched sample ({len(sample)}); "
                         f"run fetch with a larger --n")
    by_id = {p["id"]: Passage(p["id"], p["text"], list(p["references"])) for p in data["passages"]}
    return [by_id[i] for i in (sample if n is None else sample[:n])]


# --- generate -------------------------------------------------------------------------------


def available_models(base_url: str) -> set[str]:
    """
    Lists the models an Ollama server holds, sending the gateway token to a remote server.

    The request goes through qgen.remote, like the job's own model clients: a remote
    QGEN_OLLAMA_URL gets its bearer token (QGEN_OLLAMA_TOKEN), and a local one a plain request.

    @param base_url the Ollama server
    @return the model names it has (each with and without a ":latest" suffix)
    @throws qgen.remote.RemoteError if the server cannot be reached or refuses the request
    """
    from qgen import remote

    tags = remote.fetch_tags(remote.bind(base_url), timeout=10)
    names: set[str] = set()
    for model in tags.get("models", []):
        name = model.get("name") or model.get("model") or ""
        names.add(name)
        if name.endswith(":latest"):
            names.add(name[: -len(":latest")])
    return names


def resolve_model(name: str) -> str:
    """
    Maps a generator alias to its Ollama model name.

    @param name a model name or qgen.llm alias
    @return the Ollama model name
    """
    from qgen.llm import MODEL_ALIASES

    return MODEL_ALIASES.get(name, name)


def resolve_embedder(name: str) -> str:
    """
    Maps an embedder alias to its Ollama model name.

    @param name an embedder name or qgen.embed alias
    @return the Ollama model name
    """
    from qgen.embed import EMBED_ALIASES

    return EMBED_ALIASES.get(name, name)


def job_request(setup: Setup, lesson_id: str, args: argparse.Namespace) -> dict[str, Any]:
    """
    Builds the library job request for one passage and setup.

    @param setup the model setup
    @param lesson_id the passage's lesson id in the run library
    @param args parsed arguments (seed, verifier, repair_rounds)
    @return the library job request: one single-answer English question, forms off, the web app's
            other defaults
    """
    return {
        "lesson_id": lesson_id, "n_items": 1, "generator": setup.generator, "style": setup.style,
        "verifier": None if args.verifier == "none" else args.verifier,
        "embedder": DEFAULT_EMBEDDER, "seed": args.seed, "repair_rounds": args.repair_rounds,
        "types": ["single"], "n_options": DEFAULT_OPTIONS, "forms": False, "question_lang": "en",
    }


def generate_one(library, passage: Passage, setup: Setup, args: argparse.Namespace
                 ) -> dict[str, Any]:
    """
    Runs one library job for one passage, as the web API's worker does.

    @param library the run's qgen.library.Library
    @param passage the passage
    @param setup the model setup
    @param args parsed arguments
    @return the cache record: status "done" with the first item, or "no_item"
    @throws Exception whatever the job raised (the job is marked failed in the library)
    """
    from qgen.rag import run_library_job

    lesson, _ = library.add_lesson(passage.text, lang="en", lesson_id=passage.id)
    request = job_request(setup, lesson.id, args)
    job_id = library.create_job("lesson", request)
    start = time.monotonic()
    run_library_job(library, job_id, index=None)
    seconds = time.monotonic() - start
    items = library.items(job_id)
    record: dict[str, Any] = {
        "id": passage.id, "setup": setup.key, "job_id": job_id, "seconds": round(seconds, 2),
        "request": {k: v for k, v in request.items() if k != "lesson_id"},
    }
    if not items:
        return {**record, "status": "no_item"}
    stored = items[0]
    item = stored.item
    return {
        **record, "status": "done", "stem": item.stem, "options": list(item.options),
        "answer_indices": list(item.answer_indices), "passed": stored.passed,
        "failed_checks": sorted({c["name"] for c in stored.checks
                                 if not c.get("passed") and c.get("severity") == "reject"}),
    }


def run_generate(args: argparse.Namespace) -> int:
    """
    The generate subcommand: every requested setup in turn, one passage at a time, resuming from
    the cache. A setup whose generator (or the verifier or embedder) is not on the Ollama server is
    skipped and recorded in setups.json.

    @param args parsed arguments (n, setups, seed, verifier, repair_rounds)
    @return the exit code (1 if a passage still failed after its retries)
    """
    from qgen.cli import LIBRARY_FILE
    from qgen.library import Library
    from qgen.pipeline import DEFAULT_OLLAMA_URL

    runs = runs_dir()
    passages = load_sample(args.n)
    wanted = [s.strip() for s in args.setups.split(",") if s.strip()]
    known = {s.key: s for s in SETUPS}
    unknown = [k for k in wanted if k not in known]
    if unknown:
        print(f"unknown setup(s): {', '.join(unknown)}; known: {', '.join(known)}",
              file=sys.stderr)
        return 2
    models = available_models(DEFAULT_OLLAMA_URL)
    setups_path = runs / SETUPS_FILE
    status = read_json(setups_path) if setups_path.exists() else {}
    shared = [resolve_embedder(DEFAULT_EMBEDDER)]
    if args.verifier != "none":
        shared.append(resolve_model(args.verifier))
    library = Library(runs / "library" / LIBRARY_FILE)
    failures = 0
    try:
        for key in wanted:
            setup = known[key]
            needed = [resolve_model(setup.generator), *shared]
            missing = [m for m in needed if m not in models]
            if missing:
                status[key] = {"status": "skipped", "missing_models": missing}
                write_json(setups_path, status)
                print(f"{key}: skipped, missing model(s) {', '.join(missing)}", flush=True)
                continue
            status[key] = {"status": "run", "generator": resolve_model(setup.generator),
                           "style": setup.style, "verifier": args.verifier,
                           "repair_rounds": args.repair_rounds, "seed": args.seed}
            write_json(setups_path, status)
            failures += generate_setup(library, passages, setup, args, runs)
            if (runs / STOP_FILE).exists():
                break
    finally:
        library.close()
    return 1 if failures else 0


def generate_setup(library, passages: Sequence[Passage], setup: Setup, args: argparse.Namespace,
                   runs: Path) -> int:
    """
    Generates every passage of one setup that has no cached record yet.

    @param library the run's library
    @param passages the sampled passages
    @param setup the model setup
    @param args parsed arguments
    @param runs the run folder
    @return how many passages still failed after their retries
    """
    out_dir = runs / setup.key
    failures = 0
    for number, passage in enumerate(passages, 1):
        path = out_dir / f"{passage.id}.json"
        if path.exists():
            continue
        if (runs / STOP_FILE).exists():
            print(f"{setup.key}: stop file found, stopping before passage {number}", flush=True)
            return failures
        record = None
        for attempt, wait in enumerate((0, *RETRY_WAITS_S)):
            if wait:
                print(f"{setup.key} {number}/{len(passages)}: retry {attempt} in {wait} s",
                      flush=True)
                time.sleep(wait)
            try:
                record = generate_one(library, passage, setup, args)
                break
            except Exception as e:  # a failed job: model server busy, stalled or erroring
                print(f"{setup.key} {number}/{len(passages)} {passage.id}: "
                      f"{type(e).__name__}: {str(e)[:200]}", flush=True)
        if record is None:
            failures += 1
            continue
        write_json(path, record)
        print(f"{setup.key} {number}/{len(passages)} {passage.id}: {record['status']}"
              f" passed={record.get('passed')} {record['seconds']:.1f} s", flush=True)
    return failures


# --- metrics --------------------------------------------------------------------------------


def ngrams(tokens: Sequence[str], n: int) -> Counter:
    """
    Counts the n-grams of one order in a token sequence.

    @param tokens a token sequence
    @param n the n-gram order
    @return the counts of its n-grams
    """
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


@dataclass(frozen=True)
class BleuStats:
    """
    Sufficient statistics of BLEU-N for one or more segments.

    @param matches clipped n-gram matches per order (index 0 is unigrams)
    @param totals candidate n-grams per order
    @param cand_len candidate tokens
    @param ref_len effective reference tokens (the closest reference length per segment)
    """

    matches: tuple[int, ...]
    totals: tuple[int, ...]
    cand_len: int
    ref_len: int

    def __add__(self, other: "BleuStats") -> "BleuStats":
        """
        Adds the statistics of more segments.

        @param other statistics of more segments
        @return the summed statistics
        """
        return BleuStats(tuple(a + b for a, b in zip(self.matches, other.matches)),
                         tuple(a + b for a, b in zip(self.totals, other.totals)),
                         self.cand_len + other.cand_len, self.ref_len + other.ref_len)


def bleu_stats(candidate: Sequence[str], references: Sequence[Sequence[str]],
               max_n: int = BLEU3_ORDER) -> BleuStats:
    """
    Clipped n-gram counts for one candidate: each candidate n-gram counts at most as often as it
    appears in the one reference where it is most frequent.

    @param candidate the candidate tokens
    @param references the reference token lists (at least one)
    @param max_n the highest order
    @return the statistics; the effective reference length is the reference length closest to the
            candidate length (the shorter one on a tie)
    @throws ValueError if there is no reference
    """
    if not references:
        raise ValueError("at least one reference is needed")
    matches, totals = [], []
    for n in range(1, max_n + 1):
        cand = ngrams(candidate, n)
        max_ref: Counter = Counter()
        for ref in references:
            for gram, count in ngrams(ref, n).items():
                max_ref[gram] = max(max_ref[gram], count)
        matches.append(sum(min(count, max_ref[gram]) for gram, count in cand.items()))
        totals.append(sum(cand.values()))
    ref_len = min((len(r) for r in references), key=lambda r: (abs(r - len(candidate)), r))
    return BleuStats(tuple(matches), tuple(totals), len(candidate), ref_len)


def brevity_penalty(cand_len: int, ref_len: int) -> float:
    """
    Computes BLEU's brevity penalty.

    @param cand_len candidate length c
    @param ref_len effective reference length r
    @return 1 if c > r, else exp(1 - r/c) (0 for an empty candidate)
    """
    if cand_len == 0:
        return 0.0
    return 1.0 if cand_len > ref_len else math.exp(1 - ref_len / cand_len)


def bleu_from_stats(stats: BleuStats) -> float:
    """
    Turns summed n-gram statistics into a BLEU score.

    @param stats summed statistics
    @return BP * (p1 ... pN)^(1/N), in 0-1, with no smoothing: 0 if any precision is 0
    """
    precisions = [m / t if t else 0.0 for m, t in zip(stats.matches, stats.totals)]
    if min(precisions) == 0:
        return 0.0
    log_mean = sum(math.log(p) for p in precisions) / len(precisions)
    return brevity_penalty(stats.cand_len, stats.ref_len) * math.exp(log_mean)


def bleu_n(candidates: Sequence[Sequence[str]], references: Sequence[Sequence[Sequence[str]]],
           max_n: int = BLEU3_ORDER) -> float:
    """
    Corpus BLEU-N (Papineni et al., 2002; own implementation): clipped counts and lengths summed
    over the corpus.

    @param candidates candidate token lists
    @param references per candidate, its reference token lists
    @param max_n the highest order (3 for BLEU-3)
    @return the score in 0-1
    @throws ValueError if the lists differ in length or are empty
    """
    if not candidates or len(candidates) != len(references):
        raise ValueError("candidates and references must be non-empty and of equal length")
    total = None
    for cand, refs in zip(candidates, references):
        stats = bleu_stats(cand, refs, max_n)
        total = stats if total is None else total + stats
    return bleu_from_stats(total)


def make_rouge_scorer(lang: str):
    """
    Builds the ROUGE scorer for a language.

    @param lang "en" (rouge-score's tokenizer with the Porter stemmer) or "th" (PyThaiNLP words,
           no stemmer)
    @return a rouge_score.rouge_scorer.RougeScorer for rouge1, rouge2 and rougeL
    @throws ValueError if lang is unknown
    """
    from rouge_score import rouge_scorer

    types = ["rouge1", "rouge2", "rougeL"]
    if lang == "en":
        return rouge_scorer.RougeScorer(types, use_stemmer=True)
    if lang == "th":
        return rouge_scorer.RougeScorer(types, use_stemmer=False, tokenizer=ThaiRougeTokenizer())
    raise ValueError(f"lang must be 'en' or 'th', got {lang!r}")


def rouge_max(scorer, candidate: str, references: Sequence[str]) -> dict[str, float]:
    """
    Scores a question against each of its references and keeps the best F1 per ROUGE type.

    @param scorer a RougeScorer
    @param candidate the generated question
    @param references its references
    @return per ROUGE type, the highest F1 over the references (0-1)
    """
    best = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for ref in references:
        scores = scorer.score(ref, candidate)
        for key in best:
            best[key] = max(best[key], scores[key].fmeasure)
    return best


def copy_precision(scorer, text: str, passage: str) -> float:
    """
    Measures how much of a question is copied from its passage.

    @param scorer a RougeScorer with rougeL
    @param text a question
    @param passage its passage
    @return ROUGE-L precision of the question against the passage: the share of the question's
            tokens on the longest common subsequence (1.0 = every word in passage order)
    """
    return scorer.score(passage, text)["rougeL"].precision


def bootstrap_ci(n: int, statistic: Callable[[Sequence[int]], float], *,
                 resamples: int = BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_SEED,
                 level: float = CI_LEVEL) -> tuple[float, float]:
    """
    Percentile bootstrap over items: resample n indices with replacement, recompute the statistic.

    @param n the number of items
    @param statistic the statistic of a list of item indices
    @param resamples how many resamples
    @param seed the seed of random.Random
    @param level the confidence level
    @return the lower and upper percentile bounds
    @throws ValueError if n < 1
    """
    if n < 1:
        raise ValueError("the bootstrap needs at least one item")
    rng = random.Random(seed)
    values = sorted(statistic([rng.randrange(n) for _ in range(n)]) for _ in range(resamples))
    alpha = (1 - level) / 2
    low = values[int(math.floor(alpha * (resamples - 1)))]
    high = values[int(math.ceil((1 - alpha) * (resamples - 1)))]
    return low, high


def sacrebleu_corpus(hypotheses: Sequence[str], references: Sequence[Sequence[str]], lang: str):
    """
    Computes sacreBLEU corpus BLEU-4 with several references per question.

    @param hypotheses generated questions
    @param references per hypothesis, its references (any number, at least one)
    @param lang "en" (sacreBLEU's 13a tokenizer on raw text) or "th" (PyThaiNLP words joined by
           spaces, tokenizer "none")
    @return (score 0-100, signature string)
    """
    from sacrebleu.metrics import BLEU

    if lang == "th":
        hypotheses = [" ".join(words(h, "th")) for h in hypotheses]
        references = [[" ".join(words(r, "th")) for r in refs] for refs in references]
        bleu = BLEU(tokenize="none")
    else:
        bleu = BLEU()
    width = max(len(refs) for refs in references)
    streams = [[refs[i] if i < len(refs) else None for refs in references] for i in range(width)]
    result = bleu.corpus_score(list(hypotheses), streams)
    return result.score, str(bleu.get_signature())


def bertscore_f1(candidates: Sequence[str], references: Sequence[Sequence[str]], model: str,
                 lang: str) -> tuple[list[float], str]:
    """
    Computes rescaled BERTScore F1 per question with bert-score.

    @param candidates generated questions
    @param references per candidate, its references; bert-score keeps the best F1 over them
    @param model the BERTScore model (roberta-large by default)
    @param lang the language bert-score's baseline file is chosen for
    @return per candidate the rescaled F1, and bert-score's hash string
    """
    import bert_score
    import transformers

    transformers.logging.set_verbosity_error()  # the unused pooler weights are expected
    (_, _, f1), hash_code = bert_score.score(list(candidates), [list(r) for r in references],
                                             model_type=model, lang=lang,
                                             rescale_with_baseline=True, return_hash=True,
                                             batch_size=32)
    return [float(x) for x in f1], str(hash_code)


@dataclass
class SetupScores:
    """
    The scores of one setup (every value on a 0-100 scale).

    @param n passages scored
    @param metrics metric name -> {"value", "ci": [low, high]}
    @param copy the copy check: mean ROUGE-L precision of the stems and share at or above
           COPY_THRESHOLD
    @param passed how many of the scored questions passed every reject check
    """

    n: int
    metrics: dict[str, dict[str, Any]]
    copy: dict[str, float]
    passed: int


def score_setup(passages: Sequence[Passage], stems: Sequence[str], lang: str, *,
                seed: int = DEFAULT_SEED, resamples: int = BOOTSTRAP_RESAMPLES,
                bert: Sequence[float] | None = None) -> tuple[dict[str, dict[str, Any]],
                                                              dict[str, float], str]:
    """
    Every metric of one setup, with bootstrap intervals over passages.

    @param passages the scored passages (with references)
    @param stems the generated stem per passage
    @param lang "en" or "th"
    @param seed the bootstrap seed
    @param resamples bootstrap resamples
    @param bert per passage BERTScore F1, or None if not run
    @return metrics (name -> value and CI, 0-100), the copy check, and the sacreBLEU signature
    """
    refs = [p.references for p in passages]
    cand_tokens = [words(s, lang) for s in stems]
    ref_tokens = [[words(r, lang) for r in rs] for rs in refs]
    scorer = make_rouge_scorer(lang)
    rouge = [rouge_max(scorer, s, rs) for s, rs in zip(stems, refs)]
    n = len(stems)
    bleu4, signature = sacrebleu_corpus(stems, refs, lang)

    def bleu4_of(idx: Sequence[int]) -> float:
        """Computes sacreBLEU BLEU-4 over a resample of the passages."""
        return sacrebleu_corpus([stems[i] for i in idx], [refs[i] for i in idx], lang)[0]

    def bleu3_of(idx: Sequence[int]) -> float:
        """Computes BLEU-3 over a resample of the passages."""
        return 100 * bleu_n([cand_tokens[i] for i in idx], [ref_tokens[i] for i in idx])

    def mean_of(values: Sequence[float]) -> Callable[[Sequence[int]], float]:
        """Builds a statistic that averages per-passage values over a resample."""
        return lambda idx: 100 * sum(values[i] for i in idx) / len(idx)

    metrics: dict[str, dict[str, Any]] = {}
    for name, value, stat in [
        ("bleu4", bleu4, bleu4_of),
        ("bleu3", bleu3_of(range(n)), bleu3_of),
        *[(key, mean_of([r[key] for r in rouge])(range(n)), mean_of([r[key] for r in rouge]))
          for key in ("rouge1", "rouge2", "rougeL")],
        *([("bertscore", mean_of(bert)(range(n)), mean_of(bert))] if bert is not None else []),
    ]:
        low, high = bootstrap_ci(n, stat, resamples=resamples, seed=seed)
        metrics[name] = {"value": value, "ci": [low, high]}
    copy_scores = [copy_precision(scorer, s, p.text) for s, p in zip(stems, passages)]
    copy = {"mean": 100 * sum(copy_scores) / n,
            "copied_share": 100 * sum(c >= COPY_THRESHOLD for c in copy_scores) / n}
    return metrics, copy, signature


def reference_copy(passages: Sequence[Passage], lang: str) -> dict[str, float]:
    """
    The copy check for the reference questions themselves.

    @param passages the passages
    @param lang "en" or "th"
    @return mean ROUGE-L precision of every reference against its passage (0-100), the share at or
            above COPY_THRESHOLD, and the number of references
    """
    scorer = make_rouge_scorer(lang)
    values = [copy_precision(scorer, r, p.text) for p in passages for r in p.references]
    return {"mean": 100 * sum(values) / len(values),
            "copied_share": 100 * sum(v >= COPY_THRESHOLD for v in values) / len(values),
            "n": len(values)}


def load_generations(setup_key: str, passages: Sequence[Passage], runs: Path
                     ) -> dict[str, dict[str, Any]]:
    """
    Loads the cached generations of one setup.

    @param setup_key a setup
    @param passages the sampled passages
    @param runs the run folder
    @return passage id -> cached record, for the passages that have one
    """
    out = {}
    for p in passages:
        path = runs / setup_key / f"{p.id}.json"
        if path.exists():
            out[p.id] = read_json(path)
    return out


def run_score(args: argparse.Namespace) -> int:
    """
    The score subcommand: offline, from the cached generations.

    @param args parsed arguments (n, lang, seed, resamples, bertscore, bertscore_model)
    @return the exit code (1 if no setup has generations)
    """
    runs = runs_dir()
    passages = load_sample(args.n)
    setups_status = read_json(runs / SETUPS_FILE) if (runs / SETUPS_FILE).exists() else {}
    per_setup: dict[str, Any] = {}
    scored: dict[str, tuple[list[Passage], list[str], list[dict[str, Any]]]] = {}
    for setup in SETUPS:
        records = load_generations(setup.key, passages, runs)
        if not records:
            continue
        done = [(p, records[p.id]) for p in passages
                if p.id in records and records[p.id].get("status") == "done"]
        scored[setup.key] = ([p for p, _ in done], [r["stem"] for _, r in done],
                             [r for _, r in done])
        per_setup[setup.key] = {"generated": len(records), "no_item": sum(
            r.get("status") == "no_item" for r in records.values())}
    if not scored:
        print("no cached generations: run generate first", file=sys.stderr)
        return 1
    bert_hash = None
    bert_by_setup: dict[str, list[float]] = {}
    if args.bertscore:
        order = [(key, i) for key, (ps, _, _) in scored.items() for i in range(len(ps))]
        cands = [scored[key][1][i] for key, i in order]
        refs = [scored[key][0][i].references for key, i in order]
        f1, bert_hash = bertscore_f1(cands, refs, args.bertscore_model, args.lang)
        for (key, _), value in zip(order, f1):
            bert_by_setup.setdefault(key, []).append(value)
    signature = None
    for key, (ps, stems, records) in scored.items():
        metrics, copy, signature = score_setup(ps, stems, args.lang, seed=args.seed,
                                               resamples=args.resamples,
                                               bert=bert_by_setup.get(key))
        per_setup[key].update({
            "n": len(ps), "metrics": metrics, "copy": copy,
            "passed": sum(bool(r.get("passed")) for r in records),
            "mean_seconds": sum(r.get("seconds", 0) for r in records) / len(records),
        })
    all_scored = {p.id: p for ps, _, _ in scored.values() for p in ps}
    common = set.intersection(*[{p.id for p in ps} for ps, _, _ in scored.values()])
    result = {
        "lang": args.lang, "n_requested": len(passages), "seed": args.seed,
        "resamples": args.resamples, "ci_level": CI_LEVEL,
        "sacrebleu_signature": signature,
        "bertscore": {"run": bool(args.bertscore), "model": args.bertscore_model,
                      "hash": bert_hash},
        "setups_status": setups_status,
        "setups": per_setup,
        "common_passages": len(common),
        "reference_copy": reference_copy(list(all_scored.values()), args.lang),
        "copy_threshold": COPY_THRESHOLD,
        "tokenizers": tokenizer_notes(args.lang),
    }
    write_json(runs / SCORES_FILE, result)
    for key, data in per_setup.items():
        if "metrics" in data:
            line = ", ".join(f"{m} {v['value']:.2f}" for m, v in data["metrics"].items())
            print(f"{key}: n={data['n']} {line}")
    print(f"sacreBLEU signature: {signature}")
    return 0


def tokenizer_notes(lang: str) -> dict[str, str]:
    """
    Names the tokenizer each metric used.

    @param lang "en" or "th"
    @return per metric, the tokenizer it used, for the report
    """
    if lang == "th":
        return {
            "BLEU-4": "PyThaiNLP words (qgen.text.words) joined by spaces, sacreBLEU tokenize none",
            "BLEU-3": "PyThaiNLP words (qgen.text.words), lower case, punctuation dropped",
            "ROUGE": "PyThaiNLP words (qgen.text.words), no stemmer",
        }
    return {
        "BLEU-4": "sacreBLEU 13a on the raw text (case-sensitive)",
        "BLEU-3": "qgen.text.words: lower-case letter and digit runs, punctuation dropped",
        "ROUGE": ("rouge-score default tokenizer (lower case, [a-z0-9] runs) with the Porter "
                  "stemmer"),
    }


# --- report ---------------------------------------------------------------------------------

METRIC_COLUMNS = (("bleu4", "BLEU-4"), ("bleu3", "BLEU-3"), ("rouge1", "ROUGE-1"),
                  ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L"), ("bertscore", "BERTScore F1"))
"""Report table columns: score key and heading."""


def format_metric(entry: Mapping[str, Any] | None) -> str:
    """
    Formats a metric with its confidence interval.

    @param entry a metric's value and CI, or None
    @return "12.3 [10.1, 14.6]", or "not run"
    """
    if entry is None:
        return "not run"
    low, high = entry["ci"]
    return f"{entry['value']:.1f} [{low:.1f}, {high:.1f}]"


def references_line(per_passage: Mapping[str, int]) -> str:
    """
    Describes how many references the passages have.

    @param per_passage number of references -> number of clean passages with that many
    @return one sentence for the report
    """
    if list(per_passage) == ["1"]:
        return ("Every clean passage has exactly one reference question, so the maximum over "
                "references reduces to that one reference.")
    return "References per clean passage: " + ", ".join(
        f"{k} on {v:,} passages" for k, v in per_passage.items()) + "."


def render_report(scores: Mapping[str, Any], counts: Mapping[str, Any],
                  commands: Sequence[str]) -> str:
    """
    Renders the reference-overlap report.

    @param scores the score subcommand's output
    @param counts the fetch counts
    @param commands the commands run, as public_command lines
    @return the report Markdown; it quotes no SciQ text
    """
    status = scores.get("setups_status", {})
    lines = [
        "# Reference overlap against SciQ test questions",
        "",
        "> **Secondary metric.** n-gram and embedding overlap with crowd-written reference "
        "questions. The primary quality measure is the checker pass rate (scorecard reports); "
        "read these numbers with the limitations below.",
        "",
        "Generated by `evaluation/reference_overlap.py report`; do not edit by hand.",
        "",
        "## Data",
        "",
        f"- Source: SciQ (`{SCIQ_REPO}`), test split, revision `{counts['revision'][:12]}`, "
        f"licence {SCIQ_LICENSE}. Only aggregates are published here.",
        "- A passage is one support paragraph; its references are all the test questions "
        "written on it.",
        "",
        "| Step | Count |",
        "|---|---:|",
        f"| Test rows | {counts['test_rows']:,} |",
        f"| Rows dropped for an empty support passage | {counts['empty_support_rows']:,} |",
        f"| Distinct test passages | {counts['test_passages']:,} |",
        "| Dropped: also in the train split, normalised exact match | "
        f"{counts['dropped_exact']:,} |",
        f"| Dropped: also in the train split, fuzzy ({counts['fuzzy_rule']}) | "
        f"{counts['dropped_fuzzy']:,} |",
        f"| Clean passages | {counts['clean_passages']:,} |",
        f"| Sampled passages (seed {counts['sample_seed']}) | {scores['n_requested']:,} |",
        "",
        references_line(counts["references_per_passage"]),
        "",
        "## Setups",
        "",
        "| Setup | Description | Status |",
        "|---|---|---|",
    ]
    for setup in SETUPS:
        st = status.get(setup.key)
        if st is None:
            text = "not run"
        elif st.get("status") == "skipped":
            text = "skipped: model not available (" + ", ".join(st.get("missing_models", [])) + ")"
        else:
            text = "run"
        lines.append(f"| `{setup.key}` | {setup.label} | {text} |")
    any_run = next((st for st in status.values() if st.get("status") == "run"), None)
    if any_run:
        lines += [
            "",
            "Every setup generated one single-answer, four-option English question per passage "
            "through the library job API the web API uses (`qgen.rag.run_library_job`): forms "
            f"off, seed {any_run.get('seed')}, verifier `{any_run.get('verifier')}`, "
            f"repair rounds {any_run.get('repair_rounds')}, embedder `{DEFAULT_EMBEDDER}`. "
            "The scored text is the question stem; options are not scored.",
        ]
    lines += [
        "",
        "## Scores",
        "",
        f"All values on a 0-100 scale, with bootstrap {int(scores['ci_level'] * 100)}% "
        f"confidence intervals over passages ({scores['resamples']:,} resamples, seed "
        f"{scores['seed']}). ROUGE and BERTScore take the best reference per passage; BLEU uses "
        "all references of a passage at once.",
        "",
        "| Setup | n | Passed checks | " + " | ".join(h for _, h in METRIC_COLUMNS) + " |",
        "|---|---:|---:|" + "---|" * len(METRIC_COLUMNS),
    ]
    for key, data in scores["setups"].items():
        if "metrics" not in data:
            continue
        cells = [format_metric(data["metrics"].get(m)) for m, _ in METRIC_COLUMNS]
        lines.append(f"| `{key}` | {data['n']} | {data['passed']} of {data['n']} | "
                     + " | ".join(cells) + " |")
    lines += [""]
    incomplete = [(k, d) for k, d in scores["setups"].items()
                  if d.get("n", 0) < scores["n_requested"]]
    for key, data in incomplete:
        lines.append(f"- `{key}`: {data.get('n', 0)} of {scores['n_requested']} passages scored "
                     f"({data.get('no_item', 0)} produced no question; "
                     f"{scores['n_requested'] - data.get('generated', 0)} not generated).")
    if incomplete:
        lines.append(f"- Passages scored for every setup: {scores['common_passages']}.")
        lines.append("")
    ref_copy = scores["reference_copy"]
    threshold = int(scores["copy_threshold"] * 100)
    lines += [
        "## Copy check",
        "",
        "ROUGE-L precision of a question against its own passage: the share of the question's "
        "words that lie, in order, on the longest common subsequence with the passage. A high "
        "value with high overlap scores would mean the question copies the passage rather than "
        "matching the references.",
        "",
        f"| Questions | Mean ROUGE-L precision vs passage | Share at or above {threshold} |",
        "|---|---:|---:|",
        f"| SciQ references ({ref_copy['n']}) | {ref_copy['mean']:.1f} | "
        f"{ref_copy['copied_share']:.0f}% |",
    ]
    for key, data in scores["setups"].items():
        if "copy" in data:
            lines.append(f"| `{key}` ({data['n']}) | {data['copy']['mean']:.1f} | "
                         f"{data['copy']['copied_share']:.0f}% |")
    bert = scores["bertscore"]
    lines += [
        "",
        "## Signatures and tokenizers",
        "",
        f"- sacreBLEU: `{scores['sacrebleu_signature']}`",
        f"- BERTScore: `{bert['hash']}` (F1, rescaled with the bert-score baseline)"
        if bert["run"] else "- BERTScore: not run (`score --bertscore` to run it).",
        "- BLEU-3 (Papineni et al., 2002, with n = 3; own implementation): BP · (p1 p2 p3)^(1/3) "
        "over the corpus, clipped counts "
        "(each n-gram at most as often as in the reference where it is most frequent), "
        "BP = exp(1 − r/c) when c ≤ r with r the closest reference length, no smoothing.",
    ]
    for metric, note in scores["tokenizers"].items():
        lines.append(f"- {metric} tokens: {note}.")
    lines += ["", "## Commands", "", "```"] + list(commands) + ["```", ""]
    lines += [
        "## Limitations",
        "",
        "1. One passage admits many valid questions, so a low overlap does not mean a bad "
        "question.",
        "2. SciQ questions are crowd-written in one style. The fine-tuned setup (`sft-short`) "
        "trained on SciQ train rows, so it is favoured by construction; test passages that also "
        "appear in the train split were dropped, but the question style was still learned.",
        "3. English only. The app's main language is Thai, and no Thai reference set exists "
        "(`--lang th` is there for a future set).",
        "4. Overlap ignores correctness, answerability, distractor quality and grounding, which "
        "are what the checks measure.",
        "5. Scores depend on the tokenizer and the BERTScore model (see the signatures above).",
        f"6. {scores['n_requested']} passages and one seed.",
        "",
    ]
    return "\n".join(lines)


def run_report(args: argparse.Namespace) -> int:
    """
    The report subcommand.

    @param args parsed arguments (out)
    @return the exit code
    """
    runs = runs_dir()
    scores = read_json(runs / SCORES_FILE)
    counts = read_json(cache_dir() / PASSAGES_FILE)["counts"]
    commands_path = runs / COMMANDS_FILE
    commands = [json.loads(row)["command"] for row in
                commands_path.read_text(encoding="utf-8").splitlines() if row.strip()] \
        if commands_path.exists() else []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(scores, counts, commands), encoding="utf-8")
    print(f"wrote {out.name}")
    return 0


# --- command line ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """
    Parses the command line.

    @param argv the arguments, or None for sys.argv
    @return the parsed arguments
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download SciQ, drop train overlaps, sample passages")
    fetch.add_argument("--n", type=int, default=DEFAULT_N)
    fetch.add_argument("--seed", type=int, default=DEFAULT_SEED)
    fetch.add_argument("--revision", default=SCIQ_REVISION)
    fetch.add_argument("--test-parquet", type=Path, default=None,
                       help="a local copy of the test parquet instead of downloading")
    fetch.add_argument("--train-parquet", type=Path, default=None,
                       help="a local copy of the train parquet instead of downloading")

    gen = sub.add_parser("generate", help="one question per passage and setup, cached")
    gen.add_argument("--n", type=int, default=DEFAULT_N)
    gen.add_argument("--setups", default=",".join(s.key for s in SETUPS))
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    gen.add_argument("--verifier", default=DEFAULT_VERIFIER,
                     help="verifier model or alias, or 'none'")
    gen.add_argument("--repair-rounds", type=int, default=DEFAULT_REPAIR_ROUNDS)

    score = sub.add_parser("score", help="metrics from the cached generations (offline)")
    score.add_argument("--n", type=int, default=DEFAULT_N)
    score.add_argument("--lang", choices=("en", "th"), default="en")
    score.add_argument("--seed", type=int, default=DEFAULT_SEED)
    score.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    score.add_argument("--bertscore", action="store_true",
                       help="also BERTScore F1 (downloads the model on first use)")
    score.add_argument("--bertscore-model", default=DEFAULT_BERTSCORE_MODEL)

    report = sub.add_parser("report", help="write the Markdown report from the scores")
    report.add_argument("--out", default=str(REPORT_PATH))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Runs one subcommand.

    @param argv the arguments, or None for sys.argv
    @return the exit code
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    handlers = {"fetch": run_fetch, "generate": run_generate, "score": run_score,
                "report": run_report}
    if args.command == "report":  # listed in the report it writes
        record_command(argv, runs_dir())
        return run_report(args)
    code = handlers[args.command](args)
    if code == 0:
        record_command(argv, runs_dir())
    return code


if __name__ == "__main__":
    sys.exit(main())
