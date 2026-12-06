"""
Self-generated training items: the generator writes items on Wikipedia passages outside the test
set, the checks keep only the items that pass every reject check, and the survivors become source
item records for training/build_sft.py.

    uv run python training/distill.py --lang th --limit-chunks 4
    uv run python training/distill.py --lang en --limit-chunks 2 --max-chunks-per-passage 1
    uv run python training/distill.py --lang th --backend openai \\
        --model typhoon-ai/typhoon2.5-qwen3-30b-a3b --base-url https://<pod>-8000.proxy.runpod.net/v1

The --backend openai form runs the generator on any OpenAI-compatible server (vLLM on the RunPod
pod); the verifier and the embedder stay on the local Ollama.

Flow, one batch of --batch-chunks chunks at a time so each model loads once per batch on a shared
GPU (generator for the whole batch, then the verifier, then the embedder):

1. Passages: data/sft/passages/*.json (fetched by training/fetch_passages.py, already filtered against
   the test set), one language, in a seeded order so a short run mixes subjects.
2. normalize + chunk_lesson with the app's chunk size (qgen.pipeline.CHUNK_MAX_TOKENS).
3. Plan ITEMS_PER_CHUNK items on every chunk (plan_slots over the passage, max_per_chunk equal to
   ITEMS_PER_CHUNK), so the Bloom's levels and difficulties follow the app's default mix.
4. Generate with style "full" (the prompted teacher).
5. Check: code checks, the verifier with the chunk, and the closed-book call, which hosts the
   standalone reject check (a question that needs the slide, or asks about an example's trivia)
   besides the needs_lesson warning. It is on by default (--no-closed-book skips it: one verifier
   call per item instead of two, but such questions then reach the training data). run_checks
   skips its own duplicate check, which would compare the whole batch across documents.
6. Duplicates: the items that passed everything else, against every item already kept for the same
   passage (earlier chunks, earlier runs) and against each other.
7. Kept items get their evidence replaced by the exact passage text it matched
   (qgen.ground.copied_evidence), so the fine-tune learns to copy word for word, not the
   generator's slips (a dropped word, a stray hyphen inside a Thai word).
8. Every chunk with at least one kept item appends one source item record (docs/design/design.md) to
   data/sft/items/selfgen-<lang>.jsonl; every finished chunk appends a progress line to
   data/sft/distill/selfgen-<lang>.progress.jsonl. A chunk whose generation call failed is not
   marked done, so a rerun retries it.

Resumable: chunks already in the progress file (or in the items file) are skipped. A run killed
mid-write leaves a torn last line; it is skipped on reading, and the next append starts on a new
line so no record is glued to it. Records are written before their progress lines, so a lost
record is never marked done. A verifier or embedder failure stops the run, because unverified
items must never reach the training data.

Writes runs/distill/summary-<lang>.json: pass counts per check, items kept per chunk, seconds per
kept item and per stage, and the projected hours for TARGET_KEPT_ITEMS kept items.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

from qgen.checks import VERIFIER_PROMPT_VERSION, CheckStats, ItemReport, run_checks  # noqa: E402
from qgen.ground import copied_evidence  # noqa: E402
from qgen.embed import Embedder  # noqa: E402
from qgen.generate import DEFAULT_TEMPERATURE, GenerationCall, generate_for_chunk  # noqa: E402
from qgen.llm import LLMClient, LLMError, OllamaClient, make_client  # noqa: E402
from qgen.pipeline import (  # noqa: E402
    CHUNK_MAX_TOKENS,
    CHUNK_MIN_TOKENS,
    DEFAULT_OLLAMA_URL,
    GENERATOR_NUM_CTX,
    VERIFIER_NUM_CTX,
    check_pass_counts,
    generation_info,
    items_from_calls,
    recheck_duplicates,
)
from qgen.planner import Slot, plan_slots  # noqa: E402
from qgen.prompts import PROMPT_VERSION  # noqa: E402
from qgen.schema import GeneratedMCQ, MCQItem  # noqa: E402
from qgen.text import Chunk, chunk_lesson, normalize  # noqa: E402

PASSAGE_DIR = ROOT / "data" / "sft" / "passages"
"""Where training/fetch_passages.py writes the passages (only *.json at the top level are passages)."""

ITEMS_DIR = ROOT / "data" / "sft" / "items"
"""Where source item records go; training/build_sft.py reads every *.jsonl here."""

PROGRESS_DIR = ROOT / "data" / "sft" / "distill"
"""Where the per-chunk progress files live (kept out of ITEMS_DIR, which holds only records)."""

SUMMARY_DIR = ROOT / "runs" / "distill"
"""Where the run summaries go."""

SOURCE = "selfgen"
"""The `source` of every record this script writes."""

LICENSE = "CC BY-SA 4.0"
"""Licence of the records: the passages are Wikipedia text (CC BY-SA 4.0) and the items derive from it."""

ITEMS_PER_CHUNK = 3
"""
Items planned on each chunk, which is also the number of items per generation call.

Three is what the app asks a call for most often (10 items over a 4-5 chunk lesson), so the
training records match the calls the fine-tune will serve. More per call gives more items per
second but more near-duplicates on one excerpt.
"""

MIN_CHUNK_TOKENS = 200
"""Chunks smaller than this (estimated tokens) are skipped: too little text for three items."""

BATCH_CHUNKS = 8
"""
Chunks per batch: generation for the whole batch, then all verifier calls, then the embeddings.

Larger batches swap models less often on a shared GPU (each swap costs seconds of load time);
smaller ones lose less work if a run stops. Progress is saved after every batch.
"""

TARGET_KEPT_ITEMS = 1000
"""The run size the summary projects the time for (about 1,000 Thai items for the fine-tune)."""

API_KEY_ENV = "QGEN_API_KEY"
"""Environment variable holding the OpenAI-compatible server's API key, if it needs one."""


@dataclass
class ChunkJob:
    """
    One chunk to distill, with its planned slots.

    @param passage the passage record (data/sft/passages/<id>.json, text normalized)
    @param chunk the chunk, offsets into the normalized passage text
    @param slots the planned slots, chunk_index pointing at the chunk's position in its passage
    """

    passage: dict[str, Any]
    chunk: Chunk
    slots: list[Slot]


@dataclass
class ChunkOutcome:
    """
    What one chunk produced.

    @param job the chunk job
    @param call the generation call
    @param reports reports of the items that came back valid, in slot order
    @param kept the kept items, as the model wrote them
    @param check_s this chunk's share of the batch's check seconds
    """

    job: ChunkJob
    call: GenerationCall
    reports: list[ItemReport] = field(default_factory=list)
    kept: list[GeneratedMCQ] = field(default_factory=list)
    check_s: float = 0.0


def load_passages(lang: str, passage_dir: Path = PASSAGE_DIR) -> list[dict[str, Any]]:
    """
    Loads the passages of one language, text normalized.

    @param lang "th" or "en"
    @param passage_dir the passages folder; only its top-level *.json files are read
    @return the passage records, sorted by id
    """
    passages = []
    for path in sorted(passage_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("lang") == lang and record.get("text"):
            record["text"] = normalize(record["text"])
            passages.append(record)
    return passages


def plan_passage(passage: dict[str, Any], seed: int) -> list[ChunkJob]:
    """
    Chunks a passage and plans ITEMS_PER_CHUNK items on every chunk big enough.

    @param passage a passage record with normalized text
    @param seed the run seed; each passage gets its own seed from it and its id
    @return one ChunkJob per chunk, in passage order
    """
    chunks = chunk_lesson(passage["text"], passage["id"], passage["lang"],
                          max_tokens=CHUNK_MAX_TOKENS, min_tokens=CHUNK_MIN_TOKENS)
    chunks = [chunk for chunk in chunks if chunk.n_tokens >= MIN_CHUNK_TOKENS]
    if not chunks:
        return []
    passage_seed = seed ^ zlib.crc32(passage["id"].encode("utf-8"))
    slots = plan_slots(chunks, ITEMS_PER_CHUNK * len(chunks), max_per_chunk=ITEMS_PER_CHUNK,
                       seed=passage_seed)
    jobs = []
    for position, chunk in enumerate(chunks):
        chunk_slots = [slot for slot in slots if slot.chunk_index == position]
        jobs.append(ChunkJob(passage, chunk, chunk_slots))
    return jobs


def select_jobs(
    passages: list[dict[str, Any]], done: set[str], *, seed: int, limit_chunks: int | None,
    max_chunks_per_passage: int | None,
) -> list[ChunkJob]:
    """
    Picks the chunks to distill this run, in a seeded passage order.

    @param passages the passages of one language
    @param done chunk ids already finished
    @param seed the run seed (passage order and plans)
    @param limit_chunks most chunks to return, or None for all
    @param max_chunks_per_passage most chunks to take from one passage, or None for all
    @return the chunk jobs, skipping finished chunks
    """
    order = list(passages)
    random.Random(seed).shuffle(order)
    jobs: list[ChunkJob] = []
    for passage in order:
        planned = plan_passage(passage, seed)
        if max_chunks_per_passage is not None:
            planned = planned[:max_chunks_per_passage]
        jobs += [job for job in planned if job.chunk.id not in done]
        if limit_chunks is not None and len(jobs) >= limit_chunks:
            return jobs[:limit_chunks]
    return jobs


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """
    @param path a JSONL file
    @return its records; a missing file gives none, and a broken last line (a crash mid-write) is
            skipped
    """
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def finished_chunks(progress: list[dict[str, Any]], records: list[dict[str, Any]]) -> set[str]:
    """
    @param progress the progress lines
    @param records the items file's records
    @return ids of chunks that are done: in the progress file or already in the items file
    """
    return {line["chunk_id"] for line in progress} | {record["passage_id"] for record in records}


def kept_by_document(records: list[dict[str, Any]]) -> dict[str, list[GeneratedMCQ]]:
    """
    @param records the items file's records
    @return the kept items of each source document (passage file id), for the duplicate check
    """
    kept: dict[str, list[GeneratedMCQ]] = {}
    for record in records:
        document = record.get("document_id") or record["passage_id"].split("#")[0]
        kept.setdefault(document, []).extend(GeneratedMCQ.model_validate(i) for i in record["items"])
    return kept


def to_generated(item: MCQItem, evidence: str | None = None) -> GeneratedMCQ:
    """
    @param item a checked item (options shuffled)
    @param evidence the evidence to store instead of the model's (the exact passage copy), or None
    @return the same item in the form the model writes (key plus three distractors), with the
            question form its slot asked for
    """
    return GeneratedMCQ(
        form=item.form, bloom=item.bloom, difficulty=item.difficulty,
        evidence=evidence or item.evidence,
        stem=item.stem, correct_answer=item.correct_answer, distractors=item.distractors,
        rationale=item.rationale,
    )


def run_batch(
    jobs: list[ChunkJob],
    generator: LLMClient,
    verifier: LLMClient,
    embedder,
    kept: dict[str, list[GeneratedMCQ]],
    *,
    lang: str,
    seed: int,
    temperature: float,
    closed_book: bool,
) -> tuple[list[ChunkOutcome], dict[str, Any]]:
    """
    Generates, checks and filters one batch of chunks.

    @param jobs the chunks of this batch
    @param generator the generator client
    @param verifier the verifier client
    @param embedder the embedder for the duplicate check, or None for stems only
    @param kept kept items per document so far; updated with this batch's kept items
    @param lang "th" or "en"
    @param seed the run seed
    @param temperature generator temperature
    @param closed_book whether to run the closed-book call too (standalone, needs_lesson)
    @return one outcome per chunk, and the batch's timing and token figures
    @throws LLMError if the verifier or the embedder fails
    """
    started = time.perf_counter()
    calls = []
    for position, job in enumerate(jobs):
        slots = [replace(slot, chunk_index=position) for slot in job.slots]
        calls.append(generate_for_chunk(
            generator, job.chunk, slots, lang, style="full", temperature=temperature,
            seed=seed + zlib.crc32(job.chunk.id.encode("utf-8")) % 100_000,
            lesson_title=job.passage.get("title"),
        ))
    generate_s = time.perf_counter() - started

    started = time.perf_counter()
    entries = items_from_calls(calls, seed)
    with_items = [(slot, item) for slot, item, _ in entries if item is not None]
    stats = CheckStats()
    reports = run_checks(
        [item for _, item in with_items], [slot.chunk_index for slot, _ in with_items],
        [job.chunk for job in jobs], lang, verifier=verifier, embedder=None,
        closed_book=closed_book, stats=stats, duplicates=False,
    )
    duplicate_started = time.perf_counter()
    by_document: dict[str, list[ItemReport]] = {}
    for report in reports:
        if report.passed:
            by_document.setdefault(jobs[report.chunk_index].passage["id"], []).append(report)
    for document, document_reports in by_document.items():
        recheck_duplicates(kept.get(document, []), document_reports, embedder)
    stats.add_seconds("duplicate", time.perf_counter() - duplicate_started)
    check_s = time.perf_counter() - started

    outcomes = [ChunkOutcome(job, call, check_s=check_s / len(jobs)) for job, call in zip(jobs, calls)]
    for report in reports:
        outcome = outcomes[report.chunk_index]
        outcome.reports.append(report)
        if report.passed:
            exact = copied_evidence(report.item.evidence, outcome.job.chunk, lang)
            generated = to_generated(report.item, exact)
            outcome.kept.append(generated)
            kept.setdefault(outcome.job.passage["id"], []).append(generated)
    info = {
        "generate_s": generate_s,
        "check_s": check_s,
        "generation": generation_info(calls, getattr(generator, "model", None)),
        "check_stats": {"seconds": stats.seconds, "verifier_calls": stats.verifier_calls,
                        "verifier_load_s": stats.verifier_load_s,
                        "verifier_wall_s": stats.verifier_wall_s},
    }
    return outcomes, info


def make_record(outcome: ChunkOutcome, *, generator: str, verifier: str) -> dict[str, Any]:
    """
    Builds the source item record of one chunk (docs/design/design.md, "Training data").

    @param outcome a chunk with at least one kept item
    @param generator the generator model name
    @param verifier the verifier model name
    @return the record: passage_id is the chunk id, document_id the passage file id
    """
    passage, chunk = outcome.job.passage, outcome.job.chunk
    return {
        "source": SOURCE,
        "passage_id": chunk.id,
        "document_id": passage["id"],
        "lang": passage["lang"],
        "title": passage.get("title"),
        "heading": chunk.heading if chunk.heading != passage.get("title") else None,
        "passage": chunk.text,
        "items": [item.model_dump(mode="json") for item in outcome.kept],
        "license": LICENSE,
        "url": passage.get("url"),
        "category": passage.get("category"),
        "generator": generator,
        "verifier": verifier,
        "prompt_version": PROMPT_VERSION,
        "verifier_prompt_version": VERIFIER_PROMPT_VERSION,
    }


def make_progress_line(outcome: ChunkOutcome) -> dict[str, Any]:
    """
    @param outcome a finished chunk
    @return its progress line: counts, per-check pass counts, tokens and seconds
    """
    call = outcome.call
    result = call.result
    return {
        "chunk_id": outcome.job.chunk.id,
        "document_id": outcome.job.passage["id"],
        "requested": len(call.slots),
        "valid": len(call.valid_items),
        "kept": len(outcome.kept),
        "checks": check_pass_counts(outcome.reports),
        "item_errors": [error for error in call.item_errors if error],
        "prompt_tokens": result.prompt_tokens if result else None,
        "completion_tokens": result.completion_tokens if result else None,
        "generate_s": result.wall_s if result else None,
        "server_generate_s": result.timings.get("generate_s") if result else None,
        "check_s": outcome.check_s,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """
    Appends rows to a JSONL file and flushes, so a crash loses at most the batch in progress.

    A file that doesn't end in a newline (a run killed mid-write) first gets one, so the first new
    row starts on its own line instead of being glued to the torn one and lost with it.

    @param path the file (created with its folder if missing)
    @param rows the rows to append
    """
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    start_on_new_line(path)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def start_on_new_line(path: Path) -> None:
    """
    Makes sure the next append to a file starts on a new line.

    @param path a file; nothing happens if it is missing or empty
    """
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as f:
        f.seek(-1, 2)
        last = f.read(1)
    if last != b"\n":
        with path.open("ab") as f:
            f.write(b"\n")


def summarize(progress: list[dict[str, Any]], run: dict[str, Any]) -> dict[str, Any]:
    """
    Sums up every finished chunk (all runs) and this run's speed.

    @param progress every progress line, earlier runs included
    @param run this run's figures: chunks, kept, wall_s, generate_s, check_s, tokens
    @return the summary: totals, pass counts and rates per check, seconds per kept item and the
            projected hours for TARGET_KEPT_ITEMS
    """
    checks: dict[str, Counter] = {}
    for line in progress:
        for name, counts in line["checks"].items():
            checks.setdefault(name, Counter()).update(counts)
    requested = sum(line["requested"] for line in progress)
    valid = sum(line["valid"] for line in progress)
    kept = sum(line["kept"] for line in progress)
    per_kept = run["wall_s"] / run["kept"] if run.get("kept") else None
    return {
        "all_runs": {
            "chunks": len(progress),
            "items_requested": requested,
            "items_valid": valid,
            "items_kept": kept,
            "schema_pass_rate": valid / requested if requested else None,
            "keep_rate": kept / requested if requested else None,
            "kept_per_chunk": kept / len(progress) if progress else None,
            "checks": {
                name: {"passed": c["passed"], "failed": c["failed"],
                       "pass_rate": c["passed"] / (c["passed"] + c["failed"])}
                for name, c in checks.items()
            },
        },
        "this_run": run,
        "seconds_per_kept_item": per_kept,
        f"projected_hours_for_{TARGET_KEPT_ITEMS}_kept": (
            per_kept * TARGET_KEPT_ITEMS / 3600 if per_kept else None
        ),
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lang", required=True, choices=("th", "en"))
    parser.add_argument("--backend", default="ollama", choices=("ollama", "openai"))
    parser.add_argument("--model", default="typhoon", help="generator model or qgen.llm alias")
    parser.add_argument("--base-url", default=None, help="generator server (default: local Ollama)")
    parser.add_argument("--verifier", default="typhoon")
    parser.add_argument("--embedder", default="bge-m3", help='duplicate-check embedder, or "none"')
    parser.add_argument("--limit-chunks", type=int, default=None, help="chunks to do this run")
    parser.add_argument("--max-chunks-per-passage", type=int, default=None)
    parser.add_argument("--batch-chunks", type=int, default=BATCH_CHUNKS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--no-closed-book", dest="closed_book", action="store_false",
                        help="skip the closed-book call (standalone and needs_lesson): faster, "
                             "but context-dependent questions are kept")
    parser.add_argument("--out", type=Path, default=None,
                        help="items file (default data/sft/items/selfgen-<lang>.jsonl)")
    parser.add_argument("--dry-run", action="store_true", help="list the chunks and stop")
    args = parser.parse_args(argv)
    if args.batch_chunks < 1:
        parser.error("--batch-chunks must be >= 1")
    return args


def make_generator(args: argparse.Namespace) -> LLMClient:
    """
    @param args parsed arguments
    @return the generator client; an OpenAI-compatible server gets the key from API_KEY_ENV
    """
    if args.backend == "ollama":
        return make_client(args.model, "ollama", args.base_url or DEFAULT_OLLAMA_URL,
                           num_ctx=GENERATOR_NUM_CTX)
    return make_client(args.model, "openai", args.base_url, api_key=os.environ.get(API_KEY_ENV))


def _clock(seconds: float) -> str:
    """
    @param seconds a duration
    @return it as h:mm:ss
    """
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def main(argv: list[str] | None = None) -> int:
    """
    Runs the distillation for one language.

    @param argv command-line arguments, or None for sys.argv
    @return 0 on success, 1 if a server failed or nothing could be generated
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    out = args.out or ITEMS_DIR / f"{SOURCE}-{args.lang}.jsonl"
    progress_path = PROGRESS_DIR / f"{out.stem}.progress.jsonl"
    summary_path = SUMMARY_DIR / f"summary-{out.stem}.json"

    records = read_jsonl(out)
    progress = read_jsonl(progress_path)
    done = finished_chunks(progress, records)
    kept = kept_by_document(records)
    passages = load_passages(args.lang)
    jobs = select_jobs(passages, done, seed=args.seed, limit_chunks=args.limit_chunks,
                       max_chunks_per_passage=args.max_chunks_per_passage)
    print(f"{len(passages)} {args.lang} passages; {len(done)} chunks done before; "
          f"{len(jobs)} chunks to do now -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    if args.dry_run:
        for job in jobs:
            print(f"  {job.chunk.id}  {job.chunk.n_tokens} tok  {job.passage.get('title')}")
        return 0
    if not jobs:
        return 0

    generator = make_generator(args)
    verifier = OllamaClient(args.verifier, DEFAULT_OLLAMA_URL, num_ctx=VERIFIER_NUM_CTX)
    embedder = None if args.embedder.lower() == "none" else Embedder(args.embedder, DEFAULT_OLLAMA_URL)
    run = {"chunks": 0, "chunks_failed": 0, "requested": 0, "valid": 0, "kept": 0, "wall_s": 0.0,
           "generate_s": 0.0, "check_s": 0.0, "completion_tokens": 0, "server_generate_s": 0.0,
           "generator_load_s": 0.0,
           "verifier_calls": 0, "verifier_load_s": 0.0, "generator": generator.model,
           "verifier": verifier.model, "embedder": getattr(embedder, "model", None),
           "prompt_version": PROMPT_VERSION, "batch_chunks": args.batch_chunks}
    started = time.perf_counter()
    status = 0
    try:
        for first in range(0, len(jobs), args.batch_chunks):
            batch = jobs[first:first + args.batch_chunks]
            outcomes, info = run_batch(
                batch, generator, verifier, embedder, kept, lang=args.lang, seed=args.seed,
                temperature=args.temperature, closed_book=args.closed_book,
            )
            finished = [o for o in outcomes if o.call.error is None]
            failed = [o for o in outcomes if o.call.error is not None]
            append_jsonl(out, [make_record(o, generator=generator.model, verifier=verifier.model)
                               for o in finished if o.kept])
            lines = [make_progress_line(o) for o in finished]
            append_jsonl(progress_path, lines)
            progress += lines

            generation = info["generation"]
            run["chunks"] += len(finished)
            run["chunks_failed"] += len(failed)
            run["requested"] += generation["items_requested"]
            run["valid"] += generation["items_valid"]
            run["kept"] += sum(len(o.kept) for o in outcomes)
            run["generate_s"] += info["generate_s"]
            run["check_s"] += info["check_s"]
            run["completion_tokens"] += generation["completion_tokens"]
            run["server_generate_s"] += generation["generate_s"]
            run["generator_load_s"] += generation["load_s"]
            run["verifier_calls"] += info["check_stats"]["verifier_calls"]
            run["verifier_load_s"] += info["check_stats"]["verifier_load_s"]
            run["wall_s"] = time.perf_counter() - started

            done_now = first + len(batch)
            eta = run["wall_s"] / done_now * (len(jobs) - done_now)
            print(f"[{done_now}/{len(jobs)} chunks] kept {run['kept']} of {run['requested']} "
                  f"items ({run['kept'] / max(run['requested'], 1):.0%}), "
                  f"elapsed {_clock(run['wall_s'])}, ETA {_clock(eta)}", flush=True)
            for outcome in failed:
                print(f"  {outcome.job.chunk.id}: generation failed, will retry next run "
                      f"({outcome.call.error})", flush=True)
            if failed and not finished:
                print("every generation call of the batch failed; stopping", file=sys.stderr)
                status = 1
                break
    except LLMError as e:
        print(f"stopping: verifier or embedder failed ({e}); finished batches are saved",
              file=sys.stderr)
        status = 1
    finally:
        if embedder is not None:
            embedder.close()

    run["wall_s"] = time.perf_counter() - started
    run["tokens_per_s"] = (run["completion_tokens"] / run["server_generate_s"]
                           if run["server_generate_s"] else None)
    summary = summarize(progress, run)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"wrote {summary_path}")
    return status


if __name__ == "__main__":
    sys.exit(main())
