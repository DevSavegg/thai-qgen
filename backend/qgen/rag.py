"""
Topic jobs across lessons: the RAG mode. A topic query retrieves chunks from the chosen lessons of
the library, and the existing one-lesson pipeline writes the items on those chunks.

run_topic_job(library, request, index=...) runs these stages:

| trace name    | what runs                                                  | info (main fields)          |
|---------------|------------------------------------------------------------|-----------------------------|
| retrieve      | qgen.retrieve.Retriever.search over the chosen lessons     | query, mode, hits with each |
|               | (hybrid by default); the top k chunks are kept             | retriever's rank and score, |
|               |                                                            | timings, allocation         |
| lesson <id>   | qgen.pipeline.run_job on one lesson with chunk_weights =   | that job's summary; its own |
|               | the fused scores of its retrieved chunks (strategy "top")  | stage trace is in lessons   |
| merge         | qgen.pipeline.recheck_duplicates over every lesson's items | items, duplicates found     |

Allocation: the N items are split over the lessons of the retrieved chunks in proportion to each
lesson's summed fused score (largest remainder; at most max_per_chunk items per retrieved chunk),
so a lesson that matches the topic better gets more items, and a lesson whose share rounds to 0
gets no job. Inside a lesson the planner spreads its share over its retrieved chunks by score. A
retrieved chunk of nothing but headings gets no item.

k (chunks retrieved) defaults to max(qgen.pipeline.TOPIC_MIN_CHUNKS, ceil(N / max_per_chunk)), the
same focus rule as single-lesson topic mode. Each lesson job gets the seed
seed + position * LESSON_SEED_STRIDE, so two lessons never share an option shuffle.

Duplicates: each lesson job checks its own items; merge then judges every item against the whole
set (kept items of all lessons, passing ones first), so two lessons asking the same question
leave one duplicate. The verdicts are replaced in place, so the per-lesson results show them too.

Failures: if the embedder fails in hybrid search, the search falls back to BM25; once it has
failed anywhere (the search, a re-index, a lesson job), the later lesson jobs and the merge compare
stems only instead of calling it again. Every such fallback is noted in TopicResult.errors.

Before searching, every chosen lesson is re-chunked if the pipeline's chunk sizes changed since
it was added (qgen.library.Library.ensure_chunking); the search embeds any chunk the vector index
lacks. run_library_job runs a queued library job (kind "topic" or "lesson") to the end and stores
its items and result, which is what the CLI does now and the web app's worker will do.

The question bank: a lesson job whose request says "avoid_repeats" gets the questions earlier sets
from the same lesson already asked (earlier_questions: the library's finished sets, whole-lesson
and topic alike, items not deleted) as JobRequest.avoid_items, so its duplicate check rejects a
repeat and a repair round asks for another. The cost: a lesson asked about many times leaves the
generator fewer new facts, so more items fail as repeats and the set may come back short or need
more repair rounds. BANK_MAX_ITEMS bounds how many are compared (the newest first).

Tuning knobs: LESSON_SEED_STRIDE, BANK_MAX_ITEMS, BANK_SCAN_JOBS; retrieval knobs live in
qgen.retrieve, generation knobs in qgen.pipeline.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from qgen.checks import DUPLICATE, ItemReport
from qgen.embed import Embedder
from qgen.generate import DEFAULT_TEMPERATURE
from qgen.library import DONE, Lesson, Library, NewItem, NewScenario
from qgen.llm import LLMError
from qgen.pipeline import (
    DEFAULT_OLLAMA_URL,
    TOPIC_MIN_CHUNKS,
    JobRequest,
    JobResult,
    ProgressCallback,
    StageTrace,
    check_pass_counts,
    check_request_shape,
    key_position_counts,
    length_cue_expected,
    length_cue_rates,
    recheck_duplicates,
    run_job,
    type_counts,
    types_to_json,
)
from qgen.planner import (
    DEFAULT_MAX_PER_CHUNK,
    MAX_PER_LONG_CHUNK,
    TOPIC_CAPACITY_NOTE,
    apportion,
)
from qgen.retrieve import DEFAULT_MODE, MODES, Hit, Retriever, SearchResult, VectorIndex
from qgen.schema import DEFAULT_OPTIONS, Bloom, Difficulty, MCQItem, QuestionType
from qgen.text import has_body_text

LESSON_SEED_STRIDE = 100_000
"""
Seed offset between the lesson jobs of one topic job: lesson position p runs with
seed + p * LESSON_SEED_STRIDE. Larger than every seed one job uses (seed + round *
qgen.pipeline.REPAIR_SEED_STRIDE + chunk position), so no two lessons share a sampling seed or an
option shuffle (qgen.pipeline.slot_rng).
"""

RETRIEVE_SHARE = 0.05
"""Share of a topic job's progress bar given to retrieval (the rest is the lesson jobs)."""

MERGE_SHARE = 0.05
"""Share of a topic job's progress bar given to the cross-lesson duplicate check."""

EMBEDDER_FAILED = "embedder failed"
"""
The words qgen.retrieve and qgen.pipeline put in an error when the embedder fails; once one
appears, the rest of a topic job stops calling the embedder.
"""


@dataclass
class TopicRequest:
    """
    What a topic job across lessons should produce.

    The generation fields mean what they mean in qgen.pipeline.JobRequest and have its defaults.

    @param topic the topic query
    @param lesson_ids the lessons to search, or None for the whole library
    @param n_items how many items to ask for in total
    @param k how many chunks to retrieve, or None for max(TOPIC_MIN_CHUNKS, ceil(n_items /
           max_per_chunk))
    @param mode search mode: "hybrid", "bm25" or "dense"
    @param max_per_chunk most items on one retrieved chunk (the planner's cap)
    @param bloom_mix share per Bloom's level, or None for the planner's default
    @param difficulty_mix share per difficulty, or None for the planner's default
    @param generator generator model or alias
    @param verifier verifier model or alias, or None
    @param embedder embedding model or alias for retrieval and duplicates; None only in bm25 mode
    @param style "full" or "short" prompt
    @param seed seed for the plans, the sampling and the option shuffles
    @param repair_rounds repair rounds per lesson job
    @param closed_book whether to run the closed-book needs_lesson check
    @param temperature generator temperature
    @param backend generator backend, "ollama" or "openai"
    @param base_url generator server address, or None
    @param types the question types, a list or a mix (qgen.pipeline.JobRequest.types); None for
           single-answer only
    @param n_options options per single or multi question
    @param forms whether to plan question forms for the single-answer slots
    @param question_lang the language the questions are written in ("th" or "en"), or None for
           each lesson's own (qgen.pipeline.JobRequest.question_lang)
    """

    topic: str
    lesson_ids: list[str] | None = None
    n_items: int = 10
    k: int | None = None
    mode: str = DEFAULT_MODE
    max_per_chunk: int = DEFAULT_MAX_PER_CHUNK
    bloom_mix: Mapping[Bloom | str, float] | None = None
    difficulty_mix: Mapping[Difficulty | str, float] | None = None
    generator: str = "typhoon"
    verifier: str | None = "typhoon"
    embedder: str | None = "bge-m3"
    style: str = "full"
    seed: int = 0
    repair_rounds: int = 1
    closed_book: bool = True
    temperature: float = DEFAULT_TEMPERATURE
    backend: str = "ollama"
    base_url: str | None = None
    types: Mapping[QuestionType | str, float] | Sequence[QuestionType | str] | None = None
    n_options: int = DEFAULT_OPTIONS
    forms: bool = False
    question_lang: str | None = None

    def search_k(self) -> int:
        """
        @return how many chunks to retrieve: k, or the default rule
        """
        if self.k is not None:
            return self.k
        return max(TOPIC_MIN_CHUNKS, math.ceil(self.n_items / self.max_per_chunk))

    def job_request(self, lesson: Lesson, n_items: int, seed: int) -> JobRequest:
        """
        @param lesson the library lesson one job covers
        @param n_items its share of the items
        @param seed its seed
        @return the qgen.pipeline.JobRequest for that lesson job
        """
        return JobRequest(
            text=lesson.text, lesson_id=lesson.id, title=lesson.title, lang=lesson.lang,
            n_items=n_items, bloom_mix=self.bloom_mix, difficulty_mix=self.difficulty_mix,
            topic=(self.topic or "").strip() or None, generator=self.generator,
            verifier=self.verifier,
            embedder=self.embedder, style=self.style, seed=seed,
            repair_rounds=self.repair_rounds, closed_book=self.closed_book,
            temperature=self.temperature, backend=self.backend, base_url=self.base_url,
            types=self.types, n_options=self.n_options, max_per_chunk=self.max_per_chunk,
            forms=self.forms, question_lang=self.question_lang,
        )

    def to_dict(self) -> dict[str, Any]:
        """
        @return the request as JSON-ready values (the jobs.request column)
        """
        data = asdict(self)
        for name in ("bloom_mix", "difficulty_mix"):
            if data[name] is not None:
                data[name] = {str(key): value for key, value in data[name].items()}
        data["types"] = types_to_json(self.types)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TopicRequest:
        """
        @param data a dict from to_dict (or a form); keys left out take their defaults
        @return the request
        @throws ValueError if a key is unknown or the topic is missing
        """
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown topic request field(s): {', '.join(unknown)}")
        return cls(**{"topic": "", **dict(data)})


@dataclass
class TopicResult:
    """
    Everything a topic job produced.

    @param request the request
    @param search the retrieval result (query, mode, hits with ranks and scores, timings), or
           None for a set over whole lessons (a blank topic)
    @param allocation lesson id -> items planned for it, in lesson order (best-ranked first)
    @param lessons one qgen.pipeline.JobResult per lesson that got items, in allocation order
    @param reports every kept item of every lesson, lesson by lesson in allocation order, each
           lesson's in slot order; their duplicate verdicts are the cross-lesson ones
    @param report_lessons the lesson id of each entry in reports
    @param trace the stages: retrieve, one "lesson <id>" per lesson job, merge
    @param errors problems that did not stop the job (every lesson job's errors, prefixed)
    """

    request: TopicRequest
    search: SearchResult | None
    allocation: dict[str, int]
    lessons: list[JobResult]
    reports: list[ItemReport]
    report_lessons: list[str]
    trace: list[StageTrace]
    errors: list[str] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        """
        @return the job's wall-clock seconds, summed over its stages
        """
        return sum(stage.seconds for stage in self.trace)

    @property
    def passed_reports(self) -> list[ItemReport]:
        """
        @return the kept items that passed every reject check, in set order
        """
        return [report for report in self.reports if report.passed]

    def summary(self) -> dict[str, Any]:
        """
        @return counts (requested, planned, with an item, passing), per-lesson counts, pass counts
                per check over the merged set, and the length-cue rates
        """
        n_planned = sum(len(job.slots) for job in self.lessons)
        n_passed = len(self.passed_reports)
        items = [report.item for report in self.reports]
        notes = [note for note in (self.note, *(job.summary().get("note") for job in self.lessons))
                 if note]
        first = [a.report for job in self.lessons for a in job.attempts
                 if a.round == 0 and a.report is not None]
        return {
            "n_requested": self.request.n_items,
            "n_planned": n_planned,
            "n_with_item": len(self.reports),
            "n_passed": n_passed,
            "pass_rate": n_passed / n_planned if n_planned else None,
            "note": notes[0] if notes else None,
            "n_lessons": len(self.lessons),
            "lessons": {
                job.lesson_id: {"planned": len(job.slots), "with_item": len(job.reports),
                                "passed": len(job.passed_reports)}
                for job in self.lessons
            },
            "checks": check_pass_counts(self.reports),
            **length_cue_rates(items),
            **length_cue_expected(items),
            "key_positions": key_position_counts(items),
            "by_type": type_counts([slot for job in self.lessons for slot in job.slots],
                                   self.reports, first),
        }

    @property
    def note(self) -> str | None:
        """
        @return a plain-language note when the retrieved sections hold fewer items than were
                asked for ("The sections found for this topic support about 12 questions; making
                12."), else None
        """
        planned = sum(self.allocation.values())
        if planned >= self.request.n_items:
            return None
        return TOPIC_CAPACITY_NOTE.format(n=planned, questions="question" if planned == 1
                                          else "questions")

    def to_dict(self) -> dict[str, Any]:
        """
        @return the whole result as JSON-ready values: request, summary, the retrieve stage (hits
                with ranks and scores), allocation, the merged items (with lesson and chunk ids
                and evidence text), every lesson job's full result, the trace and the errors
        """
        items = []
        jobs = {job.lesson_id: job for job in self.lessons}
        for position, (report, lesson_id) in enumerate(zip(self.reports, self.report_lessons)):
            job = jobs[lesson_id]
            span = report.evidence_span
            items.append({
                "position": position,
                "lesson_id": lesson_id,
                "chunk_id": job.chunks[report.chunk_index].id,
                **report.to_dict(),
                "evidence_text": None if span is None else job.text[span.start:span.end],
            })
        return {
            "kind": "topic",
            "topic": self.request.topic,
            "request": self.request.to_dict(),
            "summary": self.summary(),
            "seconds": self.seconds,
            "errors": list(self.errors),
            "retrieve": (self.search.to_dict() if self.search is not None
                         else {"whole_lessons": [job.lesson_id for job in self.lessons]}),
            "allocation": dict(self.allocation),
            "items": items,
            "lessons": [job.to_dict() for job in self.lessons],
            "trace": [asdict(stage) for stage in self.trace],
        }


def allocate_items(hits: Sequence[Hit], n_items: int,
                   max_per_chunk: int = DEFAULT_MAX_PER_CHUNK) -> dict[str, int]:
    """
    Splits a job's items over the lessons of the retrieved chunks.

    Each lesson's weight is the sum of its hits' scores (a score at or below 0 counts as a tiny
    positive one); counts follow the weights by the largest-remainder method, and a lesson holds
    at most max_per_chunk items per hit. Hits on chunks without body text count for nothing.

    @param hits the retrieved chunks, best first
    @param n_items how many items to split
    @param max_per_chunk the planner's per-chunk cap
    @return lesson id -> item count, for every lesson with a usable hit, best-ranked lesson
            first; the counts sum to n_items, or to the lessons' total capacity if that is smaller
    @throws ValueError if n_items < 0 or max_per_chunk < 1
    """
    if n_items < 0 or max_per_chunk < 1:
        raise ValueError("n_items must be >= 0 and max_per_chunk >= 1")
    weights: dict[str, float] = {}
    capacity: dict[str, int] = {}
    for hit in hits:
        if not has_body_text(hit.chunk.text):
            continue
        weights[hit.lesson_id] = weights.get(hit.lesson_id, 0.0) + max(hit.score, 1e-6)
        capacity[hit.lesson_id] = capacity.get(hit.lesson_id, 0) + max_per_chunk
    order = list(weights)  # first appearance = best-ranked hit first
    counts = dict.fromkeys(order, 0)
    remaining = min(n_items, sum(capacity.values()))
    while remaining > 0:
        active = [lesson for lesson in order if counts[lesson] < capacity[lesson]]
        total = sum(weights[lesson] for lesson in active)
        shares = {lesson: remaining * weights[lesson] / total for lesson in active}
        given = 0
        for lesson in active:
            add = min(math.floor(shares[lesson]), capacity[lesson] - counts[lesson])
            counts[lesson] += add
            given += add
        left = remaining - given
        # Largest remainder; ties go to the better-ranked lesson.
        by_remainder = sorted((lesson for lesson in active if counts[lesson] < capacity[lesson]),
                              key=lambda lesson: (-(shares[lesson] - math.floor(shares[lesson])),
                                                  order.index(lesson)))
        for lesson in by_remainder[:left]:
            counts[lesson] += 1
            given += 1
        remaining -= given
        if given == 0:
            break
    return counts


def whole_lessons_allocation(library: Library, lesson_ids: Sequence[str], n_items: int,
                             max_per_chunk: int = DEFAULT_MAX_PER_CHUNK) -> dict[str, int]:
    """
    Splits a set over whole lessons (a topic request with a blank topic): every lesson gets one
    item first when there are enough, the rest goes by lesson length (tokens), and no lesson gets
    more than its chunks can carry (planner.MAX_PER_LONG_CHUNK each).

    @param library the lesson library
    @param lesson_ids the chosen lessons, in order
    @param n_items items for the whole set
    @param max_per_chunk the usual per-chunk cap (the stretched cap bounds a lesson's share)
    @return items per lesson, in the given order (zero for a lesson that gets none)
    """
    sizes, caps = [], []
    for lesson_id in lesson_ids:
        chunks = library.chunks(lesson_id)
        sizes.append(max(sum(chunk.n_tokens for chunk in chunks), 1))
        caps.append(len(chunks) * max(max_per_chunk, MAX_PER_LONG_CHUNK))
    base = [1 if n_items >= len(lesson_ids) and cap > 0 else 0 for cap in caps]
    rest = apportion(n_items - sum(base), sizes, [cap - b for cap, b in zip(caps, base)])
    return {lesson_id: b + r for lesson_id, b, r in zip(lesson_ids, base, rest)}


def chunk_weights(lesson_id: str, n_chunks: int, hits: Sequence[Hit]) -> list[float]:
    """
    @param lesson_id a lesson
    @param n_chunks how many chunks it has
    @param hits the retrieved chunks
    @return planner weights for that lesson's job: each of its retrieved chunks with body text
            keeps its score (at least a tiny positive one), every other chunk 0
    """
    weights = [0.0] * n_chunks
    for hit in hits:
        if hit.lesson_id == lesson_id and has_body_text(hit.chunk.text):
            weights[hit.chunk_index] = max(weights[hit.chunk_index], hit.score, 1e-6)
    return weights


def job_fraction(stage: str, fraction: float) -> float:
    """
    Estimates how much of one qgen.pipeline.run_job is done from its progress callback.

    Generation is about half of a job's time and the checks most of the rest (evaluation/
    try_generate.py and try_checks.py timings), so: generate 0-0.5, check 0.5-0.8, repair rounds
    0.8-1.0, done 1.0; the stages before generation count as 0.

    @param stage the pipeline stage name
    @param fraction how much of that stage is done
    @return the estimated share of the whole job, 0 to 1
    """
    fraction = min(1.0, max(0.0, fraction))
    if stage == "generate":
        return 0.5 * fraction
    if stage == "check":
        return 0.5 + 0.3 * fraction
    if stage.startswith("repair"):
        return 0.8 + 0.2 * fraction
    if stage == "done":
        return 1.0
    return 0.0


def run_topic_job(
    library: Library,
    request: TopicRequest,
    *,
    index: VectorIndex | None = None,
    on_progress: ProgressCallback | None = None,
    generator_client=None,
    verifier_client=None,
    embedder_client=None,
) -> TopicResult:
    """
    Runs a topic job across lessons: retrieve, allocate, one pipeline job per lesson, merge.

    @param library the lesson library
    @param request what to produce
    @param index the vector index (needed unless request.mode is "bm25")
    @param on_progress called as on_progress(stage, fraction, message) with stage "retrieve",
           "lessons" (fraction of all lesson jobs done; the message names the lesson and its
           pipeline stage), "merge" or "done"
    @param generator_client a ready generator for every lesson job, or None to build them
    @param verifier_client a ready verifier, or None to build it from request.verifier
    @param embedder_client a ready embedder for retrieval and duplicates, or None to build it
           from request.embedder (at qgen.pipeline.DEFAULT_OLLAMA_URL)
    @return the merged result with the retrieve trace and every lesson job's result
    @throws ValueError if the request is invalid (blank topic, n_items < 1, unknown mode or
            lesson, an empty library, dense or hybrid without an index or embedder)
    @throws LLMError if the embedder fails in dense mode (hybrid falls back to BM25)
    """
    _validate(library, request, index, embedder_client)
    progress = on_progress or (lambda stage, fraction, message: None)
    embedder = embedder_client
    owns_embedder = embedder is None and request.embedder is not None
    if owns_embedder:
        embedder = Embedder(request.embedder, DEFAULT_OLLAMA_URL)
    try:
        return _run(library, request, index, embedder, progress, generator_client,
                    verifier_client)
    finally:
        if owns_embedder:
            embedder.close()


def _run(library: Library, request: TopicRequest, index: VectorIndex | None, embedder,
         progress: ProgressCallback, generator_client, verifier_client) -> TopicResult:
    """
    The stages of run_topic_job after validation.

    @param library the lesson library
    @param request the request
    @param index the vector index, or None in bm25 mode
    @param embedder the embedder, or None in bm25 mode without one
    @param progress the progress callback
    @param generator_client a ready generator, or None
    @param verifier_client a ready verifier, or None
    @return the topic result
    """
    trace: list[StageTrace] = []
    errors: list[str] = []
    lesson_ids = request.lesson_ids or [lesson.id for lesson in library.list_lessons()]

    started = time.perf_counter()
    progress("retrieve", 0.0, f"searching {len(lesson_ids)} lessons")
    rechunked = [lesson_id for lesson_id in lesson_ids if library.ensure_chunking(lesson_id)]
    if index is not None and embedder is not None:
        try:
            for lesson_id in rechunked:  # drops the vectors of chunks the old chunking had
                index.index_lesson(lesson_id, library.chunks(lesson_id), embedder)
        except LLMError as e:
            errors.append(f"retrieve: re-chunked lessons not re-indexed, embedder failed ({e})")
    search = None
    if not (request.topic or "").strip():
        # No topic: the chosen lessons whole, each lesson's share spread over all its chunks.
        allocation = {lesson: n for lesson, n in whole_lessons_allocation(
            library, lesson_ids, request.n_items, request.max_per_chunk).items() if n > 0}
        if not allocation:
            errors.append("retrieve: the chosen lessons have no text to ask about")
        trace.append(StageTrace("retrieve", time.perf_counter() - started, {
            "whole_lessons": list(lesson_ids), "rechunked": rechunked,
            "allocation": dict(allocation)}))
        progress("retrieve", 1.0, f"whole lessons; items for {len(allocation)} lessons")
    else:
        retriever = Retriever(library, index if request.mode != "bm25" else None,
                              embedder if request.mode != "bm25" else None)
        search = retriever.search(request.topic, request.lesson_ids, k=request.search_k(),
                                  mode=request.mode)
        errors += [f"retrieve: {error}" for error in search.errors]
        allocation = {lesson: n for lesson, n in
                      allocate_items(search.hits, request.n_items, request.max_per_chunk).items()
                      if n > 0}
        if not allocation:
            errors.append("retrieve: no retrieved chunk has text to ask about")
        trace.append(StageTrace("retrieve", time.perf_counter() - started, {
            **search.to_dict(), "rechunked": rechunked, "allocation": dict(allocation),
        }))
        progress("retrieve", 1.0, f"{len(search.hits)} chunks from "
                 f"{len({hit.lesson_id for hit in search.hits})} lessons; items for "
                 f"{len(allocation)} lessons")

    # Once the embedder has failed, later jobs and the merge compare stems only instead of waiting
    # on it again (an embedding request may wait up to qgen.embed's timeout).
    embedder_down = any(EMBEDDER_FAILED in error for error in errors)
    jobs: list[JobResult] = []
    for position, (lesson_id, n_items) in enumerate(allocation.items()):
        lesson = library.get_lesson(lesson_id)
        started = time.perf_counter()
        weights = (None if search is None
                   else chunk_weights(lesson_id, lesson.n_chunks, search.hits))
        job_request = request.job_request(lesson, n_items,
                                          request.seed + position * LESSON_SEED_STRIDE)
        if embedder_down:
            job_request = replace(job_request, embedder=None)

        def lesson_progress(stage: str, fraction: float, message: str,
                            position: int = position, lesson_id: str = lesson_id) -> None:
            """
            @param stage the lesson job's pipeline stage
            @param fraction how much of that stage is done
            @param message its message
            @param position the lesson job's position (bound now, not at call time)
            @param lesson_id the lesson (bound now)
            """
            done = (position + job_fraction(stage, fraction)) / len(allocation)
            progress("lessons", done, f"{lesson_id} {stage}: {message}")

        job = run_job(
            job_request,
            on_progress=lesson_progress,
            generator_client=generator_client,
            verifier_client=verifier_client,
            embedder_client=None if embedder_down else embedder,
            chunk_weights=weights,
        )
        add_upload_extract_stage(library, job)
        jobs.append(job)
        errors += [f"{lesson_id}: {error}" for error in job.errors]
        embedder_down = embedder_down or any(EMBEDDER_FAILED in error for error in job.errors)
        trace.append(StageTrace(f"lesson {lesson_id}", time.perf_counter() - started, {
            "lesson_id": lesson_id, "items": n_items, "seed": job.request.seed,
            "chunks_weighted": (len(job.chunks) if weights is None else sum(w > 0 for w in weights)),
            "summary": job.summary(),
            "seconds": job.seconds,
        }))

    started = time.perf_counter()
    progress("merge", 0.0, "checking duplicates across lessons")
    reports = [report for job in jobs for report in job.reports]
    report_lessons = [job.lesson_id for job in jobs for _ in job.reports]
    before = [report.check(DUPLICATE) for report in reports]
    merge_embedder = None if embedder_down else embedder
    merge_info: dict[str, Any] = {"items": len(reports), "lessons": len(jobs),
                                  "embedder": getattr(merge_embedder, "model", None)}
    if len(jobs) > 1:
        if embedder_down and embedder is not None:
            errors.append("merge: duplicates across lessons compared by stem only (the embedder "
                          "failed earlier in the job)")
        try:
            recheck_duplicates([], reports, merge_embedder)
        except LLMError as e:
            errors.append(f"merge: {EMBEDDER_FAILED}, duplicates across lessons compared by stem "
                          f"only ({e})")
            merge_info["error"] = str(e)
            merge_info["embedder"] = None
            recheck_duplicates([], reports, None)
    after = [report.check(DUPLICATE) for report in reports]
    merge_info["new_duplicates"] = sum(
        a is not None and not a.passed and (b is None or b.passed) for b, a in zip(before, after))
    merge_info["cleared_duplicates"] = sum(
        a is not None and a.passed and b is not None and not b.passed for b, a in zip(before, after))
    merge_info["passed"] = sum(report.passed for report in reports)
    trace.append(StageTrace("merge", time.perf_counter() - started, merge_info))
    progress("merge", 1.0, f"{merge_info['passed']} of {len(reports)} items pass")
    progress("done", 1.0, f"{merge_info['passed']} items from {len(jobs)} lessons")
    return TopicResult(request=request, search=search, allocation=allocation, lessons=jobs,
                       reports=reports, report_lessons=report_lessons, trace=trace, errors=errors)


def _validate(library: Library, request: TopicRequest, index: VectorIndex | None,
              embedder_client) -> None:
    """
    @param library the lesson library
    @param request the topic request
    @param index the vector index, or None
    @param embedder_client the caller's embedder, or None
    @throws ValueError if the job can't run
    """
    check_request_shape(request.n_items, request.types, request.n_options,
                        max(request.max_per_chunk, 1))
    if request.mode not in MODES:
        raise ValueError(f"unknown search mode {request.mode!r} (expected one of {MODES})")
    if request.k is not None and request.k < 1:
        raise ValueError("k must be >= 1")
    if request.max_per_chunk < 1:
        raise ValueError("max_per_chunk must be >= 1")
    if request.mode != "bm25":
        if index is None:
            raise ValueError(f"{request.mode} search needs a vector index")
        if request.embedder is None and embedder_client is None:
            raise ValueError(f"{request.mode} search needs an embedder")
    known = {lesson.id for lesson in library.list_lessons()}
    if not known:
        raise ValueError("the library has no lessons; add some with `qgen ingest`")
    if request.lesson_ids is not None:
        if not request.lesson_ids:
            raise ValueError("lesson_ids is empty (use None for the whole library)")
        missing = [lesson_id for lesson_id in request.lesson_ids if lesson_id not in known]
        if missing:
            raise ValueError(f"unknown lesson id(s): {', '.join(missing)}")


def add_result_scenarios(library: Library, job_id: int, result: TopicResult | JobResult
                         ) -> dict[str, int]:
    """
    Stores a scenario set's kept scenarios for its job (before their questions).

    @param library the lesson library
    @param job_id the job
    @param result the job's result
    @return each stored scenario's row id by its job-local id ("s1": 7); empty for a standalone set
    """
    if not isinstance(result, JobResult) or not result.scenarios:
        return {}
    kept = [(report.scenario, report.kept.checks) for report in result.scenarios
            if report.scenario is not None and report.kept is not None]
    ids = library.add_scenarios(job_id, [NewScenario(scenario, checks, result.lesson_id)
                                         for scenario, checks in kept])
    return {scenario.id: row_id for (scenario, _), row_id in zip(kept, ids, strict=True)}


def new_items(result: TopicResult | JobResult, scenario_ids: Mapping[str, int] | None = None
              ) -> list[NewItem]:
    """
    Turns a result's kept items into library item rows.

    @param result a topic result, or a one-lesson qgen.pipeline.JobResult
    @param scenario_ids the stored scenarios' row ids by job-local id (add_result_scenarios), or
           None for a standalone set
    @return one NewItem per kept item, in set order (a scenario question carries its scenario's
            row id)
    """
    scenario_ids = scenario_ids or {}
    if isinstance(result, JobResult):
        pairs = [(report, result) for report in result.reports]
    else:
        jobs = {job.lesson_id: job for job in result.lessons}
        pairs = [(report, jobs[lesson_id])
                 for report, lesson_id in zip(result.reports, result.report_lessons)]
    rows = []
    for report, job in pairs:
        span = report.evidence_span
        rows.append(NewItem(
            item=report.item, checks=report.checks, passed=report.passed,
            lesson_id=job.lesson_id, chunk_index=job.chunks[report.chunk_index].index,
            evidence_start=None if span is None else span.start,
            evidence_end=None if span is None else span.end,
            scenario_id=scenario_ids.get(getattr(report.item, "scenario_id", None) or ""),
        ))
    return rows


def add_upload_extract_stage(library: Library, job: JobResult) -> None:
    """
    Puts an "extract" stage at the front of a lesson job's trace, from how the lesson's file was
    read when it entered the library (Library.extraction): pages, OCR pages, OCR seconds and
    model. Its seconds are 0 because the job did not spend them; "at_upload" says when they were
    spent. Lessons without a record get no stage.

    @param library the lesson library
    @param job a lesson job's result (its trace is changed in place)
    """
    info = library.extraction(job.lesson_id)
    if info is None:
        return
    kept = {key: value for key, value in info.items()
            if key not in ("page_info", "ocr_candidates")}
    job.trace.insert(0, StageTrace("extract", 0.0, {**kept, "at_upload": True}))


BANK_MAX_ITEMS = 300
"""The most earlier questions a new set is compared with (the newest first): each is embedded
twice per check round (Embedder caches them after the first), so this bounds that cost."""

BANK_SCAN_JOBS = 500
"""How many of the newest finished sets earlier_questions looks through."""


def earlier_questions(library: Library, lesson_id: str, *, before_job: int | None = None,
                      limit: int | None = None) -> list[MCQItem]:
    """
    The question bank for one lesson: what earlier sets already asked about it.

    @param library the space's lesson library (so only this space's sets count)
    @param lesson_id the lesson
    @param before_job only sets made before this job id, or None for every finished set
    @param limit the most questions to return, or None for BANK_MAX_ITEMS
    @return the questions as shown (edited ones as edited), from finished sets of any kind whose
            items came from this lesson, deleted items left out; the newest set first
    """
    limit = BANK_MAX_ITEMS if limit is None else limit
    found: list[MCQItem] = []
    for job in library.list_jobs(status=DONE, limit=BANK_SCAN_JOBS):
        if before_job is not None and job.id >= before_job:
            continue
        found += [stored.item for stored in library.items(job.id)
                  if stored.lesson_id == lesson_id]
        if len(found) >= limit:
            break
    return found[:limit]


def lesson_job_request(library: Library, data: Mapping[str, Any], *,
                       job_id: int | None = None) -> JobRequest:
    """
    Builds a one-lesson job request from a library job's request JSON.

    @param library the lesson library
    @param data {"lesson_id": ..., plus any qgen.pipeline.JobRequest field except text and
           avoid_items}; "avoid_repeats": true fills avoid_items from earlier_questions
    @param job_id the library job this request is for (the bank only counts sets made before
           it), or None
    @return the request, with the lesson's text, title and language
    @throws ValueError if the lesson is unknown or a field is not a JobRequest field
    """
    data = dict(data)
    lesson = library.get_lesson(data.pop("lesson_id", None) or "")
    if lesson is None:
        raise ValueError("a lesson job needs the id of a lesson in the library")
    avoid_repeats = bool(data.pop("avoid_repeats", False))
    allowed = {f.name for f in fields(JobRequest)} - {"text", "lesson_id", "avoid_items"}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown lesson job field(s): {', '.join(unknown)}")
    avoid = (tuple(earlier_questions(library, lesson.id, before_job=job_id))
             if avoid_repeats else ())
    return JobRequest(**{"title": lesson.title, "lang": lesson.lang, **data}, text=lesson.text,
                      lesson_id=lesson.id, avoid_items=avoid)


def run_library_job(
    library: Library,
    job_id: int,
    *,
    index: VectorIndex | None = None,
    on_progress: ProgressCallback | None = None,
    generator_client=None,
    verifier_client=None,
    embedder_client=None,
) -> TopicResult | JobResult:
    """
    Runs a queued library job to the end: claims it, runs it, stores its items and result, and
    marks it done, or failed (with the error) if anything raises.

    A "topic" job's request is a TopicRequest.to_dict(); a "lesson" job's is {"lesson_id", plus
    JobRequest fields}. Progress is written to the job row as one overall fraction.

    @param library the lesson library
    @param job_id the queued job
    @param index the vector index (topic jobs, unless bm25)
    @param on_progress also called with every progress update, as on_progress(stage, fraction,
           message)
    @param generator_client a ready generator, or None
    @param verifier_client a ready verifier, or None
    @param embedder_client a ready embedder, or None
    @return the job's result
    @throws ValueError if the job is not queued (or its request is invalid; the job is then
            marked failed)
    @throws Exception whatever the job raised, after marking it failed
    """
    job = library.claim_job(job_id)
    if job is None:
        raise ValueError(f"job {job_id} is not queued")

    def record(stage: str, fraction: float, message: str) -> None:
        """
        @param stage the stage (topic or pipeline stage names)
        @param fraction how much of that stage is done
        @param message what is happening
        """
        if job.kind == "topic":
            if stage == "retrieve":
                overall = RETRIEVE_SHARE * fraction
            elif stage == "lessons":
                overall = RETRIEVE_SHARE + (1 - RETRIEVE_SHARE - MERGE_SHARE) * fraction
            else:
                overall = 1 - MERGE_SHARE + MERGE_SHARE * fraction
        else:
            overall = job_fraction(stage, fraction)
        library.update_progress(job_id, overall, f"{stage}: {message}")
        if on_progress is not None:
            on_progress(stage, fraction, message)

    clients = {"generator_client": generator_client, "verifier_client": verifier_client,
               "embedder_client": embedder_client}
    try:
        if job.kind == "topic":
            result = run_topic_job(library, TopicRequest.from_dict(job.request), index=index,
                                   on_progress=record, **clients)
        else:
            result = run_job(lesson_job_request(library, job.request, job_id=job_id),
                             on_progress=record, **clients)
            add_upload_extract_stage(library, result)
        scenario_ids = add_result_scenarios(library, job_id, result)
        library.add_items(job_id, new_items(result, scenario_ids))
        library.finish_job(job_id, result.to_dict())
    except BaseException as e:
        library.fail_job(job_id, f"{type(e).__name__}: {e}")
        raise
    return result
