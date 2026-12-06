"""
The `qgen` command: chunk a lesson, build the lesson library, search it, and generate a checked
problem set from one lesson or from a topic across the library.

    uv run qgen chunk data/test/lessons/th-photosynthesis.json
    uv run qgen generate lesson.docx -n 10 --out runs/result.json
    uv run qgen generate data/test/lessons/en-cell.json -n 6 --topic "cell membrane" --verifier none
    uv run qgen ingest data/test/lessons/*.json
    uv run qgen lessons
    uv run qgen search "photosynthesis light reactions" --lesson en-photosynthesis -k 5
    uv run qgen generate --library --topic "photosynthesis" -n 10 --lesson th-photosynthesis
    uv run qgen generate lesson.md --n 20 --types single,multi,true_false --options 5
    uv run qgen generate lesson.md --n 12 --types single=0.5,true_false=0.5
    uv run qgen serve --port 8000          # the web app (backend/qgen_api/) on the same library

Files go through qgen.extract (.pdf .docx .txt .md .html .htm). A .json file is read as a lesson
in the data/test format ({"id", "title", "lang", "text"}), so the frozen test lessons work directly
(and keep their id in the library). PDF pages whose text is in pictures are read with a local
vision model in Ollama: --ocr auto (default: pages with almost no text layer that show a picture),
always (every page, ignoring the text layer) or never; --ocr-model picks the model
(qgen.ocr.DEFAULT_OCR_MODEL). `chunk` prints how each page was read; the "extract" stage of
`generate` counts pages, OCR pages and OCR seconds.

`generate` prints every item with a mark per check ("+" passed, "x" failed a reject check, "!"
failed a warning), then the stage timing table: the first place to look when a job is wrong or
slow. --out writes the whole result as JSON (qgen.pipeline.JobResult.to_dict, or
qgen.rag.TopicResult.to_dict for --library), including every prompt, raw reply and the trace.
With --library the job is also recorded in the library (jobs and items tables). `search` prints
each hit with its rank and score in BM25 and in dense search, so you can see why it was picked.

The library lives in --library-dir (default data/library): library.sqlite and the Qdrant folder
qdrant/. Qdrant local mode lets one process open that folder at a time, so while `serve` runs,
the commands that need the index (ingest, search, generate --library --topic) fail on the same
library. Progress goes to stderr, results to stdout, which is switched to UTF-8 so Thai prints
correctly on a cp874 Windows console.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from qgen.checks import REJECT
from qgen.describe import (  # noqa: F401  (re-exported: callers import them from qgen.cli too)
    describe_extraction,
    describe_stage,
    format_trace,
)
from qgen.embed import Embedder
from qgen.extract import OCR_MODES, UnsupportedFileError
from qgen.library import DEFAULT_LIBRARY_DIR, Library
from qgen.llm import LLMError
from qgen.loading import (  # noqa: F401  (re-exported: callers import them from qgen.cli too)
    LIBRARY_FILE,
    QDRANT_FOLDER,
    LoadedLesson,
    load_lesson,
    load_lesson_bytes,
)
from qgen.ocr import DEFAULT_OCR_MODEL
from qgen.pipeline import (
    CHUNK_MAX_TOKENS,
    CHUNK_MIN_TOKENS,
    DEFAULT_OLLAMA_URL,
    JobRequest,
    JobResult,
    StageTrace,
    check_request_shape,
    check_style_shape,
    run_job,
    types_to_json,
)
from qgen.planner import MAX_ITEMS
from qgen.prompts import STYLES
from qgen.retrieve import DEFAULT_K, DEFAULT_MODE, MODES, IndexLockedError, Retriever, VectorIndex
from qgen.schema import (
    DEFAULT_OPTIONS,
    DEFAULT_QUESTIONS_PER_SCENARIO,
    DEFAULT_SCENARIOS,
    OPTION_LETTERS,
    QUESTIONS_PER_SCENARIO_LIMITS,
    SCENARIO_LIMITS,
    QuestionStyle,
    QuestionType,
    ScenarioSource,
)
from qgen.text import chunk_lesson

PASS_MARK = "+"
"""Printed after a check that passed."""

FAIL_MARK = "x"
"""Printed after a failed reject check."""

WARN_MARK = "!"
"""Printed after a failed warning check."""

NONE_WORDS = {"none", "off", "no", ""}
"""Values of --verifier / --embedder that turn the model off."""

PREVIEW_CHARS = 90
"""How much of a chunk `search` prints under each hit."""

SERVE_HOST = "127.0.0.1"
"""
Address `serve` listens on: this machine only. Pass --host 0.0.0.0 to reach the app from another
device on the network (it has no login, so only on a network you trust).
"""

SERVE_PORT = 8000
"""Port `serve` listens on."""


def parse_types(text: str) -> list[str] | dict[str, float]:
    """
    Parses --types: names separated by commas (equal shares), or name=share pairs (a mix).

    @param text e.g. "single,true_false" or "single=0.6,multi=0.2,true_false=0.2"
    @return the list of names, or the mix
    @throws argparse.ArgumentTypeError if a name is unknown, a share is not a number, or the two
            forms are mixed
    """
    parts = [part.strip() for part in text.split(",") if part.strip()]
    known = {qtype.value for qtype in QuestionType}
    if not parts:
        raise argparse.ArgumentTypeError("--types needs at least one type")
    with_shares = ["=" in part for part in parts]
    if any(with_shares) and not all(with_shares):
        raise argparse.ArgumentTypeError("--types: give every type a share, or none")
    names = [part.split("=", 1)[0].strip() for part in parts]
    unknown = [name for name in names if name not in known]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"--types: unknown type(s) {', '.join(unknown)} (expected {', '.join(sorted(known))})")
    if not all(with_shares):
        return names
    mix = {}
    for name, part in zip(names, parts):
        try:
            mix[name] = float(part.split("=", 1)[1])
        except ValueError:
            raise argparse.ArgumentTypeError(f"--types: {part!r} has no number after =") from None
    return mix


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    parser = argparse.ArgumentParser(prog="qgen", description="Thai/English lesson to MCQ set.")
    commands = parser.add_subparsers(dest="command", required=True)

    def ocr_options(sub: argparse.ArgumentParser) -> None:
        """
        @param sub a subcommand parser that reads lesson files: gets --ocr and --ocr-model
        """
        sub.add_argument("--ocr", default="auto", choices=OCR_MODES,
                         help="read PDF pages with a local vision model: auto (pages with almost "
                              "no text that show a picture), always (every page, instead of the "
                              "text layer) or never (default: %(default)s)")
        sub.add_argument("--ocr-model", default=DEFAULT_OCR_MODEL,
                         help="Ollama vision model for OCR, or a qgen.ocr.OCR_ALIASES name "
                              "(default: %(default)s)")

    chunk = commands.add_parser("chunk", help="show how a lesson is chunked")
    chunk.add_argument("file", type=Path)
    chunk.add_argument("--max-tokens", type=int, default=CHUNK_MAX_TOKENS)
    chunk.add_argument("--min-tokens", type=int, default=CHUNK_MIN_TOKENS)
    ocr_options(chunk)

    def library_dir(sub: argparse.ArgumentParser) -> None:
        """
        @param sub a subcommand parser that gets the --library-dir option
        """
        sub.add_argument("--library-dir", type=Path, default=DEFAULT_LIBRARY_DIR,
                         help=f"holds {LIBRARY_FILE} and {QDRANT_FOLDER}/ (default: %(default)s)")

    ingest = commands.add_parser("ingest", help="add lesson files to the library and index them")
    ingest.add_argument("files", type=Path, nargs="+")
    ingest.add_argument("--embedder", default="bge-m3",
                        help='embedding model for the vector index, or "none" (index later)')
    ocr_options(ingest)
    library_dir(ingest)

    lessons = commands.add_parser("lessons", help="list the lessons in the library")
    library_dir(lessons)

    search = commands.add_parser("search", help="search the library's chunks")
    search.add_argument("query")
    search.add_argument("--lesson", action="append", default=None, metavar="ID",
                        help="search only this lesson (repeat for several)")
    search.add_argument("--mode", default=DEFAULT_MODE, choices=MODES)
    search.add_argument("-k", type=int, default=DEFAULT_K, help="hits to show")
    search.add_argument("--embedder", default="bge-m3", help="embedding model (dense, hybrid)")
    library_dir(search)

    serve = commands.add_parser("serve", help="run the web app (library, jobs, inspector)")
    serve.add_argument("--host", default=SERVE_HOST, help="address to listen on (default: "
                       "%(default)s, this machine only)")
    serve.add_argument("--port", type=int, default=SERVE_PORT)
    library_dir(serve)

    gen = commands.add_parser("generate", help="generate and check a problem set")
    gen.add_argument("file", type=Path, nargs="?", default=None,
                     help="a lesson file (or use --library)")
    gen.add_argument("--library", action="store_true",
                     help="use lessons from the library: --topic across them, or one --lesson")
    gen.add_argument("--lesson", action="append", default=None, metavar="ID",
                     help="with --library: a lesson to use (repeat for several; default all)")
    gen.add_argument("--mode", default=DEFAULT_MODE, choices=MODES,
                     help="with --library: how the topic is searched")
    gen.add_argument("-k", type=int, default=None,
                     help="with --library: chunks to retrieve (default from -n)")
    library_dir(gen)
    gen.add_argument("-n", "--n", "--n-items", dest="n_items", type=int, default=10,
                     help=f"items to ask for (1-{MAX_ITEMS})")
    gen.add_argument("--options", type=int, default=DEFAULT_OPTIONS,
                     help="options per single or multi question (single 2-6, multi 3-6)")
    gen.add_argument("--forms", action="store_true",
                     help="ask each single-answer question for a question form (why, how, ...)")
    gen.add_argument("--types", type=parse_types, default=None,
                     help='question types: a list ("single,multi,true_false", equal shares) or a '
                          'mix ("single=0.5,true_false=0.5"); default single only')
    gen.add_argument("--model", default="typhoon", help="generator model or alias")
    gen.add_argument("--backend", default="ollama", choices=("ollama", "openai"))
    gen.add_argument("--base-url", default=None, help="generator server (default: local Ollama)")
    gen.add_argument("--verifier", default="typhoon", help='verifier model, or "none"')
    gen.add_argument("--embedder", default="bge-m3", help='embedding model, or "none"')
    gen.add_argument("--style", default="full", choices=STYLES)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--temperature", type=float, default=None)
    gen.add_argument("--topic", default=None, help="ask about this topic only (needs an embedder)")
    gen.add_argument("--lang", default=None, choices=("th", "en"), help="override detection")
    gen.add_argument("--question-lang", default=None, choices=("th", "en"),
                     help="write the questions in this language whatever the lesson's (default: "
                          "the lesson's); the evidence stays a quote of the lesson")
    gen.add_argument("--repair-rounds", type=int, default=1)
    gen.add_argument("--no-closed-book", action="store_true",
                     help="skip the closed-book call (needs_lesson and standalone)")
    gen.add_argument("--out", type=Path, default=None, help="write the full result as JSON")
    gen.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    gen.add_argument("--question-style", default=QuestionStyle.STANDALONE.value,
                     choices=[s.value for s in QuestionStyle],
                     help="standalone questions (-n of them) or scenario sets (a scenario above its "
                          "questions)")
    gen.add_argument("--scenarios", type=int, default=DEFAULT_SCENARIOS,
                     help=f"scenario sets: scenarios ({SCENARIO_LIMITS[0]}-{SCENARIO_LIMITS[1]})")
    gen.add_argument("--per-scenario", type=int, default=DEFAULT_QUESTIONS_PER_SCENARIO,
                     help=f"scenario sets: questions per scenario ({QUESTIONS_PER_SCENARIO_LIMITS[0]}"
                          f"-{QUESTIONS_PER_SCENARIO_LIMITS[1]})")
    gen.add_argument("--scenario-source", default=ScenarioSource.NEW.value,
                     choices=[s.value for s in ScenarioSource],
                     help='scenario sets: write a "new" scenario, or use an example from the '
                          '"lesson"')
    ocr_options(gen)
    return parser.parse_args(argv)


def run_chunk(args: argparse.Namespace) -> int:
    """
    Prints how a lesson is chunked: sizes, headings and the start of each chunk.

    @param args parsed arguments (file, max_tokens, min_tokens, ocr, ocr_model)
    @return the exit status
    """
    lesson = load_lesson(args.file, ocr=args.ocr, ocr_model=args.ocr_model,
                         on_progress=_extract_progress)
    started = time.perf_counter()
    chunks = chunk_lesson(lesson.text, lesson.lesson_id, lesson.lang,
                          max_tokens=args.max_tokens, min_tokens=args.min_tokens)
    seconds = time.perf_counter() - started
    print(f"{lesson.source}: {lesson.title!r}, lang {lesson.lang}, {len(lesson.text):,} chars")
    for line in describe_extraction(lesson.info):
        print(f"  {line}")
    for warning in lesson.info.get("warnings", []):
        print(f"  warning: {warning}")
    if not chunks:
        print("no chunks: the lesson has no text")
        return 1
    sizes = [chunk.n_tokens for chunk in chunks]
    print(f"{len(chunks)} chunks (max_tokens {args.max_tokens}, min_tokens {args.min_tokens}); "
          f"estimated tokens min {min(sizes)} / mean {statistics.fmean(sizes):.0f} / "
          f"max {max(sizes)}; read {lesson.seconds:.2f} s, chunked {seconds:.2f} s\n")
    print(f"{'#':>3}  {'tokens':>6}  {'chars':>6}  {'offsets':<13}  heading / start")
    for chunk in chunks:
        preview = " ".join(chunk.text.split())[:60]
        print(f"{chunk.index:>3}  {chunk.n_tokens:>6}  {len(chunk.text):>6}  "
              f"{f'{chunk.start}-{chunk.end}':<13}  {chunk.heading or '-'}")
        print(f"{'':>36}{preview}")
    return 0


def run_generate(args: argparse.Namespace) -> int:
    """
    Runs one job on a lesson file and prints the items, the check marks and the timing table.

    @param args parsed arguments for the generate command
    @return the exit status
    @throws ValueError if neither a file nor --library is given, or both, or the set size, types
            or option count are out of range
    """
    check_request_shape(args.n_items, args.types, args.options)
    check_style_shape(args.question_style, args.scenarios, args.per_scenario, args.scenario_source,
                      args.style)
    if args.library:
        if args.file is not None:
            raise ValueError("give a lesson file or --library, not both")
        if args.question_style == QuestionStyle.SCENARIO:
            raise ValueError("--question-style scenario works with a lesson file, not --library yet")
        if args.lang:
            raise ValueError("--lang does not apply to --library: each lesson keeps its language")
        return run_generate_library(args)
    if args.file is None:
        raise ValueError("generate needs a lesson file, or --library")
    if args.lesson:
        raise ValueError("--lesson works with --library only")
    lesson = load_lesson(args.file, ocr=args.ocr, ocr_model=args.ocr_model,
                         on_progress=None if args.quiet else _extract_progress)
    request = JobRequest(
        text=lesson.text,
        lesson_id=lesson.lesson_id,
        title=lesson.title,
        lang=args.lang or lesson.lang,
        question_lang=args.question_lang,
        n_items=args.n_items,
        topic=args.topic,
        generator=args.model,
        verifier=_model_or_none(args.verifier),
        embedder=_model_or_none(args.embedder),
        style=args.style,
        seed=args.seed,
        repair_rounds=args.repair_rounds,
        closed_book=not args.no_closed_book,
        backend=args.backend,
        base_url=args.base_url,
        types=args.types,
        n_options=args.options,
        forms=args.forms,
        question_style=args.question_style,
        n_scenarios=args.scenarios,
        per_scenario=args.per_scenario,
        scenario_source=args.scenario_source,
    )
    if args.temperature is not None:
        request.temperature = args.temperature
    result = run_job(request, on_progress=None if args.quiet else _print_progress)
    result.trace.insert(0, StageTrace("extract", lesson.seconds, lesson.info))
    print_job_result(result, lesson.source)
    if args.out:
        _write_json(args.out, {**result.to_dict(), "source": lesson.source})
    return 0


def print_job_result(result: JobResult, source: str) -> None:
    """
    Prints a one-lesson job: its items with check marks, the pass counts and the stage table.

    @param result the job result
    @param source where the lesson came from (file name or library id), for the heading
    """
    print(f"\n{source}: {result.title!r} ({result.lang}), {len(result.chunks)} chunks, "
          f"{len(result.slots)} slots")
    for error in result.errors:
        print(f"ERROR: {error}")
    _print_items(result, 1)
    print()
    print(format_summary(result))
    print()
    print(format_trace(result.trace))


def _print_items(result: JobResult, first_number: int) -> int:
    """
    Prints a job's kept items and the slots that produced none.

    @param result a job result
    @param first_number the printed number of its first item
    @return the number the next item would get
    """
    number = first_number
    scenario_of = {slot.index: report for report in result.scenarios
                   for slot in report.slot.questions}
    shown = set()
    for attempt in result.kept_attempts:
        scenario = scenario_of.get(attempt.slot_index)
        if scenario is not None and id(scenario) not in shown:
            shown.add(id(scenario))
            print()
            print(format_scenario(scenario))
        print()
        print(format_item(number, attempt.slot_index, attempt.round, attempt.report, result))
        number += 1
    for scenario in result.scenarios:
        if scenario.kept is None or scenario.kept.scenario is None:
            errors = "; ".join(a.call.error or "rejected" for a in scenario.attempts)
            print(f"\nScenario {scenario.slot.id}: no usable scenario ({errors})")
    for attempt in result.attempts:
        if attempt.kept and attempt.report is None:
            print(f"\n{result.lesson_id} slot {attempt.slot_index}: no usable item "
                  f"({attempt.error})")
    return number


def open_library(directory: Path) -> Library:
    """
    @param directory the --library-dir
    @return the library in it (created if missing)
    """
    return Library(directory / LIBRARY_FILE)


def open_index(directory: Path) -> VectorIndex:
    """
    @param directory the --library-dir
    @return the vector index in it
    @throws IndexLockedError if another process has it open
    """
    return VectorIndex(directory / QDRANT_FOLDER)


def run_ingest(args: argparse.Namespace) -> int:
    """
    Adds lesson files to the library and embeds their chunks into the vector index.

    A file whose text is already stored is reported, not added again; one that can't be read is
    skipped. PDF pages are read with OCR as --ocr says, and how each page was read is stored with
    the lesson (Library.set_extraction). If the embedder fails, the lessons are still stored and
    the next dense or hybrid search indexes them.

    @param args parsed arguments (files, embedder, ocr, ocr_model, library_dir)
    @return 0 if every file is in the library, 1 if any was skipped
    """
    embedder_name = _model_or_none(args.embedder)
    library = open_library(args.library_dir)
    index = open_index(args.library_dir) if embedder_name else None
    embedder = Embedder(embedder_name, DEFAULT_OLLAMA_URL) if embedder_name else None
    skipped = 0
    try:
        for path in args.files:
            try:
                loaded = load_lesson(path, ocr=args.ocr, ocr_model=args.ocr_model,
                                     on_progress=_extract_progress)
                lesson_id = loaded.lesson_id if loaded.info.get("format") == "json" else None
                lesson, created = library.add_lesson(
                    loaded.text, title=loaded.title, lang=loaded.lang, source=loaded.source,
                    lesson_id=lesson_id)
                if created or library.extraction(lesson.id) is None:
                    library.set_extraction(lesson.id, {**loaded.info, "source": loaded.source,
                                                       "seconds": round(loaded.seconds, 2)})
            except (FileNotFoundError, UnsupportedFileError, ValueError) as e:
                print(f"{path}: skipped ({e})")
                skipped += 1
                continue
            status = "added" if created else "already in the library:"
            line = (f"{status} {lesson.id} ({lesson.lang}, {lesson.n_chunks} chunks, "
                    f"{lesson.chars:,} chars) from {loaded.source}")
            pages = describe_extraction(loaded.info)
            if pages:
                line += f"; {pages[0]}"
            if embedder is not None:
                try:
                    report = index.index_lesson(lesson.id, library.chunks(lesson.id), embedder)
                    line += (f"; embedded {report.embedded} chunks with {report.model} in "
                             f"{report.embed_s:.1f} s" +
                             (f", {report.kept} already indexed" if report.kept else ""))
                except LLMError as e:
                    line += f"; not indexed ({e}); the next search will index it"
                    embedder.close()
                    embedder = None  # don't wait on a server that is down for every file
            print(line)
    finally:
        if embedder is not None:
            embedder.close()
        if index is not None:
            index.close()
        library.close()
    return 1 if skipped else 0


def run_lessons(args: argparse.Namespace) -> int:
    """
    Lists the lessons in the library.

    @param args parsed arguments (library_dir)
    @return the exit status
    """
    with open_library(args.library_dir) as library:
        lessons = library.list_lessons()
    if not lessons:
        print(f"no lessons in {args.library_dir}; add some with `qgen ingest <files>`")
        return 0
    width = max(len("id"), *(len(lesson.id) for lesson in lessons))
    print(f"{'id':<{width}}  lang  chunks  {'chars':>7}  added       title (source)")
    for lesson in lessons:
        print(f"{lesson.id:<{width}}  {lesson.lang:<4}  {lesson.n_chunks:>6}  {lesson.chars:>7,}  "
              f"{lesson.created_at[:10]}  {lesson.title or '-'} ({lesson.source or '-'})")
    print(f"\n{len(lessons)} lessons, {sum(lesson.n_chunks for lesson in lessons)} chunks")
    return 0


def run_search(args: argparse.Namespace) -> int:
    """
    Searches the library and prints each hit with its rank and score in each retriever.

    @param args parsed arguments (query, lesson, mode, k, embedder, library_dir)
    @return the exit status
    @throws ValueError if dense or hybrid mode has no embedder, or the search is invalid
    """
    embedder_name = _model_or_none(args.embedder) if args.mode != "bm25" else None
    if args.mode != "bm25" and embedder_name is None:
        raise ValueError(f"--mode {args.mode} needs an embedder")
    library = open_library(args.library_dir)
    index = embedder = None
    try:
        if args.mode != "bm25":
            index = open_index(args.library_dir)
            embedder = Embedder(embedder_name, DEFAULT_OLLAMA_URL)
        result = Retriever(library, index, embedder).search(args.query, args.lesson, k=args.k,
                                                            mode=args.mode)
    finally:
        if embedder is not None:
            embedder.close()
        if index is not None:
            index.close()
        library.close()
    print(format_search(result))
    return 0


def run_serve(args: argparse.Namespace) -> int:
    """
    Runs the web app (backend/qgen_api/) on the library in --library-dir until Ctrl+C.

    The app keeps the library's vector index open while it runs, so CLI commands that need the
    index (ingest, search, generate --library --topic) fail with IndexLockedError until it stops.

    @param args parsed arguments (host, port, library_dir)
    @return the exit status
    @throws IndexLockedError if another process has the vector index open
    """
    from qgen_api.server import serve  # imported here: the other commands never load the web stack

    serve(args.library_dir, host=args.host, port=args.port)
    return 0


def run_generate_library(args: argparse.Namespace) -> int:
    """
    Runs a library job: a topic across the chosen lessons (--topic), or one whole lesson
    (--lesson without --topic). The job and its items are recorded in the library.

    @param args parsed arguments for the generate command, with --library
    @return the exit status
    @throws ValueError if the lessons are unknown or the options don't fit together
    """
    from qgen.rag import TopicRequest, run_library_job

    verifier, embedder_name = _model_or_none(args.verifier), _model_or_none(args.embedder)
    library = open_library(args.library_dir)
    index = None
    try:
        known = {lesson.id for lesson in library.list_lessons()}
        if not known:
            raise ValueError(f"no lessons in {args.library_dir}; add some with `qgen ingest`")
        unknown = [lesson_id for lesson_id in args.lesson or [] if lesson_id not in known]
        if unknown:
            raise ValueError(f"unknown lesson id(s): {', '.join(unknown)} (see `qgen lessons`)")
        settings = {"generator": args.model, "verifier": verifier, "embedder": embedder_name,
                    "style": args.style, "seed": args.seed, "repair_rounds": args.repair_rounds,
                    "closed_book": not args.no_closed_book, "backend": args.backend,
                    "base_url": args.base_url}
        if args.types is not None:
            settings["types"] = types_to_json(args.types)
        if args.options != DEFAULT_OPTIONS:
            settings["n_options"] = args.options
        if args.forms:
            settings["forms"] = True
        if args.question_lang is not None:
            settings["question_lang"] = args.question_lang
        if args.temperature is not None:
            settings["temperature"] = args.temperature
        if args.topic:
            request = TopicRequest(topic=args.topic, lesson_ids=args.lesson, n_items=args.n_items,
                                   k=args.k, mode=args.mode, **settings)
            if request.mode != "bm25":
                index = open_index(args.library_dir)
            job_id = library.create_job("topic", request.to_dict())
        else:
            if not args.lesson or len(args.lesson) != 1:
                raise ValueError("--library without --topic needs exactly one --lesson "
                                 "(a whole-lesson job)")
            job_id = library.create_job("lesson", {"lesson_id": args.lesson[0],
                                                   "n_items": args.n_items, **settings})
        if not args.quiet:
            print(f"job {job_id} in {args.library_dir / LIBRARY_FILE}", file=sys.stderr)
        result = run_library_job(library, job_id, index=index,
                                 on_progress=None if args.quiet else _print_progress)
    finally:
        if index is not None:
            index.close()
        library.close()
    if isinstance(result, JobResult):
        print_job_result(result, f"library lesson {result.lesson_id} (job {job_id})")
    else:
        print_topic_result(result, job_id)
    if args.out:
        _write_json(args.out, {**result.to_dict(), "job_id": job_id})
    return 0


def print_topic_result(result, job_id: int) -> None:
    """
    Prints a topic job: the retrieved chunks, the items per lesson, every item with its check
    marks, the pass counts and the stage tables.

    @param result a qgen.rag.TopicResult
    @param job_id its library job id
    """
    print(f"\nTopic {result.request.topic!r} (job {job_id})")
    print(format_search(result.search))
    allocation = ", ".join(f"{lesson} {n}" for lesson, n in result.allocation.items()) or "none"
    print(f"\nItems planned per lesson: {allocation}")
    for error in result.errors:
        print(f"ERROR: {error}")
    number = 1
    for job in result.lessons:
        number = _print_items(job, number)
    summary = result.summary()
    print(f"\nPassed {summary['n_passed']} of {summary['n_planned']} planned items "
          f"(requested {summary['n_requested']}; {summary['n_with_item']} have an item) from "
          f"{summary['n_lessons']} lessons.")
    for lesson, counts in summary["lessons"].items():
        print(f"  {lesson}: {counts['passed']}/{counts['planned']} passed")
    print("Checks on the merged set (passed/ran): " + ", ".join(
        f"{name} {c['passed']}/{c['passed'] + c['failed']}" for name, c in summary["checks"].items()))
    print()
    print(format_trace(result.trace))
    for job in result.lessons:
        print(f"\n{job.lesson_id}:")
        print(format_trace(job.trace))


def format_search(result) -> str:
    """
    Formats a search: one line per hit with the fused score and each retriever's rank and score,
    then the start of the chunk.

    @param result a qgen.retrieve.SearchResult
    @return the lines
    """
    timings = ", ".join(f"{name} {seconds:.3f}" for name, seconds in result.timings.items())
    lessons = "all lessons" if result.lesson_ids is None else ", ".join(result.lesson_ids)
    mode = result.mode_used
    if mode == "hybrid":
        from qgen.retrieve import FUSION_DEPTH, RRF_K

        mode = f"hybrid (RRF k {RRF_K}, top {FUSION_DEPTH} of each)"
    lines = [f"{result.query!r}: {len(result.hits)} hits from {result.n_chunks} chunks of "
             f"{lessons}, {mode}{' with ' + result.embedder if result.mode_used != 'bm25' else ''}"
             f", {result.seconds:.2f} s ({timings}; {result.embedded_chunks} chunks embedded "
             "first)"]
    lines += [f"ERROR: {error}" for error in result.errors]
    lines.append(f"{'rank':>4}  {'score':>7}  {'bm25 rank (score)':<18}  "
                 f"{'dense rank (cos)':<17}  chunk / heading")
    for hit in result.hits:
        bm25 = "-" if hit.bm25_rank is None else f"{hit.bm25_rank} ({hit.bm25_score:.2f})"
        dense = "-" if hit.dense_rank is None else f"{hit.dense_rank} ({hit.dense_score:.3f})"
        lines.append(f"{hit.rank:>4}  {hit.score:>7.4f}  {bm25:<18}  {dense:<17}  "
                     f"{hit.chunk.id}  {hit.chunk.heading or '-'}")
        lines.append(f"{'':>6}{' '.join(hit.chunk.text.split())[:PREVIEW_CHARS]}")
    return "\n".join(lines)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """
    @param path where to write
    @param data a JSON-ready result
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {path}")


def format_item(number: int, slot_index: int, round_no: int, report, result: JobResult) -> str:
    """
    Formats one item for the terminal: verdict, question, options, evidence and check marks.

    @param number the item's position in the printout, from 1
    @param slot_index the item's slot
    @param round_no the round that produced it (0, or a repair round)
    @param report its ItemReport
    @param result the job result, for chunk ids and the lesson text
    @return the formatted lines
    """
    item = report.item
    verdict = "PASS" if report.passed else "FAIL"
    origin = "first try" if round_no == 0 else f"repair {round_no}"
    kind = {QuestionType.SINGLE: f"single, {item.n_options} options",
            QuestionType.MULTI: f"select all, {item.n_options} options",
            QuestionType.TRUE_FALSE: "true/false"}[item.type]
    lines = [
        f"[{number}] {verdict}  {item.bloom.value}/{item.difficulty.value}  {kind}  "
        f"chunk {result.chunks[report.chunk_index].id}, slot {slot_index}, {origin}",
        f"  {'S' if item.type is QuestionType.TRUE_FALSE else 'Q'}: {item.stem}",
    ]
    keys = set(item.answer_indices)
    for index, option in enumerate(item.options):
        key = "   <- key" if index in keys else ""
        lines.append(f"    {OPTION_LETTERS[index]}) {option}{key}")
    span = report.evidence_span
    where = "not found in the lesson" if span is None else f"lesson chars {span.start}-{span.end}"
    if item.scenario_id is not None:
        lines.append(f"  From the scenario: {item.evidence_scenario or '-'}")
        lines.append(f"  From the lesson ({where if item.evidence else 'none'}): {item.evidence or '-'}")
    else:
        lines.append(f"  Evidence ({where}): {item.evidence}")
    lines.append(f"  Rationale: {item.rationale}")
    lines.append("  Checks: " + "  ".join(f"{c.name} {_mark(c)}" for c in report.checks))
    for check in report.checks:
        if not check.passed:
            label = "FAIL" if check.severity == REJECT else "warn"
            lines.append(f"    {label} {check.name}: {check.detail}")
    return "\n".join(lines)


def format_scenario(report) -> str:
    """
    Formats one scenario of a scenario set: status, title, source, text and failed checks.

    @param report a qgen.scenarios.ScenarioReport with a kept scenario
    @return the formatted lines
    """
    scenario = report.scenario
    drawn = (f"drawn from the lesson ({report.slot.example_cue})"
             if report.slot.source == "lesson" else "new")
    status = "OK" if report.status == "ok" else "NEEDS REVIEW"
    lines = [f"=== Scenario {report.slot.id}: {scenario.title}  [{status}, {drawn}, "
             f"{report.kept.n_passed}/{len(report.slot.questions)} questions pass, version "
             f"{report.kept.round + 1}]"]
    lines += [f"  {line}" for line in scenario.text.splitlines() if line.strip()]
    lines.append("  Concepts: " + "; ".join(scenario.concepts))
    lines.append("  Checks: " + "  ".join(f"{c.name} {_mark(c)}" for c in report.kept.checks))
    for check in report.kept.checks:
        if not check.passed:
            lines.append(f"    FAIL {check.name}: {check.detail}")
    return "\n".join(lines)


def format_summary(result: JobResult) -> str:
    """
    @param result a job result
    @return the pass counts: items passing after the first round and at the end, and per check
    """
    summary = result.summary()
    lines = [
        f"Passed {summary['n_passed']} of {summary['n_planned']} planned items "
        f"(first round {summary['n_passed_first_round']}; {summary['n_with_item']} have an item)."
    ]
    if summary.get("note"):
        lines.append(summary["note"])
    scenario = summary.get("scenario")
    if scenario:
        def share(value) -> str:
            """
            @return a share as a percentage, or "-"
            """
            return "-" if value is None else f"{value:.0%}"

        lines.append(
            f"Scenarios: {scenario['scenarios_kept']} of {scenario['scenarios_planned']} kept "
            f"({', '.join(f'{k} {v}' for k, v in scenario['status'].items()) or 'none'}), source "
            f"{scenario['source']}; grounded {share(scenario['grounded_first_share'])} first, "
            f"{share(scenario['grounded_share'])} kept; uses_scenario "
            f"{share(scenario['uses_scenario_pass_rate'])}, scenario_leak "
            f"{share(scenario['scenario_leak_pass_rate'])} pass.")
    asked_verifier = result.request is not None and result.request.verifier is not None
    if asked_verifier and summary["n_unverified"]:
        lines.append(f"{summary['n_unverified']} kept items have no verifier checks (the verifier "
                     "failed): they passed the code checks only.")
    by_type = summary.get("by_type") or {}
    if len(by_type) > 1 or any(name != QuestionType.SINGLE for name in by_type):
        lines.append("Per type (passed/planned): " + ", ".join(
            f"{name} {counts['passed']}/{counts['planned']}" for name, counts in by_type.items()))
    longest = summary["key_longest_share"]
    if longest is not None:
        expected = summary.get("key_longest_expected") or 0.25
        lines.append(f"Key is the longest option in {longest:.0%} of items, the shortest in "
                     f"{summary['key_shortest_share']:.0%} (no cue: about {expected:.0%} each).")
    positions = summary.get("key_positions") or {}
    if positions:
        lines.append("Key positions: " + "; ".join(
            f"{group} " + " ".join(f"{label} {n}" for label, n in counts.items())
            for group, counts in positions.items()))
    lines.append("Checks, first round -> final (passed/ran):")
    for name, counts in summary["first_round_checks"].items():
        final = summary["checks"].get(name, {"passed": 0, "failed": 0})
        lines.append(f"  {name:<16} {counts['passed']}/{counts['passed'] + counts['failed']}"
                     f" -> {final['passed']}/{final['passed'] + final['failed']}")
    return "\n".join(lines)


def _mark(check) -> str:
    """
    @param check a CheckResult
    @return PASS_MARK, FAIL_MARK or WARN_MARK
    """
    if check.passed:
        return PASS_MARK
    return FAIL_MARK if check.severity == REJECT else WARN_MARK


def _extract_progress(done: int, total: int, message: str) -> None:
    """
    Prints OCR progress to stderr (qgen.extract's on_progress).

    @param done OCR pages read so far
    @param total OCR pages to read
    @param message what happens
    """
    _print_progress("extract", done / total if total else 1.0, message)


def _model_or_none(value: str | None) -> str | None:
    """
    @param value a model option from the command line
    @return the model name, or None if it says "none"
    """
    return None if value is None or value.strip().lower() in NONE_WORDS else value


def _print_progress(stage: str, fraction: float, message: str) -> None:
    """
    Prints one progress line to stderr.

    @param stage the stage name
    @param fraction how much of the stage is done, 0 to 1
    @param message what just happened
    """
    print(f"[{stage}] {fraction:4.0%} {message}", file=sys.stderr, flush=True)


def _use_utf8_output() -> None:
    """Switches stdout and stderr to UTF-8, so Thai prints on a cp874 Windows console."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of the `qgen` command.

    @param argv command-line arguments, or None for sys.argv
    @return the exit status: 0 on success, 1 if the file or the request is unusable, the vector
            index is open in another process, or a search's embedder failed
    """
    _use_utf8_output()
    args = parse_args(argv)
    commands = {"chunk": run_chunk, "generate": run_generate, "ingest": run_ingest,
                "lessons": run_lessons, "search": run_search, "serve": run_serve}
    try:
        return commands[args.command](args)
    except (FileNotFoundError, UnsupportedFileError, ValueError, IndexLockedError,
            LLMError) as e:
        print(f"qgen: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
