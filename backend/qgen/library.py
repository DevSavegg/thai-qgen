"""
The lesson library: lessons, their chunks, generation jobs and their items, in one SQLite file.

Tables (default file data/library/library.sqlite at the repository root, or under QGEN_LIBRARY_DIR):

| table   | one row per                    | main columns                                             |
|---------|--------------------------------|----------------------------------------------------------|
| lessons | normalized lesson text         | id, title, lang, source, sha256 (unique), text, chunk    |
|         |                                | sizes used, created_at                                   |
| chunks  | chunk of a lesson              | lesson_id, chunk_index, start_char, end_char, heading,   |
|         |                                | n_tokens, text, words (BM25 tokens, JSON)                |
| jobs    | generation job                 | kind topic or lesson, request JSON, status queued /      |
|         |                                | running / done / failed, progress + message, timestamps, |
|         |                                | error, result JSON                                       |
| items   | question a job produced        | job_id, position, lesson_id, chunk_id, item JSON (as     |
|         |                                | shown), original JSON (as generated), checks JSON,       |
|         |                                | passed, edited, deleted, evidence offsets, updated_at    |
| item_   | regeneration or re-check of an | item_id, job_id, kind regenerate / recheck, data JSON    |
| history | item (qgen.regenerate)         | (what ran: the call, the checks, the item it replaced)   |
| lesson_ | how a lesson's file was read   | lesson_id, data JSON (qgen.extract summary: pages, text /|
| extrac- | (one per lesson)               | OCR / empty pages, OCR seconds and model, Thai repairs,  |
| tion    |                                | warnings, every page's method)                           |
| meta    | setting                        | schema_version, revision (bumped on every lesson change) |

Lessons are stored normalized (qgen.text.normalize), so chunk offsets and evidence spans refer to
the stored text. Adding the same normalized text again returns the stored lesson; the SHA-256 of
the text is the key for that. A lesson's chunks come from qgen.text.chunk_lesson with the
pipeline's chunk sizes (qgen.pipeline.CHUNK_MAX_TOKENS / CHUNK_MIN_TOKENS), which are stored with
the lesson; ensure_chunking re-chunks a lesson whose sizes differ from the current ones, so the
chunk positions a retriever hands to qgen.pipeline.run_job match the job's own chunking. Each
chunk also stores its qgen.text.words tokens, so BM25 search never re-tokenizes a lesson.

Deleting a lesson deletes its chunks; items that came from it keep their text but lose the
lesson and chunk link (set to NULL), so a finished problem set survives. Deleting an item only
marks it deleted. Editing an item keeps the generated original next to the edited version. Each
regeneration or re-check of an item (qgen.regenerate) is recorded in item_history, with the item
it replaced, so replacing an item never loses the earlier version.

Threads: every thread gets its own connection (the web app's request threads and its background
worker can share one Library), the database runs in WAL mode so readers never wait for a writer,
and writes take the lock up front (BEGIN IMMEDIATE), so claim_job hands each queued job to exactly
one worker. A ":memory:" database would be private to each connection, so the library needs a
file.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qgen.schema import MCQItem, Scenario
from qgen.text import LANGUAGES, Chunk, chunk_lesson, detect_language, normalize, words

LIBRARY_DIR_ENV = "QGEN_LIBRARY_DIR"
"""Environment variable that moves the default library folder (the CLI's --library-dir wins)."""

REPO_LIBRARY_DIR = Path(__file__).resolve().parents[2] / "data" / "library"
"""data/library at the repository root, whatever the current directory (git-ignored)."""


def default_library_dir() -> Path:
    """
    The library folder used when no --library-dir is given.

    @return the path in QGEN_LIBRARY_DIR if that variable is set and not blank, else
            REPO_LIBRARY_DIR
    """
    configured = os.environ.get(LIBRARY_DIR_ENV, "").strip()
    return Path(configured) if configured else REPO_LIBRARY_DIR


DEFAULT_LIBRARY_DIR = default_library_dir()
"""
Where the library's files live: library.sqlite and the Qdrant folder. Read once at import time
from QGEN_LIBRARY_DIR, else data/library at the repository root, so `qgen serve` started from any
folder opens the same library.
"""

DEFAULT_LIBRARY_PATH = DEFAULT_LIBRARY_DIR / "library.sqlite"
"""The default SQLite file."""

SCHEMA_VERSION = 1
"""
Version of the tables below; a file with another version is refused rather than misread.

A table that older code can ignore is added without a new version: item_history and
lesson_extraction came after version 1, and CREATE TABLE IF NOT EXISTS adds them to an older file
the first time it is opened. Scenario sets added the `scenarios` table and the nullable
items.scenario_id column the same way: every open migrates an older file (MIGRATIONS), because
the app opens existing libraries and the testers' private spaces lazily, whenever they are first
used. Standalone items have no scenario_id, so nothing about them changes.
"""

MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    ("items", "scenario_id", ("ALTER TABLE items ADD COLUMN scenario_id INTEGER "
                              "REFERENCES scenarios(id) ON DELETE SET NULL")),
)
"""Columns added after version 1: (table, column, the statement that adds it to an older file)."""

SCENARIO_STATUSES = ("ok", "needs_review")
"""A stored scenario passed its checks, or is kept for a teacher to look at (qgen.schema.ScenarioStatus)."""

BUSY_TIMEOUT_S = 30.0
"""
Seconds a write waits for another connection's write lock before failing.

Writes are short (one lesson with its chunks is the largest, a few milliseconds), so 30 s only
matters when something holds a transaction open by mistake.
"""

MAX_LESSON_ID_LENGTH = 80
"""Longest lesson id; ids appear in chunk ids ("<lesson_id>#<index>"), URLs and file names."""

JOB_KINDS = ("topic", "lesson")
"""A topic job asks about a topic across lessons (qgen.rag); a lesson job covers one lesson."""

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
JOB_STATUSES = (QUEUED, RUNNING, DONE, FAILED)
"""A job goes queued -> running -> done or failed (failed also straight from queued)."""

KEPT = "kept"
"""The name of the note check Library.keep_item adds to a failing question the teacher keeps."""

_REJECT = "reject"
"""A check severity that makes a question fail (qgen.checks.REJECT; not imported, so the library
stays free of the checks module)."""

HISTORY_KINDS = ("regenerate", "recheck")
"""
What an item_history entry records: a regeneration of the item (qgen.regenerate.regenerate_item)
or a re-check of its shown version after an edit (qgen.regenerate.recheck_item).
"""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS lessons (
    id TEXT PRIMARY KEY,
    title TEXT,
    lang TEXT NOT NULL CHECK (lang IN ('th', 'en')),
    source TEXT,
    sha256 TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL,
    chunk_max_tokens INTEGER NOT NULL,
    chunk_min_tokens INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    lesson_id TEXT NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    heading TEXT,
    n_tokens INTEGER NOT NULL,
    text TEXT NOT NULL,
    words TEXT NOT NULL,
    UNIQUE (lesson_id, chunk_index)
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('topic', 'lesson')),
    request TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    progress REAL NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT NOT NULL,
    error TEXT,
    result TEXT
);
CREATE INDEX IF NOT EXISTS jobs_by_status ON jobs (status, id);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    lesson_id TEXT REFERENCES lessons(id) ON DELETE SET NULL,
    chunk_id INTEGER REFERENCES chunks(id) ON DELETE SET NULL,
    item TEXT NOT NULL,
    original TEXT NOT NULL,
    checks TEXT NOT NULL,
    passed INTEGER NOT NULL,
    edited INTEGER NOT NULL DEFAULT 0,
    deleted INTEGER NOT NULL DEFAULT 0,
    evidence_start INTEGER,
    evidence_end INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    scenario_id INTEGER REFERENCES scenarios(id) ON DELETE SET NULL,
    UNIQUE (job_id, position)
);
CREATE TABLE IF NOT EXISTS scenarios (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    lesson_id TEXT REFERENCES lessons(id) ON DELETE SET NULL,
    position INTEGER NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('new', 'lesson')),
    concepts TEXT NOT NULL,
    lesson_evidence TEXT NOT NULL,
    chunk_indexes TEXT NOT NULL,
    checks TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'needs_review')),
    original TEXT NOT NULL,
    edited INTEGER NOT NULL DEFAULT 0,
    deleted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (job_id, position)
);
CREATE INDEX IF NOT EXISTS scenarios_by_job ON scenarios (job_id, position);
CREATE INDEX IF NOT EXISTS items_by_lesson ON items (lesson_id);
CREATE INDEX IF NOT EXISTS items_by_chunk ON items (chunk_id);
CREATE TABLE IF NOT EXISTS item_history (
    id INTEGER PRIMARY KEY,
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('regenerate', 'recheck')),
    data TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS item_history_by_job ON item_history (job_id, id);
CREATE INDEX IF NOT EXISTS item_history_by_item ON item_history (item_id, id);
CREATE TABLE IF NOT EXISTS lesson_extraction (
    lesson_id TEXT PRIMARY KEY REFERENCES lessons(id) ON DELETE CASCADE,
    data TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class LessonInfo:
    """
    A lesson as the library lists it, without its text.

    @param id the lesson id (unique; used in chunk ids "<id>#<index>")
    @param title the lesson title, or None
    @param lang "th" or "en"
    @param source the file the lesson came from, or None
    @param sha256 SHA-256 hex of the normalized text
    @param chars length of the normalized text
    @param n_chunks how many chunks it has
    @param chunk_max_tokens the chunk_lesson max_tokens its chunks were made with
    @param chunk_min_tokens the chunk_lesson min_tokens its chunks were made with
    @param created_at when it was added (ISO 8601, UTC)
    """

    id: str
    title: str | None
    lang: str
    source: str | None
    sha256: str
    chars: int
    n_chunks: int
    chunk_max_tokens: int
    chunk_min_tokens: int
    created_at: str


@dataclass(frozen=True)
class Lesson(LessonInfo):
    """
    A lesson with its normalized text (every offset refers to it).

    @param text the normalized lesson text
    """

    text: str


@dataclass(frozen=True)
class Job:
    """
    A generation job.

    @param id the job id
    @param kind "topic" or "lesson"
    @param request what the job asks for (JSON object)
    @param status "queued", "running", "done" or "failed"
    @param progress how much is done, 0 to 1
    @param message the last progress message
    @param created_at when it was created (ISO 8601, UTC)
    @param started_at when a worker claimed it, or None
    @param finished_at when it finished or failed, or None
    @param updated_at when the row last changed
    @param error why it failed, or None
    @param result the job's result (JSON object), or None; list_jobs leaves it out
    """

    id: int
    kind: str
    request: dict[str, Any]
    status: str
    progress: float
    message: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    updated_at: str
    error: str | None
    result: dict[str, Any] | None


@dataclass(frozen=True)
class NewItem:
    """
    An item to store for a job.

    @param item the question as generated
    @param checks its check results: qgen.checks.CheckResult objects or their dicts
    @param passed whether it passed every reject check
    @param lesson_id the lesson it was asked about, or None
    @param chunk_index the chunk's position in that lesson, or None
    @param evidence_start start of the located evidence in the lesson text, or None
    @param evidence_end end of the located evidence (exclusive), or None
    @param scenario_id the scenarios row of its scenario (add_scenarios' id), or None for a
           standalone item
    """

    item: MCQItem
    checks: Sequence[Any]
    passed: bool
    lesson_id: str | None = None
    chunk_index: int | None = None
    evidence_start: int | None = None
    evidence_end: int | None = None
    scenario_id: int | None = None


@dataclass(frozen=True)
class NewScenario:
    """
    A scenario to store for a job, before its questions (their NewItem.scenario_id is its id).

    @param scenario the scenario (qgen.schema.Scenario)
    @param checks its check results: CheckResult objects or their dicts
    @param lesson_id the lesson it was written from, or None
    @param evidence_spans the located span (start, end) in the lesson text of each
           lesson_evidence quote, or None where it was not found; empty when unknown
    """

    scenario: Scenario
    checks: Sequence[Any] = ()
    lesson_id: str | None = None
    evidence_spans: Sequence[tuple[int, int] | None] = ()


@dataclass(frozen=True)
class StoredScenario:
    """
    A scenario as stored.

    @param id the scenarios row id (StoredItem.scenario_id of its questions)
    @param job_id the job that produced it
    @param lesson_id its lesson, or None
    @param position its place in the set, from 0
    @param scenario the scenario as shown (edited if edited is true)
    @param original the scenario as generated (or last regenerated)
    @param evidence_spans the located spans of its lesson_evidence quotes (None where not found)
    @param checks its check results (dicts)
    @param edited true once someone changed it
    @param deleted true once someone removed it (with its questions) from the set
    @param created_at when it was stored (ISO 8601, UTC)
    @param updated_at when it last changed
    """

    id: int
    job_id: int
    lesson_id: str | None
    position: int
    scenario: Scenario
    original: Scenario
    evidence_spans: list[tuple[int, int] | None]
    checks: list[dict[str, Any]]
    edited: bool
    deleted: bool
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StoredItem:
    """
    An item as stored.

    @param id the item id
    @param job_id the job that produced it
    @param position its place in the job's set, from 0
    @param lesson_id its lesson, or None (unknown, or the lesson was deleted)
    @param chunk_id the chunks row it came from, or None
    @param chunk_index that chunk's position in the lesson, or None
    @param item the question as shown (edited if edited is true)
    @param original the question as generated (or last regenerated)
    @param checks the check results (dicts with name, passed, severity, detail, score)
    @param passed whether it passed every reject check
    @param edited true once someone changed it
    @param deleted true once someone removed it from the set
    @param evidence_start start of the located evidence in the lesson text, or None
    @param evidence_end end of the located evidence (exclusive), or None
    @param created_at when it was stored (ISO 8601, UTC)
    @param updated_at when it last changed
    @param scenario_id its scenario's row id (StoredScenario.id), or None for a standalone item
    """

    id: int
    job_id: int
    position: int
    lesson_id: str | None
    chunk_id: int | None
    chunk_index: int | None
    item: MCQItem
    original: MCQItem
    checks: list[dict[str, Any]]
    passed: bool
    edited: bool
    deleted: bool
    evidence_start: int | None
    evidence_end: int | None
    created_at: str
    updated_at: str
    scenario_id: int | None = None


@dataclass(frozen=True)
class ItemHistory:
    """
    One regeneration or re-check of a stored item.

    @param id the entry id
    @param item_id the item
    @param job_id the item's job
    @param kind "regenerate" or "recheck" (HISTORY_KINDS)
    @param data what ran, as stored (qgen.regenerate.ItemRun.to_dict())
    @param created_at when it was recorded (ISO 8601, UTC)
    """

    id: int
    item_id: int
    job_id: int
    kind: str
    data: dict[str, Any]
    created_at: str


def text_sha256(text: str) -> str:
    """
    @param text a normalized lesson text
    @return its SHA-256 as 64 hex digits, the library's duplicate key
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def slugify(name: str) -> str:
    """
    Turns a file name stem or title into a lesson id.

    Letters, combining marks (Thai vowels and tone marks) and digits stay; every other run of
    characters becomes one "-"; Latin letters are lower-cased.

    @param name any text
    @return the id, at most MAX_LESSON_ID_LENGTH characters, or "lesson" if nothing is left
    """
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", name).lower():
        if unicodedata.category(ch)[0] in "LMN":
            out.append(ch)
        elif out and out[-1] != "-":
            out.append("-")
    slug = "".join(out)[:MAX_LESSON_ID_LENGTH].strip("-")
    return slug or "lesson"


def check_lesson_id(lesson_id: str) -> str:
    """
    @param lesson_id a lesson id given by a caller
    @return the id, unchanged
    @throws ValueError if it is blank, too long, or holds "#" or whitespace
    """
    if not lesson_id or not lesson_id.strip():
        raise ValueError("a lesson id must not be blank")
    if len(lesson_id) > MAX_LESSON_ID_LENGTH:
        raise ValueError(f"a lesson id must be at most {MAX_LESSON_ID_LENGTH} characters")
    if "#" in lesson_id or any(ch.isspace() for ch in lesson_id):
        raise ValueError(f"a lesson id must not hold '#' or whitespace: {lesson_id!r}")
    return lesson_id


def _now() -> str:
    """
    @return the current UTC time, ISO 8601 with milliseconds
    """
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json(value: Any) -> str:
    """
    @param value a JSON-ready value
    @return it as compact JSON, Thai kept as is
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _pipeline_chunk_sizes(max_tokens: int | None, min_tokens: int | None) -> tuple[int, int]:
    """
    @param max_tokens a caller's max_tokens, or None for the pipeline's
    @param min_tokens a caller's min_tokens, or None for the pipeline's
    @return the chunk sizes to use, read from qgen.pipeline at call time
    """
    from qgen import pipeline  # at call time: qgen.pipeline imports qgen.retrieve, which uses us

    return (pipeline.CHUNK_MAX_TOKENS if max_tokens is None else max_tokens,
            pipeline.CHUNK_MIN_TOKENS if min_tokens is None else min_tokens)


class Library:
    """
    The SQLite store of lessons, chunks, jobs and items. Safe to share between threads.

    @param path the SQLite file; created (with its folder) if missing
    @throws ValueError if path is ":memory:", or the file has another SCHEMA_VERSION
    """

    def __init__(self, path: str | Path = DEFAULT_LIBRARY_PATH):
        if str(path) == ":memory:":
            raise ValueError("the library needs a file: each thread opens its own connection")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self._closed = False
        self._create_schema()

    # --- connections ------------------------------------------------------------------------

    def _conn(self) -> sqlite3.Connection:
        """
        @return this thread's connection, opened on first use
        @throws sqlite3.ProgrammingError if the library was closed
        """
        if self._closed:
            raise sqlite3.ProgrammingError("the library is closed")
        conn = getattr(self._local, "conn", None)
        if conn is None:
            # check_same_thread=False only so close() can close every thread's connection; each
            # connection is still used only by the thread that opened it.
            conn = sqlite3.connect(self.path, timeout=BUSY_TIMEOUT_S, isolation_level=None,
                                   check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            self._local.conn = conn
            with self._lock:
                self._connections.append(conn)
        return conn

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """
        Runs a block as one write transaction, taking the write lock up front.

        @return (as a context manager) this thread's connection inside the transaction
        """
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")

    def close(self) -> None:
        """Closes every thread's connection; the library can't be used afterwards."""
        with self._lock:
            self._closed = True
            for conn in self._connections:
                conn.close()
            self._connections.clear()

    def __enter__(self) -> Library:
        """
        @return this library, closed again when the with-block ends
        """
        return self

    def __exit__(self, *exc_info) -> None:
        """
        @param exc_info the exception, if the block raised one
        """
        self.close()

    def _create_schema(self) -> None:
        """
        @throws ValueError if the file holds tables of another SCHEMA_VERSION
        """
        conn = self._conn()
        conn.executescript(_SCHEMA)
        with self._write() as conn:
            for table, column, statement in MIGRATIONS:
                columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
                if column not in columns:
                    conn.execute(statement)
            conn.execute("CREATE INDEX IF NOT EXISTS items_by_scenario ON items (scenario_id)")
            row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if row is None:
                conn.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
                conn.execute("INSERT OR IGNORE INTO meta VALUES ('revision', '0')")
            elif row["value"] != str(SCHEMA_VERSION):
                raise ValueError(f"{self.path} has library schema version {row['value']}, this "
                                 f"code reads version {SCHEMA_VERSION}")

    def revision(self) -> int:
        """
        @return a number that grows whenever a lesson is added, deleted or re-chunked (search
                caches key on it)
        """
        row = self._conn().execute("SELECT value FROM meta WHERE key = 'revision'").fetchone()
        return int(row["value"]) if row else 0

    @staticmethod
    def _bump_revision(conn: sqlite3.Connection) -> None:
        """
        @param conn a connection inside a write transaction
        """
        conn.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'revision'")

    # --- lessons ----------------------------------------------------------------------------

    def add_lesson(self, text: str, *, title: str | None = None, lang: str | None = None,
                   source: str | None = None, lesson_id: str | None = None,
                   max_tokens: int | None = None, min_tokens: int | None = None
                   ) -> tuple[Lesson, bool]:
        """
        Adds a lesson and its chunks, or finds it if the same text is already stored.

        @param text the lesson text (normalized here; normalize is idempotent)
        @param title the title, or None for the first Markdown heading
        @param lang "th" or "en", or None to detect it
        @param source the file name it came from, or None
        @param lesson_id the id to use, or None for one made from source (or title) by slugify,
               with "-2", "-3", ... added while it is taken
        @param max_tokens chunk size (qgen.text.chunk_lesson), None for the pipeline's
        @param min_tokens smallest chunk a heading may close, None for the pipeline's
        @return the stored lesson, and true if it was added now (false: the text was there)
        @throws ValueError if the text is empty, lang is unknown, or lesson_id is invalid or
                taken by another lesson
        """
        text = normalize(text)
        if not text.strip():
            raise ValueError("the lesson text is empty")
        lang = lang or detect_language(text)
        if lang not in LANGUAGES:
            raise ValueError(f"lang must be 'th' or 'en', got {lang!r}")
        if lesson_id is not None:
            check_lesson_id(lesson_id)
        if title is None:
            from qgen.pipeline import first_heading

            title = first_heading(text)
        max_tokens, min_tokens = _pipeline_chunk_sizes(max_tokens, min_tokens)
        sha = text_sha256(text)
        existing = self._lesson_by_sha(sha)
        if existing is not None:
            return existing, False
        provisional_id = lesson_id or slugify(Path(source).stem if source else (title or ""))
        # Chunking and tokenizing (pythainlp, up to seconds for a long Thai lesson) run before the
        # write lock is taken, so other threads' writes don't wait for them.
        chunks = chunk_lesson(text, provisional_id, lang, max_tokens=max_tokens,
                              min_tokens=min_tokens)
        chunk_words = [words(chunk.text, lang) for chunk in chunks]

        with self._write() as conn:
            row = conn.execute("SELECT id FROM lessons WHERE sha256 = ?", (sha,)).fetchone()
            if row is not None:
                found = row["id"]
            else:
                found = None
                final_id = provisional_id
                if lesson_id is not None:
                    if conn.execute("SELECT 1 FROM lessons WHERE id = ?", (lesson_id,)).fetchone():
                        raise ValueError(f"lesson id {lesson_id!r} is taken by another lesson")
                else:
                    suffix = 1
                    while conn.execute("SELECT 1 FROM lessons WHERE id = ?",
                                       (final_id,)).fetchone():
                        suffix += 1
                        tail = f"-{suffix}"
                        final_id = provisional_id[:MAX_LESSON_ID_LENGTH - len(tail)] + tail
                conn.execute(
                    "INSERT INTO lessons (id, title, lang, source, sha256, text, chunk_max_tokens,"
                    " chunk_min_tokens, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (final_id, title, lang, source, sha, text, max_tokens, min_tokens, _now()),
                )
                self._insert_chunks(conn, [replace(c, lesson_id=final_id) for c in chunks],
                                    chunk_words)
                self._bump_revision(conn)
        if found is not None:
            return self.get_lesson(found), False
        return self.get_lesson(final_id), True

    @staticmethod
    def _insert_chunks(conn: sqlite3.Connection, chunks: Sequence[Chunk],
                       chunk_words: Sequence[Sequence[str]]) -> None:
        """
        @param conn a connection inside a write transaction
        @param chunks a lesson's chunks
        @param chunk_words each chunk's qgen.text.words tokens (BM25), aligned with chunks
        """
        conn.executemany(
            "INSERT INTO chunks (lesson_id, chunk_index, start_char, end_char, heading, n_tokens,"
            " text, words) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(c.lesson_id, c.index, c.start, c.end, c.heading, c.n_tokens, c.text, _json(list(w)))
             for c, w in zip(chunks, chunk_words, strict=True)],
        )

    def _lesson_by_sha(self, sha: str) -> Lesson | None:
        """
        @param sha a text's SHA-256
        @return the lesson with that text, or None
        """
        row = self._conn().execute("SELECT id FROM lessons WHERE sha256 = ?", (sha,)).fetchone()
        return None if row is None else self.get_lesson(row["id"])

    def get_lesson(self, lesson_id: str) -> Lesson | None:
        """
        @param lesson_id a lesson id
        @return the lesson with its text, or None if there is none
        """
        row = self._conn().execute(
            "SELECT l.*, length(l.text) AS chars, "
            "(SELECT count(*) FROM chunks c WHERE c.lesson_id = l.id) AS n_chunks "
            "FROM lessons l WHERE l.id = ?", (lesson_id,)).fetchone()
        if row is None:
            return None
        return Lesson(**self._lesson_fields(row), text=row["text"])

    def find_lesson(self, text: str) -> Lesson | None:
        """
        @param text a lesson text (normalized here)
        @return the stored lesson with the same normalized text, or None
        """
        return self._lesson_by_sha(text_sha256(normalize(text)))

    def list_lessons(self) -> list[LessonInfo]:
        """
        @return every lesson without its text, oldest first
        """
        rows = self._conn().execute(
            "SELECT l.id, l.title, l.lang, l.source, l.sha256, length(l.text) AS chars, "
            "l.chunk_max_tokens, l.chunk_min_tokens, l.created_at, "
            "(SELECT count(*) FROM chunks c WHERE c.lesson_id = l.id) AS n_chunks "
            "FROM lessons l ORDER BY l.created_at, l.id").fetchall()
        return [LessonInfo(**self._lesson_fields(row)) for row in rows]

    @staticmethod
    def _lesson_fields(row: sqlite3.Row) -> dict[str, Any]:
        """
        @param row a lessons row with chars and n_chunks
        @return the LessonInfo fields
        """
        return {name: row[name] for name in (
            "id", "title", "lang", "source", "sha256", "chars", "n_chunks", "chunk_max_tokens",
            "chunk_min_tokens", "created_at")}

    def delete_lesson(self, lesson_id: str) -> bool:
        """
        Deletes a lesson and its chunks. Its items stay, without the lesson and chunk link.
        The caller removes its vectors (qgen.retrieve.Retriever.delete_lesson does both).

        @param lesson_id the lesson
        @return true if there was such a lesson
        """
        with self._write() as conn:
            deleted = conn.execute("DELETE FROM lessons WHERE id = ?", (lesson_id,)).rowcount
            if deleted:
                self._bump_revision(conn)
        return bool(deleted)

    def set_extraction(self, lesson_id: str, info: Mapping[str, Any]) -> None:
        """
        Stores how a lesson's file was read, replacing an earlier record: the CLI's and the app's
        qgen.extract.ExtractedDocument.summary() plus "format", "source" and "seconds".

        @param lesson_id the lesson
        @param info the record (JSON-ready)
        @throws ValueError if the lesson is unknown
        @throws TypeError if info is not JSON-ready
        """
        data = _json(dict(info))
        with self._write() as conn:
            if not conn.execute("SELECT 1 FROM lessons WHERE id = ?", (lesson_id,)).fetchone():
                raise ValueError(f"unknown lesson id: {lesson_id}")
            conn.execute("INSERT OR REPLACE INTO lesson_extraction (lesson_id, data, created_at) "
                         "VALUES (?, ?, ?)", (lesson_id, data, _now()))

    def extraction(self, lesson_id: str) -> dict[str, Any] | None:
        """
        @param lesson_id a lesson
        @return how its file was read (set_extraction), or None: no record (a lesson from text,
                or one added before records were kept)
        """
        row = self._conn().execute("SELECT data FROM lesson_extraction WHERE lesson_id = ?",
                                   (lesson_id,)).fetchone()
        return None if row is None else json.loads(row["data"])

    def chunks(self, lesson_id: str) -> list[Chunk]:
        """
        @param lesson_id a lesson
        @return its chunks in order (empty for an unknown lesson)
        """
        rows = self._conn().execute(
            "SELECT lesson_id, chunk_index, start_char, end_char, text, heading, n_tokens "
            "FROM chunks WHERE lesson_id = ? ORDER BY chunk_index", (lesson_id,)).fetchall()
        return [Chunk(row["lesson_id"], row["chunk_index"], row["start_char"], row["end_char"],
                      row["text"], row["heading"], row["n_tokens"]) for row in rows]

    def chunk_words(self, lesson_id: str) -> list[list[str]]:
        """
        @param lesson_id a lesson
        @return each chunk's qgen.text.words tokens, aligned with chunks(lesson_id)
        """
        rows = self._conn().execute(
            "SELECT words FROM chunks WHERE lesson_id = ? ORDER BY chunk_index",
            (lesson_id,)).fetchall()
        return [json.loads(row["words"]) for row in rows]

    def chunk_id(self, lesson_id: str, chunk_index: int) -> int | None:
        """
        @param lesson_id a lesson
        @param chunk_index a chunk position in it
        @return the chunks row id, or None if there is no such chunk
        """
        row = self._conn().execute(
            "SELECT id FROM chunks WHERE lesson_id = ? AND chunk_index = ?",
            (lesson_id, chunk_index)).fetchone()
        return None if row is None else row["id"]

    def get_chunk(self, chunk_id: int) -> Chunk | None:
        """
        @param chunk_id a chunks row id (StoredItem.chunk_id)
        @return the chunk, or None
        """
        row = self._conn().execute(
            "SELECT lesson_id, chunk_index, start_char, end_char, text, heading, n_tokens "
            "FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if row is None:
            return None
        return Chunk(row["lesson_id"], row["chunk_index"], row["start_char"], row["end_char"],
                     row["text"], row["heading"], row["n_tokens"])

    def ensure_chunking(self, lesson_id: str, *, max_tokens: int | None = None,
                        min_tokens: int | None = None) -> bool:
        """
        Re-chunks a lesson if it was chunked with other sizes than the given (or pipeline) ones.

        Items keep their text but lose their link to the replaced chunks.

        @param lesson_id the lesson
        @param max_tokens chunk size, None for qgen.pipeline.CHUNK_MAX_TOKENS
        @param min_tokens smallest chunk a heading may close, None for the pipeline's
        @return true if the lesson was re-chunked
        @throws ValueError if the lesson does not exist
        """
        max_tokens, min_tokens = _pipeline_chunk_sizes(max_tokens, min_tokens)
        lesson = self.get_lesson(lesson_id)
        if lesson is None:
            raise ValueError(f"unknown lesson id: {lesson_id}")
        if (lesson.chunk_max_tokens, lesson.chunk_min_tokens) == (max_tokens, min_tokens):
            return False
        chunks = chunk_lesson(lesson.text, lesson_id, lesson.lang, max_tokens=max_tokens,
                              min_tokens=min_tokens)
        chunk_words = [words(chunk.text, lesson.lang) for chunk in chunks]
        with self._write() as conn:
            conn.execute("DELETE FROM chunks WHERE lesson_id = ?", (lesson_id,))
            self._insert_chunks(conn, chunks, chunk_words)
            conn.execute("UPDATE lessons SET chunk_max_tokens = ?, chunk_min_tokens = ? "
                         "WHERE id = ?", (max_tokens, min_tokens, lesson_id))
            self._bump_revision(conn)
        return True

    # --- jobs -------------------------------------------------------------------------------

    def create_job(self, kind: str, request: Mapping[str, Any]) -> int:
        """
        Queues a job.

        @param kind "topic" or "lesson"
        @param request what the job asks for, JSON-ready (TopicRequest.to_dict, JobRequest.to_dict)
        @return the new job's id
        @throws ValueError if kind is unknown
        @throws TypeError if request is not JSON-ready
        """
        if kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind {kind!r} (expected one of {JOB_KINDS})")
        payload = _json(dict(request))
        now = _now()
        with self._write() as conn:
            cursor = conn.execute(
                "INSERT INTO jobs (kind, request, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)", (kind, payload, QUEUED, now, now))
        return cursor.lastrowid

    def claim_job(self, job_id: int | None = None) -> Job | None:
        """
        Moves a queued job to running, for exactly one caller even across threads and processes.

        @param job_id the job to claim, or None for the oldest queued job
        @return the claimed job, or None if it (or any job) is not queued
        """
        now = _now()
        with self._write() as conn:
            if job_id is None:
                row = conn.execute("SELECT id FROM jobs WHERE status = ? ORDER BY id LIMIT 1",
                                   (QUEUED,)).fetchone()
            else:
                row = conn.execute("SELECT id FROM jobs WHERE id = ? AND status = ?",
                                   (job_id, QUEUED)).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE jobs SET status = ?, started_at = ?, updated_at = ?, "
                         "message = 'started' WHERE id = ?", (RUNNING, now, now, row["id"]))
        return self.get_job(row["id"])

    def update_progress(self, job_id: int, fraction: float, message: str) -> None:
        """
        Records how far a running job is.

        @param job_id the job
        @param fraction how much is done, clamped to [0, 1]
        @param message what it is doing
        @throws ValueError if the job is not running
        """
        fraction = min(1.0, max(0.0, float(fraction)))
        with self._write() as conn:
            changed = conn.execute(
                "UPDATE jobs SET progress = ?, message = ?, updated_at = ? "
                "WHERE id = ? AND status = ?", (fraction, message, _now(), job_id, RUNNING)).rowcount
        if not changed:
            raise ValueError(f"job {job_id} is not running")

    def finish_job(self, job_id: int, result: Mapping[str, Any]) -> None:
        """
        Marks a running job done and stores its result.

        @param job_id the job
        @param result the result, JSON-ready (e.g. TopicResult.to_dict())
        @throws ValueError if the job is not running
        """
        payload = _json(dict(result))
        now = _now()
        with self._write() as conn:
            changed = conn.execute(
                "UPDATE jobs SET status = ?, progress = 1, message = 'done', result = ?, "
                "finished_at = ?, updated_at = ? WHERE id = ? AND status = ?",
                (DONE, payload, now, now, job_id, RUNNING)).rowcount
        if not changed:
            raise ValueError(f"job {job_id} is not running")

    def fail_job(self, job_id: int, error: str) -> None:
        """
        Marks a queued or running job failed.

        @param job_id the job
        @param error what went wrong
        @throws ValueError if the job is already done or failed, or doesn't exist
        """
        now = _now()
        with self._write() as conn:
            changed = conn.execute(
                "UPDATE jobs SET status = ?, error = ?, message = 'failed', finished_at = ?, "
                "updated_at = ? WHERE id = ? AND status IN (?, ?)",
                (FAILED, error, now, now, job_id, QUEUED, RUNNING)).rowcount
        if not changed:
            raise ValueError(f"job {job_id} is not queued or running")

    def get_job(self, job_id: int) -> Job | None:
        """
        @param job_id a job id
        @return the job with its request and result, or None
        """
        row = self._conn().execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return None if row is None else self._job(row, with_result=True)

    def list_jobs(self, *, status: str | None = None, limit: int = 100) -> list[Job]:
        """
        @param status only jobs with this status, or None for all
        @param limit at most this many
        @return jobs, newest first, without their result (Job.result is None; use get_job)
        @throws ValueError if status is unknown
        """
        if status is not None and status not in JOB_STATUSES:
            raise ValueError(f"unknown job status {status!r}")
        columns = ("id, kind, request, status, progress, message, created_at, started_at, "
                   "finished_at, updated_at, error")
        if status is None:
            rows = self._conn().execute(f"SELECT {columns} FROM jobs ORDER BY id DESC LIMIT ?",
                                        (limit,)).fetchall()
        else:
            rows = self._conn().execute(
                f"SELECT {columns} FROM jobs WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status, limit)).fetchall()
        return [self._job(row, with_result=False) for row in rows]

    @staticmethod
    def _job(row: sqlite3.Row, *, with_result: bool) -> Job:
        """
        @param row a jobs row
        @param with_result whether the row has the result column
        @return the Job
        """
        result = json.loads(row["result"]) if with_result and row["result"] else None
        return Job(id=row["id"], kind=row["kind"], request=json.loads(row["request"]),
                   status=row["status"], progress=row["progress"], message=row["message"],
                   created_at=row["created_at"], started_at=row["started_at"],
                   finished_at=row["finished_at"], updated_at=row["updated_at"],
                   error=row["error"], result=result)

    # --- items ------------------------------------------------------------------------------

    def add_items(self, job_id: int, items: Sequence[NewItem]) -> list[int]:
        """
        Stores items for a job, after the ones it already has.

        @param job_id the job
        @param items the items, in set order
        @return their ids, in order
        @throws ValueError if the job doesn't exist
        """
        now = _now()
        ids = []
        with self._write() as conn:
            if conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone() is None:
                raise ValueError(f"unknown job id: {job_id}")
            start = conn.execute("SELECT coalesce(max(position) + 1, 0) AS next FROM items "
                                 "WHERE job_id = ?", (job_id,)).fetchone()["next"]
            for offset, new in enumerate(items):
                chunk_row = None
                if new.lesson_id is not None and new.chunk_index is not None:
                    chunk_row = conn.execute(
                        "SELECT id FROM chunks WHERE lesson_id = ? AND chunk_index = ?",
                        (new.lesson_id, new.chunk_index)).fetchone()
                lesson_known = new.lesson_id is not None and conn.execute(
                    "SELECT 1 FROM lessons WHERE id = ?", (new.lesson_id,)).fetchone() is not None
                item_json = _json(new.item.model_dump(mode="json"))
                if new.scenario_id is not None and conn.execute(
                        "SELECT 1 FROM scenarios WHERE id = ? AND job_id = ?",
                        (new.scenario_id, job_id)).fetchone() is None:
                    raise ValueError(f"scenario {new.scenario_id} is not a scenario of job {job_id}")
                cursor = conn.execute(
                    "INSERT INTO items (job_id, position, lesson_id, chunk_id, item, original, "
                    "checks, passed, evidence_start, evidence_end, created_at, updated_at, "
                    "scenario_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (job_id, start + offset, new.lesson_id if lesson_known else None,
                     None if chunk_row is None else chunk_row["id"], item_json, item_json,
                     _json(_check_dicts(new.checks)), int(bool(new.passed)),
                     new.evidence_start, new.evidence_end, now, now, new.scenario_id))
                ids.append(cursor.lastrowid)
        return ids

    # --- scenarios --------------------------------------------------------------------------

    def add_scenarios(self, job_id: int, scenarios: Sequence[NewScenario]) -> list[int]:
        """
        Stores a scenario set's scenarios for a job (store them before their questions).

        @param job_id the job
        @param scenarios the scenarios, in set order; Scenario.position is their place
        @return their row ids, in order (NewItem.scenario_id of their questions)
        @throws ValueError if the job doesn't exist, or a position is taken
        """
        now = _now()
        ids = []
        with self._write() as conn:
            if conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone() is None:
                raise ValueError(f"unknown job id: {job_id}")
            for new in scenarios:
                scenario = new.scenario
                lesson_known = new.lesson_id is not None and conn.execute(
                    "SELECT 1 FROM lessons WHERE id = ?", (new.lesson_id,)).fetchone() is not None
                spans = list(new.evidence_spans) or [None] * len(scenario.lesson_evidence)
                evidence = [{"text": quote, "start": span[0] if span else None,
                             "end": span[1] if span else None}
                            for quote, span in zip(scenario.lesson_evidence, spans, strict=True)]
                try:
                    cursor = conn.execute(
                        "INSERT INTO scenarios (job_id, lesson_id, position, title, text, source, "
                        "concepts, lesson_evidence, chunk_indexes, checks, status, original, "
                        "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (job_id, new.lesson_id if lesson_known else None, scenario.position,
                         scenario.title, scenario.text, scenario.source.value,
                         _json(scenario.concepts), _json(evidence), _json(scenario.chunk_indexes),
                         _json(_check_dicts(new.checks)), scenario.status.value,
                         _json(scenario.model_dump(mode="json")), now, now))
                except sqlite3.IntegrityError as e:
                    raise ValueError(f"job {job_id} already has a scenario at position "
                                     f"{scenario.position}") from e
                ids.append(cursor.lastrowid)
        return ids

    def scenarios(self, job_id: int, *, include_deleted: bool = False) -> list[StoredScenario]:
        """
        @param job_id a job
        @param include_deleted also return scenarios marked deleted
        @return the job's scenarios in set order (none for a standalone set)
        """
        query = ("SELECT * FROM scenarios WHERE job_id = ?" + ("" if include_deleted else
                                                              " AND deleted = 0") + " ORDER BY position")
        return [_stored_scenario(row) for row in self._conn().execute(query, (job_id,)).fetchall()]

    def get_scenario(self, scenario_id: int) -> StoredScenario | None:
        """
        @param scenario_id a scenario row id
        @return the scenario, deleted or not, or None
        """
        row = self._conn().execute("SELECT * FROM scenarios WHERE id = ?", (scenario_id,)).fetchone()
        return None if row is None else _stored_scenario(row)

    def edit_scenario(self, scenario_id: int, *, title: str | None = None, text: str | None = None,
                      checks: Sequence[Any] | None = None, status: str | None = None
                      ) -> StoredScenario:
        """
        Changes what a scenario shows, keeping the generated original (its questions are then
        checked again by the caller, docs/design/scenario-sets.md "Edit the scenario").

        @param scenario_id the scenario
        @param title the new title, or None to keep it
        @param text the new text, or None to keep it
        @param checks new check results, or None to keep the old ones
        @param status "ok" or "needs_review", or None to keep it
        @return the updated scenario
        @throws ValueError if the scenario doesn't exist, a field is blank or the status is unknown
        """
        if status is not None and status not in SCENARIO_STATUSES:
            raise ValueError(f"unknown scenario status {status!r} (expected one of {SCENARIO_STATUSES})")
        for name, value in (("title", title), ("text", text)):
            if value is not None and not value.strip():
                raise ValueError(f"the scenario {name} must not be blank")
        with self._write() as conn:
            row = conn.execute("SELECT * FROM scenarios WHERE id = ?", (scenario_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown scenario id: {scenario_id}")
            new_title = row["title"] if title is None else title.strip()
            new_text = row["text"] if text is None else text.strip()
            original = json.loads(row["original"])
            edited = new_title != original["title"] or new_text != original["text"]
            conn.execute(
                "UPDATE scenarios SET title = ?, text = ?, checks = ?, status = ?, edited = ?, "
                "updated_at = ? WHERE id = ?",
                (new_title, new_text, row["checks"] if checks is None else _json(_check_dicts(checks)),
                 row["status"] if status is None else status, int(edited), _now(), scenario_id))
        return self.get_scenario(scenario_id)

    def replace_scenario(self, scenario_id: int, scenario: Scenario, checks: Sequence[Any]
                         ) -> StoredScenario:
        """
        Stores a regenerated scenario in a scenario's place: it becomes both what is shown and the
        original, and the scenario counts as not edited. Its id, position and source stay.

        @param scenario_id the scenario
        @param scenario the new scenario (its title, text, concepts, lesson_evidence, chunk_indexes
               and status are stored)
        @param checks its check results
        @return the updated scenario
        @throws ValueError if the scenario doesn't exist
        """
        with self._write() as conn:
            row = conn.execute("SELECT * FROM scenarios WHERE id = ?", (scenario_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown scenario id: {scenario_id}")
            kept = Scenario.model_validate_json(row["original"])
            new = scenario.model_copy(update={"id": kept.id, "position": kept.position,
                                              "source": kept.source})
            evidence = [{"text": quote, "start": None, "end": None} for quote in new.lesson_evidence]
            conn.execute(
                "UPDATE scenarios SET title = ?, text = ?, concepts = ?, lesson_evidence = ?, "
                "chunk_indexes = ?, checks = ?, status = ?, original = ?, edited = 0, "
                "updated_at = ? WHERE id = ?",
                (new.title, new.text, _json(new.concepts), _json(evidence),
                 _json(new.chunk_indexes), _json(_check_dicts(checks)), new.status.value,
                 _json(new.model_dump(mode="json")), _now(), scenario_id))
        return self.get_scenario(scenario_id)

    def delete_scenario(self, scenario_id: int, deleted: bool = True) -> None:
        """
        Marks a scenario and its questions deleted (or, with deleted=False, restores them).

        @param scenario_id the scenario
        @param deleted the new flag
        @throws ValueError if the scenario doesn't exist
        """
        now = _now()
        with self._write() as conn:
            changed = conn.execute("UPDATE scenarios SET deleted = ?, updated_at = ? WHERE id = ?",
                                   (int(deleted), now, scenario_id)).rowcount
            if not changed:
                raise ValueError(f"unknown scenario id: {scenario_id}")
            conn.execute("UPDATE items SET deleted = ?, updated_at = ? WHERE scenario_id = ?",
                         (int(deleted), now, scenario_id))

    def items(self, job_id: int, *, include_deleted: bool = False) -> list[StoredItem]:
        """
        @param job_id a job
        @param include_deleted also return items marked deleted
        @return the job's items in set order
        """
        query = (f"{_ITEM_SELECT} WHERE i.job_id = ?" + ("" if include_deleted else
                                                        " AND i.deleted = 0") + " ORDER BY i.position")
        return [_stored_item(row) for row in self._conn().execute(query, (job_id,)).fetchall()]

    def get_item(self, item_id: int) -> StoredItem | None:
        """
        @param item_id an item id
        @return the item, deleted or not, or None
        """
        row = self._conn().execute(f"{_ITEM_SELECT} WHERE i.id = ?", (item_id,)).fetchone()
        return None if row is None else _stored_item(row)

    def edit_item(self, item_id: int, item: MCQItem | Mapping[str, Any], *,
                  checks: Sequence[Any] | None = None, passed: bool | None = None) -> StoredItem:
        """
        Replaces what an item shows, keeping the generated original.

        The stored checks describe the original until new ones are passed here.

        @param item_id the item
        @param item the edited question (an MCQItem or its JSON fields)
        @param checks new check results for the edited question, or None to keep the old ones
        @param passed whether the edited question passes, or None to keep the old flag
        @return the updated item
        @throws ValueError if the item doesn't exist
        @throws pydantic.ValidationError if item is not a valid MCQItem
        """
        mcq = item if isinstance(item, MCQItem) else MCQItem.model_validate(item)
        with self._write() as conn:
            row = conn.execute("SELECT original, checks, passed FROM items WHERE id = ?",
                               (item_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown item id: {item_id}")
            item_json = _json(mcq.model_dump(mode="json"))
            edited = json.loads(item_json) != json.loads(row["original"])
            conn.execute(
                "UPDATE items SET item = ?, edited = ?, checks = ?, passed = ?, updated_at = ? "
                "WHERE id = ?",
                (item_json, int(edited),
                 row["checks"] if checks is None else _json(_check_dicts(checks)),
                 row["passed"] if passed is None else int(bool(passed)), _now(), item_id))
        return self.get_item(item_id)

    def replace_item(self, item_id: int, item: MCQItem, checks: Sequence[Any], passed: bool, *,
                     evidence_start: int | None = None, evidence_end: int | None = None
                     ) -> StoredItem:
        """
        Stores a regenerated question in an item's place: it becomes both what is shown and the
        original, and the item counts as not edited.

        @param item_id the item
        @param item the new question
        @param checks its check results
        @param passed whether it passed every reject check
        @param evidence_start start of its located evidence in the lesson text, or None
        @param evidence_end end of its located evidence, or None
        @return the updated item
        @throws ValueError if the item doesn't exist
        """
        item_json = _json(item.model_dump(mode="json"))
        with self._write() as conn:
            changed = conn.execute(
                "UPDATE items SET item = ?, original = ?, checks = ?, passed = ?, edited = 0, "
                "evidence_start = ?, evidence_end = ?, updated_at = ? WHERE id = ?",
                (item_json, item_json, _json(_check_dicts(checks)), int(bool(passed)),
                 evidence_start, evidence_end, _now(), item_id)).rowcount
        if not changed:
            raise ValueError(f"unknown item id: {item_id}")
        return self.get_item(item_id)

    def delete_item(self, item_id: int) -> None:
        """
        Marks an item deleted (items() leaves it out; get_item still returns it).

        @param item_id the item
        @throws ValueError if the item doesn't exist
        """
        self._set_deleted(item_id, True)

    def restore_item(self, item_id: int) -> None:
        """
        Undoes delete_item.

        @param item_id the item
        @throws ValueError if the item doesn't exist
        """
        self._set_deleted(item_id, False)

    def _set_deleted(self, item_id: int, deleted: bool) -> None:
        """
        @param item_id the item
        @param deleted the new flag
        @throws ValueError if the item doesn't exist
        """
        with self._write() as conn:
            changed = conn.execute("UPDATE items SET deleted = ?, updated_at = ? WHERE id = ?",
                                   (int(deleted), _now(), item_id)).rowcount
        if not changed:
            raise ValueError(f"unknown item id: {item_id}")

    def keep_item(self, item_id: int) -> StoredItem:
        """
        Keeps a failing question anyway: it counts as passed (exports and practice take it) and
        gets a KEPT note check naming the reject checks it failed. The failed checks stay. A new
        version (regenerated, or an edit once re-checked) writes new checks, so the mark goes away
        by itself.

        @param item_id the item
        @return the updated item
        @throws ValueError if the item doesn't exist, is deleted, already passes or is kept
        """
        with self._write() as conn:
            row = conn.execute("SELECT checks, passed, deleted FROM items WHERE id = ?",
                               (item_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown item id: {item_id}")
            checks = json.loads(row["checks"])
            if row["deleted"]:
                raise ValueError("Restore the question before keeping it.")
            if any(check["name"] == KEPT for check in checks):
                raise ValueError("This question is already kept.")
            if row["passed"]:
                raise ValueError("This question already passes every check.")
            failed = [check["name"] for check in checks
                      if not check["passed"] and check["severity"] == _REJECT]
            note = {"name": KEPT, "passed": True, "severity": "warn",
                    "detail": f"Kept by the teacher; it had failed: {', '.join(failed) or 'none'}",
                    "score": None}
            conn.execute("UPDATE items SET checks = ?, passed = 1, updated_at = ? WHERE id = ?",
                         (_json([*checks, note]), _now(), item_id))
        return self.get_item(item_id)

    def unkeep_item(self, item_id: int) -> StoredItem:
        """
        Undoes keep_item: the KEPT note goes and passed is worked out again from the reject
        checks.

        @param item_id the item
        @return the updated item
        @throws ValueError if the item doesn't exist or is not kept
        """
        with self._write() as conn:
            row = conn.execute("SELECT checks FROM items WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown item id: {item_id}")
            checks = json.loads(row["checks"])
            rest = [check for check in checks if check["name"] != KEPT]
            if len(rest) == len(checks):
                raise ValueError("This question is not kept.")
            passed = all(check["passed"] for check in rest if check["severity"] == _REJECT)
            conn.execute("UPDATE items SET checks = ?, passed = ?, updated_at = ? WHERE id = ?",
                         (_json(rest), int(passed), _now(), item_id))
        return self.get_item(item_id)

    # --- item history -----------------------------------------------------------------------

    def add_item_history(self, item_id: int, kind: str, data: Mapping[str, Any]) -> int:
        """
        Records a regeneration or a re-check of an item.

        @param item_id the item
        @param kind "regenerate" or "recheck"
        @param data what ran, JSON-ready (qgen.regenerate.ItemRun.to_dict())
        @return the new entry's id
        @throws ValueError if kind is unknown or the item doesn't exist
        @throws TypeError if data is not JSON-ready
        """
        if kind not in HISTORY_KINDS:
            raise ValueError(f"unknown history kind {kind!r} (expected one of {HISTORY_KINDS})")
        payload = _json(dict(data))
        with self._write() as conn:
            row = conn.execute("SELECT job_id FROM items WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown item id: {item_id}")
            cursor = conn.execute(
                "INSERT INTO item_history (item_id, job_id, kind, data, created_at) "
                "VALUES (?, ?, ?, ?, ?)", (item_id, row["job_id"], kind, payload, _now()))
        return cursor.lastrowid

    def item_history(self, *, job_id: int | None = None,
                     item_id: int | None = None) -> list[ItemHistory]:
        """
        @param job_id only the entries of this job's items, or None
        @param item_id only this item's entries, or None
        @return the matching entries, oldest first (every entry when both are None)
        """
        clauses, values = [], []
        if job_id is not None:
            clauses.append("job_id = ?")
            values.append(job_id)
        if item_id is not None:
            clauses.append("item_id = ?")
            values.append(item_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn().execute(f"SELECT * FROM item_history{where} ORDER BY id",
                                    values).fetchall()
        return [ItemHistory(id=row["id"], item_id=row["item_id"], job_id=row["job_id"],
                            kind=row["kind"], data=json.loads(row["data"]),
                            created_at=row["created_at"]) for row in rows]


_ITEM_SELECT = (
    "SELECT i.*, c.chunk_index AS chunk_index FROM items i LEFT JOIN chunks c ON c.id = i.chunk_id"
)


def _stored_item(row: sqlite3.Row) -> StoredItem:
    """
    @param row an items row joined with its chunk's chunk_index
    @return the StoredItem
    """
    return StoredItem(
        id=row["id"], job_id=row["job_id"], position=row["position"], lesson_id=row["lesson_id"],
        chunk_id=row["chunk_id"], chunk_index=row["chunk_index"],
        item=MCQItem.model_validate_json(row["item"]),
        original=MCQItem.model_validate_json(row["original"]),
        checks=json.loads(row["checks"]), passed=bool(row["passed"]), edited=bool(row["edited"]),
        deleted=bool(row["deleted"]), evidence_start=row["evidence_start"],
        evidence_end=row["evidence_end"], created_at=row["created_at"],
        updated_at=row["updated_at"], scenario_id=row["scenario_id"])


def _stored_scenario(row: sqlite3.Row) -> StoredScenario:
    """
    @param row a scenarios row
    @return the StoredScenario: the shown scenario from the row's columns, the original from its
            JSON
    """
    original = Scenario.model_validate_json(row["original"])
    evidence = json.loads(row["lesson_evidence"])
    shown = Scenario.model_validate({**original.model_dump(), "title": row["title"],
                                     "text": row["text"], "status": row["status"]})
    return StoredScenario(
        id=row["id"], job_id=row["job_id"], lesson_id=row["lesson_id"], position=row["position"],
        scenario=shown, original=original,
        evidence_spans=[None if e["start"] is None else (e["start"], e["end"]) for e in evidence],
        checks=json.loads(row["checks"]), edited=bool(row["edited"]), deleted=bool(row["deleted"]),
        created_at=row["created_at"], updated_at=row["updated_at"])


def _check_dicts(checks: Sequence[Any]) -> list[dict[str, Any]]:
    """
    @param checks CheckResult objects (dataclasses) or dicts
    @return them as dicts
    """
    return [asdict(check) if is_dataclass(check) else dict(check) for check in checks]
