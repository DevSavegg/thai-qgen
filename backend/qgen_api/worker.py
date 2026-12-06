"""
The app's background worker: one thread that runs everything that calls a model, one thing at a
time, for every space (the owner's root library and each tester's own, qgen_api.spaces).

Work, per space, in this order:

1. tasks the pages queue (Worker.submit, Worker.submit_extract): "extract" reads an uploaded PDF
   whose pages need OCR (qgen.extract with a local vision model), adds the lesson with its page
   record and queues its index task, reporting pages done / total as it goes; "index" embeds a
   lesson's chunks into the space's vector index; "regenerate" and "recheck" run qgen.regenerate
   on one item;
2. the space's queued library jobs, oldest first, through qgen.rag.run_library_job, which claims
   the job, writes its progress to the job row and stores its items and result (or marks it
   failed).

Spaces take turns: each step serves the next space (in the order they were added) that has
work, so one tester's queue never holds up another's for more than one piece of work.

One thread, because the generator, the verifier and the embedder share one 8 GB GPU: two jobs at
once would make Ollama swap models back and forth (docs/design/decisions.md). Request threads
never call a model; they queue work, and the web app polls the job or the task.

A space is a key ("root", or a tester's user id) with its library and vector index. Every task
belongs to one space: lookups, listings and the duplicate check all stay inside it, so ids that
two spaces share (lesson ids, item and job ids) never meet. SpaceWorker is the worker as one
space sees it; the server hands each request only its own.

Tasks live in memory, so a restart forgets queued ones (finished ones have already written to the
library). Jobs live in each space's library, so a queued job survives a restart once its space is
added again; a job that was running when the app stopped is marked failed when its space is
added (add_space) or at startup (recover_interrupted), because nothing would ever finish it.
That assumes no other process runs jobs on the same library at the time.

Tuning knobs: IDLE_POLL_S, STOP_WAIT_S, TASK_HISTORY.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from qgen.embed import EMBED_ALIASES, Embedder
from qgen.library import DONE, FAILED, QUEUED, RUNNING, Library
from qgen.loading import load_lesson_bytes
from qgen.pipeline import DEFAULT_OLLAMA_URL
from qgen.rag import run_library_job
from qgen.regenerate import recheck_item, regenerate_item
from qgen.scenario_edits import SCENARIO_RECHECK, SCENARIO_REGENERATE, recheck_scenario, regenerate_scenario
from qgen.retrieve import VectorIndex

from qgen_api.presets import EMBEDDER

log = logging.getLogger("qgen_api.worker")

IDLE_POLL_S = 1.0
"""
Seconds an idle worker waits before looking for queued jobs again. New work wakes it at once;
this only matters for jobs queued by another process.
"""

STOP_WAIT_S = 5.0
"""
Seconds shutdown waits for the current job or task. A model call can take minutes, so after this
the app exits anyway; the interrupted job is marked failed at the next start.
"""

TASK_HISTORY = 200
"""Finished tasks kept for the web app to poll; older ones are forgotten (the oldest first)."""

EXTRACT, INDEX, REGENERATE, RECHECK = "extract", "index", "regenerate", "recheck"
TASK_KINDS = (EXTRACT, INDEX, REGENERATE, RECHECK, SCENARIO_REGENERATE, SCENARIO_RECHECK)
"""What a task does: read an uploaded PDF with OCR, index a lesson, regenerate an item, re-check
an edited item."""

INTERRUPTED = ("Interrupted: the app stopped while this job was running. Start a new job with the "
               "same settings.")
"""The error a job left running by a stopped app gets."""

JOB_SCAN_LIMIT = 10_000
"""How many queued jobs the worker looks through for the oldest one."""

ROOT = "root"
"""The owner's space: the library in --library-dir itself."""

REROLL_MAX_TRIES = 20
"""The safety cap of a reroll: it stops writing new versions of a question after this many."""

CANCELLED = "cancelled"
"""The status of a reroll try that Stop took off the queue, or that was no longer needed when its
turn came (the question passed, was kept, edited or deleted meanwhile). Not active, not failed."""

ELSEWHERE = "elsewhere"
"""What busy_with says to a space while the worker does another space's work."""


@dataclass
class Clients:
    """
    Ready model clients for one job or task. None means "build it from the request", which is
    what qgen.pipeline.run_job and qgen.regenerate do with the request's model names.

    @param generator the generator client, or None
    @param verifier the verifier client, or None
    @param embedder the embedder, or None
    @param ocr the OCR client (qgen.ocr.OcrClient), or None
    """

    generator: Any = None
    verifier: Any = None
    embedder: Any = None
    ocr: Any = None


ClientFactory = Callable[[Mapping[str, Any]], Clients]
"""clients(settings) -> Clients for a job or task with those settings (a job's request JSON; an
index task passes {"embedder": name}, an extract task {"ocr_model": name}). Tests pass fakes; the
app passes build_from_request."""


def build_from_request(settings: Mapping[str, Any]) -> Clients:
    """
    @param settings a job's request JSON, an index task's {"embedder": name} or an extract
           task's {"ocr_model": name}
    @return no ready clients: every job and task builds its own from its settings
    """
    return Clients()


@dataclass(frozen=True)
class Upload:
    """
    An uploaded file waiting for an extract task.

    @param data the file's bytes
    @param filename its name
    @param ocr the qgen.extract.OCR_MODES value to read it with
    @param ocr_model the OCR model, or None for qgen.ocr.DEFAULT_OCR_MODEL
    """

    data: bytes
    filename: str
    ocr: str = "auto"
    ocr_model: str | None = None


def _now() -> str:
    """
    @return the current UTC time, ISO 8601 with milliseconds (as the library writes it)
    """
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class Task:
    """
    One piece of queued work that is not a library job.

    @param id the task id (counts up from 1 while the app runs, across every space)
    @param kind "extract", "index", "regenerate" or "recheck"
    @param target the file name (extract), the lesson id (index) or the item id (regenerate,
           recheck)
    @param job_id the item's job, or None for an extract or index task
    @param status "queued", "running", "done" or "failed"
    @param message what it is doing, or what it did
    @param error why it failed, or None
    @param result what it produced (JSON-ready), or None
    @param created_at when it was queued (ISO 8601, UTC)
    @param started_at when it started, or None
    @param finished_at when it ended, or None
    @param progress how much is done, 0 to 1, for tasks that report it (extract: OCR pages read
           over OCR pages to read), else None
    @param space the space it belongs to (ROOT or a tester's user id); not in to_dict()
    @param reroll true for a try of a reroll (Worker.start_reroll): it waits behind the space's
           other tasks and queued jobs, and Stop cancels it while it waits
    """

    id: int
    kind: str
    target: str | int
    job_id: int | None = None
    status: str = QUEUED
    message: str = "waiting for the worker"
    error: str | None = None
    result: dict[str, Any] | None = None
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    progress: float | None = None
    space: str = ROOT
    reroll: bool = False

    @property
    def active(self) -> bool:
        """
        @return true while it is queued or running
        """
        return self.status in (QUEUED, RUNNING)

    def to_dict(self) -> dict[str, Any]:
        """
        @return the task as JSON-ready values, with "active" (the space stays out: a page only
                ever sees its own); the target is always a string, an item or scenario id
                included
        """
        data = asdict(self)
        data.pop("space")
        return {**data, "target": str(self.target), "active": self.active}


@dataclass
class Reroll:
    """
    One "reroll until it passes" on a set's questions (Worker.start_reroll): each try is a normal
    regenerate task, and a try that comes back still failing queues the next one.

    @param job_id the set
    @param tries item id -> tries queued so far, for every target
    @param left the targets still being rerolled (not passed, not given up)
    @param active the targets with a try queued or running
    @param passed the targets that now pass (or were kept)
    @param stopped true once the teacher pressed Stop
    @param started_at when it started (ISO 8601, UTC)
    """

    job_id: int
    tries: dict[int, int] = field(default_factory=dict)
    left: set[int] = field(default_factory=set)
    active: set[int] = field(default_factory=set)
    passed: set[int] = field(default_factory=set)
    stopped: bool = False
    started_at: str = field(default_factory=_now)

    @property
    def running(self) -> bool:
        """
        @return true while a try is queued or running (after Stop, until the running one ends)
        """
        return bool(self.active)

    def to_dict(self) -> dict[str, Any]:
        """
        @return what the set page shows: running, stopped, try (the highest try among the
                questions still being rerolled, else among all), targets, failing (targets that
                don't pass yet), passed, cap (REROLL_MAX_TRIES), items (item id -> tries) and
                busy (the item ids with a try queued or running)
        """
        counts = [self.tries[i] for i in self.left] or list(self.tries.values()) or [0]
        return {"running": self.running, "stopped": self.stopped, "try": max(counts),
                "targets": len(self.tries), "failing": len(self.tries) - len(self.passed),
                "passed": len(self.passed), "cap": REROLL_MAX_TRIES,
                "items": {str(i): n for i, n in self.tries.items()},
                "busy": sorted(self.active), "started_at": self.started_at}


@dataclass
class _Space:
    """
    One space as the worker keeps it.

    @param key ROOT or a tester's user id
    @param library its lesson library
    @param index its vector index, or None
    @param queue its queued tasks, oldest first
    """

    key: str
    library: Library
    index: VectorIndex | None
    queue: deque[Task] = field(default_factory=deque)


class Worker:
    """
    The one thread that runs tasks and library jobs for every space (module docstring).

    @param library the owner's lesson library (the ROOT space)
    @param index its vector index (topic jobs and index tasks), or None
    @param clients builds the model clients for a job or task; default: build from the request
    @param embedder the embedding model index tasks use
    """

    def __init__(self, library: Library, *, index: VectorIndex | None = None,
                 clients: ClientFactory | None = None, embedder: str = EMBEDDER):
        self.clients = clients or build_from_request
        self.embedder = embedder
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._spaces: dict[str, _Space] = {ROOT: _Space(ROOT, library, index)}
        self._order: list[str] = [ROOT]
        self._turn = 0
        self._tasks: dict[int, Task] = {}
        self._uploads: dict[int, tuple[str, Upload]] = {}  # extract task id -> (sha256, file)
        self._next_id = 1
        self._thread: threading.Thread | None = None
        self._current_task: Task | None = None
        self._current_job: tuple[str, int] | None = None
        self._rerolls: dict[tuple[str, int], Reroll] = {}  # (space, job id) -> its last reroll

    @property
    def library(self) -> Library:
        """
        @return the owner's library (the ROOT space)
        """
        return self._spaces[ROOT].library

    @property
    def index(self) -> VectorIndex | None:
        """
        @return the owner's vector index, or None
        """
        return self._spaces[ROOT].index

    # --- spaces -----------------------------------------------------------------------------

    def add_space(self, key: str, library: Library, index: VectorIndex | None) -> list[int]:
        """
        Starts serving a space. Its jobs left running are marked failed first: this worker can't
        be running them, since it did not know the space.

        @param key the space's key (a tester's user id)
        @param library its library
        @param index its vector index, or None
        @return the ids of the jobs it marked failed
        @throws ValueError if the key is already served
        """
        with self._lock:
            if key in self._spaces:
                raise ValueError(f"space {key!r} is already served")
        failed = _fail_running(library)
        with self._lock:
            self._spaces[key] = _Space(key, library, index)
            self._order.append(key)
        self._wake.set()
        return failed

    def remove_space(self, key: str) -> None:
        """
        Stops serving a space (before its library closes); its queued tasks are dropped.

        @param key a space added with add_space (the ROOT space stays)
        """
        with self._lock:
            space = self._spaces.pop(key, None) if key != ROOT else None
            if space is None:
                return
            self._order.remove(key)
            self._turn = 0
            self._drop_rerolls(key)
            for task in space.queue:
                task.status, task.error, task.message = FAILED, "the app stopped", "failed"
                task.finished_at = _now()
                self._uploads.pop(task.id, None)

    def serves(self, key: str) -> bool:
        """
        @param key a space key
        @return true if the worker serves that space
        """
        with self._lock:
            return key in self._spaces

    def cancel(self, key: str, reason: str) -> int:
        """
        Marks a space's queued tasks failed (the owner turned the tester's account off). A task
        that is running finishes.

        @param key the space
        @param reason the error the tasks get
        @return how many were cancelled
        """
        with self._lock:
            space = self._spaces.get(key)
            if space is None:
                return 0
            cancelled = list(space.queue)
            space.queue.clear()
            self._drop_rerolls(key)
            for task in cancelled:
                task.status, task.error, task.message = FAILED, reason, "failed"
                task.finished_at = _now()
                self._uploads.pop(task.id, None)
        return len(cancelled)

    def view(self, key: str) -> SpaceWorker:
        """
        @param key a space
        @return the worker as that space sees it
        """
        return SpaceWorker(self, key)

    # --- control ----------------------------------------------------------------------------

    def start(self) -> None:
        """Starts the worker thread (a daemon, so a stuck model call never blocks exit)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="qgen-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = STOP_WAIT_S) -> bool:
        """
        Asks the thread to stop after its current work and waits for it.

        @param timeout seconds to wait
        @return true if the thread has ended (or never ran)
        """
        self._stop.set()
        self._wake.set()
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    @property
    def alive(self) -> bool:
        """
        @return true while the worker thread runs
        """
        return self._thread is not None and self._thread.is_alive()

    def wake(self) -> None:
        """Makes an idle worker look for work now (call after queueing a job)."""
        self._wake.set()

    def busy_with(self, space: str = ROOT) -> str | None:
        """
        @param space the space asking
        @return what the worker is doing now, e.g. "job 3" or "regenerate item 12", ELSEWHERE
                while it works for another space, or None when idle
        """
        with self._lock:
            if self._current_job is not None:
                key, job_id = self._current_job
                return f"job {job_id}" if key == space else ELSEWHERE
            task = self._current_task
            if task is not None:
                if task.space != space:
                    return ELSEWHERE
                what = {INDEX: "lesson", EXTRACT: "file"}.get(task.kind, "item")
                return f"{task.kind} {what} {task.target}"
        return None

    def recover_interrupted(self) -> list[tuple[str, int]]:
        """
        Marks failed every job the served libraries still have as running: at startup none can
        be running.

        @return (space, job id) for each job it marked failed
        """
        with self._lock:
            spaces = list(self._spaces.values())
        return [(space.key, job_id) for space in spaces for job_id in _fail_running(space.library)]

    # --- tasks ------------------------------------------------------------------------------

    def submit(self, kind: str, target: str | int, *, job_id: int | None = None,
               space: str = ROOT) -> Task:
        """
        Queues a task, or returns the same one if it is already waiting in that space.

        A queued task of the same kind and target is returned (it will see the latest state when
        it runs), and so is a running index or regenerate task (a second click means the same).
        A running re-check is not: it read the item before this edit, so the edit gets a new one.

        @param kind "index", "regenerate", "recheck", "scenario-regenerate" or "scenario-recheck"
        @param target the lesson id (index), the item id, or the scenario id (scenario-*)
        @param job_id the item's or scenario's job (all but index)
        @param space the space it belongs to
        @return the task
        @throws ValueError if kind is unknown, or "extract" (use submit_extract)
        @throws KeyError if the space is not served
        """
        if kind not in TASK_KINDS or kind == EXTRACT:
            raise ValueError(f"unknown task kind {kind!r} (expected one of "
                             f"{tuple(k for k in TASK_KINDS if k != EXTRACT)})")
        with self._lock:
            queue = self._spaces[space].queue
            for task in self._tasks.values():
                if task.space != space or task.kind != kind or task.target != target:
                    continue
                if task.status == QUEUED or (task.status == RUNNING
                                             and kind not in (RECHECK, SCENARIO_RECHECK)):
                    return task
            task = Task(self._next_id, kind, target, job_id, space=space)
            self._next_id += 1
            self._tasks[task.id] = task
            queue.append(task)
            self._forget_old_tasks()
        self._wake.set()
        return task

    def submit_extract(self, data: bytes, filename: str, *, ocr: str = "auto",
                       ocr_model: str | None = None, space: str = ROOT) -> Task:
        """
        Queues reading an uploaded file (a PDF whose pages need OCR) into a space's library, or
        returns the extract task already queued or running there for the same bytes. The bytes
        stay in memory until the task runs.

        @param data the file's bytes
        @param filename the file's name
        @param ocr the qgen.extract.OCR_MODES value to read it with
        @param ocr_model the OCR model, or None for qgen.ocr.DEFAULT_OCR_MODEL
        @param space the space whose library gets the lesson
        @return the task (kind "extract", target the file name)
        @throws KeyError if the space is not served
        """
        sha = hashlib.sha256(data).hexdigest()
        with self._lock:
            queue = self._spaces[space].queue
            for task_id, (other, _) in self._uploads.items():
                task = self._tasks.get(task_id)
                if other == sha and task is not None and task.active and task.space == space:
                    return task
            task = Task(self._next_id, EXTRACT, filename, message="waiting to read the pages",
                        progress=0.0, space=space)
            self._next_id += 1
            self._tasks[task.id] = task
            self._uploads[task.id] = (sha, Upload(data, filename, ocr, ocr_model))
            queue.append(task)
            self._forget_old_tasks()
        self._wake.set()
        return task

    def task(self, task_id: int, *, space: str = ROOT) -> Task | None:
        """
        @param task_id a task id
        @param space the space asking
        @return the task, or None if it is unknown, was forgotten or belongs to another space
        """
        with self._lock:
            task = self._tasks.get(task_id)
        return task if task is not None and task.space == space else None

    def tasks(self, *, job_id: int | None = None, active: bool | None = None,
              space: str = ROOT) -> list[Task]:
        """
        @param job_id only the tasks on this job's items, or None for all
        @param active only active (True) or finished (False) tasks, or None for both
        @param space the space whose tasks to list
        @return the tasks, oldest first
        """
        with self._lock:
            return [task for task in self._tasks.values()
                    if task.space == space
                    and (job_id is None or task.job_id == job_id)
                    and (active is None or task.active == active)]

    # --- reroll until it passes -------------------------------------------------------------

    def start_reroll(self, job_id: int, item_ids: list[int], *, space: str = ROOT
                     ) -> dict[str, Any]:
        """
        Rerolls questions until they pass: queues a reroll try (a regenerate task) for each, and
        each try that comes back still failing queues the next one (_after_try), so other spaces'
        work interleaves between tries. It ends when every target passes, at Stop, or when a
        question reaches REROLL_MAX_TRIES. Questions given while one runs join it. The caller
        checks the targets (failing, not deleted, kept or edited). Held in memory only.

        @param job_id the set
        @param item_ids its questions to reroll
        @param space the space
        @return the reroll's state (Reroll.to_dict)
        @throws KeyError if the space is not served
        """
        with self._lock:
            queue = self._spaces[space].queue
            state = self._rerolls.get((space, job_id))
            if state is None or not state.running or state.stopped:
                state = self._rerolls[(space, job_id)] = Reroll(job_id)
            for item_id in item_ids:
                if item_id in state.left:
                    continue
                state.left.add(item_id)
                state.passed.discard(item_id)
                state.tries.setdefault(item_id, 0)
                running = any(task.active and task.space == space and task.kind == REGENERATE
                              and task.target == item_id for task in self._tasks.values())
                if running:  # an ordinary regenerate is on it already: it counts as a try
                    state.tries[item_id] += 1
                    state.active.add(item_id)
                else:
                    self._queue_try(state, space, queue, item_id)
            data = state.to_dict()
        self._wake.set()
        return data

    def stop_reroll(self, job_id: int, *, space: str = ROOT) -> dict[str, Any] | None:
        """
        Stops a reroll: its waiting tries are cancelled and no new ones are queued; a try that is
        running finishes (the reroll counts as running until then).

        @param job_id the set
        @param space the space
        @return the reroll's state, or None if the set has none
        """
        with self._lock:
            state = self._rerolls.get((space, job_id))
            if state is None:
                return None
            state.stopped = True
            space_ = self._spaces.get(space)
            for task in list(space_.queue if space_ else ()):
                if task.reroll and task.job_id == job_id:
                    space_.queue.remove(task)
                    task.status, task.message, task.finished_at = CANCELLED, "stopped", _now()
                    state.active.discard(int(task.target))
            return state.to_dict()

    def reroll(self, job_id: int, *, space: str = ROOT) -> dict[str, Any] | None:
        """
        @param job_id a set
        @param space the space asking
        @return its last reroll's state (Reroll.to_dict), or None if it had none since the app
                started
        """
        with self._lock:
            state = self._rerolls.get((space, job_id))
            return None if state is None else state.to_dict()

    def _queue_try(self, state: Reroll, space: str, queue: deque[Task], item_id: int) -> None:
        """
        Queues the next reroll try of a question (called with the lock held; no duplicate check,
        since the try before it may still be running).

        @param state the reroll
        @param space the space's key
        @param queue the space's queue
        @param item_id the question
        """
        state.tries[item_id] = state.tries.get(item_id, 0) + 1
        state.active.add(item_id)
        task = Task(self._next_id, REGENERATE, item_id, state.job_id, space=space, reroll=True,
                    message=f"waiting for the worker (try {state.tries[item_id]})")
        self._next_id += 1
        self._tasks[task.id] = task
        queue.append(task)
        self._forget_old_tasks()

    def _after_try(self, space: _Space, task: Task) -> None:
        """
        After a regenerate task on a question a reroll waits for: it is done if the question now
        passes (or was kept), given up if the try failed with an error, the question is gone,
        deleted or edited, or it reached REROLL_MAX_TRIES; else, unless stopped, the next try is
        queued at the back of the space's queue.

        @param space the task's space
        @param task a finished (or cancelled) task
        """
        if task.kind != REGENERATE or task.job_id is None:
            return
        item_id = int(task.target)
        with self._lock:
            state = self._rerolls.get((space.key, task.job_id))
            if state is None or item_id not in state.active:
                return
        stored = space.library.get_item(item_id)
        with self._lock:
            if self._rerolls.get((space.key, task.job_id)) is not state:
                return
            state.active.discard(item_id)
            if stored is not None and stored.passed and not stored.deleted:
                state.passed.add(item_id)
                state.left.discard(item_id)
            elif (task.status == FAILED or stored is None or stored.deleted or stored.edited
                  or state.tries.get(item_id, 0) >= REROLL_MAX_TRIES):
                state.left.discard(item_id)
            elif not state.stopped and item_id in state.left:
                self._queue_try(state, space.key, space.queue, item_id)
        if state.active:
            self._wake.set()

    def _drop_rerolls(self, key: str) -> None:
        """
        @param key a space whose rerolls end (its queue is going away; called with the lock held)
        """
        for found in [k for k in self._rerolls if k[0] == key]:
            del self._rerolls[found]

    def _forget_old_tasks(self) -> None:
        """Drops the oldest finished tasks beyond TASK_HISTORY (called with the lock held)."""
        finished = [task_id for task_id, task in self._tasks.items() if not task.active]
        for task_id in finished[:max(0, len(finished) - TASK_HISTORY)]:
            del self._tasks[task_id]

    # --- the loop ---------------------------------------------------------------------------

    def run_pending(self) -> int:
        """
        Runs everything queued now, in the calling thread (tests and scripts; not while the
        thread runs).

        @return how many tasks and jobs ran
        """
        ran = 0
        while self._step():
            ran += 1
        return ran

    def _loop(self) -> None:
        """The thread: run work while there is some, else wait to be woken."""
        log.info("worker started")
        while not self._stop.is_set():
            try:
                worked = self._step()
            except Exception:  # never let one bad job end the worker
                log.exception("worker step failed")
                worked = False
            if not worked and not self._stop.is_set():
                self._wake.wait(IDLE_POLL_S)
                self._wake.clear()
        log.info("worker stopped")

    def _step(self) -> bool:
        """
        Serves the next space that has work, starting after the one served last: its next task,
        else its oldest queued job, else its next reroll try (so a reroll never holds up the
        space's own new work).

        @return true if something ran
        """
        with self._lock:
            turn = self._turn % len(self._order)
            order = self._order[turn:] + self._order[:turn]
        for key in order:
            with self._lock:
                space = self._spaces.get(key)
                task = _pop_task(space.queue, rerolls=False) if space is not None else None
            if space is None:
                continue
            job_id = None
            if task is None:
                queued = space.library.list_jobs(status=QUEUED, limit=JOB_SCAN_LIMIT)
                if queued:
                    job_id = min(job.id for job in queued)
                else:
                    with self._lock:
                        task = _pop_task(space.queue, rerolls=True)
                    if task is None:
                        continue
            with self._lock:
                if key in self._order:
                    self._turn = self._order.index(key) + 1
            if task is not None:
                self._run_task(space, task)
            else:
                self._run_job(space, job_id)
            return True
        return False

    def _run_job(self, space: _Space, job_id: int) -> None:
        """
        @param space the job's space
        @param job_id a queued library job, run to the end (it is marked done or failed)
        """
        job = space.library.get_job(job_id)
        if job is None:
            return
        clients = self.clients(job.request)
        with self._lock:
            self._current_job = (space.key, job_id)
        log.info("job %s in space %s (%s) started", job_id, space.key, job.kind)
        try:
            run_library_job(space.library, job_id, index=space.index,
                            generator_client=clients.generator, verifier_client=clients.verifier,
                            embedder_client=clients.embedder)
            log.info("job %s in space %s done", job_id, space.key)
        except Exception as e:  # run_library_job has already marked the job failed
            log.warning("job %s in space %s failed: %s: %s", job_id, space.key,
                        type(e).__name__, e)
        finally:
            with self._lock:
                self._current_job = None

    def _run_task(self, space: _Space, task: Task) -> None:
        """
        @param space the task's space
        @param task a queued task, run to the end (it ends done or failed; a reroll try whose
               question no longer needs it ends cancelled without running)
        """
        if task.reroll:
            stored = space.library.get_item(int(task.target))
            if stored is None or stored.passed or stored.deleted or stored.edited:
                with self._lock:
                    task.status, task.message, task.finished_at = (CANCELLED, "not needed any more",
                                                                   _now())
                self._after_try(space, task)
                return
        with self._lock:
            task.status, task.started_at, task.message = RUNNING, _now(), "running"
            self._current_task = task
        try:
            if task.kind == EXTRACT:
                result, message = self._extract(space, task)
            elif task.kind == INDEX:
                result, message = self._index(space, str(task.target))
            elif task.kind == REGENERATE:
                result, message = self._regenerate(space, int(task.target))
            elif task.kind in (SCENARIO_REGENERATE, SCENARIO_RECHECK):
                result, message = self._scenario(space, task.kind, int(task.target))
            else:
                result, message = self._recheck(space, int(task.target))
            with self._lock:
                task.status, task.result, task.message = DONE, result, message
                if task.progress is not None:
                    task.progress = 1.0
        except Exception as e:
            log.warning("%s %s in space %s failed: %s: %s", task.kind, task.target, space.key,
                        type(e).__name__, e)
            with self._lock:
                task.status, task.error, task.message = FAILED, f"{type(e).__name__}: {e}", "failed"
        finally:
            with self._lock:
                task.finished_at = _now()
                self._current_task = None
                self._uploads.pop(task.id, None)
            self._after_try(space, task)

    def _extract(self, space: _Space, task: Task) -> tuple[dict[str, Any], str]:
        """
        Reads an uploaded file with OCR, adds it to the space's library with its page record and
        queues its index task. Progress goes to task.progress and task.message as OCR pages are
        read.

        @param space the task's space
        @param task the extract task
        @return what happened (lesson_id, status "added" or "exists", pages, OCR pages and
                seconds, empty pages, warnings, the index task id), and a message
        @throws ValueError if the file is gone from memory or holds no lesson
        @throws UnsupportedFileError if the file can't be read or has no text even with OCR
        """
        with self._lock:
            pending = self._uploads.get(task.id)
        if pending is None:
            raise ValueError("the uploaded file is no longer in memory; upload it again")
        upload = pending[1]
        clients = self.clients({"ocr_model": upload.ocr_model})

        def progress(done: int, total: int, message: str) -> None:
            """
            @param done OCR pages read
            @param total OCR pages to read
            @param message what happens
            """
            with self._lock:
                task.progress = done / total if total else 1.0
                task.message = message

        with self._lock:
            task.message = "reading the text layer"
        loaded = load_lesson_bytes(upload.data, upload.filename, ocr=upload.ocr,
                                   ocr_client=clients.ocr, ocr_model=upload.ocr_model,
                                   on_progress=progress)
        library = space.library
        lesson_id = loaded.lesson_id if loaded.info.get("format") == "json" else None
        lesson, created = library.add_lesson(
            loaded.text, title=loaded.title, lang=loaded.lang, source=loaded.source,
            lesson_id=lesson_id)
        if created or library.extraction(lesson.id) is None:
            library.set_extraction(lesson.id, {**loaded.info, "source": loaded.source,
                                               "seconds": round(loaded.seconds, 2)})
        index_task = None
        if (space.index is not None and space.index.count(
                EMBED_ALIASES.get(self.embedder, self.embedder), lesson.id) < lesson.n_chunks):
            index_task = self.submit(INDEX, lesson.id, space=space.key)
        info = loaded.info
        result = {
            "lesson_id": lesson.id, "status": "added" if created else "exists",
            "title": lesson.title, "lang": lesson.lang, "n_chunks": lesson.n_chunks,
            "chars": lesson.chars, "pages": info.get("pages"),
            "ocr_pages": info.get("ocr_pages", 0), "empty_pages": info.get("empty_pages", 0),
            "ocr_seconds": info.get("ocr_seconds", 0.0), "ocr_model": info.get("ocr_model"),
            "warnings": list(info.get("warnings") or []),
            "index_task": None if index_task is None else index_task.id,
        }
        verb = "added" if created else "already in the library as"
        message = (f"{verb} {lesson.id}: {info.get('pages')} pages, {result['ocr_pages']} read by "
                   f"OCR in {result['ocr_seconds']:.0f} s")
        return result, message

    def _index(self, space: _Space, lesson_id: str) -> tuple[dict[str, Any], str]:
        """
        @param space the lesson's space
        @param lesson_id a lesson to embed into the space's vector index
        @return the qgen.retrieve.IndexReport as a dict, and a message
        @throws ValueError if the space has no vector index
        @throws LLMError if the embedder fails (the next topic search embeds the lesson)
        """
        if space.index is None:
            raise ValueError("the app runs without a vector index")
        chunks = space.library.chunks(lesson_id)
        if not chunks:
            return {"embedded": 0}, "the lesson is no longer in the library"
        embedder = self.clients({"embedder": self.embedder}).embedder
        owned = embedder is None
        if owned:
            embedder = Embedder(self.embedder, DEFAULT_OLLAMA_URL)
        try:
            report = space.index.index_lesson(lesson_id, chunks, embedder)
        finally:
            if owned:
                embedder.close()
        message = f"embedded {report.embedded} chunks with {report.model} in {report.embed_s:.1f} s"
        if report.kept:
            message += f", {report.kept} already indexed"
        return asdict(report), message

    def _item_clients(self, space: _Space, item_id: int) -> Clients:
        """
        @param space the item's space
        @param item_id a stored item
        @return the clients for its job's settings
        @throws ValueError if the item or its job is unknown
        """
        stored = space.library.get_item(item_id)
        job = None if stored is None else space.library.get_job(stored.job_id)
        if job is None:
            raise ValueError(f"unknown item id: {item_id}")
        return self.clients(job.request)

    def _regenerate(self, space: _Space, item_id: int) -> tuple[dict[str, Any], str]:
        """
        @param space the item's space
        @param item_id the item to regenerate
        @return the run's outcome, and a message
        """
        clients = self._item_clients(space, item_id)
        run = regenerate_item(space.library, item_id, generator_client=clients.generator,
                              verifier_client=clients.verifier, embedder_client=clients.embedder)
        if not run.changed:
            message = "no usable item came back, so the item is unchanged"
        else:
            message = "the new item passes" if run.passed else "the new item fails some checks"
        return {"changed": run.changed, "passed": run.passed, "errors": run.errors,
                "seconds": run.seconds}, message

    def _scenario(self, space: _Space, kind: str, scenario_id: int) -> tuple[dict[str, Any], str]:
        """
        @param space the scenario's space
        @param kind SCENARIO_REGENERATE (write it and its questions again) or SCENARIO_RECHECK
               (check the edited scenario and its questions again)
        @param scenario_id the scenario
        @return the run's outcome, and a message
        @throws ValueError if the scenario or its job is unknown
        """
        stored = space.library.get_scenario(scenario_id)
        job = None if stored is None else space.library.get_job(stored.job_id)
        if job is None:
            raise ValueError(f"unknown scenario id: {scenario_id}")
        clients = self.clients(job.request)
        if kind == SCENARIO_REGENERATE:
            run = regenerate_scenario(space.library, scenario_id,
                                      generator_client=clients.generator,
                                      verifier_client=clients.verifier,
                                      embedder_client=clients.embedder)
        else:
            run = recheck_scenario(space.library, scenario_id, verifier_client=clients.verifier,
                                   embedder_client=clients.embedder)
        if not run.changed:
            message = "nothing was stored: " + (run.errors[-1] if run.errors else "no change")
        else:
            message = f"{run.passed} of {run.questions} questions pass"
        return run.to_dict(), message

    def _recheck(self, space: _Space, item_id: int) -> tuple[dict[str, Any], str]:
        """
        @param space the item's space
        @param item_id the edited item to check again
        @return the run's outcome, and a message
        """
        clients = self._item_clients(space, item_id)
        run = recheck_item(space.library, item_id, verifier_client=clients.verifier,
                           embedder_client=clients.embedder)
        if not run.changed:
            message = "the item was edited again meanwhile; its new version is checked next"
        else:
            message = "the edited item passes" if run.passed else "the edited item fails some checks"
        return {"changed": run.changed, "passed": run.passed, "errors": run.errors,
                "seconds": run.seconds}, message


class SpaceWorker:
    """
    The worker as one space sees it: it queues work into that space and lists and finds only that
    space's tasks. The server gives each request the view of its own user's space.

    @param worker the worker
    @param space the space's key
    """

    def __init__(self, worker: Worker, space: str):
        self._worker = worker
        self.space = space

    def submit(self, kind: str, target: str | int, *, job_id: int | None = None) -> Task:
        """
        @param kind "index", "regenerate", "recheck", "scenario-regenerate" or "scenario-recheck"
        @param target the lesson id (index), the item id, or the scenario id (scenario-*)
        @param job_id the item's or scenario's job (all but index)
        @return the task (Worker.submit)
        """
        return self._worker.submit(kind, target, job_id=job_id, space=self.space)

    def submit_extract(self, data: bytes, filename: str, *, ocr: str = "auto",
                       ocr_model: str | None = None) -> Task:
        """
        @param data the file's bytes
        @param filename the file's name
        @param ocr how to read it
        @param ocr_model the OCR model, or None
        @return the extract task (Worker.submit_extract)
        """
        return self._worker.submit_extract(data, filename, ocr=ocr, ocr_model=ocr_model,
                                           space=self.space)

    def task(self, task_id: int) -> Task | None:
        """
        @param task_id a task id
        @return this space's task with that id, or None
        """
        return self._worker.task(task_id, space=self.space)

    def tasks(self, *, job_id: int | None = None, active: bool | None = None) -> list[Task]:
        """
        @param job_id only the tasks on this job's items, or None
        @param active only active (True) or finished (False) tasks, or None
        @return this space's tasks, oldest first
        """
        return self._worker.tasks(job_id=job_id, active=active, space=self.space)

    def busy_with(self) -> str | None:
        """
        @return what the worker is doing, as this space may know it (Worker.busy_with)
        """
        return self._worker.busy_with(self.space)

    def start_reroll(self, job_id: int, item_ids: list[int]) -> dict[str, Any]:
        """
        @param job_id a set of this space
        @param item_ids its questions to reroll until they pass
        @return the reroll's state (Worker.start_reroll)
        """
        return self._worker.start_reroll(job_id, item_ids, space=self.space)

    def stop_reroll(self, job_id: int) -> dict[str, Any] | None:
        """
        @param job_id a set of this space
        @return the stopped reroll's state, or None (Worker.stop_reroll)
        """
        return self._worker.stop_reroll(job_id, space=self.space)

    def reroll(self, job_id: int) -> dict[str, Any] | None:
        """
        @param job_id a set of this space
        @return its last reroll's state, or None (Worker.reroll)
        """
        return self._worker.reroll(job_id, space=self.space)

    def wake(self) -> None:
        """Wakes the worker (a job was queued)."""
        self._worker.wake()


def _pop_task(queue: deque[Task], *, rerolls: bool) -> Task | None:
    """
    @param queue a space's queue (called with the worker's lock held)
    @param rerolls take the first reroll try (True) or the first other task (False)
    @return that task, now off the queue, or None if there is none
    """
    for task in queue:
        if task.reroll == rerolls:
            queue.remove(task)
            return task
    return None


def _fail_running(library: Library) -> list[int]:
    """
    @param library a library no worker runs jobs on now
    @return the ids of its jobs still marked running, now marked failed (INTERRUPTED)
    """
    failed = []
    for job in library.list_jobs(status=RUNNING, limit=JOB_SCAN_LIMIT):
        try:
            library.fail_job(job.id, INTERRUPTED)
            failed.append(job.id)
        except ValueError:
            pass  # it finished meanwhile
    return failed
