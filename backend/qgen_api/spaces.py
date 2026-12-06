"""
Spaces: where each person's lessons and question sets live.

- The owner's space is the library in --library-dir itself (library.sqlite and qdrant/), so what
  was there before accounts existed stays the owner's.
- Each tester's space is <library-dir>/users/<user_id>/, with a library.sqlite and a qdrant/
  folder of its own (the same files and schema as the owner's). It is opened the first time the
  tester needs it, and the worker serves it from then on.

Isolation by construction: Spaces.of(user) is the only way the server reaches a library for a
request, and it returns that user's space alone. Lesson, job, item and task ids are per space, so
another person's id is simply not there: every page, API call, export and inspector answers 404.

A tester's folder records whose it is (space.json: the user id, the name and when the account
was made). A folder that names another account, or none (accounts.sqlite was replaced, so an id
came back for a new person), is moved aside to users/<id>.moved-<time>/ and never handed over.

At startup, resume() opens the spaces that still have queued or running jobs, so the worker
finishes the queued ones and marks the interrupted ones failed (qgen_api.worker.Worker.add_space).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from qgen.library import QUEUED, RUNNING, Library
from qgen.loading import LIBRARY_FILE, QDRANT_FOLDER
from qgen.retrieve import VectorIndex

from qgen_api.accounts import User
from qgen_api.worker import ROOT, Worker

log = logging.getLogger("qgen_api.spaces")

SPACES_FOLDER = "users"
"""The folder under --library-dir that holds one folder per tester."""

MARKER = "space.json"
"""The file in a tester's folder that says whose it is."""

IndexOpener = Callable[[Path], "VectorIndex | None"]
"""open_index(folder) -> the vector index kept in that folder, or None for none."""


@dataclass(frozen=True)
class Space:
    """
    One person's lessons and question sets.

    @param key the worker's name for it: "root" for the owner, the user id for a tester
    @param library the lesson library
    @param index its vector index, or None
    """

    key: str
    library: Library
    index: VectorIndex | None


def index_opener(root_index: VectorIndex | None) -> IndexOpener:
    """
    @param root_index the owner's vector index, or None
    @return an opener that gives testers the same kind: none without one, an in-memory index
            next to an in-memory one (tests), else a Qdrant folder of their own
    """
    if root_index is None:
        return lambda folder: None
    if root_index.path is None:
        return lambda folder: VectorIndex(":memory:")
    return lambda folder: VectorIndex(folder)


class Spaces:
    """
    The owner's space and the testers' spaces, opened on first use. Safe to share between
    threads.

    @param library the owner's library
    @param index the owner's vector index, or None
    @param base_dir where tester folders go (<library-dir>/users)
    @param worker the worker, which serves each space once it is open
    @param open_index opens a tester's vector index, or None for index_opener(index)
    """

    def __init__(self, library: Library, index: VectorIndex | None, base_dir: Path,
                 worker: Worker, *, open_index: IndexOpener | None = None):
        self.root = Space(ROOT, library, index)
        self.base_dir = Path(base_dir)
        self._worker = worker
        self._open_index = open_index or index_opener(index)
        self._open: dict[int, Space] = {}
        self._lock = threading.Lock()

    def folder(self, user_id: int) -> Path:
        """
        @param user_id a tester's id
        @return their folder
        """
        return self.base_dir / str(int(user_id))

    def of(self, user: User) -> Space:
        """
        @param user a signed-in user
        @return their space: the root one for the owner, else their own (opened now if needed)
        @throws IndexLockedError if another process holds the tester's vector index
        """
        if user.is_owner:
            return self.root
        with self._lock:
            space = self._open.get(user.id)
            if space is None:
                space = self._open_space(user)
            return space

    def _open_space(self, user: User, library: Library | None = None) -> Space:
        """
        Opens a tester's space and has the worker serve it (call with the lock held).

        @param user the tester
        @param library their library if it is already open, else None
        @return the space
        """
        folder = self.folder(user.id)
        if library is None:
            self._claim(folder, user)
            library = Library(folder / LIBRARY_FILE)
        try:
            index = self._open_index(folder / QDRANT_FOLDER)
        except BaseException:
            library.close()
            raise
        space = Space(str(user.id), library, index)
        interrupted = self._worker.add_space(space.key, library, index)
        if interrupted:
            log.warning("marked %d interrupted jobs of tester %s failed: %s", len(interrupted),
                        user.id, interrupted)
        self._open[user.id] = space
        return space

    def _claim(self, folder: Path, user: User) -> None:
        """
        Makes sure the folder is this user's: an unmarked one, or one marked for another account,
        is moved aside first; a new one gets the user's marker.

        @param folder the tester's folder
        @param user the tester
        """
        if folder.exists() and not self._owned(folder, user):
            moved = folder.with_name(
                f"{folder.name}.moved-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}")
            folder.rename(moved)
            log.warning("%s belonged to another account; moved it to %s", folder, moved)
        if not folder.exists():
            folder.mkdir(parents=True)
            marker = {"user_id": user.id, "username": user.username,
                      "created_at": user.created_at}
            (folder / MARKER).write_text(json.dumps(marker, indent=2), encoding="utf-8")

    @staticmethod
    def _owned(folder: Path, user: User) -> bool:
        """
        @param folder a tester's folder
        @param user the tester
        @return true if its marker names this account (its id and when it was made)
        """
        try:
            marker = json.loads((folder / MARKER).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (isinstance(marker, dict) and marker.get("user_id") == user.id
                and marker.get("created_at") == user.created_at)

    def _peek(self, user: User) -> Library | None:
        """
        @param user a tester whose space is not open
        @return their library, opened, if their folder is theirs and holds one, else None
        """
        folder = self.folder(user.id)
        if not (folder / LIBRARY_FILE).is_file() or not self._owned(folder, user):
            return None
        return Library(folder / LIBRARY_FILE)

    def resume(self, users: Iterable[User]) -> list[int]:
        """
        Opens the spaces of active testers that still have queued or running jobs (startup).

        @param users every account
        @return the ids of the testers whose spaces it opened
        """
        resumed = []
        for user in users:
            if user.is_owner or not user.active:
                continue
            with self._lock:
                if user.id in self._open:
                    continue
                library = self._peek(user)
                if library is None:
                    continue
                if not (library.list_jobs(status=QUEUED, limit=1)
                        or library.list_jobs(status=RUNNING, limit=1)):
                    library.close()
                    continue
                try:
                    self._open_space(user, library)
                except Exception:
                    log.exception("could not open the space of tester %s", user.id)
                    continue
            resumed.append(user.id)
        return resumed

    def lesson_count(self, user: User) -> int:
        """
        @param user an account
        @return how many lessons their space holds (without opening its vector index)
        """
        if user.is_owner:
            return len(self.root.library.list_lessons())
        with self._lock:
            space = self._open.get(user.id)
            if space is not None:
                return len(space.library.list_lessons())
            library = self._peek(user)
        if library is None:
            return 0
        try:
            return len(library.list_lessons())
        finally:
            library.close()

    def stop_work(self, user: User, reason: str) -> int:
        """
        Fails a tester's queued question sets and cancels their queued tasks (their account was
        turned off). Work already running finishes.

        @param user the tester
        @param reason the error the jobs and tasks get
        @return how many jobs and tasks were stopped
        """
        if user.is_owner:
            return 0
        with self._lock:
            space = self._open.get(user.id)
            library = space.library if space is not None else self._peek(user)
        if library is None:
            return 0
        stopped = 0
        try:
            for job in library.list_jobs(status=QUEUED, limit=10_000):
                try:
                    library.fail_job(job.id, reason)
                    stopped += 1
                except ValueError:
                    pass  # it started meanwhile
        finally:
            if space is None:
                library.close()
        if space is not None:
            stopped += self._worker.cancel(space.key, reason)
        return stopped

    def close(self) -> None:
        """Stops serving the testers' spaces and closes them (after the worker stopped)."""
        with self._lock:
            spaces, self._open = list(self._open.values()), {}
        for space in spaces:
            self._worker.remove_space(space.key)
            if space.index is not None:
                space.index.close()
            space.library.close()
