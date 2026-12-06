"""
Student practice: a finished question set as a quiz, opened with a share link and no account.

| route                              | who                  | what                                    |
|------------------------------------|----------------------|-----------------------------------------|
| GET    /api/practice/{token}       | anyone with the link | the set's questions with their keys     |
|                                    |                      | (PRACTICE_REQUESTS per client per       |
|                                    |                      | PRACTICE_WINDOW_S, then 429)            |
| GET    /api/jobs/{id}/practice     | the set's owner      | the same, as a preview                  |
| GET    /api/jobs/{id}/share        | the set's owner      | the link, if one works                  |
| PUT    /api/jobs/{id}/share        | the set's owner      | make the link (or keep the one that     |
|                                    |                      | works)                                  |
| DELETE /api/jobs/{id}/share        | the set's owner      | stop it: the link answers 404 from now  |

The share link (qgen_api.accounts shares): secrets.token_urlsafe(SHARE_TOKEN_BYTES), so it can't be
guessed; one per set at a time; read-only; dead while its owner's account is disabled.
/api/practice/ is a public prefix (qgen_api.access), so the request has no Workspace:
AppState.shared_set finds the one set the token opens, and the answer holds only that set's
questions (qgen_api.views.practice_json). It holds no lesson text (only each question's source
sentence), no checks, and nothing about other sets.

The keys ride in the answer (the browser checks the answers), so practice costs one request
however many questions a student answers. A student who reads the answer can see the keys; this
is for practice, not for tests.

Tuning knobs: PRACTICE_REQUESTS, PRACTICE_WINDOW_S, PRACTICE_CLIENTS.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

PRACTICE_REQUESTS = 30
"""How many practice-link requests one client may make per PRACTICE_WINDOW_S (a student needs
one per visit: the answers are checked in the browser)."""

PRACTICE_WINDOW_S = 600.0
"""The window PRACTICE_REQUESTS counts over, in seconds."""

PRACTICE_CLIENTS = 5000
"""The most clients the rate limit remembers at once; past it, the quietest are forgotten."""


class RateLimit:
    """
    A sliding-window request count per client, in memory (it starts empty at each restart).
    Safe to share between threads.

    @param requests how many requests a client may make per window
    @param window_s the window, in seconds
    @param clock the monotonic clock (tests pass their own)
    @param max_clients the most clients remembered at once
    """

    def __init__(self, requests: int, window_s: float, *,
                 clock: Callable[[], float] = time.monotonic,
                 max_clients: int = PRACTICE_CLIENTS):
        self.requests = requests
        self.window_s = window_s
        self._clock = clock
        self._max_clients = max_clients
        self._seen: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        """
        @param client who sent the request (qgen_api.access.client_of)
        @return true if it may go ahead (and it is counted), false if the client is over the
                limit
        """
        now = self._clock()
        with self._lock:
            times = self._seen.get(client)
            if times is None:
                if len(self._seen) >= self._max_clients:
                    self._forget(now)
                times = self._seen[client] = deque()
            while times and now - times[0] >= self.window_s:
                times.popleft()
            if len(times) >= self.requests:
                return False
            times.append(now)
            return True

    def _forget(self, now: float) -> None:
        """
        Drops the clients with nothing in the window, else the half seen least recently; call
        with the lock held.

        @param now the clock's time
        """
        stale = [c for c, t in self._seen.items() if not t or now - t[-1] >= self.window_s]
        if not stale:
            ordered = sorted(self._seen, key=lambda c: self._seen[c][-1])
            stale = ordered[: max(1, len(ordered) // 2)]
        for client in stale:
            del self._seen[client]
