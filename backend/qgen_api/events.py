"""
Live progress for a running question set over Server-Sent Events (GET /api/jobs/{id}/events).

One long request per open question set replaces polling: a tunnel or proxy that counts requests
is not spent by a poll every few seconds. The stream sends the same JSON as
GET /api/jobs/{id} (an unnamed "message" event) whenever it changes, a comment line as a
heartbeat while nothing does (so proxies keep the connection open), and ends once the set is done
or failed and no reroll of its questions runs (qgen_api.worker.Worker.start_reroll), or after
STREAM_MAX_S (the browser's EventSource then reconnects by itself). The web app closes it when
the tab is hidden and opens it again when it shows; if the stream fails, it falls back to polling
GET /api/jobs/{id}. Responses carry X-Accel-Buffering: no, so a proxy passes each event on.

The route sits behind the accounts middleware like every other API route, so the stream only
ever reads the request's own workspace. Each look at the library runs in the thread pool (the
library's connections are per thread).

Tuning knobs: STREAM_TICK_S, STREAM_HEARTBEAT_S, STREAM_MAX_S, STREAM_RETRY_MS.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from starlette.concurrency import run_in_threadpool

from qgen.library import DONE, FAILED

STREAM_TICK_S = 1.0
"""How often the stream looks at the job (a cheap read of one row and its counts)."""

STREAM_HEARTBEAT_S = 15.0
"""A comment line this often while nothing changes, so the tunnel keeps the connection open."""

STREAM_MAX_S = 600.0
"""The longest one stream stays open; EventSource reconnects after it ends (one request each)."""

STREAM_RETRY_MS = 3000
"""How long the browser waits before it reconnects a stream that ended or dropped."""

FINISHED = frozenset({DONE, FAILED})
"""The statuses after which a job changes no more: the stream sends the last state and ends."""


def sse_event(data: dict[str, Any], *, event: str | None = None) -> str:
    """
    @param data the event's payload
    @param event the event name, or None for the default "message"
    @return one Server-Sent Event, its JSON on a single data line
    """
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


async def job_events(snapshot: Callable[[], dict[str, Any] | None],
                     is_disconnected: Callable[[], Awaitable[bool]], *,
                     tick: float | None = None, heartbeat: float | None = None,
                     max_seconds: float | None = None,
                     clock: Callable[[], float] = time.monotonic) -> AsyncIterator[str]:
    """
    The stream for one job: its state first, then each change, until it finishes, the client
    goes away, or max_seconds pass.

    @param snapshot returns the job's JSON (what GET /api/jobs/{id} answers), or None once it is
           gone (deleted); called in the thread pool
    @param is_disconnected true once the browser closed the connection
    @param tick seconds between looks, or None for STREAM_TICK_S
    @param heartbeat seconds between heartbeat comments, or None for STREAM_HEARTBEAT_S
    @param max_seconds the stream's longest life, or None for STREAM_MAX_S
    @param clock the monotonic clock (tests pass their own)
    @return (as an async iterator) the stream's text: a retry line, then events and heartbeats; a
            job that is gone gets a "gone" event
    """
    tick = STREAM_TICK_S if tick is None else tick
    heartbeat = STREAM_HEARTBEAT_S if heartbeat is None else heartbeat
    max_seconds = STREAM_MAX_S if max_seconds is None else max_seconds
    started = last_sent = clock()
    yield f"retry: {STREAM_RETRY_MS}\n\n"
    previous: str | None = None
    while True:
        job = await run_in_threadpool(snapshot)
        if job is None:
            yield sse_event({}, event="gone")
            return
        text = sse_event(job)
        if text != previous:
            yield text
            previous, last_sent = text, clock()
        if job.get("status") in FINISHED and not (job.get("reroll") or {}).get("running"):
            return
        now = clock()
        if now - started >= max_seconds:
            return
        if now - last_sent >= heartbeat:
            yield ": still working\n\n"
            last_sent = now
        await asyncio.sleep(tick)
        if await is_disconnected():
            return
