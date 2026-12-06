"""
What a tester may do, so a few testers can share the host's one GPU: the size of an uploaded
file, the PDF pages read by OCR (per file and per day), the PDFs waiting for OCR, the question
sets waiting or running, and the question sets made per day. The owner has no limits. Each limit
comes from an environment variable, read when the app starts; "a day" starts at midnight on the
host's clock (qgen_api.accounts.day_start). The cap on questions per set (qgen_api.presets.MAX_N_ITEMS)
applies to everyone.

| Limit                                    | Variable                         | Default |
|------------------------------------------|----------------------------------|---------|
| upload size, per file                    | QGEN_TESTER_UPLOAD_MB            | 25 (MB) |
| PDF pages read by OCR, per uploaded file | QGEN_TESTER_OCR_PAGES_PER_UPLOAD | 60      |
| PDF pages read by OCR, per day           | QGEN_TESTER_OCR_PAGES_PER_DAY    | 300     |
| PDFs waiting for OCR or being read       | QGEN_TESTER_OCR_FILES            | 3       |
| question sets waiting or running         | QGEN_TESTER_ACTIVE_JOBS          | 2       |
| question sets made per day               | QGEN_TESTER_JOBS_PER_DAY         | 30      |

OCR pages count when the PDF is queued (a reading that fails still counts), so the day's count
never runs ahead of what was asked. The check functions raise LimitReached with a message that
says which limit, how much is left and what to do; the server answers 429 `limit_reached` with it
(with Retry-After, the seconds to midnight, for a per-day limit).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any


ENV_VARS = {
    "upload_mb": "QGEN_TESTER_UPLOAD_MB",
    "ocr_pages_per_upload": "QGEN_TESTER_OCR_PAGES_PER_UPLOAD",
    "ocr_pages_per_day": "QGEN_TESTER_OCR_PAGES_PER_DAY",
    "ocr_files": "QGEN_TESTER_OCR_FILES",
    "active_jobs": "QGEN_TESTER_ACTIVE_JOBS",
    "jobs_per_day": "QGEN_TESTER_JOBS_PER_DAY",
}
"""Limits field -> the environment variable that sets it."""

RESETS = "The count starts again at midnight on the host's clock."
"""What the daily limits' messages say about tomorrow."""


def plural(count: int, word: str, words: str | None = None) -> str:
    """
    @param count how many
    @param word the singular, e.g. "question"
    @param words the plural, or None for word + "s"
    @return e.g. "1 question", "5 questions"
    """
    return f"{count:,} {word if count == 1 else (words or word + 's')}"


class LimitReached(ValueError):
    """
    A tester limit stops this request; the message says which one and what to do.

    @param message the sentence the tester sees
    @param daily true for a per-day limit, which lifts at midnight (the 429 then carries
           Retry-After)
    """

    def __init__(self, message: str, *, daily: bool = False):
        super().__init__(message)
        self.daily = daily


@dataclass(frozen=True)
class Limits:
    """
    The tester limits (module docstring).

    @param upload_mb largest file a tester may upload, in MB
    @param ocr_pages_per_upload most PDF pages one file may need read by OCR
    @param ocr_pages_per_day most PDF pages a tester may have read by OCR in a day
    @param ocr_files most PDFs a tester may have waiting for OCR or being read at once
    @param active_jobs most question sets a tester may have waiting or running at once
    @param jobs_per_day most question sets a tester may make in a day
    """

    upload_mb: float = 25
    ocr_pages_per_upload: int = 60
    ocr_pages_per_day: int = 300
    ocr_files: int = 3
    active_jobs: int = 2
    jobs_per_day: int = 30

    @property
    def upload_bytes(self) -> int:
        """
        @return upload_mb in bytes
        """
        return int(self.upload_mb * 1024 * 1024)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Limits:
        """
        @param environ the environment, or None for os.environ
        @return the limits, each from its ENV_VARS variable when set, else the default
        @throws ValueError naming the variable if one is not a number above 0
        """
        environ = os.environ if environ is None else environ
        values: dict[str, float | int] = {}
        for field in fields(cls):
            variable = ENV_VARS[field.name]
            raw = (environ.get(variable) or "").strip()
            if not raw:
                continue
            kind = "number" if field.name == "upload_mb" else "whole number"
            try:
                number = float(raw) if field.name == "upload_mb" else int(raw)
            except ValueError:
                raise ValueError(f"{variable} must be a {kind}, got {raw!r}") from None
            if number <= 0:
                raise ValueError(f"{variable} must be more than 0, got {raw!r}")
            values[field.name] = number
        return cls(**values)

    def rows(self) -> list[dict[str, Any]]:
        """
        @return one row per limit for the admin view: key (the Limits field), label, value (the
                number), display (the value as shown) and variable (the environment variable
                that sets it)
        """
        labels = (("upload_mb", "Upload size, per file"),
                  ("ocr_pages_per_upload", "PDF pages read by OCR, per file"),
                  ("ocr_pages_per_day", "PDF pages read by OCR, per day"),
                  ("ocr_files", "PDFs waiting for OCR at once"),
                  ("active_jobs", "Question sets waiting or running"),
                  ("jobs_per_day", "Question sets per day"))
        rows = []
        for key, label in labels:
            value = getattr(self, key)
            display = f"{value:g} MB" if key == "upload_mb" else f"{value:,}"
            rows.append({"key": key, "label": label, "value": value, "display": display,
                         "variable": ENV_VARS[key]})
        return rows


def too_large(limits: Limits | None, owner_mb: float) -> str:
    """
    @param limits the tester's limits, or None for the owner
    @param owner_mb the owner's own limit per file (qgen_api.server.MAX_UPLOAD_MB)
    @return what a skipped file's outcome says when it is over the limit
    """
    if limits is None:
        return f"larger than {owner_mb:g} MB"
    return f"larger than {limits.upload_mb:g} MB, the limit per file for testers"


def check_ocr(limits: Limits | None, filename: str, pages: int, used_today: int,
              waiting: int) -> None:
    """
    @param limits the tester's limits, or None for the owner (never limited)
    @param filename the uploaded PDF
    @param pages how many of its pages OCR would read
    @param used_today OCR pages the tester queued today
    @param waiting the tester's PDFs waiting for OCR or being read now
    @throws LimitReached if reading it would break a limit
    """
    if limits is None:
        return
    if pages > limits.ocr_pages_per_upload:
        raise LimitReached(
            f"{filename} needs OCR on {pages:,} pages; testers can have at most "
            f"{plural(limits.ocr_pages_per_upload, 'page')} read by OCR per file. Split the PDF, "
            "or add it with How to read PDFs set to the text layer only.")
    left = max(0, limits.ocr_pages_per_day - used_today)
    if pages > left:
        raise LimitReached(
            f"{filename} needs OCR on {plural(pages, 'page')}, but only {left:,} of today's "
            f"{limits.ocr_pages_per_day:,} OCR pages are left for you. {RESETS}", daily=True)
    if waiting >= limits.ocr_files:
        raise LimitReached(
            f"{filename} would wait behind {plural(waiting, 'PDF')} of yours that OCR is still "
            f"reading; testers can have {limits.ocr_files:,} at a time. Add it again when one "
            "is done.")


def check_job(limits: Limits | None, active: int, made_today: int) -> None:
    """
    @param limits the tester's limits, or None for the owner (never limited)
    @param active the tester's question sets waiting or running now
    @param made_today the question sets they made today
    @throws LimitReached if one more would break a limit
    """
    if limits is None:
        return
    if active >= limits.active_jobs:
        raise LimitReached(
            f"You have {plural(active, 'question set')} waiting or running; testers can have "
            f"{limits.active_jobs:,} at a time. Start this one when one of them is done.")
    if made_today >= limits.jobs_per_day:
        raise LimitReached(
            f"You have made {plural(made_today, 'question set')} today, the most a tester can "
            f"make in a day. {RESETS}", daily=True)
