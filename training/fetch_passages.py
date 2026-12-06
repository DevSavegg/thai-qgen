"""
Fetch Wikipedia passages on school subjects, to be turned into training questions later.

    uv run python training/fetch_passages.py              # discover articles, fetch what is missing
    uv run python training/fetch_passages.py --dry-run    # discover only, print the pool per subject
    uv run python training/fetch_passages.py --lang th    # one language only
    uv run python training/fetch_passages.py --refresh    # rediscover categories instead of the cache

Writes, under data/sft/passages/ (git-ignored):

- <lang>-<pageid>.json  one passage, in the test-lesson format (training/fetch_lessons.py) plus
                        "pageid", "category" (our subject), "found_in" (the Wikipedia category or
                        search that found it) and "counterpart" (its title in the other language)
- MANIFEST.tsv          id, lang, category, pageid, chars, sha256, title, url
- EXCLUSION_LIST.tsv    every title derived from the test set: test titles, their redirects,
                        their other-language counterparts and the counterparts' redirects
- EXCLUDED.tsv          candidates we dropped because they match or nearly match a test title
- _cache/               category listings and rejected pages, so a rerun sends few requests

How articles are found: each subject has a curated list of seed categories per language (SUBJECTS).
We list their members through the MediaWiki API, then one level of subcategories, then a search
fallback, until the subject's pool holds POOL_FACTOR times its quota. Candidates are real articles
(namespace 0, not redirects, not disambiguation pages, not lists) whose wikitext is long enough to
be worth fetching. A candidate is kept only if its cleaned text has MIN_PASSAGE_CHARS.

How the test set is kept out: data/test/topics.yaml titles, their redirects, and their
counterparts in the other language (from langlinks) are excluded by page id and title, in both
languages, and so is a candidate whose own counterpart is one of those titles. Titles that are
near-duplicates of a test title or its counterpart are excluded too (TITLE_RATIO_THRESHOLD,
CONTAINMENT_MIN_LENGTH_SHARE), and subcategories named after a test topic are never opened.
Every exclusion is logged in EXCLUDED.tsv.

Polite crawling: at most MAX_REQUESTS_PER_SECOND requests, retries with exponential backoff on
429/5xx and connection errors (honouring Retry-After), and resumable: passages already on disk are
counted toward their subject's quota and never fetched again.

Source: Thai and English Wikipedia through the TextExtracts API (CC BY-SA 4.0).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Iterator

import httpx
import yaml
from pythainlp.tokenize import word_tokenize
from rapidfuzz import fuzz, process

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)  # training/ is not a package; tests import this file by path

import fetch_lessons  # noqa: E402
from fetch_lessons import API, LICENSE, ROOT, TOPICS, fetch_extract, to_lesson_text, user_agent  # noqa: E402

PASSAGE_DIR = ROOT / "data" / "sft" / "passages"
CACHE_DIR = PASSAGE_DIR / "_cache"
MANIFEST = PASSAGE_DIR / "MANIFEST.tsv"
EXCLUSION_LIST = PASSAGE_DIR / "EXCLUSION_LIST.tsv"
EXCLUDED_LOG = PASSAGE_DIR / "EXCLUDED.tsv"
REJECTED_LOG = CACHE_DIR / "rejected.tsv"

LANGS = ("th", "en")
OTHER_LANG = {"th": "en", "en": "th"}

# ---------------------------------------------------------------------------------------------
# Tuning knobs
# ---------------------------------------------------------------------------------------------

MAX_REQUESTS_PER_SECOND = 2.0
"""Request-rate cap for every API call, retries included. Wikimedia asks crawlers to stay slow."""

MAX_RETRIES = 5
"""Retries per request after a 429/5xx answer or a connection error, before giving up."""

BACKOFF_BASE_S = 2.0
"""First retry waits this long; each later retry doubles it (2, 4, 8, ... seconds)."""

BACKOFF_MAX_S = 60.0
"""Upper bound on one retry wait, including a server's Retry-After."""

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
"""HTTP statuses worth retrying: rate limiting and transient server errors."""

HTTP_TIMEOUT_S = 30.0
"""Per-request timeout in seconds."""

MAX_PASSAGE_CHARS = 12_000
"""Passage length budget in characters; the text is cut at a section boundary (to_lesson_text)."""

MIN_PASSAGE_CHARS = {"th": 3000, "en": 4000}
"""Shortest cleaned passage we keep. Shorter articles give too few facts for a set of questions."""

MIN_WIKITEXT_BYTES = {"th": 9000, "en": 10000}
"""
Pre-filter on the page's wikitext size, so we only fetch extracts likely to pass MIN_PASSAGE_CHARS.
Measured on Thai genetics pages: cleaned text is roughly a third to a quarter of the wikitext bytes
(Thai letters take 3 bytes in UTF-8, and references and templates are dropped).
"""

MIN_THAI_LETTER_SHARE = 0.7
"""Thai passages need this share of their letters in Thai script; some Thai pages are untranslated."""

TITLE_RATIO_THRESHOLD = 85
"""
Near-duplicate rule 1: a candidate title whose rapidfuzz ratio (0-100) to any test-derived title
reaches this is excluded, e.g. a variant spelling of a test topic. Parenthetical qualifiers such as
"(biology)" are ignored on both sides.
"""

CONTAINMENT_MIN_LENGTH_SHARE = 0.6
"""
Near-duplicate rule 2: when one title contains the other as a run of whole words (newmm words in
Thai), the candidate is excluded if the shorter title has at least this share of the longer one's
characters. "Laws of motion" vs "Newton's laws of motion" and "Human evolution" vs "Evolution" are
excluded; "Cell membrane" vs "Cell" is kept.
"""

PREFER_COUNTERPART = {"th": False, "en": True}
"""
Within one source, try pages that have an article in the other language first, then longer pages.
On for English: Thai Wikipedia is small, so a Thai counterpart marks a core school topic (longest-first
alone picked pages like "Stress granule"). Off for Thai: almost every long Thai page has an English
counterpart, and Thai-only pages (much of Thai history) are exactly what we want.
"""

POOL_FACTOR = 3
"""Stop discovering for a subject once its pool holds this many candidates per passage needed."""

MAX_SUBCATEGORIES_PER_SEED = 12
"""How many subcategories of each seed category we may open (one level only)."""

MAX_LISTING_REQUESTS = 4
"""Requests per category listing (up to 500 members each), so huge categories stay cheap."""

SEARCH_RESULTS = 50
"""Results taken from each fallback search query."""

SKIP_TITLE = {
    "th": re.compile(r"^(รายชื่อ|รายการ|ลำดับเหตุการณ์|เส้นเวลา|อภิธานศัพท์|ศัพท์)"),
    "en": re.compile(r"^(lists? of|timeline of|glossary of|outline of|index of|bibliography of)\b",
                     re.IGNORECASE),
}
"""Article titles that are lists or indexes rather than prose."""

SKIP_SUBCATEGORY = {
    "th": re.compile(r"^(หมวดหมู่:)?(นัก|ผู้|บุคคล|ชาว|รายชื่อ|แม่แบบ|บทความ|ภาพ|สถานีย่อย|โครงการ|หนังสือ"
                     r"|ผลงาน|วารสาร|องค์กร|องค์การ|บริษัท|ภาพยนตร์|รางวัล|ตัวละคร|เกม)"
                     r"|ที่ยังไม่สมบูรณ์|ในจินตนาการ|ในวัฒนธรรม|ตามประเทศ"),
    "en": re.compile(r"\b(people|scientists|stubs?|templates?|lists?|awards?|organi[sz]ations|journals"
                     r"|books|works|fiction|popular culture|by country|by continent|images|portals?"
                     r"|wikiproject|companies|films|museums|biographies|deaths|births)\b"
                     r"|(ists|ians|ers)$", re.IGNORECASE),
}
"""Subcategories we never open: people, stubs, templates, media, organisations, fiction."""


@dataclass(frozen=True)
class SubjectSources:
    """
    Where one subject's articles come from in one language.

    @param quota passages wanted for this subject in this language
    @param categories seed categories, most central first; members of earlier ones are tried first
    @param searches fallback search queries, used only if the categories give too small a pool
    """

    quota: int
    categories: tuple[str, ...]
    searches: tuple[str, ...] = ()


SUBJECTS: dict[str, dict[str, SubjectSources]] = {
    "biology": {
        "th": SubjectSources(20, ("หมวดหมู่:ชีววิทยา", "หมวดหมู่:ชีววิทยาของเซลล์", "หมวดหมู่:พันธุศาสตร์",
                                  "หมวดหมู่:นิเวศวิทยา", "หมวดหมู่:สรีรวิทยา", "หมวดหมู่:จุลชีววิทยา",
                                  "หมวดหมู่:พฤกษศาสตร์"),
                             ("ชีววิทยา สิ่งมีชีวิต",)),
        "en": SubjectSources(5, ("Category:Cell biology", "Category:Genetics", "Category:Ecology",
                                 "Category:Physiology")),
    },
    "chemistry": {
        "th": SubjectSources(18, ("หมวดหมู่:เคมี", "หมวดหมู่:ธาตุเคมี", "หมวดหมู่:ปฏิกิริยาเคมี",
                                  "หมวดหมู่:เคมีอินทรีย์", "หมวดหมู่:เคมีกรด-เบส", "หมวดหมู่:พันธะเคมี",
                                  "หมวดหมู่:ชีวเคมี"),
                             ("สารเคมี ปฏิกิริยา",)),
        "en": SubjectSources(5, ("Category:Chemical reactions", "Category:Chemical bonding",
                                 "Category:Acid–base chemistry", "Category:Chemical elements")),
    },
    "physics": {
        "th": SubjectSources(18, ("หมวดหมู่:ฟิสิกส์", "หมวดหมู่:กลศาสตร์ดั้งเดิม", "หมวดหมู่:อุณหพลศาสตร์",
                                  "หมวดหมู่:แม่เหล็กไฟฟ้า", "หมวดหมู่:ทัศนศาสตร์", "หมวดหมู่:ฟิสิกส์นิวเคลียร์",
                                  "หมวดหมู่:ฟิสิกส์เบื้องต้น"),
                             ("ฟิสิกส์ พลังงาน แรง",)),
        "en": SubjectSources(5, ("Category:Classical mechanics", "Category:Thermodynamics",
                                 "Category:Electromagnetism", "Category:Optics")),
    },
    "earth_science": {
        "th": SubjectSources(18, ("หมวดหมู่:ธรณีวิทยา", "หมวดหมู่:อุตุนิยมวิทยา", "หมวดหมู่:ภูเขาไฟ",
                                  "หมวดหมู่:สมุทรศาสตร์", "หมวดหมู่:ภูมิอากาศวิทยา", "หมวดหมู่:หิน"),
                             ("ธรณีวิทยา เปลือกโลก",)),
        "en": SubjectSources(5, ("Category:Plate tectonics", "Category:Volcanology",
                                 "Category:Meteorology", "Category:Oceanography")),
    },
    "astronomy": {
        "th": SubjectSources(18, ("หมวดหมู่:ดาราศาสตร์", "หมวดหมู่:ระบบสุริยะ", "หมวดหมู่:ดาวเคราะห์",
                                  "หมวดหมู่:ดาวฤกษ์", "หมวดหมู่:ดาราจักร", "หมวดหมู่:การสำรวจอวกาศ"),
                             ("ดาราศาสตร์ ดาวฤกษ์",)),
        "en": SubjectSources(5, ("Category:Planets of the Solar System", "Category:Stellar astronomy",
                                 "Category:Galaxies", "Category:Space exploration")),
    },
    "health": {
        "th": SubjectSources(18, ("หมวดหมู่:สุขภาพ", "หมวดหมู่:โรค", "หมวดหมู่:โภชนาการ",
                                  "หมวดหมู่:สาธารณสุข", "หมวดหมู่:โรคติดเชื้อ"),
                             ("สุขภาพ โรค การป้องกัน",)),
        "en": SubjectSources(5, ("Category:Nutrition", "Category:Infectious diseases",
                                 "Category:Public health", "Category:Human physiology")),
    },
    "thai_history": {
        "th": SubjectSources(22, ("หมวดหมู่:ประวัติศาสตร์ไทย", "หมวดหมู่:อาณาจักรรัตนโกสินทร์",
                                  "หมวดหมู่:อาณาจักรธนบุรี", "หมวดหมู่:สงครามเกี่ยวข้องกับไทย",
                                  "หมวดหมู่:ยุคสมัยในประวัติศาสตร์ไทย"),
                             ("ประวัติศาสตร์ไทย",)),
        "en": SubjectSources(5, ("Category:History of Thailand", "Category:Rattanakosin Kingdom (1782–1932)",
                                 "Category:Thonburi Kingdom", "Category:Lan Na")),
    },
    "world_history": {
        "th": SubjectSources(18, ("หมวดหมู่:ประวัติศาสตร์โลก", "หมวดหมู่:สงครามโลกครั้งที่หนึ่ง",
                                  "หมวดหมู่:สงครามโลกครั้งที่สอง", "หมวดหมู่:สงครามเย็น",
                                  "หมวดหมู่:จักรวรรดิโรมัน", "หมวดหมู่:การปฏิวัติ"),
                             ("ประวัติศาสตร์ สงคราม จักรวรรดิ",)),
        "en": SubjectSources(5, ("Category:World War I", "Category:Cold War", "Category:Ancient Rome",
                                 "Category:French Revolution", "Category:Renaissance")),
    },
    "geography": {
        "th": SubjectSources(18, ("หมวดหมู่:ภูมิศาสตร์", "หมวดหมู่:ภูมิศาสตร์ไทย", "หมวดหมู่:ภูมิภาคของประเทศไทย", "หมวดหมู่:ทวีป",
                                  "หมวดหมู่:แม่น้ำในประเทศไทย", "หมวดหมู่:ภูมิศาสตร์เอเชีย",
                                  "หมวดหมู่:ภูมิศาสตร์กายภาพ"),
                             ("ภูมิศาสตร์ ภูมิประเทศ",)),
        "en": SubjectSources(5, ("Category:Continents", "Category:Geography of Thailand",
                                 "Category:Physical geography", "Category:Rivers of Asia")),
    },
    "economics": {
        "th": SubjectSources(17, ("หมวดหมู่:เศรษฐศาสตร์", "หมวดหมู่:เศรษฐศาสตร์มหภาค",
                                  "หมวดหมู่:เศรษฐศาสตร์จุลภาค", "หมวดหมู่:การเงิน",
                                  "หมวดหมู่:การค้าระหว่างประเทศ", "หมวดหมู่:เศรษฐกิจไทย"),
                             ("เศรษฐศาสตร์ ตลาด ราคา",)),
        "en": SubjectSources(5, ("Category:Macroeconomics", "Category:Microeconomics",
                                 "Category:International trade", "Category:Money")),
    },
    "civics": {
        "th": SubjectSources(17, ("หมวดหมู่:รัฐธรรมนูญ", "หมวดหมู่:ประชาธิปไตย", "หมวดหมู่:สิทธิมนุษยชน",
                                  "หมวดหมู่:รัฐศาสตร์", "หมวดหมู่:กฎหมายไทย", "หมวดหมู่:การเลือกตั้ง"),
                             ("หน้าที่พลเมือง การปกครอง",)),
        "en": SubjectSources(5, ("Category:Democracy", "Category:Human rights", "Category:Constitutions",
                                 "Category:Politics of Thailand")),
    },
    "technology": {
        "th": SubjectSources(18, ("หมวดหมู่:เทคโนโลยี", "หมวดหมู่:วิทยาการคอมพิวเตอร์", "หมวดหมู่:อินเทอร์เน็ต",
                                  "หมวดหมู่:ปัญญาประดิษฐ์", "หมวดหมู่:อิเล็กทรอนิกส์",
                                  "หมวดหมู่:พลังงานหมุนเวียน"),
                             ("เทคโนโลยี คอมพิวเตอร์",)),
        "en": SubjectSources(5, ("Category:Computer science", "Category:Internet",
                                 "Category:Renewable energy", "Category:Artificial intelligence")),
    },
}
"""
Subjects, in priority order: a page found by two subjects belongs to the first one. Seeds are
conceptual categories; we leave out current-politics categories (coups, court cases, factions),
which make poor school material.
"""


# ---------------------------------------------------------------------------------------------
# Polite HTTP
# ---------------------------------------------------------------------------------------------


class PoliteTransport(httpx.BaseTransport):
    """
    An httpx transport that caps the request rate and retries transient failures with backoff.

    Wrapping the transport, not the call sites, makes every request polite, including those made
    inside fetch_lessons.fetch_extract.

    @param inner the transport that actually sends requests; a plain HTTPTransport by default
    @param max_per_second request-rate cap; retries count toward it
    @param max_retries retries per request before the last failure is returned or raised
    @param backoff_base_s wait before the first retry; doubled for each later retry
    @param backoff_max_s cap on one wait, including a server's Retry-After
    @param clock monotonic clock in seconds (replaceable in tests)
    @param sleep function that waits a number of seconds (replaceable in tests)
    """

    def __init__(self, inner: httpx.BaseTransport | None = None, *,
                 max_per_second: float = MAX_REQUESTS_PER_SECOND, max_retries: int = MAX_RETRIES,
                 backoff_base_s: float = BACKOFF_BASE_S, backoff_max_s: float = BACKOFF_MAX_S,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.inner = inner if inner is not None else httpx.HTTPTransport()
        self.min_interval_s = 1.0 / max_per_second
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self._clock = clock
        self._sleep = sleep
        self._next_slot: float | None = None
        self.requests_sent = 0
        self.retries = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        """
        Sends one request, waiting for a free rate slot and retrying transient failures.

        @param request the request to send
        @return the first non-retryable response, or the last response once retries run out
        @throws httpx.TransportError if the connection still fails after max_retries retries
        """
        attempt = 0
        while True:
            self._wait_for_slot()
            self.requests_sent += 1
            try:
                response = self.inner.handle_request(request)
            except httpx.TransportError:
                if attempt >= self.max_retries:
                    raise
                delay = self._backoff_s(attempt)
            else:
                if response.status_code not in RETRY_STATUSES or attempt >= self.max_retries:
                    return response
                delay = max(self._backoff_s(attempt), retry_after_s(response) or 0.0)
                response.close()
            attempt += 1
            self.retries += 1
            self._sleep(min(delay, self.backoff_max_s))

    def close(self) -> None:
        """Closes the wrapped transport."""
        self.inner.close()

    def _wait_for_slot(self) -> None:
        now = self._clock()
        if self._next_slot is not None and now < self._next_slot:
            self._sleep(self._next_slot - now)
            now = self._next_slot
        self._next_slot = now + self.min_interval_s

    def _backoff_s(self, attempt: int) -> float:
        return min(self.backoff_base_s * 2 ** attempt, self.backoff_max_s)


def retry_after_s(response: httpx.Response) -> float | None:
    """
    Reads a Retry-After header given in seconds.

    @param response the response to read
    @return the wait in seconds, or None if the header is missing or is an HTTP date
    """
    value = response.headers.get("Retry-After", "").strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


@dataclass
class QueryResult:
    """
    A MediaWiki query with every continuation merged.

    @param pages page records merged by page id (or title for missing pages); list-valued
        properties such as "langlinks" and "redirects" are concatenated across continuations
    @param normalized requested title -> title after MediaWiki's normalization
    @param redirects redirect title -> target title, for titles the query followed
    """

    pages: list[dict]
    normalized: dict[str, str] = field(default_factory=dict)
    redirects: dict[str, str] = field(default_factory=dict)

    def resolve(self, title: str) -> str:
        """
        Follows normalization and a redirect for a title that was requested.

        @param title a title as requested
        @return the title of the page the query returned for it
        """
        title = self.normalized.get(title, title)
        return self.redirects.get(title, title)


class WikiApiError(RuntimeError):
    """Raised when the MediaWiki API answers with an error object."""


def api_query(http: httpx.Client, lang: str, params: dict, *, max_requests: int = 50) -> QueryResult:
    """
    Runs one action=query request and follows its continuations.

    @param http the client to send requests with
    @param lang "th" or "en"
    @param params query parameters, without action/format/formatversion
    @param max_requests stop following continuations after this many requests
    @return the merged result
    @throws WikiApiError if the API returns an error object
    @throws httpx.HTTPError if a request fails after retries
    """
    request = {"action": "query", "format": "json", "formatversion": 2, **params}
    merged: dict[object, dict] = {}
    result = QueryResult(pages=[])
    for _ in range(max_requests):
        resp = http.get(API[lang], params=request)
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            err = data["error"]
            raise WikiApiError(f"{lang} API error {err.get('code')}: {err.get('info')}")
        query = data.get("query", {})
        result.normalized.update({n["from"]: n["to"] for n in query.get("normalized", [])})
        result.redirects.update({r["from"]: r["to"] for r in query.get("redirects", [])})
        for page in query.get("pages", []):
            key = page.get("pageid") or ("missing", page.get("title"))
            if key not in merged:
                merged[key] = page
                continue
            known = merged[key]
            for name, value in page.items():
                if isinstance(value, list):
                    known.setdefault(name, []).extend(value)
                else:
                    known[name] = value
        if "continue" not in data:
            break
        request = {**request, **data["continue"]}
    result.pages = list(merged.values())
    return result


# ---------------------------------------------------------------------------------------------
# Titles and the test-set exclusion list
# ---------------------------------------------------------------------------------------------


def normalize_title(title: str) -> str:
    """
    Reduces a page title to the form used for comparing titles.

    @param title a Wikipedia page title
    @return the title in NFC, with underscores as spaces, whitespace collapsed and case folded
    """
    title = unicodedata.normalize("NFC", title).replace("_", " ")
    return " ".join(title.split()).casefold()


def core_title(title: str) -> str:
    """
    Normalizes a title and drops a trailing parenthetical qualifier, as in "Cell (biology)".

    @param title a Wikipedia page title
    @return the normalized title without its qualifier
    """
    return re.sub(r"\s*\([^()]*\)$", "", normalize_title(title)) or normalize_title(title)


@lru_cache(maxsize=20_000)
def title_words(title: str, lang: str) -> tuple[str, ...]:
    """
    Splits a title into words: pythainlp's newmm for Thai (no spaces between words), word
    characters for English.

    @param title a normalized title
    @param lang "th" or "en"
    @return the words, without spaces or punctuation
    """
    if lang == "th":
        return tuple(w for w in word_tokenize(title, engine="newmm", keep_whitespace=False)
                     if re.search(r"\w", w))
    return tuple(re.findall(r"\w+", title))


def contains_title(longer: str, shorter: str, lang: str) -> bool:
    """
    Tells whether one title contains another as a run of whole words. Whole words matter in Thai
    too: "เหล็ก" (iron) is a substring of "แม่เหล็ก" (magnet) but not one of its words.

    @param longer the title that may contain the other
    @param shorter the title to look for
    @param lang "th" or "en"
    @return True if the words of shorter appear consecutively in the words of longer
    """
    outer, inner = title_words(longer, lang), title_words(shorter, lang)
    if not inner:
        return False
    return any(outer[i:i + len(inner)] == inner for i in range(len(outer) - len(inner) + 1))


@dataclass(frozen=True)
class ExclusionEntry:
    """
    One title derived from the test set.

    @param lang the wiki the title belongs to
    @param title the title as Wikipedia writes it
    @param kind test, test-redirect, counterpart or counterpart-redirect
    @param test_id the test lesson it comes from
    """

    lang: str
    title: str
    kind: str
    test_id: str


class TestExclusions:
    """
    Every title and page id derived from the test set, and the rules that match candidates to it.

    Exact rules use every derived title, redirects included. The near-duplicate rules compare a
    candidate's own title with the test titles and their counterparts only: redirects include
    odd alternative names ("Earth I" for the Moon, "SDNA" for DNA) that would make fuzzy matching
    exclude unrelated articles.

    @param entries the derived titles
    @param pageids lang -> page id -> test lesson id, for test pages and their counterparts
    """

    __test__ = False  # not a pytest test class, despite the name

    def __init__(self, entries: Iterable[ExclusionEntry], pageids: dict[str, dict[int, str]]) -> None:
        self.entries = sorted(set(entries), key=lambda e: (e.lang, e.test_id, e.kind, e.title))
        self.pageids = {lang: dict(pageids.get(lang, {})) for lang in LANGS}
        self._by_title: dict[str, dict[str, ExclusionEntry]] = {lang: {} for lang in LANGS}
        self._cores: dict[str, dict[str, ExclusionEntry]] = {lang: {} for lang in LANGS}
        for entry in self.entries:
            self._by_title[entry.lang].setdefault(normalize_title(entry.title), entry)
            if entry.kind in ("test", "counterpart"):
                self._cores[entry.lang].setdefault(core_title(entry.title), entry)

    def size(self, lang: str | None = None) -> int:
        """
        @param lang count only this language's titles, or every title if None
        @return the number of distinct derived titles
        """
        return sum(len(self._by_title[l]) for l in LANGS if lang in (None, l))

    def match(self, lang: str, pageid: int | None, title: str, counterpart: str | None = None) -> str | None:
        """
        Checks a candidate against the test set.

        @param lang the candidate's language
        @param pageid the candidate's page id, if known
        @param title the candidate's title
        @param counterpart the candidate's title in the other language, if it has one
        @return why the candidate overlaps the test set, or None if it doesn't
        """
        if pageid is not None and pageid in self.pageids[lang]:
            return f"page id of {self.pageids[lang][pageid]}"
        exact = self._by_title[lang].get(normalize_title(title))
        if exact is not None:
            return f"{exact.kind} of {exact.test_id}"
        if counterpart:
            exact = self._by_title[OTHER_LANG[lang]].get(normalize_title(counterpart))
            if exact is not None:
                return f"counterpart {counterpart!r} is {exact.kind} of {exact.test_id}"
        return self.near_duplicate(lang, title)

    def near_duplicate(self, lang: str, title: str) -> str | None:
        """
        Applies the near-duplicate rules (TITLE_RATIO_THRESHOLD, CONTAINMENT_MIN_LENGTH_SHARE).

        @param lang the title's language
        @param title the title to check
        @return which test title it nearly duplicates, or None
        """
        core = core_title(title)
        cores = self._cores[lang]
        best = process.extractOne(core, cores.keys(), scorer=fuzz.ratio,
                                  score_cutoff=TITLE_RATIO_THRESHOLD)
        if best is not None:
            entry = cores[best[0]]
            return f"similar ({best[1]:.0f}) to {entry.kind} {entry.title!r} of {entry.test_id}"
        for other, entry in cores.items():
            shorter, longer = sorted((core, other), key=len)
            if not shorter or len(shorter) / len(longer) < CONTAINMENT_MIN_LENGTH_SHARE:
                continue
            if contains_title(longer, shorter, lang):
                return f"contains/contained in {entry.kind} {entry.title!r} of {entry.test_id}"
        return None


def batched(items: list, size: int) -> Iterator[list]:
    """
    @param items the list to split
    @param size the largest batch
    @return consecutive slices of at most size items
    """
    for start in range(0, len(items), size):
        yield items[start:start + size]


def build_test_exclusions(http: httpx.Client, topics: list[dict]) -> tuple[TestExclusions, list[str]]:
    """
    Collects the test-set titles, their redirects and their other-language counterparts.

    @param http the client to send requests with
    @param topics the "lessons" list of data/test/topics.yaml
    @return the exclusions, and warnings about test titles the API could not find
    @throws WikiApiError if the API returns an error object
    @throws httpx.HTTPError if a request fails after retries
    """
    entries: list[ExclusionEntry] = []
    pageids: dict[str, dict[int, str]] = {lang: {} for lang in LANGS}
    counterparts: dict[str, list[tuple[str, str]]] = {lang: [] for lang in LANGS}
    warnings: list[str] = []

    def collect(lang: str, wanted: list[tuple[str, str]], kind: str, with_langlinks: bool) -> None:
        for batch in batched(wanted, 50):
            params = {"titles": "|".join(title for title, _ in batch), "redirects": 1,
                      "prop": "info|redirects" + ("|langlinks" if with_langlinks else ""),
                      "rdlimit": "max", "rdnamespace": 0}
            if with_langlinks:
                params.update({"lllang": OTHER_LANG[lang], "lllimit": "max"})
            result = api_query(http, lang, params)
            by_title = {p["title"]: p for p in result.pages}
            for title, test_id in batch:
                entries.append(ExclusionEntry(lang, title, kind, test_id))
                page = by_title.get(result.resolve(title))
                if page is None or page.get("missing"):
                    warnings.append(f"{lang} {kind} {title!r} of {test_id} not found")
                    continue
                entries.append(ExclusionEntry(lang, page["title"], kind, test_id))
                pageids[lang][page["pageid"]] = test_id
                for redirect in page.get("redirects", []):
                    entries.append(ExclusionEntry(lang, redirect["title"], f"{kind}-redirect", test_id))
                for link in page.get("langlinks", []):
                    counterparts[OTHER_LANG[lang]].append((link["title"], test_id))

    for lang in LANGS:
        collect(lang, [(t["title"], t["id"]) for t in topics if t["lang"] == lang], "test", True)
    for lang in LANGS:
        collect(lang, sorted(set(counterparts[lang])), "counterpart", False)
    return TestExclusions(entries, pageids), warnings


# ---------------------------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------------------------


@dataclass
class Candidate:
    """
    An article that may become a passage.

    @param lang "th" or "en"
    @param pageid the page id on that wiki
    @param title the page title
    @param wikitext_bytes the page's wikitext size, a cheap proxy for its text length
    @param subject our subject key, e.g. "biology"
    @param found_in the category, or "search:<query>", that listed it
    @param counterpart its title in the other language, if it has one
    """

    lang: str
    pageid: int
    title: str
    wikitext_bytes: int
    subject: str
    found_in: str
    counterpart: str | None


def _compact(page: dict) -> dict:
    links = page.get("langlinks") or []
    return {
        "ns": page.get("ns"),
        "pageid": page.get("pageid"),
        "title": page.get("title"),
        "length": page.get("length", 0),
        "redirect": bool(page.get("redirect")),
        "disambiguation": "disambiguation" in (page.get("pageprops") or {}),
        "counterpart": links[0]["title"] if links else None,
    }


class ListingCache:
    """
    Category listings and search results on disk, so reruns and dry runs send few requests.

    @param http the client used on a cache miss
    @param lang "th" or "en"
    @param refresh ignore what is cached and list again
    """

    def __init__(self, http: httpx.Client, lang: str, refresh: bool = False) -> None:
        self.http = http
        self.lang = lang
        self.path = CACHE_DIR / f"listings-{lang}.json"
        self.data: dict[str, list[dict]] = {}
        if self.path.exists() and not refresh:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def category(self, category: str) -> list[dict]:
        """
        Lists a category's articles and subcategories.

        @param category the full category title, namespace prefix included
        @return compact page records (ns, pageid, title, length, redirect, disambiguation,
            counterpart); empty if the category doesn't exist
        @throws WikiApiError if the API returns an error object
        @throws httpx.HTTPError if a request fails after retries
        """
        if category not in self.data:
            params = {"generator": "categorymembers", "gcmtitle": category, "gcmnamespace": "0|14",
                      "gcmlimit": "max", "prop": "info|pageprops|langlinks", "ppprop": "disambiguation",
                      "lllang": OTHER_LANG[self.lang], "lllimit": "max"}
            pages = api_query(self.http, self.lang, params, max_requests=MAX_LISTING_REQUESTS).pages
            self._store(category, [_compact(p) for p in pages])
        return self.data[category]

    def search(self, query: str) -> list[dict]:
        """
        Runs a full-text search over articles.

        @param query the search text
        @return compact page records of the top SEARCH_RESULTS hits, best first
        @throws WikiApiError if the API returns an error object
        @throws httpx.HTTPError if a request fails after retries
        """
        key = f"search:{query}"
        if key not in self.data:
            params = {"generator": "search", "gsrsearch": query, "gsrnamespace": 0,
                      "gsrlimit": SEARCH_RESULTS, "prop": "info|pageprops|langlinks",
                      "ppprop": "disambiguation", "lllang": OTHER_LANG[self.lang], "lllimit": "max"}
            pages = api_query(self.http, self.lang, params, max_requests=1).pages
            pages.sort(key=lambda p: p.get("index", 0))
            self._store(key, [_compact(p) for p in pages])
        return self.data[key]

    def _store(self, key: str, pages: list[dict]) -> None:
        self.data[key] = pages
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)


@dataclass
class Discovery:
    """
    What discovery found for one language.

    @param pools subject -> candidates in the order to try them
    @param excluded (subject, candidate, reason) for candidates that overlap the test set
    @param sources subject -> how many categories and searches were opened
    @param errors listings that failed
    """

    pools: dict[str, list[Candidate]]
    excluded: list[tuple[str, Candidate, str]]
    sources: dict[str, Counter]
    errors: list[str]


def interleave(groups: list[list[Candidate]]) -> list[Candidate]:
    """
    Round-robins over groups, so one large subcategory can't fill a subject on its own.

    @param groups candidate lists, each already in the order to try
    @return one list taking the first of every group, then the second, and so on
    """
    out: list[Candidate] = []
    for rank in range(max((len(g) for g in groups), default=0)):
        out.extend(g[rank] for g in groups if rank < len(g))
    return out


def discover(listings: ListingCache, exclusions: TestExclusions, lang: str) -> Discovery:
    """
    Builds each subject's candidate pool for one language.

    Seed categories come first, then their subcategories (one level), then searches, until the
    pool holds POOL_FACTOR times the subject's quota. Within one source, pages with a counterpart
    come first where PREFER_COUNTERPART says so, then longer pages.

    @param listings where category listings and searches come from
    @param exclusions the test-set exclusions
    @param lang "th" or "en"
    @return the pools, the test-overlap exclusions and the sources opened
    """
    seen: set[int] = set()
    seen_categories: set[str] = set()
    found = Discovery(pools={}, excluded=[], sources={}, errors=[])
    for subject, by_lang in SUBJECTS.items():
        sources = by_lang[lang]
        groups: list[list[Candidate]] = []
        opened: Counter = Counter()
        wanted = POOL_FACTOR * sources.quota

        def take(pages: list[dict], found_in: str) -> list[dict]:
            group = []
            for page in pages:
                if (page["ns"] != 0 or page["redirect"] or page["disambiguation"]
                        or page["pageid"] in seen or page["length"] < MIN_WIKITEXT_BYTES[lang]
                        or SKIP_TITLE[lang].search(page["title"])):
                    continue
                seen.add(page["pageid"])
                cand = Candidate(lang, page["pageid"], page["title"], page["length"], subject,
                                 found_in, page["counterpart"])
                reason = exclusions.match(lang, cand.pageid, cand.title, cand.counterpart)
                if reason is not None:
                    found.excluded.append((subject, cand, reason))
                    continue
                group.append(cand)
            group.sort(key=lambda c: (PREFER_COUNTERPART[lang] and c.counterpart is None,
                                      -c.wikitext_bytes, c.pageid))
            groups.append(group)
            return pages

        def pool_size() -> int:
            return sum(len(g) for g in groups)

        subcategories: list[str] = []
        for category in sources.categories:
            try:
                pages = take(listings.category(category), category)
            except (WikiApiError, httpx.HTTPError) as e:
                found.errors.append(f"{lang} {category}: {e}")
                continue
            opened["categories"] += 1
            if not pages:
                found.errors.append(f"{lang} {category}: empty or missing category")
            subs = []
            for page in pages:
                if (page["ns"] != 14 or page["title"] in sources.categories or page["title"] in seen_categories
                        or SKIP_SUBCATEGORY[lang].search(page["title"])):
                    continue
                seen_categories.add(page["title"])
                reason = exclusions.match(lang, None, page["title"].split(":", 1)[-1], page["counterpart"])
                if reason is not None:
                    cand = Candidate(lang, page["pageid"], page["title"], 0, subject, category,
                                     page["counterpart"])
                    found.excluded.append((subject, cand, f"subcategory named after a test topic: {reason}"))
                    continue
                subs.append(page["title"])
            subcategories.extend(subs[:MAX_SUBCATEGORIES_PER_SEED])
        for category in dict.fromkeys(subcategories):
            if pool_size() >= wanted:
                break
            if category in sources.categories:
                continue
            try:
                take(listings.category(category), category)
            except (WikiApiError, httpx.HTTPError) as e:
                found.errors.append(f"{lang} {category}: {e}")
                continue
            opened["subcategories"] += 1
        for query in sources.searches:
            if pool_size() >= wanted:
                break
            try:
                take(listings.search(query), f"search:{query}")
            except (WikiApiError, httpx.HTTPError) as e:
                found.errors.append(f"{lang} search {query!r}: {e}")
                continue
            opened["searches"] += 1
        # Seed categories keep their own order ahead of subcategories and searches.
        seeds = groups[:opened["categories"]]
        found.pools[subject] = interleave(seeds) + interleave(groups[len(seeds):])
        found.sources[subject] = opened
    return found


# ---------------------------------------------------------------------------------------------
# Fetching passages
# ---------------------------------------------------------------------------------------------


def passage_text(title: str, raw: str, lang: str) -> str:
    """
    Cleans a TextExtracts extract into lesson text with the passage budget, not the test one.

    fetch_lessons.to_lesson_text reads its budget from the module constant MAX_CHARS, so we swap
    that constant for the duration of the call instead of copying the function.

    @param title the page title, used as the top heading
    @param raw the plain-text extract with "== Section ==" headings
    @param lang "th" or "en"
    @return Markdown-headed text of at most about MAX_PASSAGE_CHARS characters
    """
    saved = fetch_lessons.MAX_CHARS
    fetch_lessons.MAX_CHARS = {**saved, lang: MAX_PASSAGE_CHARS}
    try:
        return to_lesson_text(title, raw, lang)
    finally:
        fetch_lessons.MAX_CHARS = saved


def thai_letter_share(text: str) -> float:
    """
    @param text any text
    @return the share of its letters that are in Thai script, 0.0 if it has no letters
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum("฀" <= ch <= "๿" for ch in letters) / len(letters)


def make_passage(cand: Candidate, page: dict, exclusions: TestExclusions) -> tuple[dict | None, str | None]:
    """
    Turns a fetched extract into a passage record, or says why it doesn't qualify.

    @param cand the candidate that was fetched
    @param page fetch_lessons.fetch_extract's result: title, url, raw
    @param exclusions the test-set exclusions, rechecked if the page was renamed since listing
    @return (record, None) for a passage, or (None, reason) for a rejected page
    """
    lang = cand.lang
    if normalize_title(page["title"]) != normalize_title(cand.title):
        reason = exclusions.match(lang, None, page["title"], cand.counterpart)
        if reason is not None:
            return None, f"renamed to {page['title']!r}, which overlaps the test set: {reason}"
    text = passage_text(page["title"], page["raw"], lang)
    if len(text) < MIN_PASSAGE_CHARS[lang]:
        return None, f"only {len(text)} chars"
    if lang == "th" and (share := thai_letter_share(text)) < MIN_THAI_LETTER_SHARE:
        return None, f"Thai letter share {share:.2f}"
    record = {
        "id": f"{lang}-{cand.pageid}",
        "lang": lang,
        "source": "wikipedia",
        "title": page["title"],
        "url": page["url"],
        "license": LICENSE,
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chars": len(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "pageid": cand.pageid,
        "category": cand.subject,
        "found_in": cand.found_in,
        "counterpart": cand.counterpart,
        "text": text,
    }
    return record, None


def passage_path(lang: str, pageid: int) -> Path:
    """
    @param lang "th" or "en"
    @param pageid the page id
    @return where that passage is stored
    """
    return PASSAGE_DIR / f"{lang}-{pageid}.json"


def write_json(path: Path, record: dict) -> None:
    """
    Writes a JSON file atomically, so an interrupted run never leaves half a passage behind.

    @param path the destination
    @param record the JSON-serializable value
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_passages() -> list[dict]:
    """
    @return every passage record on disk, without its text
    """
    out = []
    for path in sorted(PASSAGE_DIR.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        record.pop("text", None)
        record["_path"] = path
        out.append(record)
    return out


def load_rejected() -> dict[tuple[str, int], str]:
    """
    @return (lang, pageid) -> reason, for pages an earlier run fetched and rejected
    """
    if not REJECTED_LOG.exists():
        return {}
    with REJECTED_LOG.open(encoding="utf-8", newline="") as f:
        return {(r["lang"], int(r["pageid"])): r["reason"] for r in csv.DictReader(f, delimiter="\t")}


def append_rejected(cand: Candidate, reason: str) -> None:
    """
    Records a rejected page, so later runs don't fetch it again.

    @param cand the rejected candidate
    @param reason why it was rejected
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    new = not REJECTED_LOG.exists()
    with REJECTED_LOG.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        if new:
            writer.writerow(["lang", "pageid", "subject", "title", "reason"])
        writer.writerow([cand.lang, cand.pageid, cand.subject, cand.title, reason])


@dataclass
class FillStats:
    """
    What one language's fetch phase did.

    @param written passages written in this run
    @param rejected pages fetched and rejected in this run
    @param errors pages that failed to fetch (retried on the next run)
    """

    written: int = 0
    rejected: int = 0
    errors: list[str] = field(default_factory=list)


def fill(http: httpx.Client, lang: str, discovery: Discovery, exclusions: TestExclusions) -> FillStats:
    """
    Fetches passages until every subject meets its quota, then tops up the language total from
    subjects that still have candidates. Passages already on disk count and are not fetched again.

    @param http the client to send requests with
    @param lang "th" or "en"
    @param discovery the candidate pools for this language
    @param exclusions the test-set exclusions
    @return counts of what was written and rejected
    """
    stats = FillStats()
    on_disk = [r for r in load_passages() if r["lang"] == lang]
    have = Counter(r["category"] for r in on_disk)
    stored = {r["pageid"] for r in on_disk}
    rejected = load_rejected()
    cursors = {subject: iter(pool) for subject, pool in discovery.pools.items()}

    def take_one(subject: str) -> bool:
        for cand in cursors[subject]:
            if cand.pageid in stored or (lang, cand.pageid) in rejected:
                continue
            try:
                page = fetch_extract(http, lang, cand.title)
                record, reason = make_passage(cand, page, exclusions)
            except LookupError as e:
                record, reason = None, str(e)
            except (httpx.HTTPError, KeyError, ValueError) as e:
                stats.errors.append(f"{lang} {cand.title}: {type(e).__name__}: {e}")
                continue
            if record is None:
                rejected[(lang, cand.pageid)] = reason
                append_rejected(cand, reason)
                stats.rejected += 1
                continue
            write_json(passage_path(lang, cand.pageid), record)
            stored.add(cand.pageid)
            have[subject] += 1
            stats.written += 1
            print(f"  {lang} {subject:<14} {record['chars']:>6} chars  {record['title']}", flush=True)
            return True
        return False

    for subject, by_lang in SUBJECTS.items():
        while have[subject] < by_lang[lang].quota and take_one(subject):
            pass
    target = sum(by_lang[lang].quota for by_lang in SUBJECTS.values())
    exhausted: set[str] = set()
    while sum(have[s] for s in SUBJECTS) < target and len(exhausted) < len(SUBJECTS):
        for subject in SUBJECTS:
            if sum(have[s] for s in SUBJECTS) >= target:
                break
            if subject not in exhausted and not take_one(subject):
                exhausted.add(subject)
    return stats


# ---------------------------------------------------------------------------------------------
# Logs, manifest and report
# ---------------------------------------------------------------------------------------------


def write_tsv(path: Path, header: list[str], rows: Iterable[Iterable[object]]) -> int:
    """
    Writes a tab-separated file.

    @param path the destination
    @param header column names
    @param rows the rows; tabs and newlines inside values are replaced by spaces
    @return the number of rows written
    """
    lines = ["\t".join(header)]
    for row in rows:
        lines.append("\t".join(re.sub(r"[\t\r\n]+", " ", str(v)) for v in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines) - 1


def write_excluded_log(langs: Iterable[str], excluded: list[tuple[str, Candidate, str]]) -> None:
    """
    Replaces this run's languages in EXCLUDED.tsv, keeping rows of languages not run now.

    @param langs the languages discovered in this run
    @param excluded (subject, candidate, reason) rows from this run
    """
    langs = set(langs)
    kept: list[list[str]] = []
    if EXCLUDED_LOG.exists():
        with EXCLUDED_LOG.open(encoding="utf-8", newline="") as f:
            kept = [r for r in csv.reader(f, delimiter="\t")][1:]
        kept = [r for r in kept if r and r[0] not in langs]
    rows = kept + [[c.lang, subject, c.pageid, c.title, c.counterpart or "", reason]
                   for subject, c, reason in excluded]
    write_tsv(EXCLUDED_LOG, ["lang", "subject", "pageid", "title", "counterpart", "reason"], rows)


def prune_overlapping(exclusions: TestExclusions) -> list[str]:
    """
    Deletes passages on disk that overlap the test set under the current rules (they can appear
    when the test set or the rules change), so no later step can train on them.

    @param exclusions the test-set exclusions
    @return a line per deleted passage
    """
    removed = []
    for record in load_passages():
        reason = exclusions.match(record["lang"], record["pageid"], record["title"], record.get("counterpart"))
        if reason is not None:
            record["_path"].unlink()
            removed.append(f"{record['id']} {record['title']}: {reason}")
    return removed


def write_manifest() -> list[dict]:
    """
    Rewrites MANIFEST.tsv from the passages on disk.

    @return the passage records, without text, in manifest order
    """
    records = sorted(load_passages(), key=lambda r: (r["lang"], r["category"], r["pageid"]))
    write_tsv(MANIFEST, ["id", "lang", "category", "pageid", "chars", "sha256", "title", "url"],
              ([r["id"], r["lang"], r["category"], r["pageid"], r["chars"], r["sha256"], r["title"], r["url"]]
               for r in records))
    return records


def char_stats(values: list[int]) -> str:
    """
    @param values passage lengths in characters
    @return a one-line summary: count, min, median, mean, max, total
    """
    if not values:
        return "none"
    return (f"n={len(values)} min={min(values)} median={statistics.median(values):.0f} "
            f"mean={statistics.mean(values):.0f} max={max(values)} total={sum(values)}")


def print_report(records: list[dict], exclusions: TestExclusions, excluded: list[tuple[str, Candidate, str]],
                 transport: PoliteTransport, seconds: float) -> None:
    """
    Prints counts per language and subject, character statistics, exclusions and runtime.

    @param records the passages on disk
    @param exclusions the test-set exclusions
    @param excluded candidates excluded in this run
    @param transport the transport, for request and retry counts
    @param seconds wall time of the run
    """
    counts = Counter((r["category"], r["lang"]) for r in records)
    print(f"\n{'subject':<14} {'th':>4} {'en':>4}   quota th/en")
    for subject, by_lang in SUBJECTS.items():
        print(f"{subject:<14} {counts[subject, 'th']:>4} {counts[subject, 'en']:>4}   "
              f"{by_lang['th'].quota}/{by_lang['en'].quota}")
    total = Counter(r["lang"] for r in records)
    print(f"{'total':<14} {total['th']:>4} {total['en']:>4}")
    for lang in LANGS:
        print(f"chars {lang}: {char_stats([r['chars'] for r in records if r['lang'] == lang])}")
    print(f"exclusion list: {exclusions.size()} titles (th {exclusions.size('th')}, en {exclusions.size('en')}), "
          f"{sum(len(v) for v in exclusions.pageids.values())} page ids")
    kinds = Counter((c.lang, "near-duplicate" if ("similar" in reason or "contains" in reason) else "exact")
                    for _, c, reason in excluded)
    print("excluded candidates this run: " + (", ".join(f"{l} {k} {n}" for (l, k), n in sorted(kinds.items()))
                                              or "none"))
    print(f"requests {transport.requests_sent} (retries {transport.retries}), runtime {seconds:.0f} s")


def set_quota(langs: Iterable[str], quota: int) -> None:
    """
    Raises (or lowers) every subject's quota for some languages, for a larger training pool.

    Only the number changes: discovery still fills each pool to POOL_FACTOR times the quota from
    the same seed categories and searches, and every exclusion rule applies as before.

    @param langs the languages whose quotas change
    @param quota passages wanted per subject
    """
    for by_lang in SUBJECTS.values():
        for lang in langs:
            by_lang[lang] = replace(by_lang[lang], quota=quota)


def main(argv: list[str] | None = None) -> int:
    """
    Command-line entry point.

    @param argv arguments, or None for sys.argv
    @return the process exit code: 0 if every language met its target, 1 otherwise
    """
    ap = argparse.ArgumentParser(description="Fetch Wikipedia passages for training data.")
    ap.add_argument("--lang", choices=LANGS, help="only this language")
    ap.add_argument("--dry-run", action="store_true", help="discover and report pools; fetch nothing")
    ap.add_argument("--refresh", action="store_true", help="list categories again instead of the cache")
    ap.add_argument("--quota", type=int, default=None,
                    help="passages per subject for the chosen language(s), instead of SUBJECTS' "
                         "quotas (same discovery and exclusion rules; e.g. --lang en --quota 16)")
    args = ap.parse_args(argv)
    if args.quota is not None and args.quota < 1:
        ap.error("--quota must be >= 1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    langs = [args.lang] if args.lang else list(LANGS)
    if args.quota is not None:
        set_quota(langs, args.quota)

    started = time.monotonic()
    PASSAGE_DIR.mkdir(parents=True, exist_ok=True)
    topics = yaml.safe_load(TOPICS.read_text(encoding="utf-8"))["lessons"]
    transport = PoliteTransport(httpx.HTTPTransport())
    excluded: list[tuple[str, Candidate, str]] = []
    problems: list[str] = []
    with httpx.Client(headers={"User-Agent": user_agent()}, timeout=HTTP_TIMEOUT_S, transport=transport) as http:
        exclusions, warnings = build_test_exclusions(http, topics)
        problems += warnings
        write_tsv(EXCLUSION_LIST, ["lang", "title", "kind", "test_id"],
                  ([e.lang, e.title, e.kind, e.test_id] for e in exclusions.entries))
        print(f"exclusion list: {exclusions.size()} titles -> {EXCLUSION_LIST.relative_to(ROOT)}")
        for lang in langs:
            found = discover(ListingCache(http, lang, args.refresh), exclusions, lang)
            excluded += found.excluded
            problems += found.errors
            print(f"\n[{lang}] candidate pools (excluded for test overlap: {len(found.excluded)})")
            for subject, pool in found.pools.items():
                opened = found.sources[subject]
                print(f"  {subject:<14} pool {len(pool):>4}  quota {SUBJECTS[subject][lang].quota:>3}  "
                      f"opened {opened['categories']} cats, {opened['subcategories']} subcats, "
                      f"{opened['searches']} searches")
            if args.dry_run:
                continue
            stats = fill(http, lang, found, exclusions)
            problems += stats.errors
            print(f"[{lang}] wrote {stats.written}, rejected {stats.rejected}, errors {len(stats.errors)}")
    write_excluded_log(langs, excluded)
    if not args.dry_run:
        for line in prune_overlapping(exclusions):
            print(f"REMOVED (overlaps test set) {line}")
    records = write_manifest()
    print_report(records, exclusions, excluded, transport, time.monotonic() - started)
    for p in problems:
        print(f"PROBLEM {p}")
    short = [lang for lang in langs if sum(r["lang"] == lang for r in records)
             < sum(by_lang[lang].quota for by_lang in SUBJECTS.values())]
    return 1 if short and not args.dry_run else 0


if __name__ == "__main__":
    sys.exit(main())
