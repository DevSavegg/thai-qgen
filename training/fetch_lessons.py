"""Fetch the frozen test lessons listed in data/test/topics.yaml.

    uv run python training/fetch_lessons.py              # fetch lessons not on disk yet
    uv run python training/fetch_lessons.py --refetch    # fetch everything again

Writes data/test/lessons/<id>.json and data/test/MANIFEST.tsv (id, lang, chars, sha256, title, url).
These lessons are the test set: never train on them or on their source articles.

Source: Thai and English Wikipedia through the TextExtracts API (CC BY-SA 4.0).
OpenStax is deliberately not used: its pages forbid ingesting the books into LLMs
without OpenStax's written permission.

Wikimedia rejects requests whose User-Agent has no contact details (https://w.wiki/4wJS).
Set QGEN_CONTACT to an email or project URL, in the environment or in a git-ignored .env file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
TOPICS = ROOT / "data" / "test" / "topics.yaml"
LESSON_DIR = ROOT / "data" / "test" / "lessons"
MANIFEST = ROOT / "data" / "test" / "MANIFEST.tsv"

API = {"th": "https://th.wikipedia.org/w/api.php", "en": "https://en.wikipedia.org/w/api.php"}
LICENSE = "CC BY-SA 4.0"

# Lesson length budget in characters. Text is cut at a section boundary.
MAX_CHARS = {"th": 9000, "en": 10000}
MIN_CHARS = 2500

# Trailing sections with no lesson content.
DROP_SECTIONS = {
    "th": {"อ้างอิง", "เอกสารอ้างอิง", "ดูเพิ่ม", "ดูเพิ่มเติม", "แหล่งข้อมูลอื่น", "แหล่งข้อมูล",
           "เชิงอรรถ", "หมายเหตุ", "บรรณานุกรม", "อ่านเพิ่มเติม"},
    "en": {"References", "See also", "External links", "Notes", "Further reading", "Bibliography",
           "Sources", "Citations", "Footnotes", "Gallery", "Explanatory notes"},
}
HEADING = re.compile(r"^(={2,})\s*(.*?)\s*\1\s*$")


def fetch_extract(http: httpx.Client, lang: str, title: str) -> dict:
    params = {
        "action": "query", "prop": "extracts|info", "inprop": "url",
        "explaintext": 1, "exsectionformat": "wiki", "redirects": 1,
        "format": "json", "formatversion": 2, "titles": title,
    }
    resp = http.get(API[lang], params=params)
    resp.raise_for_status()
    page = resp.json()["query"]["pages"][0]
    if page.get("missing"):
        raise LookupError(f"no {lang} Wikipedia page titled {title!r}")
    return {"title": page["title"], "url": page["fullurl"], "raw": page.get("extract", "")}


def to_lesson_text(title: str, raw: str, lang: str) -> str:
    """Wiki extract -> '# Title' / '## Section' text, without reference sections, cut to budget."""
    blocks: list[tuple[int, str, str]] = []  # (heading level, heading, body)
    level, heading, body = 1, title, []
    for line in raw.splitlines():
        m = HEADING.match(line)
        if m:
            blocks.append((level, heading, "\n".join(body).strip()))
            level, heading, body = len(m.group(1)), m.group(2), []
        else:
            body.append(line)
    blocks.append((level, heading, "\n".join(body).strip()))

    out: list[str] = []
    size = 0
    pending: list[tuple[int, str]] = []  # empty parent headings, kept if a subsection has text
    dropping_below: int | None = None
    for level, heading, text in blocks:
        if dropping_below is not None and level > dropping_below:
            continue  # subsection of a dropped section
        dropping_below = None
        if heading in DROP_SECTIONS[lang]:
            dropping_below = level
            continue
        text = _tidy(text)
        if not text:
            pending = [p for p in pending if p[0] < level] + [(level, heading)]
            continue
        heads = [f"{'#' * lvl} {h}" for lvl, h in pending if lvl < level]
        pending = []
        piece = "\n\n".join([*heads, f"{'#' * level} {heading}", text])
        if out and size + len(piece) > MAX_CHARS[lang]:
            break
        out.append(piece)
        size += len(piece) + 2
    return "\n\n".join(out) + "\n"


def _tidy(text: str) -> str:
    text = _drop_math(text)
    lines = [line.rstrip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _drop_math(text: str) -> str:
    """Remove '{\\displaystyle ...}' blocks that TextExtracts leaves behind for formulas."""
    out, i = [], 0
    while (j := text.find("{\\displaystyle", i)) != -1:
        out.append(text[i:j])
        depth, k = 0, j
        while k < len(text):
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
            if depth == 0:
                break
        i = k
    out.append(text[i:])
    return "".join(out)


def user_agent() -> str:
    contact = os.environ.get("QGEN_CONTACT")
    env_file = ROOT / ".env"
    if not contact and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "QGEN_CONTACT":
                contact = value.strip().strip("'\"")
    if not contact:
        sys.exit(
            "Wikimedia blocks requests without contact details in the User-Agent "
            "(https://w.wiki/4wJS).\nAdd a line like this to .env in the repo root, then rerun:\n"
            "  QGEN_CONTACT=you@example.com"
        )
    return f"qgen-coursework/0.1 ({contact}) httpx/{httpx.__version__}"


def write_manifest(topics: list[dict]) -> int:
    rows = ["id\tlang\tchars\tsha256\ttitle\turl"]
    for t in topics:
        path = LESSON_DIR / f"{t['id']}.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            rows.append(f"{d['id']}\t{d['lang']}\t{d['chars']}\t{d['sha256']}\t{d['title']}\t{d['url']}")
    MANIFEST.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows) - 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch the frozen test lessons.")
    ap.add_argument("--refetch", action="store_true", help="fetch lessons that already exist too")
    args = ap.parse_args()

    topics = yaml.safe_load(TOPICS.read_text(encoding="utf-8"))["lessons"]
    ids = [t["id"] for t in topics]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        sys.exit(f"duplicate ids in {TOPICS.name}: {dupes}")

    LESSON_DIR.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    with httpx.Client(headers={"User-Agent": user_agent()}, timeout=30) as http:
        for t in topics:
            path = LESSON_DIR / f"{t['id']}.json"
            if path.exists() and not args.refetch:
                continue
            try:
                page = fetch_extract(http, t["lang"], t["title"])
            except (LookupError, httpx.HTTPError) as e:
                problems.append(f"{t['id']}: {e}")
                continue
            text = to_lesson_text(page["title"], page["raw"], t["lang"])
            if len(text) < MIN_CHARS:
                problems.append(f"{t['id']}: only {len(text)} chars after cleaning, pick a longer article")
                continue
            lesson = {
                "id": t["id"],
                "lang": t["lang"],
                "source": "wikipedia",
                "title": page["title"],
                "url": page["url"],
                "license": LICENSE,
                "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "chars": len(text),
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "text": text,
            }
            path.write_text(json.dumps(lesson, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"  {t['id']:<28} {len(text):>6} chars  {page['title']}")
            time.sleep(0.2)

    orphans = sorted({p.stem for p in LESSON_DIR.glob("*.json")} - set(ids))
    count = write_manifest(topics)
    print(f"\n{count}/{len(topics)} lessons in {MANIFEST.relative_to(ROOT)}")
    if orphans:
        print(f"not in topics.yaml (delete if unwanted): {', '.join(orphans)}")
    for p in problems:
        print(f"PROBLEM {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
