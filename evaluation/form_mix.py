"""
Question-form mix: how often generated stems ask What, Which, Why, How, When, Where, Who, How much.

    uv run python evaluation/form_mix.py
    uv run python evaluation/form_mix.py --root . --library data/library

It counts the sets made in the app (the library database), the cloud scorecard runs per setup,
the training items in data/sft/items/ and the fine-tuning rows in data/sft/train.jsonl. Each
stem is classified by its question word: in English the first question word of the last sentence
that ends with "?", in Thai the question words that usually close the sentence (เพราะเหตุใด,
อย่างไร, เมื่อใด, ที่ใด, ใคร, เท่าใด, ข้อใด, อะไร). The measured mix is in
docs/design/question-forms.md.

The rules live in backend/qgen/forms.py (qgen.forms.classify), shared with the form check, the scorecard
and the training rows' labels, so every count agrees. "Which of the following" counts as which,
and "What happens if ..." as what_if.
"""

from __future__ import annotations

import argparse
import glob
import json
import sqlite3
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from qgen.forms import classify, is_thai  # noqa: E402,F401  (is_thai: the script's old helper)

def stems_in(value: object) -> Iterator[str]:
    """
    Finds question stems anywhere in a parsed JSON value, including JSON strings that hold items.

    @param value a parsed JSON value (an item, a run file, a training row)
    @return an iterator over the stems found
    """
    if isinstance(value, dict):
        stem = value.get("stem") or value.get("question")
        item_keys = ("options", "distractors", "correct_answer", "answer_index")
        if isinstance(stem, str) and any(key in value for key in item_keys):
            yield stem
            return
        for child in value.values():
            yield from stems_in(child)
    elif isinstance(value, list):
        for child in value:
            yield from stems_in(child)
    elif isinstance(value, str) and value.lstrip().startswith("{") and '"items"' in value:
        try:
            yield from stems_in(json.loads(value))
        except json.JSONDecodeError:
            return


def mix_lines(name: str, stems: Iterable[str]) -> list[str]:
    """
    Formats the form mix of one source, one line per language.

    @param name the source's label
    @param stems the source's question stems
    @return the report lines (none for an empty source)
    """
    counts = {"en": Counter(), "th": Counter()}
    for stem in stems:
        lang, form = classify(stem)
        counts[lang][form] += 1
    lines = []
    for lang in ("en", "th"):
        n = sum(counts[lang].values())
        if n:
            mix = ", ".join(f"{form} {100 * c / n:.0f}%" for form, c in counts[lang].most_common())
            lines.append(f"{name:32s} {lang} n={n:5d}  {mix}")
    return lines


def jsonl_stems(path: Path) -> list[str]:
    """
    Reads every stem from a JSON-lines file, skipping lines that do not parse.

    @param path the .jsonl file
    @return the stems in file order
    """
    stems: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                stems.extend(stems_in(json.loads(line)))
            except json.JSONDecodeError:
                continue
    return stems


def main(argv: list[str] | None = None) -> int:
    """
    Prints the form mix of every source that exists under the project root.

    @param argv command-line arguments, or None for sys.argv
    @return the exit status
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--root", type=Path, default=Path("."), help="project root")
    parser.add_argument("--library", type=Path, default=Path("data/library"),
                        help="library directory, relative to --root")
    args = parser.parse_args(argv)
    root: Path = args.root
    lines: list[str] = []
    database = root / args.library / "library.sqlite"
    if database.exists():
        with sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True) as con:
            rows = con.execute("SELECT item FROM items").fetchall()
        lines += mix_lines("sets made in the app", (json.loads(r[0])["stem"] for r in rows))
    for setup_dir in sorted((root / "runs/scorecard-cloud/runs/scorecard").glob("*")):
        stems = []
        for run in setup_dir.glob("*.json"):
            data = json.loads(run.read_text(encoding="utf-8"))
            stems += [it["item"]["stem"] for it in data.get("items", [])
                      if isinstance(it.get("item"), dict)]
        lines += mix_lines(f"scorecard {setup_dir.name}", stems)
    for items_file in sorted(glob.glob(str(root / "data/sft/items/*.jsonl"))):
        lines += mix_lines(f"items/{Path(items_file).name}", jsonl_stems(Path(items_file)))
    train = root / "data/sft/train.jsonl"
    if train.exists():
        lines += mix_lines("train.jsonl (fine-tune)", jsonl_stems(train))
    print("\n".join(lines) if lines else "no generated questions found under " + str(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
