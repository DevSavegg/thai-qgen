"""
Builds the fine-tuning files from the source item records: decontaminate against the test set,
dedupe, check, pack, split by passage, format as TRL prompt-completion rows, and write the data
card. It also decides whether the set is ready to train on.

    uv run python training/build_sft.py
    uv run python training/build_sft.py --val-share 0.05 --seed 0
    uv run python training/build_sft.py --allow-not-ready     # plumbing runs on too little Thai data
    uv run python training/check_sft_data.py \\
        --train data/sft/train.jsonl --val data/sft/val.jsonl --ollama-model none

Steps:

1. Read every data/sft/items/*.jsonl (source item records, docs/design/design.md "Training data"). A
   record holds one question type and option count (its `type` and `n_options`, default single
   with four options) and says whether its teacher thought (`thinking`, default false). Each item
   is validated with that type's model (qgen.schema.parse_generated); an invalid item, or one of
   another type or option count than its record, is counted and dropped. A line that is not JSON
   (a torn write) is counted and skipped.
2. Decontaminate against the 40 frozen test lessons (data/test/lessons). A record is dropped when:
   - title: its title equals a test lesson title, or a title in the passages' exclusion list
     (data/sft/passages/EXCLUSION_LIST.tsv: test titles, their redirects and other-language
     counterparts), case and spacing ignored;
   - hash: a line of its passage (HASH_MIN_CHARS or longer once normalized) is a line of a test
     lesson;
   - n-gram: its passage plus item text shares at least NGRAM_MIN_SHARED n-grams with the test
     lessons of its language: NGRAM_N-word n-grams in English, THAI_SHINGLE_CHARS-character
     shingles (spaces removed) in Thai.
3. Dedupe: a record whose passage, question type and option count were seen before is merged into
   the first one (records of other types on the same passage stay apart: a row asks for one type);
   an item whose stem (statement) and keys match an earlier item's (qgen.ground.match_key) is
   dropped.
4. Check every item with the app's own code checks (docs/design/decisions.md: the same check code
   filters training data). Evidence that is not an exact copy of the passage is replaced by the passage
   text it matches (qgen.ground.copied_evidence), so the fine-tune learns to copy word for word;
   then an item failing evidence or a surface check (qgen.checks.check_surface) is dropped.
   Every single-answer item is then labelled with its stem's question form (qgen.forms.classify:
   "Why ...?" is why), so its prompt asks for the form its completion has; a stem with no form
   (a yes/no question, a fill-in) gets none.
5. Pack: SciQ passages are short and hold one question, while the app asks one call for 1 to 4
   items on a 300-1,200-token chunk, so SciQ records are joined into rows of 1-4 items
   (PACK_ITEMS_MIX, at most PACK_MAX_TOKENS), items ordered from the lowest Bloom's level up as
   the planner orders a chunk's slots. Then at most SOURCE_MAX_ROWS rows per source are kept, and
   SciQ What questions are dropped (in a seeded order: whole rows of nothing but What first,
   then the What items of mixed rows) until What is at most MAX_EN_WHAT_SHARE of the English
   single-answer items: SciQ is 80% What with no Why, and the fine-tune copied that habit.
6. Split by passage: all records of one source document share a split (document_id, else the
   passage_id), and so do a Thai passage and the English passage named as its counterpart. Within
   each (source, language) stratum, VAL_SHARE of the records go to val, by whole groups in a
   seeded order.
7. Format: the prompt is qgen.prompts.generation_messages(style="short") on a Chunk holding the
   record's passage, with one slot per target item taken from the item's Bloom's level,
   difficulty, question type and option count (and, for true/false, whether it is true), so the
   request always matches the answer: the same function the app serves the fine-tune with. The
   completion is the item set's JSON, each item's keys in the order Ollama makes the model write
   them (qgen.prompts.field_order, "sorted"), ensure_ascii=False. Rows carry type, n_options,
   thinking, document_id and split_group, and are shuffled with the seed so the first rows of a
   file (train_lora's template check, --smoke) mix sources and languages.
8. Readiness (readiness_problems): the fine-tune is a Thai generator, so the set is not ready
   while it has fewer than MIN_THAI_TRAIN_ROWS Thai train rows, fewer than MIN_THAI_VAL_ROWS Thai
   val rows (eval loss could not show Thai at all) or a Thai share under MIN_THAI_ROW_SHARE; and,
   since the app serves every question type, while a type has fewer than MIN_TYPE_TRAIN_ROWS train
   rows or a Thai share under MIN_THAI_TYPE_SHARE, or an option count the app accepts has fewer
   than MIN_OPTION_TRAIN_ROWS.
9. Write data/sft/train.jsonl, data/sft/val.jsonl, data/sft/build_stats.json and
   training/cards/data_card.md (readiness, sources, licences, counts, Bloom's mix, decontamination,
   checks, token lengths). A set that is not ready is still written, marked NOT READY in the
   stats and the card, and the script exits 2 unless --allow-not-ready; check_sft_data.py refuses
   it the same way.

Token lengths are counted with the generator's tokenizer from the local Hugging Face cache, with the
ChatML render written out by hand (Typhoon 2.5's template; jinja2 is not a project dependency). If
the tokenizer is not cached, qgen.text.estimate_tokens is used and the card says so.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]

from pydantic import ValidationError  # noqa: E402

from qgen.checks import REJECT, check_evidence, check_surface  # noqa: E402
from qgen.forms import FORM_ORDER, classify, stem_form  # noqa: E402
from qgen.ground import copied_evidence, match_key  # noqa: E402
from qgen.pipeline import CHUNK_MAX_TOKENS  # noqa: E402
from qgen.planner import DEFAULT_MAX_PER_CHUNK, Slot  # noqa: E402
from qgen.prompts import FIELD_ORDER, PROMPT_VERSION, field_order, generation_messages  # noqa: E402
from qgen.schema import (  # noqa: E402
    DEFAULT_OPTIONS,
    OPTION_LIMITS,
    Bloom,
    Difficulty,
    GeneratedItem,
    GeneratedMCQ,
    GeneratedMulti,
    GeneratedTrueFalse,
    MCQItem,
    QuestionType,
    as_written,
    parse_generated,
)
from qgen.text import Chunk, detect_language, estimate_tokens, normalize, words  # noqa: E402

ITEMS_DIR = ROOT / "data" / "sft" / "items"
"""Where the source item records live, one *.jsonl per source."""

TEST_DIR = ROOT / "data" / "test" / "lessons"
"""The frozen test lessons; nothing from them may reach the training files."""

PASSAGE_DIR = ROOT / "data" / "sft" / "passages"
"""Wikipedia passages (training/fetch_passages.py): their counterparts link Thai and English pages."""

EXCLUSION_LIST = PASSAGE_DIR / "EXCLUSION_LIST.tsv"
"""Test titles with their redirects and counterparts, written by training/fetch_passages.py."""

OUT_DIR = ROOT / "data" / "sft"
"""Where train.jsonl, val.jsonl and build_stats.json go."""

DATA_CARD = ROOT / "training" / "cards" / "data_card.md"
"""The data card this script writes."""

TOKENIZER_REPO = "typhoon-ai/typhoon2.5-qwen3-4b"
"""Tokenizer used for the token statistics (the model the fine-tune trains)."""

VAL_SHARE = 0.05
"""Share of each (source, language) stratum's records that go to val."""

MIN_STRATUM_FOR_VAL = 20
"""A stratum with fewer records than this goes to train only: a val of one or two records says nothing."""

NGRAM_N = 8
"""Word n-gram size for the English overlap check (qgen.text.words tokens)."""

THAI_SHINGLE_CHARS = 60
"""
Character shingle size for the Thai overlap check, on the text with every space removed.

A newmm 8-gram is often one transliterated name or term ("ด มี ตรี เมน เด เล เย ฟ", a royal name),
so the word rule dropped clean Thai chunks, our scarcest data, for mentioning a name. Measured
over the 220 Thai Wikipedia passages against the 20 Thai test lessons: 30-character shingles match
32 passages, 40 match 7, 45 match 3, 50 match 2 and 60 match none; every match from 45 up is a
royal name (พระบาทสมเด็จพระมงกุฎเกล้าเจ้าอยู่หัว... is about 50 characters on its own). A copied test
sentence of L characters still shares L - 59 of them, and the line hash catches copied lines.
"""

NGRAM_MIN_SHARED = 1
"""
Shared n-grams with the test lessons at or above which a record is dropped.

1 means any shared n-gram drops the record. It is strict on purpose: a dropped training record
costs little, a leaked test sentence makes the scorecard meaningless. The build stats list the
dropped records' shared n-grams, so a false positive (a stock phrase) can be checked by hand.
"""

HASH_MIN_CHARS = 40
"""Shortest normalized line whose hash is compared with the test lessons' lines (shorter lines are headings and stock phrases)."""

PACK_SOURCES = ("sciq",)
"""Sources whose short one-question records are packed into multi-item rows."""

PACK_ITEMS_MIX = {1: 0.15, 2: 0.25, 3: 0.35, 4: 0.25}
"""
Share of packed rows asking for 1, 2, 3 and 4 items. The app asks one call for 1 to
qgen.planner.DEFAULT_MAX_PER_CHUNK (4) items, and 3 most often (10 items on a 3-4 chunk lesson;
training/distill.py writes 3 per chunk), so rows of one SciQ question alone would never teach the
model to write several distinct items on one excerpt.
"""

PACK_MAX_TOKENS = CHUNK_MAX_TOKENS
"""Largest packed passage, in estimated tokens: the app's largest chunk (qgen.pipeline)."""

SOURCE_MAX_ROWS = {"sciq": 1000}
"""
Most rows kept per source, by a seeded sample of whole rows. SciQ is English recall: uncapped, it
was 2,845 of 2,851 train rows (94% "remember") next to 4 Thai rows, so it would decide what the
Thai generator learns. 1,000 rows next to MIN_THAI_TRAIN_ROWS Thai rows keeps Thai near a quarter.
"""

MIN_THAI_TRAIN_ROWS = 300
"""Fewest Thai train rows a set needs before it is ready to train (readiness_problems)."""

MIN_THAI_VAL_ROWS = 10
"""Fewest Thai val rows: without them eval loss cannot show how the model does on Thai."""

MIN_THAI_ROW_SHARE = 0.2
"""Smallest share of Thai rows in train; below it English rows decide what the model learns."""

MIN_TYPE_TRAIN_ROWS = 50
"""
Fewest train rows of each question type: the app serves single, multi and true/false, and a type
the fine-tune barely saw would be served a prompt it was never trained on.
"""

MIN_THAI_TYPE_SHARE = 0.3
"""
Smallest Thai share of each question type's train rows, so no type is learnt from English alone
(the DeepSeek source is 65% Thai; SciQ adds English single-answer rows).
"""

MIN_OPTION_TRAIN_ROWS = 20
"""Fewest train rows of each option count the app accepts (single 2-6, multi 3-6, true/false 2)."""

MAX_EN_WHAT_SHARE = 0.40
"""
Largest share of "What" among the English single-answer items of the set (docs/design/question-forms.md):
SciQ What questions are dropped until it holds (downsample_what). Measured before: the English
training rows were 80% What and 0% Why (SciQ), and the fine-tune's English stems 86% What.
"""

LICENSES = {
    "sciq": "CC BY-NC 3.0 (allenai/sciq, train split)",
    "selfgen": "CC BY-SA 4.0 (Wikipedia passages; items generated from them)",
    "deepseek": "CC BY-SA 4.0 (Wikipedia passages; items written by deepseek-v4-pro, whose "
                "outputs the DeepSeek Open Platform Terms, effective 2026-04-29, section 4.2, "
                "allow for training other models, model distillation included)",
}
"""Licence of each source, for the data card; a record's own `license` field wins."""


@dataclass
class SourceRecord:
    """
    One source item record, after validation.

    @param source the source name (sciq, selfgen, ...)
    @param passage_id the record's passage id (a chunk id for selfgen)
    @param group_key the id of the whole source document, for the split
    @param lang "th" or "en"
    @param title the source document's title, or None
    @param heading the passage's section heading, or None
    @param passage the passage text, normalized
    @param items the validated items, text fields normalized; all of question_type and n_options
    @param license the record's licence
    @param file the items file it came from
    @param question_type the record's question type
    @param n_options the record's option count
    @param thinking whether the teacher wrote the items in thinking mode
    @param cost_usd what the record cost to make (DeepSeek records), else 0
    @param generator the model that wrote the items, if the record says
    """

    source: str
    passage_id: str
    group_key: str
    lang: str
    title: str | None
    heading: str | None
    passage: str
    items: list[GeneratedItem]
    license: str
    file: str
    question_type: QuestionType = QuestionType.SINGLE
    n_options: int = DEFAULT_OPTIONS
    thinking: bool = False
    cost_usd: float = 0.0
    generator: str | None = None


@dataclass
class TestSet:
    """
    What decontamination compares against.

    @param titles normalized titles that must not appear (test titles, redirects, counterparts)
    @param line_hashes hashes of the test lessons' normalized lines
    @param ngrams per language, the test lessons' overlap units (English word n-grams, Thai
        character shingles)
    """

    titles: set[str]
    line_hashes: set[str]
    ngrams: dict[str, set[tuple[str, ...] | str]]


@dataclass
class BuildStats:
    """
    Counts for the data card and build_stats.json.

    @param read records and items read per "source/lang" stratum
    @param bad_lines lines that were not JSON (a torn write), per file
    @param invalid_items items that failed validation (or had another type or option count than
        their record), per source
    @param decontaminated records dropped per rule and source
    @param shared_ngram_examples a few shared n-grams of dropped records, for a manual check
    @param duplicate_passages records whose passage repeated an earlier one (items merged into it), per source
    @param duplicate_items items dropped as repeated stem + key, per source
    @param evidence_copied items whose evidence was replaced by the exact passage text, per source
    @param failed_checks items dropped by a failed reject check, per source and check name
    @param packed rows built by packing, per source, and how many records went into them
    @param capped rows dropped by SOURCE_MAX_ROWS, per source
    @param what_downsampled SciQ "What" rows and items dropped for MAX_EN_WHAT_SHARE, and the
        English What share before and after
    """

    read: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    bad_lines: Counter = field(default_factory=Counter)
    invalid_items: Counter = field(default_factory=Counter)
    decontaminated: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    shared_ngram_examples: list[dict[str, Any]] = field(default_factory=list)
    duplicate_passages: Counter = field(default_factory=Counter)
    duplicate_items: Counter = field(default_factory=Counter)
    evidence_copied: Counter = field(default_factory=Counter)
    failed_checks: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    packed: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    capped: Counter = field(default_factory=Counter)
    what_downsampled: dict[str, Any] = field(default_factory=dict)


def norm_title(title: str | None) -> str:
    """
    @param title a title, or None
    @return the title normalized, case folded, with spaces and underscores removed ("" for None)
    """
    if not title:
        return ""
    return "".join(normalize(title).replace("_", " ").casefold().split())


def line_hash(line: str) -> str:
    """
    @param line one line of text
    @return the SHA-256 of the line normalized, case folded and with whitespace collapsed
    """
    flat = " ".join(normalize(line).casefold().split())
    return hashlib.sha256(flat.encode("utf-8")).hexdigest()


def long_lines(text: str) -> list[str]:
    """
    @param text a passage or lesson
    @return its lines that are at least HASH_MIN_CHARS long once whitespace is collapsed
    """
    return [line for line in text.split("\n") if len(" ".join(line.split())) >= HASH_MIN_CHARS]


def ngrams(text: str, lang: str, n: int = NGRAM_N) -> set[tuple[str, ...] | str]:
    """
    @param text any text
    @param lang "th" or "en", which overlap unit to use
    @param n the English n-gram size
    @return English: the set of word n-grams (lower-cased words); Thai: the set of
            THAI_SHINGLE_CHARS-character shingles of the case-folded text with spaces removed
    """
    if lang == "th":
        flat = "".join(normalize(text).casefold().split())
        size = THAI_SHINGLE_CHARS
        return {flat[i : i + size] for i in range(len(flat) - size + 1)}
    tokens = [token.casefold() for token in words(text, lang)]
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def show_gram(gram: tuple[str, ...] | str) -> str:
    """
    @param gram an English word n-gram or a Thai shingle
    @return it as text, for the build stats
    """
    return gram if isinstance(gram, str) else " ".join(gram)


def load_test_set(test_dir: Path = TEST_DIR, exclusion_list: Path = EXCLUSION_LIST) -> TestSet:
    """
    Loads the test lessons' titles, line hashes and n-grams.

    @param test_dir the folder of test lesson JSON files
    @param exclusion_list the passages' exclusion list (titles column), if it exists
    @return the test set
    @throws FileNotFoundError if test_dir holds no lessons
    """
    lessons = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(test_dir.glob("*.json"))]
    if not lessons:
        raise FileNotFoundError(f"no test lessons in {test_dir}")
    titles = {norm_title(lesson.get("title")) for lesson in lessons} - {""}
    if exclusion_list.exists():
        with exclusion_list.open(encoding="utf-8", newline="") as f:
            titles |= {norm_title(row["title"]) for row in csv.DictReader(f, delimiter="\t")} - {""}
    line_hashes: set[str] = set()
    grams: dict[str, set[tuple[str, ...] | str]] = defaultdict(set)
    for lesson in lessons:
        text = normalize(lesson["text"])
        lang = lesson.get("lang") or detect_language(text)
        line_hashes |= {line_hash(line) for line in long_lines(text)}
        grams[lang] |= ngrams(text, lang)
    return TestSet(titles, line_hashes, dict(grams))


def read_records(items_dir: Path, stats: BuildStats) -> list[SourceRecord]:
    """
    Reads and validates every source item record.

    @param items_dir the folder of *.jsonl record files
    @param stats where read, bad-line and invalid counts go
    @return the records with at least one valid item, in file then line order
    """
    records = []
    for path in sorted(items_dir.glob("*.jsonl")):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                raw = None
            if not isinstance(raw, dict) or not {"passage", "passage_id"} <= set(raw):
                stats.bad_lines[path.name] += 1
                print(f"warning: {path.name} line {line_no} is not a source item record "
                      "(a torn write?); skipped", file=sys.stderr)
                continue
            source = raw.get("source") or path.stem
            passage = normalize(raw["passage"])
            lang = raw.get("lang") or detect_language(passage)
            stratum = f"{source}/{lang}"
            stats.read[stratum]["records"] += 1
            qtype, n_options = record_type(raw)
            items = []
            for item in raw.get("items", []):
                stats.read[stratum]["items"] += 1
                try:
                    parsed = parse_generated(item)
                except (ValidationError, ValueError):
                    stats.invalid_items[source] += 1
                    continue
                if (parsed.question_type, parsed.n_options) != (qtype, n_options):
                    stats.invalid_items[source] += 1
                    continue
                items.append(normalized_item(parsed))
            if not items:
                continue
            records.append(SourceRecord(
                source=source,
                passage_id=raw["passage_id"],
                group_key=raw.get("document_id") or raw["passage_id"].split("#")[0],
                lang=lang,
                title=raw.get("title"),
                heading=raw.get("heading"),
                passage=passage,
                items=items,
                license=raw.get("license") or LICENSES.get(source, "unknown"),
                file=path.name,
                question_type=qtype,
                n_options=n_options,
                thinking=bool(raw.get("thinking", False)),
                cost_usd=float(raw.get("cost_usd") or 0.0),
                generator=raw.get("generator"),
            ))
    return records


def record_type(raw: dict[str, Any]) -> tuple[QuestionType, int]:
    """
    @param raw a source item record
    @return its question type and option count: the record's `type` and `n_options`, else those of
            its first item, else single with four options (records from before question types)
    """
    if raw.get("type"):
        qtype = QuestionType(raw["type"])
        default = 2 if qtype is QuestionType.TRUE_FALSE else DEFAULT_OPTIONS
        return qtype, int(raw.get("n_options") or default)
    first = (raw.get("items") or [None])[0]
    try:
        parsed = parse_generated(first)
    except (ValidationError, ValueError):
        return QuestionType.SINGLE, DEFAULT_OPTIONS
    return parsed.question_type, parsed.n_options


def normalized_item(item: GeneratedItem) -> GeneratedItem:
    """
    @param item a validated item of any type
    @return the same item (same class) with every text field passed through qgen.text.normalize,
            the form the app shows the model (lesson text is normalized before chunking)
    """
    fields = item.model_dump()
    for name, value in fields.items():
        if isinstance(value, str) and name not in ("bloom", "difficulty"):
            fields[name] = normalize(value)
        elif isinstance(value, list):
            fields[name] = [normalize(v) for v in value]
    return type(item).model_validate(fields)


def item_texts(item: GeneratedItem) -> list[str]:
    """
    @param item an item of any type
    @return its model-written texts: stem or statement, answers, evidence and rationale
    """
    if isinstance(item, GeneratedTrueFalse):
        return [item.statement, item.evidence, item.rationale]
    keys = item.correct_answers if isinstance(item, GeneratedMulti) else [item.correct_answer]
    return [item.stem, *keys, *item.distractors, item.evidence, item.rationale]


def item_key(item: GeneratedItem) -> tuple[str, ...]:
    """
    @param item an item of any type
    @return what makes two items the same: its type, its stem (statement) and its keys (a
            true/false item's truth), as qgen.ground.match_key text
    """
    if isinstance(item, GeneratedTrueFalse):
        return ("true_false", match_key(item.statement), str(item.is_true))
    keys = item.correct_answers if isinstance(item, GeneratedMulti) else [item.correct_answer]
    return (item.question_type.value, match_key(item.stem),
            "|".join(sorted(match_key(k) for k in keys)))


def record_text(record: SourceRecord) -> str:
    """
    @param record a source record
    @return its passage and every item's text, for the n-gram check
    """
    parts = [record.passage]
    for item in record.items:
        parts += item_texts(item)
    return "\n".join(parts)


def contamination(record: SourceRecord, test: TestSet) -> tuple[str | None, list[tuple[str, ...] | str]]:
    """
    Decides whether a record overlaps the test set.

    @param record a source record
    @param test the test set
    @return the first rule that matched ("title", "hash" or "ngram"), or None if clean, and the
            shared n-grams (empty unless the rule is "ngram")
    """
    if record.title and norm_title(record.title) in test.titles:
        return "title", []
    if any(line_hash(line) in test.line_hashes for line in long_lines(record.passage)):
        return "hash", []
    shared = ngrams(record_text(record), record.lang) & test.ngrams.get(record.lang, set())
    if len(shared) >= NGRAM_MIN_SHARED:
        return "ngram", sorted(shared, key=show_gram)
    return None, []


def decontaminate(records: list[SourceRecord], test: TestSet, stats: BuildStats) -> list[SourceRecord]:
    """
    @param records source records
    @param test the test set
    @param stats where the counts per rule and source go
    @return the records that don't overlap the test set
    """
    clean = []
    for record in records:
        rule, shared = contamination(record, test)
        if rule is None:
            clean.append(record)
            continue
        stats.decontaminated[record.source][rule] += 1
        if shared and len(stats.shared_ngram_examples) < 20:
            stats.shared_ngram_examples.append({
                "passage_id": record.passage_id, "shared": len(shared),
                "examples": [show_gram(gram) for gram in shared[:3]],
            })
    return clean


def dedupe(records: list[SourceRecord], stats: BuildStats) -> list[SourceRecord]:
    """
    Drops repeated items (same type, stem and keys) and merges records that repeat a passage.

    A record whose passage (compared by qgen.ground.match_key), question type and option count
    were seen before gives its new items to the first such record, so one passage of one type is
    one training row; records of other types on the same passage stay rows of their own (one row
    asks for one type). The split keeps a document's rows together.

    @param records source records, in reading order
    @param stats where the duplicate counts go
    @return the records that still have at least one item, in reading order
    """
    by_passage: dict[str, SourceRecord] = {}
    seen_items: set[tuple[str, ...]] = set()
    kept = []
    for record in records:
        items = []
        for item in record.items:
            key = item_key(item)
            if key in seen_items:
                stats.duplicate_items[record.source] += 1
                continue
            seen_items.add(key)
            items.append(item)
        passage_key = hashlib.sha256(
            f"{record.question_type.value}:{record.n_options}:{match_key(record.passage)}"
            .encode("utf-8")).hexdigest()
        first = by_passage.get(passage_key)
        if first is not None:
            stats.duplicate_passages[record.source] += 1
            first.items.extend(items)
            continue
        if items:
            record.items = items
            by_passage[passage_key] = record
            kept.append(record)
    return kept


def passage_chunk(record: SourceRecord) -> Chunk:
    """
    @param record a source record
    @return a Chunk holding the record's whole passage, as the prompt and the checks see it
    """
    return Chunk(
        lesson_id=record.passage_id, index=0, start=0, end=len(record.passage),
        text=record.passage, heading=record.heading,
        n_tokens=estimate_tokens(record.passage, record.lang),
    )


def check_items(records: list[SourceRecord], stats: BuildStats) -> list[SourceRecord]:
    """
    Runs the app's code checks on every item, after making its evidence an exact copy.

    Evidence that is not a substring of the passage becomes the passage text it matches
    (qgen.ground.copied_evidence). Then evidence (qgen.checks.check_evidence) and the surface
    checks (language, banned_option, length_cue, stem_echo) run, and an item failing any reject
    check is dropped, so no training target is an item the app itself would reject.

    @param records source records
    @param stats where copied-evidence and failed-check counts go
    @return the records that still have at least one item, in order
    """
    kept = []
    for record in records:
        chunk = passage_chunk(record)
        items = []
        for item in record.items:
            exact = copied_evidence(item.evidence, chunk, record.lang)
            if exact is not None and exact != item.evidence:
                stats.evidence_copied[record.source] += 1
                item = item.model_copy(update={"evidence": exact})
            mcq = item_as_mcq(item, record.lang)
            evidence, _ = check_evidence(mcq, chunk, record.lang)
            failed = [c.name for c in [evidence, *check_surface(mcq, record.lang)]
                      if not c.passed and c.severity == REJECT]
            for name in failed:
                stats.failed_checks[record.source][name] += 1
            if failed:
                stats.failed_checks[record.source]["items_dropped"] += 1
                continue
            items.append(labelled(item))
        if items:
            record.items = items
            kept.append(record)
    return kept


def labelled(item: GeneratedItem) -> GeneratedItem:
    """
    @param item a target item
    @return a single-answer item with its form set to its stem's form (qgen.forms.stem_form; None
            for a stem without one), so its training prompt asks for the form its completion
            has; other types unchanged
    """
    if not isinstance(item, GeneratedMCQ):
        return item
    return item.model_copy(update={"form": stem_form(item.stem)})


def item_as_mcq(item: GeneratedItem, lang: str | None = None) -> MCQItem:
    """
    @param item a target item of any type
    @param lang the record's language (a true/false item's options), or None to detect it
    @return the same item as an MCQItem with the keys first, for qgen.checks (order is irrelevant)
    """
    return as_written(item, lang=lang)


def pack_records(records: list[SourceRecord], *, seed: int, stats: BuildStats) -> list[SourceRecord]:
    """
    Joins the short records of PACK_SOURCES into rows of 1-4 items, as the app asks for.

    Records are taken in a seeded order; each row draws its item count from PACK_ITEMS_MIX and
    takes whole records while the items fit that count and the joined passage (blank lines between)
    fits PACK_MAX_TOKENS. A row's items go from the lowest Bloom's level up, the planner's order.

    @param records source records
    @param seed seed for the record order and the row sizes
    @param stats where the packed row counts go
    @return the records of other sources unchanged, then the packed rows
    """
    rng = random.Random(seed)
    sizes, shares = zip(*PACK_ITEMS_MIX.items())
    result = [r for r in records if r.source not in PACK_SOURCES]
    for source in PACK_SOURCES:
        pool = sorted((r for r in records if r.source == source), key=lambda r: r.passage_id)
        rng.shuffle(pool)
        position = 0
        while position < len(pool):
            target = min(rng.choices(sizes, shares)[0], DEFAULT_MAX_PER_CHUNK)
            group = [pool[position]]
            position += 1
            while position < len(pool):
                candidate = pool[position]
                n_items = sum(len(r.items) for r in group) + len(candidate.items)
                passage = "\n\n".join([*(r.passage for r in group), candidate.passage])
                if n_items > target or estimate_tokens(passage, candidate.lang) > PACK_MAX_TOKENS:
                    break
                group.append(candidate)
                position += 1
            result.append(joined_record(group))
            stats.packed[source]["rows"] += 1
            stats.packed[source]["records_in"] += len(group)
    return result


def joined_record(group: list[SourceRecord]) -> SourceRecord:
    """
    @param group records of one source and language, in passage order
    @return one record: passages joined by blank lines, items from the lowest Bloom's level up
    """
    first = group[0]
    levels = list(Bloom)
    items = sorted((item for r in group for item in r.items), key=lambda i: levels.index(i.bloom))
    if len(group) == 1:
        first.items = items
        return first
    ids = "+".join(r.passage_id for r in group)
    return SourceRecord(
        source=first.source, passage_id=ids, group_key=ids, lang=first.lang, title=None,
        heading=None, passage="\n\n".join(r.passage for r in group), items=items,
        license=first.license, file=first.file, question_type=first.question_type,
        n_options=first.n_options, thinking=first.thinking,
        cost_usd=sum(r.cost_usd for r in group), generator=first.generator,
    )


def cap_records(records: list[SourceRecord], *, seed: int, stats: BuildStats) -> list[SourceRecord]:
    """
    Keeps at most SOURCE_MAX_ROWS rows of each capped source, by a seeded sample.

    @param records source records (rows)
    @param seed seed for the sample
    @param stats where the dropped counts go
    @return the kept records, in input order
    """
    dropped: set[int] = set()
    for source, limit in SOURCE_MAX_ROWS.items():
        positions = [i for i, r in enumerate(records) if r.source == source]
        if len(positions) <= limit:
            continue
        random.Random(f"{seed}:{source}").shuffle(positions)
        dropped |= set(positions[limit:])
        stats.capped[source] += len(positions) - limit
    return [r for i, r in enumerate(records) if i not in dropped]


def english_what_share(records: list[SourceRecord]) -> tuple[int, int]:
    """
    @param records source records (rows)
    @return the English single-answer items asking "What" (qgen.forms.classify), and all of them
    """
    what = total = 0
    for record in records:
        if record.lang != "en" or record.question_type is not QuestionType.SINGLE:
            continue
        for item in record.items:
            total += 1
            what += classify(item.stem)[1] == "what"
    return what, total


def downsample_what(records: list[SourceRecord], *, seed: int, stats: BuildStats) -> list[SourceRecord]:
    """
    Brings What down to MAX_EN_WHAT_SHARE of the English single-answer items, from SciQ only, in a
    seeded order: first it drops SciQ rows whose items all ask "What"; if that is not enough, it
    takes the What items out of mixed SciQ rows, which keep their other items (a Why or a How is
    rarer than a What, so a row is never dropped for its What items). It stops once the share
    holds, or when no SciQ What item is left.

    @param records source records (rows), after packing and capping
    @param seed seed for the order rows and items are dropped in
    @param stats where the rows and items dropped and the shares before and after go
    @return the kept records, in input order (mixed rows with their What items removed)
    """
    what, total = english_what_share(records)
    before = what / total if total else None
    candidates = [i for i, r in enumerate(records)
                  if r.source == "sciq" and r.lang == "en"
                  and all(classify(item.stem)[1] == "what" for item in r.items)]
    random.Random(f"{seed}:what").shuffle(candidates)
    dropped: set[int] = set()
    for i in candidates:
        if not total or what / total <= MAX_EN_WHAT_SHARE:
            break
        dropped.add(i)
        what -= len(records[i].items)
        total -= len(records[i].items)
    mixed = [i for i, r in enumerate(records)
             if i not in dropped and r.source == "sciq" and r.lang == "en"
             and r.question_type is QuestionType.SINGLE
             and any(classify(item.stem)[1] == "what" for item in r.items)
             and not all(classify(item.stem)[1] == "what" for item in r.items)]
    random.Random(f"{seed}:what-mixed").shuffle(mixed)
    trimmed: dict[int, SourceRecord] = {}
    removed = 0
    for i in mixed:
        if not total or what / total <= MAX_EN_WHAT_SHARE:
            break
        record = records[i]
        rest = [item for item in record.items if classify(item.stem)[1] != "what"]
        n = len(record.items) - len(rest)
        trimmed[i] = replace(record, items=rest)
        removed += n
        what -= n
        total -= n
    stats.what_downsampled = {
        "rows_dropped": len(dropped),
        "items_dropped": sum(len(records[i].items) for i in dropped),
        "rows_trimmed": len(trimmed),
        "items_trimmed": removed,
        "en_what_share_before": before,
        "en_what_share_after": what / total if total else None,
        "max_en_what_share": MAX_EN_WHAT_SHARE,
    }
    return [trimmed.get(i, r) for i, r in enumerate(records) if i not in dropped]


def form_mix(records: list[SourceRecord]) -> dict[str, dict[str, int]]:
    """
    @param records source records
    @return per language, the question form of every single-answer item (qgen.forms.classify)
    """
    mix: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        if record.question_type is not QuestionType.SINGLE:
            continue
        for item in record.items:
            mix[record.lang][classify(item.stem)[1]] += 1
    order = [form.value for form in FORM_ORDER]
    return {lang: dict(sorted(c.items(), key=lambda kv: (order.index(kv[0]) if kv[0] in order
                                                         else len(order), kv[0])))
            for lang, c in sorted(mix.items())}


def readiness_problems(train: Counter, val: Counter, types: Counter | None = None) -> list[str]:
    """
    Says why a set is not ready to train the Thai generator on, if it isn't.

    @param train train rows per (source, lang)
    @param val val rows per (source, lang)
    @param types train rows per (question type, option count, lang); None skips the type rules
           (MIN_TYPE_TRAIN_ROWS, MIN_THAI_TYPE_SHARE, MIN_OPTION_TRAIN_ROWS)
    @return one sentence per problem; empty when the set is ready
    """
    thai_train = sum(n for (_, lang), n in train.items() if lang == "th")
    thai_val = sum(n for (_, lang), n in val.items() if lang == "th")
    total = sum(train.values())
    problems = []
    if thai_train < MIN_THAI_TRAIN_ROWS:
        problems.append(f"{thai_train} Thai train rows, fewer than MIN_THAI_TRAIN_ROWS "
                        f"({MIN_THAI_TRAIN_ROWS}); run training/distill.py --lang th first")
    if thai_val < MIN_THAI_VAL_ROWS:
        problems.append(f"{thai_val} Thai val rows, fewer than MIN_THAI_VAL_ROWS "
                        f"({MIN_THAI_VAL_ROWS}): eval loss could not show Thai")
    if total and thai_train / total < MIN_THAI_ROW_SHARE:
        problems.append(f"Thai is {thai_train / total:.1%} of train rows, under "
                        f"MIN_THAI_ROW_SHARE ({MIN_THAI_ROW_SHARE:.0%})")
    if types is not None:
        problems += type_problems(types)
    return problems


def type_problems(types: Counter) -> list[str]:
    """
    @param types train rows per (question type, option count, lang)
    @return one sentence per question type or option count with too few rows (or too little Thai);
            empty when every type and option count the app accepts is there
    """
    problems = []
    for qtype in QuestionType:
        rows = sum(n for (t, _, _), n in types.items() if t == qtype.value)
        thai = sum(n for (t, _, lang), n in types.items() if t == qtype.value and lang == "th")
        if rows < MIN_TYPE_TRAIN_ROWS:
            problems.append(f"{rows} {qtype.value} train rows, fewer than MIN_TYPE_TRAIN_ROWS "
                            f"({MIN_TYPE_TRAIN_ROWS}); run training/distill_deepseek.py")
        elif thai / rows < MIN_THAI_TYPE_SHARE:
            problems.append(f"Thai is {thai / rows:.1%} of the {qtype.value} train rows, under "
                            f"MIN_THAI_TYPE_SHARE ({MIN_THAI_TYPE_SHARE:.0%})")
    missing = []
    for qtype, (low, high) in OPTION_LIMITS.items():
        for k in range(low, high + 1):
            rows = sum(n for (t, n_options, _), n in types.items()
                       if t == qtype.value and n_options == k)
            if rows < MIN_OPTION_TRAIN_ROWS:
                missing.append(f"{qtype.value}-{k} ({rows})")
    if missing:
        problems.append(f"option counts with fewer than MIN_OPTION_TRAIN_ROWS "
                        f"({MIN_OPTION_TRAIN_ROWS}) train rows: {', '.join(missing)}")
    return problems


def counterpart_links(passage_dir: Path = PASSAGE_DIR) -> list[tuple[str, str]]:
    """
    Finds Thai/English passage pairs about the same topic (fetch_passages' `counterpart` field).

    @param passage_dir the passages folder; only top-level *.json files are passages
    @return (passage id, passage id) pairs that must share a split
    """
    passages = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(passage_dir.glob("*.json"))]
    by_title = {(p.get("lang"), norm_title(p.get("title"))): p["id"] for p in passages if p.get("id")}
    links = []
    for passage in passages:
        counterpart = passage.get("counterpart")
        other = "en" if passage.get("lang") == "th" else "th"
        if counterpart and (other, norm_title(counterpart)) in by_title:
            links.append((passage["id"], by_title[(other, norm_title(counterpart))]))
    return links


def split_groups(records: list[SourceRecord], links: Iterable[tuple[str, str]]) -> dict[str, str]:
    """
    Groups records that must share a split: same source document, or linked counterparts.

    @param records the source records
    @param links pairs of group keys that must share a split
    @return group key -> the group's representative key
    """
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        """
        @param key a group key
        @return its representative, with paths compressed
        """
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for record in records:
        find(record.group_key)
    for a, b in links:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    return {key: find(key) for key in parent}


def split_records(
    records: list[SourceRecord], links: Iterable[tuple[str, str]], *, val_share: float, seed: int
) -> tuple[list[SourceRecord], list[SourceRecord]]:
    """
    Splits records into train and val by whole groups.

    Within each (source, language) stratum of at least MIN_STRATUM_FOR_VAL records, groups are
    taken in a seeded order into val until it holds round(val_share * stratum size) records; a
    group that would push any of its strata past its target stays in train.

    @param records the source records
    @param links pairs of group keys that must share a split (counterparts)
    @param val_share share of each stratum to put in val
    @param seed seed for the group order
    @return (train records, val records), each in input order
    """
    representative = split_groups(records, links)
    groups: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in records:
        groups[representative[record.group_key]].append(record)
    sizes = Counter((record.source, record.lang) for record in records)
    target = {stratum: (round(val_share * n) if n >= MIN_STRATUM_FOR_VAL else 0)
              for stratum, n in sizes.items()}
    in_val: Counter = Counter()
    val_groups: set[str] = set()
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    for key in order:
        strata = Counter((record.source, record.lang) for record in groups[key])
        if all(in_val[s] + n <= target[s] for s, n in strata.items()):
            val_groups.add(key)
            in_val.update(strata)
    train = [r for r in records if representative[r.group_key] not in val_groups]
    val = [r for r in records if representative[r.group_key] in val_groups]
    return train, val


def completion_text(items: list[GeneratedItem]) -> str:
    """
    @param items the target items (one question type)
    @return the item set's JSON, each item's keys in the order Ollama makes the model write them
            (qgen.prompts.field_order(type, "sorted"); FIELD_ORDER for single answer), non-ASCII
            kept as is
    """
    ordered = []
    for item in items:
        data = item.model_dump(mode="json")
        ordered.append({name: data.get(name) for name in field_order(item.question_type, "sorted")})
    return json.dumps({"items": ordered}, ensure_ascii=False)


def target_slots(record: SourceRecord) -> list[Slot]:
    """
    @param record a source record
    @return one slot per target item, as the planner would have asked for it: its level,
            difficulty, type, option count and question form; a true/false slot's key position
            says whether the statement is true (0) or false (1), which the short prompt asks for
    """
    slots = []
    for i, item in enumerate(record.items):
        key = (0 if item.is_true else 1) if isinstance(item, GeneratedTrueFalse) else None
        form = getattr(item, "form", None)
        slots.append(Slot(i, 0, item.bloom, item.difficulty, record.question_type,
                          record.n_options, key, form))
    return slots


def training_row(record: SourceRecord, split_group: str | None = None) -> dict[str, Any]:
    """
    Formats one record as a TRL conversational prompt-completion row.

    @param record a source record
    @param split_group the record's split group (split_groups), or None to use its document
    @return {"prompt", "completion", "source", "passage_id", "document_id", "split_group", "lang",
            "type", "n_options", "thinking", "prompt_version"}
    """
    chunk = passage_chunk(record)
    prompt = generation_messages(chunk, target_slots(record), record.lang, style="short",
                                 lesson_title=record.title)
    return {
        "prompt": prompt,
        "completion": [{"role": "assistant", "content": completion_text(record.items)}],
        "source": record.source,
        "passage_id": record.passage_id,
        "document_id": record.group_key,
        "split_group": split_group or record.group_key,
        "lang": record.lang,
        "type": record.question_type.value,
        "n_options": record.n_options,
        "thinking": record.thinking,
        "prompt_version": PROMPT_VERSION,
    }


def load_tokenizer():
    """
    @return the generator's tokenizer from the local Hugging Face cache, or None if not cached
    """
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(TOKENIZER_REPO, local_files_only=True)
    except Exception as e:  # noqa: BLE001 - token counts are optional; fall back to the estimate
        print(f"(tokenizer not available, using estimate_tokens: {type(e).__name__})")
        return None


def chatml(messages: list[dict[str, str]], *, generation_prompt: bool) -> str:
    """
    Renders messages the way Typhoon 2.5's chat template does (ChatML, no default system prompt).

    @param messages the messages
    @param generation_prompt true to end with the assistant header
    @return the rendered text
    """
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return text + ("<|im_start|>assistant\n" if generation_prompt else "")


def token_lengths(row: dict[str, Any], tokenizer) -> dict[str, int]:
    """
    @param row a training row
    @param tokenizer a transformers tokenizer, or None for estimate_tokens
    @return prompt, completion and total token counts
    """
    prompt_text = chatml(row["prompt"], generation_prompt=True)
    full_text = chatml(row["prompt"] + row["completion"], generation_prompt=False)
    if tokenizer is None:
        prompt = estimate_tokens(prompt_text, row["lang"])
        total = estimate_tokens(full_text, row["lang"])
    else:
        prompt = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        total = len(tokenizer(full_text, add_special_tokens=False)["input_ids"])
    return {"prompt": prompt, "completion": total - prompt, "total": total}


def describe(values: list[int]) -> dict[str, float]:
    """
    @param values numbers
    @return count, min, median, mean, 95th percentile, max and sum (zeros for no values)
    """
    if not values:
        return {"n": 0, "min": 0, "median": 0, "mean": 0, "p95": 0, "max": 0, "sum": 0}
    ordered = sorted(values)
    return {
        "n": len(ordered), "min": ordered[0], "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered), "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "max": ordered[-1], "sum": sum(ordered),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """
    @param path the output file (its folder is created)
    @param rows the rows, one JSON object per line
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def mix(records: list[SourceRecord], attribute: str) -> dict[tuple[str, str], Counter]:
    """
    @param records source records
    @param attribute "bloom" or "difficulty"
    @return per (source, language), the count of items per value
    """
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for record in records:
        for item in record.items:
            counts[(record.source, record.lang)][getattr(item, attribute).value] += 1
    return counts


def build_stats_dict(
    stats: BuildStats, train: list[SourceRecord], val: list[SourceRecord],
    lengths: dict[str, dict[str, list[int]]], tokenizer_name: str, args: argparse.Namespace,
    source_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    @param stats the counts collected while building
    @param train the train records
    @param val the val records
    @param lengths per split, prompt/completion/total token lengths
    @param tokenizer_name what counted the tokens
    @param args the parsed arguments
    @param source_stats per source, the stats its builder left next to its items (e.g. SciQ's
           skip counts), or None
    @return everything the data card shows, JSON-ready, with the readiness verdict
    """
    def per_stratum(records: list[SourceRecord]) -> dict[str, dict[str, int]]:
        counts: dict[str, Counter] = defaultdict(Counter)
        for record in records:
            counts[f"{record.source}/{record.lang}"]["records"] += 1
            counts[f"{record.source}/{record.lang}"]["items"] += len(record.items)
        return {key: dict(value) for key, value in sorted(counts.items())}

    def per_type(records: list[SourceRecord]) -> dict[str, dict[str, int]]:
        counts: dict[str, Counter] = defaultdict(Counter)
        for record in records:
            key = f"{record.question_type.value}-{record.n_options}"
            counts[key]["rows"] += 1
            counts[key]["items"] += len(record.items)
            counts[key][f"rows_{record.lang}"] += 1
            counts[key]["thinking_rows"] += int(record.thinking)
        return {key: dict(value) for key, value in sorted(counts.items())}

    def teacher(records: list[SourceRecord]) -> dict[str, Any]:
        bands: dict[str, Counter] = defaultdict(Counter)
        for record in records:
            band = bands["thinking" if record.thinking else "plain"]
            band["rows"] += 1
            band["items"] += len(record.items)
            band["cost_usd_micro"] += round(record.cost_usd * 1e6)
        return {
            "generators": sorted({r.generator for r in records if r.generator}),
            "cost_usd": round(sum(r.cost_usd for r in records), 4),
            "bands": {name: {"rows": c["rows"], "items": c["items"],
                             "cost_usd": c["cost_usd_micro"] / 1e6} for name, c in bands.items()},
        }

    everything = train + val
    problems = readiness_problems(Counter((r.source, r.lang) for r in train),
                                  Counter((r.source, r.lang) for r in val),
                                  Counter((r.question_type.value, r.n_options, r.lang)
                                          for r in train))
    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ready_to_train": not problems,
        "not_ready_reasons": problems,
        "readiness_rules": {"min_thai_train_rows": MIN_THAI_TRAIN_ROWS,
                            "min_thai_val_rows": MIN_THAI_VAL_ROWS,
                            "min_thai_row_share": MIN_THAI_ROW_SHARE,
                            "min_type_train_rows": MIN_TYPE_TRAIN_ROWS,
                            "min_thai_type_share": MIN_THAI_TYPE_SHARE,
                            "min_option_train_rows": MIN_OPTION_TRAIN_ROWS},
        "types": {"train": per_type(train), "val": per_type(val)},
        "forms": form_mix(everything),
        "what_downsampled": stats.what_downsampled,
        "deepseek": teacher([r for r in everything if r.source == "deepseek"]),
        "prompt_version": PROMPT_VERSION,
        "field_order": list(FIELD_ORDER),
        "seed": args.seed,
        "val_share": args.val_share,
        "read": {stratum: dict(c) for stratum, c in sorted(stats.read.items())},
        "bad_lines": dict(stats.bad_lines),
        "invalid_items": dict(stats.invalid_items),
        "decontaminated": {source: dict(c) for source, c in stats.decontaminated.items()},
        "decontamination_rules": {"ngram_n": NGRAM_N, "thai_shingle_chars": THAI_SHINGLE_CHARS,
                                  "ngram_min_shared": NGRAM_MIN_SHARED,
                                  "hash_min_chars": HASH_MIN_CHARS},
        "shared_ngram_examples": stats.shared_ngram_examples,
        "duplicate_passages": dict(stats.duplicate_passages),
        "duplicate_items": dict(stats.duplicate_items),
        "evidence_copied": dict(stats.evidence_copied),
        "failed_checks": {source: dict(c) for source, c in stats.failed_checks.items()},
        "packed": {source: dict(c) for source, c in stats.packed.items()},
        "capped": dict(stats.capped),
        "source_max_rows": dict(SOURCE_MAX_ROWS),
        "source_stats": source_stats or {},
        "train": per_stratum(train),
        "val": per_stratum(val),
        "bloom": {f"{s}/{l}": dict(c) for (s, l), c in sorted(mix(everything, "bloom").items())},
        "difficulty": {f"{s}/{l}": dict(c)
                       for (s, l), c in sorted(mix(everything, "difficulty").items())},
        "items_per_record": dict(Counter(len(r.items) for r in everything)),
        "tokenizer": tokenizer_name,
        "tokens": {split: {kind: describe(values) for kind, values in kinds.items()}
                   for split, kinds in lengths.items()},
        "licenses": sorted({(r.source, r.license) for r in everything}),
    }


def read_source_stats(items_dir: Path) -> dict[str, Any]:
    """
    @param items_dir the folder of the source item records
    @return per source, the <source>.stats.json its builder wrote there (training/build_sciq.py
            does), parsed; sources without one are left out
    """
    found = {}
    for path in sorted(items_dir.glob("*.stats.json")):
        try:
            found[path.name.removesuffix(".stats.json")] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return found


def data_card(build: dict[str, Any]) -> str:
    """
    Writes the data card from the build statistics.

    @param build the build_stats dict
    @return the Markdown text of training/cards/data_card.md
    """
    strata = sorted(set(build["train"]) | set(build["val"]) | set(build["read"]))
    rules = build["readiness_rules"]
    if build["ready_to_train"]:
        verdict = ["**Ready to train: yes.** The set meets the readiness rules below."]
    else:
        verdict = ["**Ready to train: NO.** Do not rent a GPU for this set:", ""]
        verdict += [f"- {reason}" for reason in build["not_ready_reasons"]]
    deepseek = build.get("deepseek") or {}
    bands = deepseek.get("bands") or {}
    sciq_skipped = build.get("source_stats", {}).get("sciq", {}).get("skipped", {})
    openstax = sciq_skipped.get("openstax_like")
    openstax_text = (f"{openstax:,} SciQ rows were dropped for OpenStax-style markers"
                     if openstax is not None else "the SciQ build's skip counts were not found")
    lines = [
        "# Data card: Thai-QGen fine-tuning set",
        "",
        f"Built by `training/build_sft.py` (seed {build['seed']}, val share "
        f"{build['val_share']:.0%}, prompt version `{build['prompt_version']}`). Regenerate it "
        "with the same command after any change to `data/sft/items/`; this file is overwritten.",
        "",
        *verdict,
        "",
        "Readiness rules (the fine-tune is a Thai generator): at least "
        f"{rules['min_thai_train_rows']} Thai train rows, at least {rules['min_thai_val_rows']} "
        "Thai val rows, and Thai at least "
        f"{rules['min_thai_row_share']:.0%} of train rows; and, since the app serves every question "
        f"type, at least {rules.get('min_type_train_rows', 0)} train rows of each type (single, "
        f"multi, true/false) with Thai at least {rules.get('min_thai_type_share', 0):.0%} of them, "
        f"and at least {rules.get('min_option_train_rows', 0)} train rows of every option count "
        "the app accepts (single 2-6, multi 3-6). `training/check_sft_data.py` applies the same "
        "rules before training starts.",
        "",
        "## What it is for",
        "",
        "LoRA fine-tuning of the question generator (Typhoon 2.5 Qwen3 4B, `training/runpod/`). Each row "
        "asks for N items of one question type and option count on one passage with the short "
        "prompt (`qgen.prompts`, style \"short\", the same function the app serves the "
        "fine-tune with) and answers with the items as JSON, so the fine-tuned model learns the "
        "item-writing rules that the full prompt spells out. The loss is on the completion only.",
        "",
        "## Sources and licences",
        "",
        "| Source | What | Licence |",
        "|---|---|---|",
        "| `sciq` | SciQ (`allenai/sciq`, revision `2c94ad3e1aafab77146f384e23536f97a4849815`, "
        "train split): crowd-written science questions with a support paragraph, reshaped by "
        "`training/build_sciq.py` (evidence: the support sentence that states the key and supports "
        "the question; rationale built from it, at most 30 words; Bloom's level and difficulty by "
        "rules), then packed into rows of 1-4 items | CC BY-NC 3.0 (non-commercial) |",
        "| `selfgen` | Items written by Typhoon 2.5 4B (`training/distill.py`, full prompt) on "
        "Thai and English Wikipedia passages outside the test set (`training/fetch_passages.py`, "
        "TextExtracts API), kept only if they pass every reject check with gemma3:4b as the "
        "verifier; evidence replaced by the exact passage text it matched | Passages CC BY-SA "
        "4.0; the items derive from them. Generator: Apache-2.0 plus the OpenTyphoon terms; "
        "verifier: Gemma terms of use |",
        "| `deepseek` | Items of every question type (single answer with 2-6 options, \"select "
        "all that apply\" with 3-6, true/false) written by `deepseek-v4-pro` "
        "(`training/distill_deepseek.py`, the full prompt in its declared field order, JSON-object "
        "mode with a shape example) on Thai and English Wikipedia passages outside the test set, "
        "every chunk decontaminated before it was sent; about 65% Thai; levels and difficulties "
        "from the app's mixes; thinking mode on for about one call in four, all of them on the "
        "harder slots (Bloom's apply or above, or "
        "difficulty hard) and off for the rest. Kept only if they pass every reject check of the "
        "app (code checks, plus `deepseek-flash` as the verifier with the app's verifier prompts, "
        "with and without the excerpt, including the standalone check) and the duplicate check "
        "(BGE-M3); evidence replaced by the exact passage text it matched | Passages CC BY-SA "
        "4.0; the items derive from them. DeepSeek's Open Platform Terms of Service (effective "
        "2026-04-29, section 4.2) permit using its outputs for \"training other models (such as "
        "model distillation)\" |",
        "",
        f"**DeepSeek teacher** (`deepseek` rows in this set): generator(s) "
        f"{', '.join(deepseek.get('generators') or []) or 'none yet'}; thinking split "
        + (", ".join(f"{name} {band['rows']:,} rows / {band['items']:,} items"
                     for name, band in sorted(bands.items()))
           or "no DeepSeek rows yet")
        + "; spend per batch is recorded in the git-ignored run summary "
        "(runs/distill/summary-deepseek.json).",
        "",
        "Components used to build or check the data, not distributed in it: pythainlp 5.4 "
        "(Apache-2.0) with its `words_th.txt` word list and `tnc_freq.txt` Thai National Corpus "
        "frequencies (both CC0-1.0 per pythainlp's corpus licence; the PDF glyph repair in "
        "`backend/qgen/extract.py` uses them) and the `crfcut` sentence model (CC BY 4.0); BGE-M3 "
        "(MIT) for the duplicate check.",
        "",
        "**Licence consequences.** SciQ is non-commercial, so the fine-tuned weights and this set "
        "are for coursework only. SciQ support paragraphs partly come from OpenStax textbooks, "
        "and the project excludes OpenStax because its pages forbid training LLMs on the books "
        "(`docs/design/decisions.md`). "
        "Decision: `training/build_sciq.py` now drops every passage with OpenStax-style page "
        "markers by default (figure, table and example numbers, `(credit:`, \"By the end of this "
        f"section\", \"Check Your Understanding\"): {openstax_text}. The markers cannot find every "
        "OpenStax paragraph, so dropping SciQ altogether stays the stricter option where "
        "non-commercial terms are a concern.",
        "",
        "## Counts",
        "",
        "| Source/lang | Read records | Read items | Train rows | Train items | Val rows | "
        "Val items |",
        "|---|---|---|---|---|---|---|",
    ]
    for stratum in strata:
        read = build["read"].get(stratum, {})
        train = build["train"].get(stratum, {})
        val = build["val"].get(stratum, {})
        lines.append(
            f"| {stratum} | {read.get('records', 0):,} | {read.get('items', 0):,} | "
            f"{train.get('records', 0):,} | {train.get('items', 0):,} | {val.get('records', 0):,} | "
            f"{val.get('items', 0):,} |"
        )
    packed = build["packed"]
    capped = build["capped"]
    lines += [
        "",
        "Read counts are source item records per source and language, before any filter. A row is "
        "one prompt-completion pair; SciQ rows are packed from several records "
        + ", ".join(f"({source}: {c.get('records_in', 0):,} records into {c.get('rows', 0):,} rows)"
                    for source, c in packed.items())
        + (", then capped at " + ", ".join(f"{n:,} {s} rows ({capped.get(s, 0):,} dropped)"
                                           for s, n in build["source_max_rows"].items()))
        + ". Items per row (rows with 1, 2, 3... items): "
        f"{dict(sorted(build['items_per_record'].items()))}.",
        "",
        "## Decontamination, dedupe and checks",
        "",
        "Against the 40 frozen test lessons (`data/test/lessons`). A record is dropped when its "
        "title is a test title (or a redirect or other-language counterpart of one, from "
        "`data/sft/passages/EXCLUSION_LIST.tsv`), when a passage line of at least "
        f"{build['decontamination_rules']['hash_min_chars']} characters has the same hash as a "
        f"test lesson line, or when its passage and items share at least "
        f"{build['decontamination_rules']['ngram_min_shared']} n-gram with the test lessons of its "
        f"language: English word {build['decontamination_rules']['ngram_n']}-grams, Thai "
        f"{build['decontamination_rules']['thai_shingle_chars']}-character shingles (spaces "
        "removed; a Thai word 8-gram is often a single name). The Wikipedia passages were already "
        "filtered by title (and redirects and counterparts) when they were fetched.",
        "",
        "Then every item goes through the app's own code checks: evidence that is not an exact "
        "copy of the passage is replaced by the passage text it matches, and an item failing "
        "evidence, language, banned_option, length_cue or stem_echo is dropped.",
        "",
        "| Source | Invalid items | Dropped: title | Dropped: hash | Dropped: n-gram | "
        "Repeated passages (merged) | Repeated items | Evidence made exact | Items failing a check |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for source in sorted({stratum.split("/")[0] for stratum in build["read"]}):
        dropped = build["decontaminated"].get(source, {})
        failed = build["failed_checks"].get(source, {})
        failed_names = ", ".join(f"{n} {c}" for n, c in sorted(failed.items()) if n != "items_dropped")
        lines.append(
            f"| {source} | {build['invalid_items'].get(source, 0)} | {dropped.get('title', 0)} | "
            f"{dropped.get('hash', 0)} | {dropped.get('ngram', 0)} | "
            f"{build['duplicate_passages'].get(source, 0)} | "
            f"{build['duplicate_items'].get(source, 0)} | "
            f"{build['evidence_copied'].get(source, 0)} | "
            f"{failed.get('items_dropped', 0)}{f' ({failed_names})' if failed_names else ''} |"
        )
    if build["bad_lines"]:
        lines += ["", "Lines that were not JSON (torn writes), skipped: "
                  + ", ".join(f"{name} {n}" for name, n in sorted(build["bad_lines"].items())) + "."]
    if build["shared_ngram_examples"]:
        lines += ["", "Examples of shared n-grams in dropped records (to check for stock phrases):", ""]
        for example in build["shared_ngram_examples"][:8]:
            shown = "; ".join(f"`{gram}`" for gram in example["examples"])
            lines.append(f"- {example['passage_id']} ({example['shared']} shared): {shown}")
    lines += [
        "",
        "**Split.** By passage: every record of one source document is in the same split, and a "
        "Thai Wikipedia passage shares its split with the English passage named as its "
        "counterpart. Strata with fewer than "
        f"{MIN_STRATUM_FOR_VAL} records go to train only. Each row carries `document_id` and "
        "`split_group`, and `training/check_sft_data.py` checks that no split group is in both "
        "files. Rows are shuffled with the seed, so the first rows of a file mix sources and "
        "languages.",
        "",
        "## Question types and option counts",
        "",
        "| Type-options | Train rows | Train items | Train rows th / en | Thinking rows | Val rows |",
        "|---|---|---|---|---|---|",
        *[f"| {key} | {c.get('rows', 0):,} | {c.get('items', 0):,} | {c.get('rows_th', 0):,} / "
          f"{c.get('rows_en', 0):,} | {c.get('thinking_rows', 0):,} | "
          f"{build.get('types', {}).get('val', {}).get(key, {}).get('rows', 0):,} |"
          for key, c in sorted(build.get("types", {}).get("train", {}).items())],
        "",
        "## Question forms (single-answer items, train + val)",
        "",
        "Every single-answer item is labelled with its stem's question form "
        "(`qgen.forms.classify`), so its prompt asks for the form its completion has. "
        + ("SciQ What questions were dropped until What was at most "
           f"{build.get('what_downsampled', {}).get('max_en_what_share', 0.4):.0%} of the English "
           f"items: {build.get('what_downsampled', {}).get('rows_dropped', 0):,} rows of nothing "
           f"but What ({build.get('what_downsampled', {}).get('items_dropped', 0):,} items) "
           f"dropped, and {build.get('what_downsampled', {}).get('items_trimmed', 0):,} What "
           f"items taken out of {build.get('what_downsampled', {}).get('rows_trimmed', 0):,} "
           "mixed rows; English What share "
           + (f"{build['what_downsampled']['en_what_share_before']:.0%} before, "
              f"{build['what_downsampled']['en_what_share_after']:.0%} after."
              if build.get("what_downsampled", {}).get("en_what_share_before") is not None
              else "not measured (no English items).")),
        "",
        "| Lang | n | " + " | ".join(form.value for form in FORM_ORDER) + " | other |",
        "|---|---|" + "---|" * (len(FORM_ORDER) + 1),
        *[f"| {lang} | {sum(c.values()):,} | "
          + " | ".join(f"{c.get(form.value, 0) / max(sum(c.values()), 1):.0%}" for form in FORM_ORDER)
          + f" | {sum(n for k, n in c.items() if k not in {f.value for f in FORM_ORDER}) / max(sum(c.values()), 1):.0%} |"
          for lang, c in build.get("forms", {}).items()],
        "",
        "## Bloom's levels and difficulty (train + val items)",
        "",
        "| Source/lang | " + " | ".join(b.value for b in Bloom) + " | "
        + " | ".join(d.value for d in Difficulty) + " |",
        "|---|" + "---|" * (len(Bloom) + len(Difficulty)),
    ]
    for stratum in sorted(build["bloom"]):
        blooms = build["bloom"][stratum]
        difficulties = build["difficulty"][stratum]
        lines.append(f"| {stratum} | " + " | ".join(str(blooms.get(b.value, 0)) for b in Bloom)
                     + " | " + " | ".join(str(difficulties.get(d.value, 0)) for d in Difficulty)
                     + " |")
    lines += [
        "",
        "SciQ is almost all recall (\"remember\"), so the higher levels come from the selfgen "
        "items, whose levels follow the planner's default mix (30/30/20/20).",
        "",
        "## Token lengths",
        "",
        f"Counted with {build['tokenizer']}, prompt rendered as ChatML (Typhoon 2.5's template).",
        "",
        "| Split | Part | n | min | median | mean | p95 | max | total |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for split, kinds in build["tokens"].items():
        for kind, s in kinds.items():
            lines.append(f"| {split} | {kind} | {s['n']:,} | {s['min']:,} | {s['median']:,.0f} | "
                         f"{s['mean']:,.0f} | {s['p95']:,} | {s['max']:,} | {s['sum']:,} |")
    lines += [
        "",
        "## Format",
        "",
        "`data/sft/train.jsonl` and `val.jsonl`, one TRL conversational prompt-completion row per "
        "line: `prompt` (system + user, `qgen.prompts.generation_messages(style=\"short\")` with one "
        "slot per target item), `completion` (one assistant message: `{\"items\": [...]}`, keys in "
        "the order Ollama makes the model write them, `qgen.prompts.field_order(type, \"sorted\")`; "
        f"for single answer {', '.join(build['field_order'])}), plus `source`, `passage_id`, "
        "`document_id`, `split_group`, `lang`, `type`, `n_options`, `thinking` and "
        "`prompt_version`. `training/check_sft_data.py` validates the files against the chat "
        "template and the app's prompt, field order, evidence and language rules.",
        "",
        "## Known limitations",
        "",
        "- SciQ questions are mostly recall that copies the support paragraph; its rationales are "
        "templated from the evidence (at most 30 words), not written explanations.",
        "- SciQ passages have no title, so SciQ prompts have no `Lesson:` line, while the app's "
        "prompts always have one.",
        "- Selfgen items are only as good as the checks: gemma3:4b misses some two-correct Thai "
        "items (single_answer), and needs_lesson is not used as a filter.",
        "- Repair rounds of the short prompt are plain re-samples (no feedback section), because "
        "no row here teaches the model to read feedback.",
        "- The n-gram rule is strict (any shared n-gram); stock phrases can drop clean records.",
        "- Thai items exist only where `training/distill.py` or `training/distill_deepseek.py` has "
        "run; see the counts and the readiness verdict above.",
        "- DeepSeek items are checked by `deepseek-flash`, a stronger verifier than the app's "
        "gemma3:4b, so they are filtered harder than the app filters at inference; the thinking "
        "rows carry no reasoning text (only the answer is trained on).",
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--items-dir", type=Path, default=ITEMS_DIR)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--passage-dir", type=Path, default=PASSAGE_DIR,
                        help="passages folder: EXCLUSION_LIST.tsv and counterparts")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--data-card", type=Path, default=DATA_CARD)
    parser.add_argument("--val-share", type=float, default=VAL_SHARE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-tokenizer", action="store_true", help="estimate tokens instead")
    parser.add_argument("--allow-not-ready", action="store_true",
                        help="exit 0 even if the set fails the readiness rules (plumbing runs)")
    args = parser.parse_args(argv)
    if not 0 <= args.val_share < 1:
        parser.error("--val-share must be in [0, 1)")
    return args


def main(argv: list[str] | None = None) -> int:
    """
    Builds train.jsonl, val.jsonl, build_stats.json and the data card.

    @param argv command-line arguments, or None for sys.argv
    @return 0 on success, 1 if no record survived, 2 if the set is not ready to train (the files
            are written and marked; --allow-not-ready returns 0 instead)
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    stats = BuildStats()
    test = load_test_set(args.test_dir, args.passage_dir / EXCLUSION_LIST.name)
    records = read_records(args.items_dir, stats)
    print(f"read {sum(c['records'] for c in stats.read.values()):,} records from {args.items_dir}")
    records = decontaminate(records, test, stats)
    records = dedupe(records, stats)
    records = check_items(records, stats)
    records = pack_records(records, seed=args.seed, stats=stats)
    records = cap_records(records, seed=args.seed, stats=stats)
    records = downsample_what(records, seed=args.seed, stats=stats)
    if not records:
        print("no records left after decontamination, dedupe and checks", file=sys.stderr)
        return 1
    links = counterpart_links(args.passage_dir)
    train, val = split_records(records, links, val_share=args.val_share, seed=args.seed)
    representative = split_groups(records, links)

    tokenizer = None if args.no_tokenizer else load_tokenizer()
    tokenizer_name = (f"the `{TOKENIZER_REPO}` tokenizer" if tokenizer is not None
                      else "qgen.text.estimate_tokens (tokenizer not cached)")
    lengths: dict[str, dict[str, list[int]]] = {}
    for split, split_records_ in (("train", train), ("val", val)):
        rows = [training_row(record, representative[record.group_key]) for record in split_records_]
        random.Random(f"{args.seed}:{split}").shuffle(rows)
        write_jsonl(args.out_dir / f"{split}.jsonl", rows)
        counted = [token_lengths(row, tokenizer) for row in rows]
        lengths[split] = {kind: [c[kind] for c in counted] for kind in ("prompt", "completion", "total")}

    build = build_stats_dict(stats, train, val, lengths, tokenizer_name, args,
                             read_source_stats(args.items_dir))
    (args.out_dir / "build_stats.json").write_text(
        json.dumps(build, ensure_ascii=False, indent=1), encoding="utf-8")
    args.data_card.parent.mkdir(parents=True, exist_ok=True)
    args.data_card.write_text(data_card(build), encoding="utf-8")
    print(json.dumps({key: build[key] for key in ("decontaminated", "duplicate_passages",
                                                    "duplicate_items", "evidence_copied",
                                                    "failed_checks", "packed", "capped",
                                                    "train", "val")},
                     ensure_ascii=False, indent=1))
    for split in ("train", "val"):
        total = build["tokens"][split]["total"]
        print(f"{split}: {total['n']:,} rows, tokens median {total['median']:,.0f}, "
              f"max {total['max']:,}, sum {total['sum']:,}")
    print(f"wrote {args.out_dir / 'train.jsonl'}, {args.out_dir / 'val.jsonl'}, {args.data_card}")
    if build["not_ready_reasons"]:
        print("\nNOT READY TO TRAIN:", file=sys.stderr)
        for reason in build["not_ready_reasons"]:
            print(f"  - {reason}", file=sys.stderr)
        return 0 if args.allow_not_ready else 2
    print("ready to train")
    return 0


if __name__ == "__main__":
    sys.exit(main())
