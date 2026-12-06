"""
Teacher training data from DeepSeek: deepseek-v4-pro writes items of every question type on the
Wikipedia training passages, our code checks and deepseek-flash (with the app's own verifier
prompts) filter them, and the survivors become source item records for training/build_sft.py.

    uv run python training/distill_deepseek.py --dry-run          # the plan and its projected cost
    uv run python training/distill_deepseek.py --pilot            # about 20 calls, at most $0.30
    uv run python training/distill_deepseek.py --forms-pilot      # every question form, both languages
    uv run python training/distill_deepseek.py --thinking-pairs   # 60 harder slots, thinking vs plain
    uv run python training/distill_deepseek.py --batch batch1     # ~3,000 kept items, at most $8.00

What is sent to DeepSeek: only Wikipedia training passages (data/sft/passages, fetched outside the
test topics by training/fetch_passages.py), and every chunk is checked against the test set before
it is planned (build_sft's title, line-hash and n-gram rules), so a contaminated chunk is never
sent. Never the test lessons, the private slide decks in testsets/, or anything from .env except the key.

The plan (deterministic for a seed and the passages on disk; --dry-run prints it):

1. Chunks: every chunk of TRAIN_MIN_CHUNK_TOKENS or more, as the app chunks lessons
   (qgen.pipeline.CHUNK_MAX_TOKENS), per language in a seeded order.
2. Units: one call's worth of items on one chunk. Each new unit goes to the language furthest
   below its share of the items (THAI_SHARE Thai), takes that language's next chunk (a chunk gets
   at most MAX_UNITS_PER_CHUNK units, of different types where possible), and draws its question
   type (TYPE_MIX), option count (OPTION_MIX: single 2-6, multi 3-6, true/false 2), item count
   (ITEMS_PER_CALL_MIX) and slot band, each by the largest deficit against its mix.
3. Slot bands: a unit's band is "think" (the harder slots: Bloom's apply or above, or difficulty
   hard) or "plain" (remember / understand with easy / medium), each band's level pairs dealt by
   the largest remainder from the app's mixes (qgen.planner.DEFAULT_BLOOM_MIX x
   DEFAULT_DIFFICULTY_MIX), so the whole set has the app's mix; about 52% of the items are in the
   harder band. Thinking: about one call in four thinks (THINKING_CALL_SHARE), all of them in the
   harder band, spread evenly over (type, language); every other call is plain. The band and the
   call ids do not depend on the share, so a run can resume with another --thinking-share.
4. Key positions: balanced per (type, option count) over the whole run (qgen.planner.
   balanced_positions); true/false statements about half true.
5. Question forms (qgen.forms): every single-answer slot gets a form from the same allocation the
   app's planner uses (its chunk's cues, its Bloom's level, the target shares, what + which at
   most 45%), over the whole run, so the batch reaches the target mix; the summary reports the mix
   asked for, the mix produced and how often the stem followed its form (qgen.forms.classify).

Each call: the full prompt in DeepSeek's declared field order (evidence, stem, answers, rationale)
and its shared_prefix layout (qgen.prompts.LAYOUTS: one system message for every call, which
DeepSeek serves from its prompt cache), with a JSON shape example (qgen.llm.DeepSeekClient). The
calls of a run are sent grouped by (language, type, option count) (cache_order), so the verifier's
per-type prompts are cached too. Then our code checks and deepseek-flash as the
verifier with the chunk and without it (answerable, single_answer, standalone, needs_lesson), then
duplicates against everything already kept for the same passage (BGE-M3 on the local Ollama, or
stems only with --embedder none). A kept item has passed every reject check, including the
verifier's; its evidence is the exact passage text it matched (qgen.ground.copied_evidence).

Records: data/sft/items/deepseek.jsonl, one per call with a kept item: the source item record
format (docs/design/design.md) plus type, n_options, thinking (whether the kept reply came from a
thinking attempt), slot_band, generator, verifier, the prompt versions, call_id and the call's cost. Progress: data/sft/distill/deepseek.progress.jsonl, one line per
finished call (a call whose generation failed is not marked done, so a rerun retries it).

Spend control: every run belongs to a batch (BATCHES) with a hard cap: batch1 $8.00, batch2 $4.00
(scenario sets), checker calibration $2.00, and each pilot batch its own cap; --budget-usd can
only lower it. The ledger (LEDGER_FILE) gets a "start" line before a call is sent and a "finish"
line with its cost after, failed calls included; a start without a finish (the process was
interrupted) counts as ORPHAN_CALL_USD. Every run of a batch counts what the batch's earlier runs
spent, and qgen.llm.Budget makes each request reserve its worst-case cost before it is sent, so the
batch can't pass its cap; the run stops cleanly when the next call doesn't fit, or when the batch
has kept its target. It runs off-peak only (qgen.llm.DEEPSEEK_PEAK_HOURS_UTC): no call starts in
peak hours or within PEAK_MARGIN_S of them, and the runner sleeps until off-peak instead (unless
--allow-peak). Every finished call prints the calls done, items kept, dollars spent, the projected
total and the ETA. Resumable: calls in the progress file are skipped, whenever the run restarts.

Paired comparison (--thinking-pairs): PAIR_SLOTS_PER_LANG harder slots per language, whole calls
from the plan, each sent twice, with and without thinking, with the same chunk, type, option
count, forms and request. Both sides go through the same checks; data/sft/distill/
thinking_pairs.jsonl gets one line per pair with each side's cost, seconds, checks and kept items
(for a blind review sheet), and runs/distill/summary-thinking-pairs.json the totals per side. The
pairs are not training data and do not mark their plan calls done.

Writes runs/distill/summary-deepseek.json: the run's numbers per thinking mode, slot band and type
(calls, items, kept, cost with failed calls' spend included, cost per kept item, the share of
prompt tokens served from DeepSeek's cache), JSON failure, retry and plain-fallback rates, how many
items each check rejected, the question-form follow rates, three example items per type, and the
projected cost and hours for TARGET_KEPT_ITEMS with thinking off and with thinking on the harder
slots.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

from qgen.checks import (  # noqa: E402
    ANSWERABLE,
    STANDALONE,
    VERIFIER_PROMPT_VERSION,
    CheckStats,
    ItemReport,
    run_checks,
)
from qgen.embed import Embedder  # noqa: E402
from qgen.forms import FORM_ORDER, allocate_forms, classify, supported_forms  # noqa: E402
from qgen.generate import DEFAULT_TEMPERATURE, GenerationCall, generate_for_chunk  # noqa: E402
from qgen.ground import copied_evidence  # noqa: E402
from qgen.llm import (  # noqa: E402
    Budget,
    BudgetExceeded,
    DeepSeekClient,
    LLMError,
    is_off_peak,
)
from qgen.pipeline import (  # noqa: E402
    CHUNK_MAX_TOKENS,
    CHUNK_MIN_TOKENS,
    DEFAULT_OLLAMA_URL,
    check_pass_counts,
    items_from_calls,
    recheck_duplicates,
)
from qgen.planner import (  # noqa: E402
    DEFAULT_BLOOM_MIX,
    DEFAULT_DIFFICULTY_MIX,
    Slot,
    balanced_positions,
)
from qgen.prompts import PROMPT_VERSION  # noqa: E402
from qgen.schema import (  # noqa: E402
    Bloom,
    Difficulty,
    GeneratedItem,
    QuestionType,
    parse_generated,
    to_generated,
)
from qgen.text import Chunk, chunk_lesson, normalize  # noqa: E402

PASSAGE_DIR = ROOT / "data" / "sft" / "passages"
"""Where training/fetch_passages.py writes the passages (only *.json at the top level are passages)."""

ITEMS_FILE = ROOT / "data" / "sft" / "items" / "deepseek.jsonl"
"""The source item records this script appends to (training/build_sft.py reads every *.jsonl there)."""

PROGRESS_FILE = ROOT / "data" / "sft" / "distill" / "deepseek.progress.jsonl"
"""One line per finished call: what it asked, what it kept, what it cost."""

SUMMARY_FILE = ROOT / "runs" / "distill" / "summary-deepseek.json"
"""The run summary."""

SOURCE = "deepseek"
"""The `source` of every record this script writes."""

LICENSE = "CC BY-SA 4.0"
"""
Licence of the records: the passages are Wikipedia text (CC BY-SA 4.0) and the items derive from
them. DeepSeek's Open Platform Terms (effective 2026-04-29, section 4.2) allow using its outputs
for training other models, model distillation included (the data card says so).
"""

GENERATOR = "deepseek-v4-pro"
"""The teacher."""

VERIFIER = "deepseek-flash"
"""The cheap verifier: the app's verifier prompts, so 6,000 items need no hours of the local GPU."""

TARGET_KEPT_ITEMS = 6000
"""How many kept items the full run aims at (the plan's size and the summary's projection)."""

EXPECTED_KEEP_RATE = 0.75
"""
Share of requested items the plan expects to keep, for sizing the plan before anything is measured
(the local Typhoon distillation kept 48%; a stronger teacher should keep more). The pilot measures
it; rerun with --keep-rate to size the full run from the pilot.
"""

THAI_SHARE = 0.65
"""Share of the planned items written on Thai passages: the fine-tune is a Thai generator."""

TYPE_MIX: dict[QuestionType, float] = {
    QuestionType.SINGLE: 0.5,
    QuestionType.MULTI: 0.25,
    QuestionType.TRUE_FALSE: 0.25,
}
"""Share of each question type in the planned items: single answer stays the main format."""

OPTION_MIX: dict[QuestionType, dict[int, float]] = {
    QuestionType.SINGLE: {2: 0.1, 3: 0.2, 4: 0.4, 5: 0.2, 6: 0.1},
    QuestionType.MULTI: {3: 0.25, 4: 0.4, 5: 0.2, 6: 0.15},
    QuestionType.TRUE_FALSE: {2: 1.0},
}
"""
Share of each option count per type: every count the app accepts appears, and four options (the
app's default) most often, so the fine-tune learns them all.
"""

ITEMS_PER_CALL_MIX = {1: 0.15, 2: 0.25, 3: 0.35, 4: 0.25}
"""Share of calls asking for 1-4 items, as the app's calls do (build_sft.PACK_ITEMS_MIX)."""

TRAIN_MIN_CHUNK_TOKENS = 200
"""Chunks smaller than this (estimated tokens) are skipped: too little text for several items."""

MAX_UNITS_PER_CHUNK = 3
"""Most calls on one chunk (of different types where possible), so items stay spread out."""

HARDER_BLOOMS = frozenset({Bloom.APPLY, Bloom.ANALYZE, Bloom.EVALUATE, Bloom.CREATE})
"""Bloom's levels that put a slot in the thinking band."""

HARDER_DIFFICULTIES = frozenset({Difficulty.HARD})
"""Difficulties that put a slot in the thinking band."""

THINKING_CALL_SHARE = 0.25
"""
Share of the plan's calls that think, all from the harder band (Bloom's apply or analyze, or
difficulty hard: 52% of the app's level mix, so about half the harder-band calls think and the
other half run plain). Chosen after the 20-call pilot, where a kept item cost $0.0056
with thinking (88% kept, 113 s a call) and $0.00135 without (77% kept, 14 s a call); the paired
comparison (--thinking-pairs) measures the difference on the same requests.
"""

LEDGER_FILE = ROOT / "data" / "sft" / "distill" / "deepseek.ledger.jsonl"
"""The spend ledger: a start line before each call is sent, a finish line with its cost after."""

PAIRS_FILE = ROOT / "data" / "sft" / "distill" / "thinking_pairs.jsonl"
"""The paired comparison: one line per pair, both sides."""

PAIRS_SUMMARY_FILE = ROOT / "runs" / "distill" / "summary-thinking-pairs.json"
"""The paired comparison's totals per side."""

PAIR_SLOTS_PER_LANG = 30
"""Harder slots per language in the paired comparison (whole calls, so exactly this many)."""

ORPHAN_CALL_USD = 0.05
"""
What a call that started but never finished (the process was interrupted) is counted as
against its batch's cap: more than any call costs with the plain fallback (a thinking attempt at
the full DEEPSEEK_THINKING_TOKENS is $0.035, the pilot's dearest finished call $0.022).
"""

PEAK_MARGIN_S = 600.0
"""
No call starts this close to DeepSeek's peak hours: a thinking call takes about two minutes and its
retries a few more, and every request of it should be billed at the off-peak price.
"""

PILOT_CALLS = 20
"""Generation calls in a --pilot run."""

@dataclass(frozen=True)
class Batch:
    """
    A named part of the work with a hard spending cap.

    @param cap_usd the most all its runs together may spend, failed calls included
    @param target_kept stop once its runs have kept this many items (None: run what is selected)
    @param description what it is
    @param built whether this script runs it (the others are kept here so the caps live in one
           place)
    """

    cap_usd: float
    target_kept: int | None
    description: str
    built: bool = True


BATCHES: dict[str, Batch] = {
    "pilot": Batch(0.30, None, f"the first {PILOT_CALLS} calls of the plan"),
    "forms_pilot": Batch(0.10, None, "single-answer calls covering every question form in both "
                                     "languages, to measure how often DeepSeek follows the form"),
    "thinking_pairs": Batch(0.85, None, f"{PAIR_SLOTS_PER_LANG} harder slots per language, each "
                                        "generated with and without thinking"),
    "batch1": Batch(8.00, 3000, "about 3,000 kept stand-alone items of every type and form, Thai "
                                "and English"),
    "batch1_topup": Batch(4.00, 1500, "the rest of batch 1's plan in interleaved order: the "
                                      "English and true/false calls batch 1's grouped order never "
                                      "reached (its cap was moved from batch2)"),
    "batch2": Batch(0.00, None, "scenario sets (not run; its $4 cap went to batch1_topup)",
                    built=False),
    "calibration": Batch(2.00, None, "checker calibration (runs in evaluation/calibrate_checker.py)", built=False),
}
"""
Spending caps per batch: batch1 $8.00, batch2 $4.00, checker calibration $2.00; the forms pilot
and the paired comparison together under $1.00.
"""

DEFAULT_WORKERS = 4
"""Calls in flight at once (DeepSeek allows 500 concurrent requests for v4-pro; we stay polite)."""

PEAK_WAIT_S = 300.0
"""How long to sleep between checks while waiting for off-peak hours."""

EXAMPLES_PER_TYPE = 3
"""Example items per type in the summary (short excerpts)."""

EXAMPLE_CHARS = 140
"""Longest text of an example item's field in the summary."""


@dataclass
class PlannedCall:
    """
    One generation call of the plan.

    @param call_id stable id: "<chunk id>|<type>-<options>|<band>" (plus "#n" on a repeat)
    @param passage the passage record (text normalized)
    @param chunk the chunk, offsets into the normalized passage text
    @param lang "th" or "en"
    @param question_type the call's question type
    @param n_options the call's option count
    @param harder whether the call is in the harder slot band ("think" in its id): Bloom's apply or
           above, or difficulty hard
    @param slots the planned items, chunk_index 0 (the call's own chunk)
    @param thinking whether the call thinks (THINKING_CALL_SHARE of the calls, harder band only)
    """

    call_id: str
    passage: dict[str, Any]
    chunk: Chunk
    lang: str
    question_type: QuestionType
    n_options: int
    harder: bool
    slots: list[Slot]
    thinking: bool = False

    @property
    def slot_band(self) -> str:
        """
        @return "harder" or "easier"
        """
        return "harder" if self.harder else "easier"


@dataclass
class CallOutcome:
    """
    What one call produced.

    @param call the planned call
    @param generation the generation call record
    @param reports reports of the items that came back valid, in slot order
    @param kept the kept items in generated form (evidence exact)
    @param generation_usage the call's teacher usage totals (a dict of qgen.llm.UsageTotals: every
           attempt, retries included, so the cost is exact even when the call failed)
    @param verifier_usage the call's verifier usage totals, the same way
    @param seconds wall seconds of the whole call (generation and checks)
    @param error why the call could not finish (budget, a server failure), or None
    @param verifier_failed true if the verifier failed (a server error, not the budget), which
           stops the run: unverified items must never reach the training data
    @param thinking whether the call asked the teacher for thinking
    @param report_slots the slot index of each report, in order
    """

    call: PlannedCall
    generation: GenerationCall | None
    reports: list[ItemReport] = field(default_factory=list)
    kept: list[GeneratedItem] = field(default_factory=list)
    generation_usage: dict[str, Any] = field(default_factory=dict)
    verifier_usage: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None
    verifier_failed: bool = False
    thinking: bool = False
    report_slots: list[int] = field(default_factory=list)

    @property
    def reply_usage(self) -> dict[str, Any]:
        """
        @return the generation reply's own usage (qgen.llm.CallUsage as a dict), or {} without one
        """
        result = self.generation.result if self.generation is not None else None
        return dict(result.usage) if result is not None and result.usage else {}

    @property
    def reply_thinking(self) -> bool:
        """
        @return whether the reply the items came from was a thinking attempt (false after a
                fallback to plain, qgen.llm.DEEPSEEK_THINKING_FALLBACK)
        """
        return bool(self.reply_usage.get("reply_thinking", self.thinking))

    @property
    def cost_usd(self) -> float:
        """
        @return what the call cost, teacher and verifier, every attempt included
        """
        return (float(self.generation_usage.get("cost_usd", 0.0))
                + float(self.verifier_usage.get("cost_usd", 0.0)))


def load_build_sft():
    """
    @return training/build_sft.py as a module, for its decontamination rules
    """
    if "build_sft" in sys.modules:
        return sys.modules["build_sft"]
    spec = importlib.util.spec_from_file_location("build_sft", ROOT / "training" / "build_sft.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_sft"] = module
    spec.loader.exec_module(module)
    return module


def load_passages(passage_dir: Path = PASSAGE_DIR) -> dict[str, list[dict[str, Any]]]:
    """
    @param passage_dir the passages folder; only its top-level *.json files are passages
    @return the passages per language ("th", "en"), text normalized, sorted by id
    """
    by_lang: dict[str, list[dict[str, Any]]] = {"th": [], "en": []}
    for path in sorted(passage_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("lang") in by_lang and record.get("text"):
            record["text"] = normalize(record["text"])
            by_lang[record["lang"]].append(record)
    return by_lang


def clean_chunks(passages: list[dict[str, Any]], test=None) -> tuple[list[tuple[dict, Chunk]], int]:
    """
    Chunks passages as the app does and drops chunks that overlap the test set.

    @param passages the passages of one language
    @param test build_sft's TestSet, or None to skip the decontamination
    @return (passage, chunk) pairs of TRAIN_MIN_CHUNK_TOKENS or more, in passage order, and how
            many chunks were dropped for overlapping the test set
    """
    build_sft = load_build_sft() if test is not None else None
    pairs, dropped = [], 0
    for passage in passages:
        chunks = chunk_lesson(passage["text"], passage["id"], passage["lang"],
                              max_tokens=CHUNK_MAX_TOKENS, min_tokens=CHUNK_MIN_TOKENS)
        for chunk in chunks:
            if chunk.n_tokens < TRAIN_MIN_CHUNK_TOKENS:
                continue
            if build_sft is not None:
                record = build_sft.SourceRecord(
                    source=SOURCE, passage_id=chunk.id, group_key=passage["id"],
                    lang=passage["lang"], title=passage.get("title"), heading=chunk.heading,
                    passage=chunk.text, items=[], license=LICENSE, file="-")
                rule, _ = build_sft.contamination(record, test)
                if rule is not None:
                    dropped += 1
                    continue
            pairs.append((passage, chunk))
    return pairs, dropped


def pick(shares: dict, counts: Counter, add: float = 1.0, allowed=None):
    """
    Picks the label furthest below its share once `add` more is handed out.

    @param shares label -> share (need not sum to 1)
    @param counts label -> how much it has
    @param add how much the next pick adds
    @param allowed labels that may be picked, or None for all
    @return the label; ties go to the first in shares
    """
    total = sum(shares.values())
    handed = sum(counts.values()) + add
    candidates = [label for label in shares if allowed is None or label in allowed]
    return max(candidates, key=lambda label: (shares[label] / total * handed - counts[label],
                                               -list(shares).index(label)))


def level_pairs() -> dict[tuple[Bloom, Difficulty], float]:
    """
    @return the app's level pairs with their shares (Bloom's mix times difficulty mix)
    """
    return {(bloom, difficulty): b * d for bloom, b in DEFAULT_BLOOM_MIX.items()
            for difficulty, d in DEFAULT_DIFFICULTY_MIX.items()}


def is_harder(bloom: Bloom, difficulty: Difficulty) -> bool:
    """
    @param bloom a Bloom's level
    @param difficulty a difficulty
    @return true for the thinking band: apply or above, or hard
    """
    return bloom in HARDER_BLOOMS or difficulty in HARDER_DIFFICULTIES


def largest_remainder(total: int, shares: dict) -> dict:
    """
    @param total how many to hand out
    @param shares label -> share
    @return label -> count, summing to total (ties to the earlier label)
    """
    weight = sum(shares.values())
    exact = {label: total * share / weight for label, share in shares.items()}
    counts = {label: math.floor(value) for label, value in exact.items()}
    order = sorted(shares, key=lambda label: (-round(exact[label] - counts[label], 9),
                                              list(shares).index(label)))
    for label in order[: total - sum(counts.values())]:
        counts[label] += 1
    return counts


def plan_calls(
    chunks: dict[str, list[tuple[dict, Chunk]]],
    *,
    target_items: int = TARGET_KEPT_ITEMS,
    keep_rate: float = EXPECTED_KEEP_RATE,
    seed: int = 0,
    thinking_share: float = THINKING_CALL_SHARE,
) -> list[PlannedCall]:
    """
    Plans the whole run (see the module docstring): units, levels, key positions, forms, thinking.

    @param chunks per language, the (passage, chunk) pairs to use
    @param target_items kept items the run aims at
    @param keep_rate the share of requested items expected to be kept
    @param seed the plan's seed
    @param thinking_share share of the calls that think (harder band only; capped by its size)
    @return the calls, in the order they run (the deficits interleave languages, types and bands,
            so any prefix, e.g. the pilot's, mixes them all)
    """
    needed = math.ceil(target_items / max(keep_rate, 0.01))
    order: dict[str, list[tuple[dict, Chunk]]] = {}
    for lang, pairs in chunks.items():
        shuffled = list(pairs)
        random.Random(f"{seed}:{lang}").shuffle(shuffled)
        order[lang] = shuffled
    lang_shares = {lang: (THAI_SHARE if lang == "th" else 1 - THAI_SHARE)
                   for lang, pairs in order.items() if pairs}
    pairs_by_level = level_pairs()
    harder = sum(share for (b, d), share in pairs_by_level.items() if is_harder(b, d))
    band_shares = {True: harder, False: 1 - harder}

    cursor = dict.fromkeys(order, 0)
    used: dict[str, list[QuestionType]] = defaultdict(list)
    lang_items, type_items, per_count = Counter(), Counter(), Counter()
    option_items: dict[QuestionType, Counter] = defaultdict(Counter)
    # Bands are balanced within each (type, language), so thinking never goes with one type.
    band_items: dict[tuple[QuestionType, str], Counter] = defaultdict(Counter)
    units = []
    while sum(lang_items.values()) < needed and lang_shares:
        n_items = pick(ITEMS_PER_CALL_MIX, per_count)
        lang = pick(lang_shares, lang_items, n_items)
        pairs = order[lang]
        if cursor[lang] >= len(pairs) * MAX_UNITS_PER_CHUNK:
            lang_shares.pop(lang)
            continue
        passage, chunk = pairs[cursor[lang] % len(pairs)]
        cursor[lang] += 1
        fresh = [t for t in TYPE_MIX if t not in used[chunk.id]] or list(TYPE_MIX)
        qtype = pick(TYPE_MIX, type_items, n_items, allowed=fresh)
        n_options = pick(OPTION_MIX[qtype], option_items[qtype], n_items)
        thinking = pick(band_shares, band_items[(qtype, lang)], n_items)
        used[chunk.id].append(qtype)
        for counter, label in ((lang_items, lang), (type_items, qtype),
                               (band_items[(qtype, lang)], thinking),
                               (option_items[qtype], n_options)):
            counter[label] += n_items
        per_count[n_items] += 1
        units.append((passage, chunk, lang, qtype, n_options, thinking, n_items))

    levels: dict[bool, list[tuple[Bloom, Difficulty]]] = {}
    for band in (True, False):
        band_pairs = {pair: share for pair, share in pairs_by_level.items()
                      if is_harder(*pair) == band}
        total = sum(unit[6] for unit in units if unit[5] == band)
        dealt = [pair for pair, count in largest_remainder(total, band_pairs).items()
                 for _ in range(count)]
        random.Random(f"{seed}:levels:{band}").shuffle(dealt)
        levels[band] = dealt

    groups: dict[tuple[QuestionType, int], int] = Counter()
    for unit in units:
        groups[(unit[3], unit[4])] += unit[6]
    positions = {group: balanced_positions(count, group[1],
                                           random.Random(f"{seed}:keys:{group[0].value}:{group[1]}"))
                 for group, count in groups.items()}

    calls: list[PlannedCall] = []
    seen_ids: Counter = Counter()
    taken = {True: 0, False: 0}
    position_taken: Counter = Counter()
    supported: dict[str, dict] = {}
    for passage, chunk, lang, qtype, n_options, thinking, n_items in units:
        slots = []
        for i in range(n_items):
            bloom, difficulty = levels[thinking][taken[thinking]]
            taken[thinking] += 1
            group = (qtype, n_options)
            key = positions[group][position_taken[group]]
            position_taken[group] += 1
            slots.append(Slot(i, 0, bloom, difficulty, qtype, n_options, key))
        slots.sort(key=lambda s: list(Bloom).index(s.bloom))
        slots = [Slot(i, 0, s.bloom, s.difficulty, s.type, s.n_options, s.key_position)
                 for i, s in enumerate(slots)]
        base = f"{chunk.id}|{qtype.value}-{n_options}|{'think' if thinking else 'plain'}"
        seen_ids[base] += 1
        call_id = base if seen_ids[base] == 1 else f"{base}#{seen_ids[base]}"
        calls.append(PlannedCall(call_id, passage, chunk, lang, qtype, n_options, thinking, slots))
        if qtype is QuestionType.SINGLE and chunk.id not in supported:
            supported[chunk.id] = supported_forms(chunk.text, lang)
    singles = [(c, i) for c, call in enumerate(calls) for i, slot in enumerate(call.slots)
               if call.question_type is QuestionType.SINGLE]
    picks = allocate_forms([(calls[c].slots[i].bloom, supported[calls[c].chunk.id],
                             calls[c].chunk.id) for c, i in singles])
    for (c, i), (form, cue) in zip(singles, picks, strict=True):
        slot = calls[c].slots[i]
        calls[c].slots[i] = Slot(slot.index, 0, slot.bloom, slot.difficulty, slot.type,
                                 slot.n_options, slot.key_position, form, cue)
    # Thinking: a harder-band call thinks while its (type, language) is below the share.
    seen, thinking = Counter(), Counter()
    for call in calls:
        group = (call.question_type, call.lang)
        seen[group] += 1
        if call.harder and thinking[group] < thinking_share * seen[group]:
            call.thinking = True
            thinking[group] += 1
    return calls


def forms_pilot_calls(plan: list[PlannedCall], done: set[str]) -> list[PlannedCall]:
    """
    Picks single-answer calls that together ask for every question form in both languages.

    Calls of the easier band are taken first (with thinking on the harder band, a thinking call
    costs about four times as much per item), then harder-band calls for the pairs only they hold
    (what_if goes to apply and analyze slots, which are in the harder band).

    @param plan the whole plan
    @param done call ids already finished
    @return calls in plan order, each adding a (form, language) pair not covered before, until
            every pair is covered (or no call adds one)
    """
    wanted = {(form, lang) for form in FORM_ORDER for lang in ("th", "en")}
    chosen: set[str] = set()
    for harder in (False, True):
        for call in plan:
            if (call.question_type is not QuestionType.SINGLE or call.call_id in done
                    or call.harder != harder):
                continue
            adds = {(slot.form, call.lang) for slot in call.slots} & wanted
            if adds:
                chosen.add(call.call_id)
                wanted -= adds
            if not wanted:
                break
    return [call for call in plan if call.call_id in chosen]


CACHE_BLOCK_CALLS = 8
"""Calls of one group sent one after another, so they share their prompt prefix in the cache."""


def cache_order(calls: list[PlannedCall], block: int = CACHE_BLOCK_CALLS) -> list[PlannedCall]:
    """
    Orders calls so that consecutive ones share a long prompt prefix, without leaving any group
    to the end: calls are grouped by language, question type and option count (the verifier's
    system prompt and the generator's type line depend on the type and option count), and the
    groups take turns in blocks of `block` calls, the group furthest behind its share going next.
    A run stopped by its cap or target has then covered every group in proportion. (Sorting the
    groups one after another, as before, let batch 1 spend its whole cap on Thai single-answer and
    select-all calls: 2,731 Thai items and 27 English ones.)

    @param calls the calls to run
    @param block calls of one group per turn
    @return the same calls, interleaved by group, plan order within a group
    """
    types = list(QuestionType)
    groups: dict[tuple, list[PlannedCall]] = {}
    for call in calls:
        key = (call.lang != "th", types.index(call.question_type), call.n_options)
        groups.setdefault(key, []).append(call)
    taken = {key: 0 for key in groups}
    ordered: list[PlannedCall] = []
    while len(ordered) < len(calls):
        key = min((k for k in groups if taken[k] < len(groups[k])),
                  key=lambda k: (taken[k] / len(groups[k]), k))
        ordered.extend(groups[key][taken[key]:taken[key] + block])
        taken[key] = min(taken[key] + block, len(groups[key]))
    return ordered


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """
    @param path a JSONL file
    @return its records; a missing file gives none, and a torn line (a crash mid-write) is skipped
    """
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """
    Appends rows and flushes; a file left without a final newline (a torn write) gets one first.

    @param path the file (created with its folder if missing)
    @param rows the rows
    """
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                with path.open("ab") as g:
                    g.write(b"\n")
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def kept_by_document(records: list[dict[str, Any]]) -> dict[str, list[GeneratedItem]]:
    """
    @param records the items file's records
    @return the kept items of each source document (passage id), for the duplicate check
    """
    kept: dict[str, list[GeneratedItem]] = defaultdict(list)
    for record in records:
        document = record.get("document_id") or record["passage_id"].split("#")[0]
        for item in record.get("items", []):
            try:
                kept[document].append(parse_generated(item))
            except ValueError:
                continue
    return kept


def run_call(call: PlannedCall, budget: Budget, seed: int, *, teacher_factory=None,
             verifier_factory=None, thinking: bool | None = None) -> CallOutcome:
    """
    Generates and checks one call (code checks and the verifier, not duplicates).

    Each call gets its own clients, so its usage (every attempt, retries included) and cost are
    exact even with several calls in flight; both share the run's budget.

    @param call the planned call
    @param budget the run's cap
    @param seed the run seed
    @param teacher_factory builds the call's generator from its thinking flag (tests pass a
           fake); None for a DeepSeekClient(GENERATOR) on the budget
    @param verifier_factory builds the call's verifier (tests pass a fake); None for a
           DeepSeekClient(VERIFIER) on the budget
    @param thinking whether the teacher thinks, or None for the plan's call.thinking (the paired
           comparison runs a call both ways)
    @return the outcome; a budget stop or a server failure is recorded in it, never raised
    """
    started = time.perf_counter()
    thinking = call.thinking if thinking is None else thinking
    teacher = (teacher_factory or (lambda thinking: DeepSeekClient(
        GENERATOR, thinking=thinking, budget=budget)))(thinking)
    verifier = (verifier_factory or (lambda: DeepSeekClient(VERIFIER, budget=budget)))()
    outcome = CallOutcome(call, None, thinking=thinking)
    try:
        outcome.generation = generate_for_chunk(
            teacher, call.chunk, call.slots, call.lang, style="full",
            temperature=DEFAULT_TEMPERATURE,
            seed=seed + zlib.crc32(call.call_id.encode("utf-8")) % 100_000,
            lesson_title=call.passage.get("title"))
        if outcome.generation.error is not None:
            outcome.error = outcome.generation.error
            return outcome
        entries = items_from_calls([outcome.generation], seed, 0, call.lang)
        items = [item for _, item, _ in entries if item is not None]
        outcome.report_slots = [slot.index for slot, item, _ in entries if item is not None]
        if items:
            try:
                outcome.reports = run_checks(items, [0] * len(items), [call.chunk], call.lang,
                                             verifier=verifier, embedder=None, closed_book=True,
                                             stats=CheckStats(), duplicates=False)
            except BudgetExceeded as e:
                outcome.error = f"verifier: {e}"
            except LLMError as e:
                outcome.error = f"verifier failed: {e}"
                outcome.verifier_failed = True
    finally:
        for client, name in ((teacher, "generation_usage"), (verifier, "verifier_usage")):
            usage = getattr(client, "usage", None)
            setattr(outcome, name, dict(vars(usage)) if usage is not None else {})
            close = getattr(client, "close", None)
            if close is not None:
                close()
        outcome.seconds = time.perf_counter() - started
    return outcome


def kept_texts(outcome: CallOutcome) -> set[str]:
    """
    @param outcome a call
    @return the stem (true/false: the statement) of every kept item, to tell which reports were
            kept (a report's item keeps the statement in its stem)
    """
    return {getattr(item, "stem", None) or getattr(item, "statement", "") for item in outcome.kept}


def keepable(report: ItemReport) -> bool:
    """
    @param report an item's report (before the duplicate check)
    @return true if it passed every reject check and both verifier calls judged it
    """
    return (report.passed and report.check(ANSWERABLE) is not None
            and report.check(STANDALONE) is not None)


def make_record(outcome: CallOutcome) -> dict[str, Any]:
    """
    @param outcome a call with at least one kept item
    @return its source item record (docs/design/design.md, "Training data", plus the type fields)
    """
    call = outcome.call
    return {
        "source": SOURCE,
        "passage_id": call.chunk.id,
        "document_id": call.passage["id"],
        "lang": call.lang,
        "title": call.passage.get("title"),
        "heading": call.chunk.heading if call.chunk.heading != call.passage.get("title") else None,
        "passage": call.chunk.text,
        "type": call.question_type.value,
        "n_options": call.n_options,
        "thinking": outcome.reply_thinking,
        "slot_band": call.slot_band,
        "items": [item.model_dump(mode="json") for item in outcome.kept],
        "license": LICENSE,
        "url": call.passage.get("url"),
        "category": call.passage.get("category"),
        "generator": GENERATOR,
        "verifier": VERIFIER,
        "prompt_version": PROMPT_VERSION,
        "verifier_prompt_version": VERIFIER_PROMPT_VERSION,
        "call_id": call.call_id,
        "cost_usd": round(outcome.cost_usd, 6),
    }


def make_progress_line(outcome: CallOutcome, batch: str | None = None) -> dict[str, Any]:
    """
    @param outcome a call, finished or not (an unfinished one is written too, so its cost is in
           the figures; it is not marked done and runs again)
    @param batch the batch the call ran in (BATCHES)
    @return its progress line: what it asked, what came back, what was kept and rejected, its
            usage and cost
    """
    call, generation = outcome.call, outcome.generation
    failed_checks = Counter(check.name for report in outcome.reports for check in report.failures)
    kept_stems = kept_texts(outcome)
    form_results = [
        {"planned": report.item.form.value, "produced": classify(report.item.stem)[1],
         "passed_checks": keepable(report), "kept": report.item.stem in kept_stems}
        for report in outcome.reports if report.item.form is not None
    ]
    return {
        "call_id": call.call_id,
        "batch": batch,
        "finished": outcome.error is None,
        "error": outcome.error,
        "forms": form_results,
        "chunk_id": call.chunk.id,
        "document_id": call.passage["id"],
        "lang": call.lang,
        "type": call.question_type.value,
        "n_options": call.n_options,
        "thinking": outcome.thinking,
        "slot_band": call.slot_band,
        "reply_thinking": outcome.reply_thinking if generation and generation.result else None,
        "fallback_plain": bool(outcome.reply_usage.get("fallback_plain", False)),
        "finish_reasons": outcome.reply_usage.get("finish_reasons", []),
        "reasoning_by_attempt": outcome.reply_usage.get("reasoning_by_attempt", []),
        "requested": len(call.slots),
        "valid": len(generation.valid_items) if generation else 0,
        "passed_checks": sum(keepable(r) for r in outcome.reports),
        "kept": len(outcome.kept),
        "item_errors": [e for e in (generation.item_errors if generation else []) if e],
        "failed_checks": dict(failed_checks),
        "checks": check_pass_counts(outcome.reports),
        "generation_usage": outcome.generation_usage,
        "verifier_usage": outcome.verifier_usage,
        "cost_usd": round(outcome.cost_usd, 6),
        "seconds": round(outcome.seconds, 2),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def cache_hit_share(usages: list[dict[str, Any]]) -> float | None:
    """
    @param usages usage totals (qgen.llm.UsageTotals as dicts)
    @return the share of their prompt tokens served from DeepSeek's cache, or None without any
    """
    hit = sum(u.get("cache_hit_tokens", 0) for u in usages)
    miss = sum(u.get("cache_miss_tokens", 0) for u in usages)
    return hit / (hit + miss) if hit + miss else None


def group_figures(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """
    @param lines progress lines, unfinished ones included: their spend is real, so it counts in
           the cost and the cost per kept item; their items count nowhere (the call runs again)
    @return calls, items, kept, keep rate, cost (and the failed calls' part of it), cost per kept
            item, tokens, the cache-hit shares and the mean seconds per call
    """
    finished = [line for line in lines if line.get("finished", True)]
    failed = [line for line in lines if not line.get("finished", True)]
    cost = sum(line["cost_usd"] for line in lines)
    kept = sum(line["kept"] for line in finished)
    requested = sum(line["requested"] for line in finished)
    return {
        "calls": len(finished), "failed_calls": len(failed), "items_requested": requested,
        "items_valid": sum(line["valid"] for line in finished),
        "items_passed_checks": sum(line["passed_checks"] for line in finished),
        "items_kept": kept, "keep_rate": kept / requested if requested else None,
        "cost_usd": round(cost, 4),
        "failed_calls_cost_usd": round(sum(line["cost_usd"] for line in failed), 4),
        "generation_cost_usd": round(sum(line["generation_usage"].get("cost_usd", 0.0)
                                         for line in lines), 4),
        "verifier_cost_usd": round(sum(line["verifier_usage"].get("cost_usd", 0.0)
                                       for line in lines), 4),
        "cost_per_kept_item_usd": cost / kept if kept else None,
        "reasoning_tokens": sum(line["generation_usage"].get("reasoning_tokens", 0)
                                for line in lines),
        "completion_tokens": sum(line["generation_usage"].get("completion_tokens", 0)
                                 for line in lines),
        "generation_cache_hit_share": cache_hit_share([l["generation_usage"] for l in lines]),
        "verifier_cache_hit_share": cache_hit_share([l["verifier_usage"] for l in lines]),
        "plain_fallbacks": sum(l["generation_usage"].get("plain_fallbacks", 0) for l in lines),
        "mean_call_seconds": (sum(line["seconds"] for line in finished) / len(finished)
                              if finished else None),
    }


def line_band(line: dict[str, Any]) -> str:
    """
    @param line a progress line
    @return its slot band, "harder" or "easier" (from its call id for lines written before the
            band was recorded)
    """
    return line.get("slot_band") or ("harder" if "|think" in line["call_id"] else "easier")


def summarize(progress: list[dict[str, Any]], records: list[dict[str, Any]],
              planned: list[PlannedCall], workers: int, run: dict[str, Any]) -> dict[str, Any]:
    """
    Sums up every call (all runs; a failed call's spend included) and projects the full run.

    @param progress every progress line, earlier runs included
    @param records every record, for the example items
    @param planned the whole plan, for the projection
    @param workers calls in flight at once, for the time projection
    @param run this run's figures (calls, seconds, stop reason)
    @return the summary (see the module docstring)
    """
    group = group_figures

    def json_rates(usages: list[dict[str, Any]]) -> dict[str, Any]:
        calls = sum(u.get("calls", 0) for u in usages)
        attempts = sum(u.get("attempts", 0) for u in usages)
        blank = sum(u.get("blank_replies", 0) for u in usages)
        invalid = sum(u.get("invalid_replies", 0) for u in usages)
        return {
            "calls": calls, "attempts": attempts, "unusable_attempts": blank + invalid,
            "blank": blank, "invalid": invalid,
            "unusable_rate": (blank + invalid) / attempts if attempts else None,
            "retry_rate": (attempts - calls) / calls if calls else None,
            "calls_still_invalid": sum(u.get("failed_calls", 0) for u in usages),
        }

    every_line = progress
    progress = [line for line in progress if line.get("finished", True)]
    rejected: Counter = Counter()
    schema_invalid = 0
    for line in progress:
        rejected.update(line["failed_checks"])
        schema_invalid += line["requested"] - line["valid"]
    duplicates_dropped = sum(line["passed_checks"] - line["kept"] for line in progress)

    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        qtype = record.get("type", "single")
        for item in record.get("items", []):
            if len(examples[qtype]) >= EXAMPLES_PER_TYPE:
                break
            short = {name: (value if not isinstance(value, str) else value[:EXAMPLE_CHARS])
                     for name, value in item.items()}
            for name in ("distractors", "correct_answers"):
                if isinstance(short.get(name), list):
                    short[name] = [v[:EXAMPLE_CHARS] for v in short[name]]
            examples[qtype].append({"lang": record["lang"], "n_options": record.get("n_options"),
                                    "thinking": record.get("thinking"), "item": short})

    done = {line["call_id"] for line in progress}
    by_mode = {mode: group([l for l in every_line if l["thinking"] == (mode == "thinking")])
               for mode in ("thinking", "plain")}
    by_band = {band: group([l for l in every_line if line_band(l) == band])
               for band in ("harder", "easier")}
    forms_seen = [dict(f, lang=l["lang"]) for l in progress for f in l.get("forms", [])]
    form_report: dict[str, Any] = {}
    for lang in ("th", "en"):
        rows = [f for f in forms_seen if f["lang"] == lang]
        if not rows:
            continue
        per_form = {}
        for form in FORM_ORDER:
            asked = [f for f in rows if f["planned"] == form.value]
            if asked:
                per_form[form.value] = {
                    "asked": len(asked), "followed": sum(f["produced"] == f["planned"] for f in asked),
                    "kept": sum(f["kept"] for f in asked)}
        kept_mix = Counter(f["produced"] for f in rows if f["kept"])
        form_report[lang] = {
            "asked": len(rows),
            "follow_rate": sum(f["produced"] == f["planned"] for f in rows) / len(rows),
            "per_form": per_form,
            "kept_mix": dict(kept_mix.most_common()),
            "kept_what_share": kept_mix["what"] / sum(kept_mix.values()) if kept_mix else None,
        }
    thinking_items = sum(len(c.slots) for c in planned if c.thinking)
    planned_share = thinking_items / max(sum(len(c.slots) for c in planned), 1)
    mean_items = max(statistics_mean([len(c.slots) for c in planned]), 1)
    projections = {}
    for setting, thinking_share in (("thinking_off", 0.0), ("as_planned", planned_share)):
        shares = {"thinking": thinking_share, "plain": 1 - thinking_share}
        if any(share and not by_mode[mode]["cost_per_kept_item_usd"] for mode, share in shares.items()):
            continue
        per_kept = sum(share * by_mode[mode]["cost_per_kept_item_usd"]
                       for mode, share in shares.items() if share)
        keep = sum(share * by_mode[mode]["keep_rate"] for mode, share in shares.items() if share)
        seconds = sum(share * by_mode[mode]["mean_call_seconds"]
                      for mode, share in shares.items() if share)
        calls_needed = math.ceil(TARGET_KEPT_ITEMS / max(keep, 0.01) / mean_items)
        projections[setting] = {
            "target_kept_items": TARGET_KEPT_ITEMS,
            "cost_usd": round(per_kept * TARGET_KEPT_ITEMS, 2),
            "cost_per_kept_item_usd": per_kept,
            "keep_rate": keep,
            "calls_needed": calls_needed,
            "hours_at_workers": round(calls_needed * seconds / max(workers, 1) / 3600, 2),
            "workers": workers,
            "thinking_share_of_items": thinking_share,
        }
    projection = projections.get("as_planned")
    return {
        "all_runs": {
            "calls_done": len(done),
            "calls_planned": len(planned),
            "by_mode": by_mode,
            "by_slot_band": by_band,
            "by_type": {qtype.value: group([l for l in every_line if l["type"] == qtype.value])
                        for qtype in QuestionType},
            "total": group(every_line),
            "json": {"generation": json_rates([l["generation_usage"] for l in every_line]),
                     "verifier": json_rates([l["verifier_usage"] for l in every_line])},
            "unfinished_calls": len(every_line) - len(progress),
            "spent_usd": round(sum(l.get("cost_usd", 0.0) for l in every_line), 4),
            "rejected_by_check": dict(rejected.most_common()),
            "schema_invalid_items": schema_invalid,
            "duplicates_dropped": duplicates_dropped,
            "item_errors": Counter(e.split(":")[0] for l in progress for e in l["item_errors"]).most_common(8),
            "forms": form_report,
        },
        "this_run": run,
        "projection": projection,
        "projections": projections,
        "examples": dict(examples),
    }


def statistics_mean(values: list[float]) -> float:
    """
    @param values numbers
    @return their mean, or 0.0 for none
    """
    return sum(values) / len(values) if values else 0.0


def _clock(seconds: float) -> str:
    """
    @param seconds a duration
    @return it as h:mm:ss
    """
    seconds = int(round(max(seconds, 0)))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments, with args.batch set to the run's batch (BATCHES)
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--batch", choices=sorted(BATCHES), default=None,
                        help="the batch this run belongs to: its cap counts every run of it")
    parser.add_argument("--budget-usd", type=float, default=None,
                        help="a lower cap than the batch's (it can't raise it)")
    parser.add_argument("--pilot", action="store_true",
                        help=f"run the first {PILOT_CALLS} calls of the plan (batch pilot)")
    parser.add_argument("--forms-pilot", action="store_true",
                        help="run single-answer calls that cover every question form in both "
                             "languages (batch forms_pilot)")
    parser.add_argument("--thinking-pairs", action="store_true",
                        help=f"run {PAIR_SLOTS_PER_LANG} harder slots per language with and without "
                             "thinking (batch thinking_pairs)")
    parser.add_argument("--thinking-share", type=float, default=THINKING_CALL_SHARE,
                        help="share of the calls that think (harder band only); 0 for none")
    parser.add_argument("--limit-calls", type=int, default=None, help="calls to run this time")
    parser.add_argument("--target-items", type=int, default=TARGET_KEPT_ITEMS)
    parser.add_argument("--keep-rate", type=float, default=EXPECTED_KEEP_RATE,
                        help="expected share of requested items kept, for sizing the plan")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embedder", default="bge-m3", help='duplicate-check embedder, or "none"')
    parser.add_argument("--allow-peak", action="store_true",
                        help="also run during DeepSeek's peak hours (twice the price)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    parser.add_argument("--items-file", type=Path, default=ITEMS_FILE)
    parser.add_argument("--progress-file", type=Path, default=PROGRESS_FILE)
    parser.add_argument("--summary-file", type=Path, default=SUMMARY_FILE)
    parser.add_argument("--ledger-file", type=Path, default=LEDGER_FILE)
    parser.add_argument("--pairs-file", type=Path, default=PAIRS_FILE)
    parser.add_argument("--pairs-summary-file", type=Path, default=PAIRS_SUMMARY_FILE)
    args = parser.parse_args(argv)
    modes = [name for name, on in (("pilot", args.pilot), ("forms_pilot", args.forms_pilot),
                                   ("thinking_pairs", args.thinking_pairs)) if on]
    if len(modes) > 1 or (modes and args.batch and args.batch != modes[0]):
        parser.error("give one of --pilot, --forms-pilot, --thinking-pairs or --batch")
    args.batch = modes[0] if modes else args.batch
    if args.batch is None and not args.dry_run:
        parser.error("give --batch (batch1, ...), --pilot, --forms-pilot, --thinking-pairs or "
                     "--dry-run")
    if args.batch is not None and not BATCHES[args.batch].built:
        parser.error(f"{args.batch} is not run by this script ({BATCHES[args.batch].description})")
    if args.batch is not None:
        cap = BATCHES[args.batch].cap_usd
        args.budget_usd = cap if args.budget_usd is None else min(args.budget_usd, cap)
    if args.pilot:
        args.limit_calls = args.limit_calls or PILOT_CALLS
    if modes:
        args.workers = min(args.workers, 3)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if not 0 <= args.thinking_share <= 1:
        parser.error("--thinking-share must be between 0 and 1")
    return args


def describe_plan(calls: list[PlannedCall], dropped: dict[str, int]) -> list[str]:
    """
    @param calls the plan
    @param dropped chunks dropped for overlapping the test set, per language
    @return lines describing it: calls and items per language, type, option count, band and
            thinking
    """
    items = Counter()
    for call in calls:
        items[("lang", call.lang)] += len(call.slots)
        items[("type", call.question_type.value)] += len(call.slots)
        items[("options", f"{call.question_type.value}-{call.n_options}")] += len(call.slots)
        items[("band", call.slot_band)] += len(call.slots)
        items[("thinking", "thinking" if call.thinking else "plain")] += len(call.slots)
    total = sum(len(c.slots) for c in calls) or 1
    lines = [f"{len(calls)} calls, {total} items planned; chunks dropped for test overlap: "
             f"{dict(dropped)}"]
    for kind in ("lang", "type", "options", "band", "thinking"):
        parts = [f"{label} {n} ({n / total:.0%})" for (k, label), n in sorted(items.items()) if k == kind]
        lines.append(f"  {kind}: " + ", ".join(parts))
    thinking_calls = sum(c.thinking for c in calls)
    lines.append(f"  thinking calls: {thinking_calls} of {len(calls)} "
                 f"({thinking_calls / max(len(calls), 1):.0%}), all in the harder band")
    return lines


def ledger_spent(rows: list[dict[str, Any]], batch: str) -> tuple[float, int]:
    """
    @param rows the ledger's lines
    @param batch a batch name
    @return what the batch has spent (finished calls' costs, failed ones included, plus
            ORPHAN_CALL_USD per call that started and never finished), and how many orphans
    """
    starts, finishes, spent = Counter(), Counter(), 0.0
    for row in rows:
        if row.get("batch") != batch:
            continue
        if row.get("event") == "start":
            starts[row["job"]] += 1
        elif row.get("event") == "finish":
            finishes[row["job"]] += 1
            spent += float(row.get("cost_usd", 0.0))
    orphans = sum(max(n - finishes[job], 0) for job, n in starts.items())
    return spent + orphans * ORPHAN_CALL_USD, orphans


def can_start(now: datetime) -> bool:
    """
    @param now the current time (UTC)
    @return true if a call may start: off-peak now and PEAK_MARGIN_S from now
    """
    return is_off_peak(now) and is_off_peak(now + timedelta(seconds=PEAK_MARGIN_S))


def pair_calls(plan: list[PlannedCall], done: set[str], skip: set[str],
               per_lang: int = PAIR_SLOTS_PER_LANG) -> list[PlannedCall]:
    """
    Picks the paired comparison's calls: harder-band calls in plan order (so the types and option
    counts come as the plan mixes them), whole calls only, until each language has exactly
    per_lang slots (a call that would overshoot is passed over).

    @param plan the whole plan
    @param done call ids already finished
    @param skip call ids to leave out (the forms pilot's)
    @param per_lang slots per language
    @return the calls
    """
    chosen, slots = [], Counter()
    for call in plan:
        if not call.harder or call.call_id in done or call.call_id in skip:
            continue
        if slots[call.lang] + len(call.slots) > per_lang:
            continue
        chosen.append(call)
        slots[call.lang] += len(call.slots)
        if all(slots[lang] >= per_lang for lang in ("th", "en")):
            break
    return chosen


@dataclass
class Job:
    """
    One call to send.

    @param key its ledger id (the call id, plus "|thinking" or "|plain" for a pair side)
    @param call the planned call
    @param thinking whether the teacher thinks
    @param side "thinking" or "plain" for a pair side, else None
    """

    key: str
    call: PlannedCall
    thinking: bool
    side: str | None = None


def execute(jobs: list[Job], args: argparse.Namespace, budget: Budget, on_outcome,
            stop_when=None) -> dict[str, Any]:
    """
    Sends jobs on a thread pool within the budget and off-peak, writing the ledger.

    @param jobs the jobs, in order
    @param args the parsed arguments (workers, seed, allow_peak, batch, ledger_file)
    @param budget the batch's cap
    @param on_outcome called in this thread with (job, outcome) for every job that came back,
           finished or not; it may raise LLMError (the embedder), which stops the run
    @param stop_when returns true when no more jobs should start (the batch's target), or None
    @return the run's figures: calls, failed, kept, stopped (why), status (1 if a server failed)
    """
    run: dict[str, Any] = {"jobs": len(jobs), "calls": 0, "failed": 0, "kept": 0, "stopped": None,
                           "status": 0}
    started = time.perf_counter()
    spent_before = budget.spent_usd
    pending: dict[Future, Job] = {}
    queue = list(jobs)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            while queue or pending:
                while queue and len(pending) < args.workers and run["stopped"] is None:
                    if stop_when is not None and stop_when():
                        run["stopped"] = "target reached"
                        break
                    if not args.allow_peak and not can_start(datetime.now(timezone.utc)):
                        if not pending:
                            print("peak hours (DeepSeek bills twice): waiting for off-peak...",
                                  flush=True)
                            time.sleep(PEAK_WAIT_S)
                        break
                    job = queue.pop(0)
                    append_jsonl(args.ledger_file, [{
                        "event": "start", "batch": args.batch, "job": job.key,
                        "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}])
                    pending[pool.submit(run_call, job.call, budget, args.seed,
                                        thinking=job.thinking)] = job
                if run["stopped"] is not None:
                    queue.clear()
                if not pending:
                    continue
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    job = pending.pop(future)
                    outcome = future.result()
                    append_jsonl(args.ledger_file, [{
                        "event": "finish", "batch": args.batch, "job": job.key,
                        "finished": outcome.error is None, "cost_usd": round(outcome.cost_usd, 6),
                        "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}])
                    if outcome.error is not None:
                        run["failed"] += 1
                        print(f"  {job.key}: not finished ({outcome.error})", flush=True)
                        if "budget" in outcome.error:
                            run["stopped"] = run["stopped"] or "budget"
                        elif outcome.verifier_failed:
                            run["stopped"] = run["stopped"] or "verifier failed"
                            run["status"] = 1
                    else:
                        run["calls"] += 1
                    on_outcome(job, outcome)
                    run["kept"] += len(outcome.kept)
                    elapsed = time.perf_counter() - started
                    done_now = run["calls"] + run["failed"]
                    spent = budget.spent_usd
                    mean_cost = (spent - spent_before) / max(done_now, 1)
                    eta = elapsed / done_now * (len(jobs) - done_now) if done_now else 0
                    print(f"[{done_now}/{len(jobs)} calls] kept {run['kept']} items this run | "
                          f"${spent:.4f} of ${budget.limit_usd:.2f} spent "
                          f"(${spent - spent_before:.4f} now), ~"
                          f"${spent + mean_cost * (len(jobs) - done_now):.3f} at the end | "
                          f"elapsed {_clock(elapsed)}, ETA {_clock(eta)}", flush=True)
    except KeyboardInterrupt:
        run["stopped"] = "interrupted"
    except LLMError as e:
        run["stopped"] = f"embedder failed ({e})"
        run["status"] = 1
    run["seconds"] = round(time.perf_counter() - started, 1)
    run["spent_this_run_usd"] = round(budget.spent_usd - spent_before, 6)
    return run


def item_review(report: ItemReport, kept_stems: set[str]) -> dict[str, Any]:
    """
    @param report an item's report
    @param kept_stems stems of the side's kept items
    @return the item as shown to a student (options in order, keys), every check's result, and
            whether it passed and was kept, for the review sheet
    """
    item = report.item
    return {
        "item": item.model_dump(mode="json"),
        "checks": [{"name": c.name, "passed": c.passed, "severity": c.severity,
                    "detail": c.detail[:300]} for c in report.checks],
        "failed_checks": [c.name for c in report.failures],
        "passed_checks": keepable(report),
        "kept": item.stem in kept_stems,
        "form_asked": item.form.value if item.form is not None else None,
        "form_produced": classify(item.stem)[1] if item.type is QuestionType.SINGLE else None,
    }


def side_record(outcome: CallOutcome) -> dict[str, Any]:
    """
    @param outcome one side of a pair
    @return its cost, seconds, tokens, reply mode, checks and items, for thinking_pairs.jsonl
    """
    generation = outcome.generation
    kept_stems = kept_texts(outcome)
    by_slot: dict[int, Any] = dict(zip(outcome.report_slots,
                                       (item_review(r, kept_stems) for r in outcome.reports),
                                       strict=True))
    errors = generation.item_errors if generation else []
    return {
        "finished": outcome.error is None,
        "error": outcome.error,
        "thinking_asked": outcome.thinking,
        "reply_thinking": outcome.reply_thinking if generation and generation.result else None,
        "fallback_plain": bool(outcome.reply_usage.get("fallback_plain", False)),
        "finish_reasons": outcome.reply_usage.get("finish_reasons", []),
        "cost_usd": round(outcome.cost_usd, 6),
        "generation_cost_usd": round(float(outcome.generation_usage.get("cost_usd", 0.0)), 6),
        "verifier_cost_usd": round(float(outcome.verifier_usage.get("cost_usd", 0.0)), 6),
        "seconds": round(outcome.seconds, 2),
        "reasoning_tokens": outcome.generation_usage.get("reasoning_tokens", 0),
        "completion_tokens": outcome.generation_usage.get("completion_tokens", 0),
        "generation_cache_hit_share": cache_hit_share([outcome.generation_usage]),
        "valid": len(generation.valid_items) if generation else 0,
        "passed_checks": sum(keepable(r) for r in outcome.reports),
        "kept": len(outcome.kept),
        "slots": [by_slot.get(i) or {"error": errors[i] if i < len(errors) else outcome.error}
                  for i in range(len(outcome.call.slots))],
        "kept_items": [item.model_dump(mode="json") for item in outcome.kept],
    }


def pair_line(call: PlannedCall, sides: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    @param call the pair's planned call
    @param sides "thinking" and "plain" side records (side_record)
    @return the pair's line in thinking_pairs.jsonl
    """
    return {
        "pair_id": call.call_id,
        "lang": call.lang,
        "type": call.question_type.value,
        "n_options": call.n_options,
        "chunk_id": call.chunk.id,
        "document_id": call.passage["id"],
        "title": call.passage.get("title"),
        "heading": call.chunk.heading if call.chunk.heading != call.passage.get("title") else None,
        "passage": call.chunk.text,
        "url": call.passage.get("url"),
        "license": LICENSE,
        "slots": [{"bloom": s.bloom.value, "difficulty": s.difficulty.value,
                   "form": s.form.value if s.form is not None else None,
                   "key_position": s.key_position} for s in call.slots],
        "generator": GENERATOR,
        "verifier": VERIFIER,
        "prompt_version": PROMPT_VERSION,
        "verifier_prompt_version": VERIFIER_PROMPT_VERSION,
        "sides": sides,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def summarize_pairs(lines: list[dict[str, Any]], run: dict[str, Any]) -> dict[str, Any]:
    """
    @param lines thinking_pairs.jsonl lines (the last line per pair counts)
    @param run this run's figures
    @return totals per side (calls, slots, valid, passed, kept, keep rate, cost, cost per kept
            item, seconds, reasoning tokens, plain fallbacks, rejections per check, form follow
            rate) and how often each side alone kept a slot's item
    """
    latest = {line["pair_id"]: line for line in lines}
    out: dict[str, Any] = {"pairs": len(latest), "slots": sum(len(l["slots"]) for l in latest.values()),
                           "by_lang": dict(Counter(l["lang"] for l in latest.values())),
                           "by_type": dict(Counter(l["type"] for l in latest.values())),
                           "this_run": run}
    for name in ("thinking", "plain"):
        sides = [l["sides"].get(name) or {} for l in latest.values()]
        slots = [s for side in sides for s in side.get("slots", []) if s and "item" in s]
        cost = sum(side.get("cost_usd", 0.0) for side in sides)
        kept = sum(side.get("kept", 0) for side in sides)
        rejected = Counter(c for s in slots for c in s["failed_checks"])
        forms = [s for s in slots if s.get("form_asked")]
        out[name] = {
            "finished_calls": sum(bool(side.get("finished")) for side in sides),
            "items_valid": sum(side.get("valid", 0) for side in sides),
            "items_passed_checks": sum(side.get("passed_checks", 0) for side in sides),
            "items_kept": kept,
            "keep_rate": kept / out["slots"] if out["slots"] else None,
            "cost_usd": round(cost, 4),
            "cost_per_kept_item_usd": cost / kept if kept else None,
            "mean_call_seconds": statistics_mean([side.get("seconds", 0.0) for side in sides]),
            "reasoning_tokens": sum(side.get("reasoning_tokens", 0) for side in sides),
            "plain_fallbacks": sum(bool(side.get("fallback_plain")) for side in sides),
            "rejected_by_check": dict(rejected.most_common()),
            "form_follow_rate": (sum(s["form_produced"] == s["form_asked"] for s in forms) / len(forms)
                                 if forms else None),
        }
    both = only_thinking = only_plain = neither = 0
    for line in latest.values():
        think = (line["sides"].get("thinking") or {}).get("slots", [])
        plain = (line["sides"].get("plain") or {}).get("slots", [])
        for a, b in zip(think, plain):
            a_kept, b_kept = bool(a and a.get("kept")), bool(b and b.get("kept"))
            both += a_kept and b_kept
            only_thinking += a_kept and not b_kept
            only_plain += b_kept and not a_kept
            neither += not a_kept and not b_kept
    out["slot_outcomes"] = {"both_kept": both, "only_thinking_kept": only_thinking,
                            "only_plain_kept": only_plain, "neither_kept": neither}
    return out


def main(argv: list[str] | None = None) -> int:
    """
    Plans the run, then generates, checks and keeps items call by call within the batch's cap.

    @param argv command-line arguments, or None for sys.argv
    @return 0 on success (also when the cap or the target stopped the run), 1 if a server failed
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    build_sft = load_build_sft()
    test = build_sft.load_test_set()
    chunks, dropped = {}, {}
    for lang, passages in load_passages().items():
        chunks[lang], dropped[lang] = clean_chunks(passages, test)
    plan = plan_calls(chunks, target_items=args.target_items, keep_rate=args.keep_rate,
                      seed=args.seed, thinking_share=args.thinking_share)
    for line in describe_plan(plan, dropped):
        print(line)

    progress = read_jsonl(args.progress_file)
    records = read_jsonl(args.items_file)
    done = {line["call_id"] for line in progress if line.get("finished", True)}
    if args.thinking_pairs:
        paired = {line["pair_id"] for line in read_jsonl(args.pairs_file)
                  if all((line["sides"].get(s) or {}).get("finished") for s in ("thinking", "plain"))}
        todo = [c for c in pair_calls(plan, done, {c.call_id for c in forms_pilot_calls(plan, done)})
                if c.call_id not in paired]
    elif args.forms_pilot:
        todo = forms_pilot_calls(plan, done)
    else:
        todo = [call for call in plan if call.call_id not in done]
    if args.limit_calls is not None:
        todo = todo[:args.limit_calls]
    todo = cache_order(todo)
    print(f"{len(done)} calls done before; {len(todo)} to run now"
          + (" (each twice)" if args.thinking_pairs else ""))
    if args.dry_run or not todo:
        return 0

    batch = BATCHES[args.batch]
    ledger = read_jsonl(args.ledger_file)
    spent_before, orphans = ledger_spent(ledger, args.batch)
    budget = Budget(args.budget_usd, spent_usd=spent_before)
    print(f"batch {args.batch}: cap ${args.budget_usd:.2f}, ${spent_before:.4f} spent before"
          + (f" ({orphans} unfinished calls counted at ${ORPHAN_CALL_USD:.2f})" if orphans else ""))
    if budget.remaining_usd <= 0:
        print(f"the cap (${args.budget_usd:.2f}) is spent already; nothing to do")
        return 0
    embedder = None if args.embedder.lower() == "none" else Embedder(args.embedder, DEFAULT_OLLAMA_URL)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        if args.thinking_pairs:
            run = run_pairs(todo, args, budget, embedder)
        else:
            run = run_batch(todo, args, budget, embedder, progress, records, batch)
    finally:
        if embedder is not None:
            embedder.close()
    run.update({"batch": args.batch, "started_at": started_at, "spent_batch_usd":
                round(budget.spent_usd, 6), "cap_usd": args.budget_usd,
                "refused_requests": budget.refused, "thinking_share": args.thinking_share})
    if args.thinking_pairs:
        summary = summarize_pairs(read_jsonl(args.pairs_file), run)
        path = args.pairs_summary_file
    else:
        summary = summarize(progress, records, plan, args.workers, run)
        path = args.summary_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    shown = {k: summary[k] for k in ("this_run", "projection") if k in summary}
    print(json.dumps(shown or summary, ensure_ascii=False, indent=1))
    print(f"wrote {path}")
    return run["status"]


def run_batch(todo: list[PlannedCall], args: argparse.Namespace, budget: Budget, embedder,
              progress: list[dict[str, Any]], records: list[dict[str, Any]], batch: Batch) -> dict[str, Any]:
    """
    Runs plan calls: progress lines, records and the duplicate check against everything kept.

    @param todo the calls
    @param args the parsed arguments
    @param budget the batch's cap
    @param embedder the duplicate-check embedder, or None
    @param progress every progress line so far; this run's are appended
    @param records every record so far; this run's are appended
    @param batch the batch, for its target
    @return the run's figures (execute's, plus this run's group_figures)
    """
    kept = kept_by_document(records)
    first_line = len(progress)
    kept_before = sum(line["kept"] for line in progress if line.get("batch") == args.batch)

    def on_outcome(job: Job, outcome: CallOutcome) -> None:
        if outcome.error is None:
            finish(outcome, kept, embedder)
        progress.append(make_progress_line(outcome, args.batch))
        append_jsonl(args.progress_file, [progress[-1]])
        if outcome.error is None and outcome.kept:
            record = make_record(outcome)
            records.append(record)
            append_jsonl(args.items_file, [record])

    def target_reached() -> bool:
        if batch.target_kept is None:
            return False
        return kept_before + sum(l["kept"] for l in progress[first_line:]) >= batch.target_kept

    jobs = [Job(call.call_id, call, call.thinking) for call in todo]
    run = execute(jobs, args, budget, on_outcome, target_reached)
    run["figures"] = group_figures(progress[first_line:])
    run["batch_kept"] = kept_before + sum(l["kept"] for l in progress[first_line:])
    return run


def run_pairs(todo: list[PlannedCall], args: argparse.Namespace, budget: Budget, embedder) -> dict[str, Any]:
    """
    Runs every call twice, with and without thinking, and writes one line per pair.

    The two sides of a pair never see each other's items; each side's duplicate check runs on its
    own items only. Nothing is written to the progress or items files.

    @param todo the calls
    @param args the parsed arguments
    @param budget the batch's cap
    @param embedder the duplicate-check embedder, or None
    @return the run's figures (execute's)
    """
    sides: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    calls = {call.call_id: call for call in todo}
    written: set[str] = set()

    def on_outcome(job: Job, outcome: CallOutcome) -> None:
        if outcome.error is None:
            finish(outcome, {}, embedder)
        sides[job.call.call_id][job.side] = side_record(outcome)
        if len(sides[job.call.call_id]) == 2:
            append_jsonl(args.pairs_file, [pair_line(job.call, sides[job.call.call_id])])
            written.add(job.call.call_id)

    jobs = [Job(f"{call.call_id}|{side}", call, side == "thinking", side)
            for call in todo for side in ("thinking", "plain")]
    run = execute(jobs, args, budget, on_outcome)
    for call_id, done_sides in sides.items():
        if call_id not in written:
            for side in ("thinking", "plain"):
                done_sides.setdefault(side, {"finished": False, "error": f"not run ({run['stopped']})"})
            append_jsonl(args.pairs_file, [pair_line(calls[call_id], done_sides)])
    return run


def finish(outcome: CallOutcome, kept: dict[str, list[GeneratedItem]], embedder) -> None:
    """
    Runs the duplicate check of one finished call against the passage's kept items, and keeps
    the survivors (evidence made exact).

    @param outcome a call whose generation and checks finished
    @param kept the kept items per passage id; updated with this call's kept items
    @param embedder the duplicate-check embedder, or None for stems only
    @throws LLMError if the embedder fails
    """
    document = outcome.call.passage["id"]
    passing = [report for report in outcome.reports if keepable(report)]
    if passing:
        recheck_duplicates(kept.get(document, []), passing, embedder)
    for report in passing:
        if not report.passed:
            continue
        exact = copied_evidence(report.item.evidence, outcome.call.chunk, outcome.call.lang)
        generated = to_generated(report.item, exact)
        outcome.kept.append(generated)
        kept.setdefault(document, []).append(generated)


if __name__ == "__main__":
    sys.exit(main())
