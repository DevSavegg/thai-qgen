"""
One job end to end: lesson text in, a checked multiple-choice set out, with a trace of every stage.

run_job() is what the CLI, the app and the scorecard call. Each stage is recorded as a StageTrace
with its seconds and the numbers that explain it, so "where do you tune" and "why is it slow" are
answered from the trace (docs/architecture.md, "The pipeline, as an engineer sees it"):

| trace name | what runs                                                | info (main fields)                 |
|------------|----------------------------------------------------------|------------------------------------|
| normalize  | qgen.text.normalize, detect_language                     | characters, language, detected?    |
| chunk      | qgen.text.chunk_lesson                                   | chunks, token min/mean/max         |
| retrieve   | topic only: rank chunks (TOPIC_RETRIEVAL), or weights    | embedder, ranking, embed seconds   |
|            | handed in by the caller (qgen.rag, across lessons)       |                                    |
| plan       | qgen.planner.plan_set ("spread", or "top" for a topic)   | slots per chunk, Bloom's and type  |
|            |                                                          | mix, capacity note                 |
| generate   | one schema-constrained call per chunk and question type  | model, tokens, tokens/s, schema OK |
| check      | qgen.checks.run_checks                                   | pass counts per check, seconds     |
| repair-N   | regenerate failed slots with repair feedback, re-check   | slots tried, improved, passing     |

Model order: every generation call runs first, then every verifier call, then one embedding batch,
so on a shared 8 GB GPU Ollama swaps models as rarely as possible. A repair round goes back to the
generator, so each round costs up to one more load per model (visible as load_s in the trace).

Question types (JobRequest.types, n_options): a set may mix single-answer (2-6 options), "select
all that apply" (3-6) and true/false items. The planner clusters each chunk's items by type, one
generation call writes one type, and the key positions are planned per set so every letter is used
about equally (true/false: about half true); a repair keeps the slot's planned position. The
summary reports pass rates per type and the key-position spread next to the length cue.

Repair (repair_rounds, default 1): every slot whose best attempt failed a reject check, or that
produced no valid item at all, is regenerated. Failed slots of one chunk and type share one call. With the
full prompt, the call gets qgen.checks.repair_feedback for each of them and the stems of every item
already kept (avoid_stems). With the short prompt it is a plain re-sample with a new seed, because
the fine-tuned model was never trained on feedback or avoid sections. The new items go through
every check again, and the duplicate check compares them with everything kept plus each other. A
slot keeps whichever attempt ranks better: passing beats failing, then fewer failed reject checks,
then fewer warnings; on a tie the earlier attempt stays, and an attempt the verifier never saw
never replaces one it checked. After every repair round, each kept item's duplicate check is run
again against the kept set, so no item stays rejected for repeating an item that was replaced.

Duplicates are judged with priority to good items: kept items first, then new items that pass every
other reject check, then the rest. A rejected item can therefore never make a good one a duplicate.

Failures never stop a job. A generator failure is recorded in its GenerationCall. If the verifier
server fails, the job notes it in JobResult.errors and keeps the code-level checks, and
JobResult.summary() counts the items left without verifier checks (n_unverified); if the embedder
fails, duplicates are compared by stem only (and a topic job covers the whole lesson). A server
that failed is skipped for the rest of the job. Chunks holding nothing but headings get no item.

Tuning knobs (module constants): CHUNK_MAX_TOKENS and CHUNK_MIN_TOKENS (chunk size), TOPIC_MIN_CHUNKS
(how many retrieved chunks a topic job spreads over), TOPIC_RETRIEVAL (how a topic job ranks one
lesson's chunks), GENERATOR_NUM_CTX and VERIFIER_NUM_CTX (Ollama
context sizes: a change makes Ollama reload the model), DEFAULT_OLLAMA_URL, REPAIR_SEED_STRIDE.
JobRequest carries the per-job ones: models, style, temperature, repair_rounds, closed_book.
"""

from __future__ import annotations

import math
import os
import random
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from qgen.checks import (
    ANSWERABLE,
    CHECK_ORDER,
    DUPLICATE,
    FORM,
    VERIFIER_PROMPT_VERSION,
    WARN,
    CheckStats,
    ItemReport,
    check_duplicates,
    repair_feedback,
    run_checks,
)
from qgen.embed import Embedder, cosine_matrix
from qgen.forms import FORM_ORDER, classify
from qgen.generate import DEFAULT_TEMPERATURE, GenerationCall, generate, generate_for_chunk
from qgen.llm import LLMClient, LLMError, OllamaClient, make_client
from qgen.planner import (
    DEFAULT_MAX_PER_CHUNK,
    elastic_cap,
    MAX_ITEMS,
    Slot,
    check_scenario_shape,
    checked_types,
    plan_set,
)
from qgen.prompts import PROMPT_VERSION, STYLES
from qgen.retrieve import rank_lesson_chunks
from qgen.schema import (
    DEFAULT_OPTIONS,
    DEFAULT_QUESTIONS_PER_SCENARIO,
    DEFAULT_SCENARIOS,
    OPTION_LETTERS,
    Bloom,
    Difficulty,
    MCQItem,
    QuestionStyle,
    QuestionType,
    ScenarioSource,
    check_option_count,
    to_mcq_item,
)
from qgen.text import (
    LANGUAGES,
    Chunk,
    chunk_lesson,
    detect_language,
    has_body_text,
    normalize,
    visible_length,
)

DEFAULT_OLLAMA_URL = os.environ.get("QGEN_OLLAMA_URL", "http://127.0.0.1:11434")
"""
Where Ollama listens, for the generator (Ollama backend), the verifier and the embedder.

127.0.0.1 rather than localhost: on this Windows machine Ollama listens on IPv4 only, and every new
connection to "localhost" first waits about 2 s for IPv6 to fail (evaluation/check_embed.py measured
2,050-2,082 ms against 18-26 ms). httpx drops idle connections after 5 s, so the cost would recur
during a job. Override with the QGEN_OLLAMA_URL environment variable.
"""

CHUNK_MAX_TOKENS = 1200
"""
Largest chunk, in estimated tokens (qgen.text.chunk_lesson max_tokens).

One chunk is one generation call's excerpt and one verifier call's context. Larger chunks mean
fewer calls (faster) but a longer prompt per call and fuzzier retrieval; the full-style prompt for
a 1,200-token Thai chunk is about 2,300 tokens (evaluation/reports/token_ratio.md, evaluation/try_generate.py).
"""

CHUNK_MIN_TOKENS = 300
"""Smallest chunk a heading may close (qgen.text.chunk_lesson min_tokens)."""

GENERATOR_NUM_CTX = 8192
"""
Ollama context window for the generator, in tokens.

The longest full-style prompt we measured is about 2,300 tokens, and the output cap of a 4-item
call is 64 + 4 x 600 = 2,464 (qgen.generate), so 4,096 can cut a long reply while 8,192 never does.
It also equals qgen.llm's default and the value the training kit's template check used, so those
calls don't make Ollama reload the model. Keep it fixed: any change reloads the model.
"""

VERIFIER_NUM_CTX = 4096
"""
Ollama context window for the verifier, in tokens.

A verifier call is the chunk (at most CHUNK_MAX_TOKENS) plus a short system prompt and the question,
and its reply is capped at qgen.checks.VERIFIER_MAX_TOKENS (512), so 4,096 is enough. The checks
stage was measured with this value (evaluation/try_checks.py).
"""

TOPIC_MIN_CHUNKS = 3
"""
Fewest top-ranked chunks a topic job asks about.

Topic mode keeps the k best chunks, k = max(TOPIC_MIN_CHUNKS, ceil(n_items / max_per_chunk)), and
gives the others weight 0, so items come from the chunks that match the topic but are not all piled
onto one excerpt (which tends to give near-duplicate questions). Lower it for a sharper focus,
raise it for more variety.
"""

TOPIC_RETRIEVAL = "hybrid"
"""
How single-lesson topic mode ranks the lesson's chunks (qgen.retrieve.rank_lesson_chunks):
"hybrid" (BM25 + dense cosine, fused with qgen.retrieve.RRF_K) or "dense" (cosine only, the same
ranking as rank_chunks, used before the benchmark).

Hybrid is at least as good as dense on every metric of every set in evaluation/reports/retrieval.md (bge-m3;
recall@1/5/10 and MRR@10): MRR@10 0.965 vs 0.945 Thai (190 passages), 0.932 vs 0.909 Thai (1,903
passages), 0.872 vs 0.827 English (2,067 passages); recall@5 0.987 vs 0.968, 0.953 vs 0.926 and
0.968 vs 0.941. The benchmark ranks thousands of passages by question, a lesson has tens of
chunks and a topic is a short phrase, so this is evidence for the direction, not a lesson-level
measurement.
"""

FORMS_DEFAULT = False
"""
Whether a job plans question forms (JobRequest.forms) when the caller doesn't say. Off, so every
caller from before forms (the web app, its tests, saved library jobs) keeps its plans, prompts and
repair rounds exactly; the CLI and the scorecard turn forms on with --forms, the DeepSeek teacher
always, and the app's composer will offer them in its next step. With forms on, a stem in the
wrong form fails the form check in the first round, so a job runs more repair calls.
"""

CLOSED_BOOK_DEFAULT = True
"""
Whether a job runs the closed-book verifier call (JobRequest.closed_book). It hosts the standalone
reject check (a question that needs the slide, or asks about example trivia) and the needs_lesson
warning, so it stays on by default. Turning it off is the speed knob: one verifier call per item
instead of two (the speed table measured 0.81x of a job's time), at the price of letting
context-dependent questions through.
"""

REPAIR_SEED_STRIDE = 1000
"""
Seed offset per repair round: a repair call on chunk position i in round r uses
seed + r * REPAIR_SEED_STRIDE + i, so it never repeats the sampling of the first attempt.
"""

ProgressCallback = Callable[[str, float, str], None]
"""on_progress(stage, fraction of that stage done 0-1, message)."""

_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", re.MULTILINE)


@dataclass
class JobRequest:
    """
    What one job should produce.

    @param text the lesson text (normalized again by the job, which is idempotent)
    @param lesson_id an id for the lesson, used in chunk ids ("<lesson_id>#<index>")
    @param title the lesson's title for the prompts; None takes the first Markdown heading
    @param lang "th" or "en"; None detects it from the text
    @param question_lang the language the questions are written in, "th" or "en", whatever the
           lesson's; None (the default) writes them in the lesson's language. The evidence always
           stays a quote of the lesson, in the lesson's language
    @param n_items how many items to ask for
    @param bloom_mix share per Bloom's level, or None for qgen.planner.DEFAULT_BLOOM_MIX
    @param difficulty_mix share per difficulty, or None for qgen.planner.DEFAULT_DIFFICULTY_MIX
    @param topic a topic query (topic mode), or None to cover the whole lesson
    @param generator generator model name or qgen.llm alias
    @param verifier verifier model name or alias, or None to skip the verifier checks
    @param embedder embedding model or alias, or None (stem-only duplicate check; no topic mode)
    @param style "full" or "short" prompt (qgen.prompts)
    @param seed seed for the plan, the sampling and the option shuffle
    @param repair_rounds how many repair rounds to run at most (0 for none)
    @param closed_book whether to run the closed-book call (standalone and needs_lesson; one more
           call per item); CLOSED_BOOK_DEFAULT
    @param temperature generator sampling temperature
    @param backend generator backend, "ollama" or "openai" (an OpenAI-compatible server)
    @param base_url generator server address; None for DEFAULT_OLLAMA_URL (Ollama) or the
           OpenAI-compatible default. The verifier and the embedder always use DEFAULT_OLLAMA_URL
    @param types the question types: a list of names ("single", "multi", "true_false"; equal
           shares) or a mix of shares; None for single-answer only (qgen.planner.DEFAULT_TYPE_MIX)
    @param n_options options per single or multi question, 2-6 (multi 3-6); true/false always 2
    @param max_per_chunk most items one chunk may get (qgen.planner.DEFAULT_MAX_PER_CHUNK)
    @param forms whether to plan question forms (qgen.forms) for the single-answer slots;
           FORMS_DEFAULT (off) asks for none, as before forms existed
    @param question_style "standalone" (the default: n_items questions) or "scenario" (scenario
           sets, qgen.scenarios: n_scenarios scenarios of per_scenario questions; n_items is then
           not used)
    @param n_scenarios scenarios of a scenario set, 1-10
    @param per_scenario questions per scenario, 2-6 (at most qgen.planner.MAX_ITEMS in all)
    @param scenario_source "new" (write a new scenario) or "lesson" (use an example of the lesson,
           falling back to "new" with a note when it has none)
    @param avoid_items the question bank: questions earlier sets from this lesson already asked
           (qgen.rag.earlier_questions). The duplicate check compares new items with them first,
           so a repeat is rejected and repaired like a duplicate. Empty for none
    """

    text: str
    lesson_id: str
    title: str | None = None
    lang: str | None = None
    question_lang: str | None = None
    n_items: int = 10
    bloom_mix: Mapping[Bloom | str, float] | None = None
    difficulty_mix: Mapping[Difficulty | str, float] | None = None
    topic: str | None = None
    generator: str = "typhoon"
    verifier: str | None = "typhoon"
    embedder: str | None = "bge-m3"
    style: str = "full"
    seed: int = 0
    repair_rounds: int = 1
    closed_book: bool = CLOSED_BOOK_DEFAULT
    temperature: float = DEFAULT_TEMPERATURE
    backend: str = "ollama"
    base_url: str | None = None
    types: Mapping[QuestionType | str, float] | Sequence[QuestionType | str] | None = None
    n_options: int = DEFAULT_OPTIONS
    max_per_chunk: int = DEFAULT_MAX_PER_CHUNK
    forms: bool = False
    question_style: str = QuestionStyle.STANDALONE.value
    n_scenarios: int = DEFAULT_SCENARIOS
    per_scenario: int = DEFAULT_QUESTIONS_PER_SCENARIO
    scenario_source: str = ScenarioSource.NEW.value
    avoid_items: Sequence[MCQItem] = ()

    @property
    def is_scenario(self) -> bool:
        """
        @return true for a scenario-set request
        """
        return self.question_style == QuestionStyle.SCENARIO

    def question_language(self, lang: str) -> str:
        """
        @param lang the lesson language the job uses
        @return the language the questions are written in: question_lang, or lang when it is None
        """
        return self.question_lang or lang

    @property
    def n_questions(self) -> int:
        """
        @return how many questions the request asks for: n_items, or scenarios times questions
                per scenario for a scenario set
        """
        return self.n_scenarios * self.per_scenario if self.is_scenario else self.n_items

    def to_dict(self) -> dict[str, Any]:
        """
        @return the request as JSON-ready values, with the lesson text replaced by its length and
                the question bank by how many questions it held (only when it held any)
        """
        data = asdict(replace(self, avoid_items=()))
        data["text_chars"] = len(data.pop("text"))
        data.pop("avoid_items")
        if self.avoid_items:
            data["avoid_items"] = len(self.avoid_items)
        for name in ("bloom_mix", "difficulty_mix"):
            if data[name] is not None:
                data[name] = {str(key): value for key, value in data[name].items()}
        data["types"] = types_to_json(self.types)
        return data


def types_to_json(types: Mapping[QuestionType | str, float] | Sequence[QuestionType | str] | str
                  | None) -> dict[str, float] | list[str] | None:
    """
    @param types a request's types: a list, a mix, one name or None
    @return the same as JSON-ready values (a list of names, or a mix keyed by name), or None
    """
    if types is None:
        return None
    if isinstance(types, str):
        return [str(types)]
    if isinstance(types, Mapping):
        return {str(key): float(value) for key, value in types.items()}
    return [str(name) for name in types]


@dataclass
class StageTrace:
    """
    One stage of a job: how long it took and the numbers that explain the result.

    @param name the stage name (see the module docstring)
    @param seconds wall-clock seconds the stage took
    @param info JSON-ready measurements: counts, tokens, models, pass counts
    """

    name: str
    seconds: float
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Attempt:
    """
    One try at one slot: the first generation (round 0) or a repair round.

    @param slot_index the slot (Slot.index) this attempt is for
    @param round 0 for the first generation, r for repair round r
    @param report the item's check report, or None if the model gave no valid item
    @param error why there is no item (a failed call or a failed validation), or None
    @param kept true for the attempt whose item is in JobResult.reports
    """

    slot_index: int
    round: int
    report: ItemReport | None
    error: str | None = None
    kept: bool = False

    @property
    def passed(self) -> bool:
        """
        @return true if this attempt has an item that passed every reject check
        """
        return self.report is not None and self.report.passed

    def rank(self) -> tuple[int, int, int, int]:
        """
        Orders attempts from worst to best, for keeping the better one after a repair.

        @return (has an item, passed, minus failed reject checks, minus warnings); larger is better
        """
        if self.report is None:
            return (0, 0, 0, 0)
        return (1, int(self.report.passed), -len(self.report.failures), -len(self.report.warnings))

    @property
    def verified(self) -> bool:
        """
        @return true if this attempt has an item that the verifier checked (answerable ran)
        """
        return self.report is not None and self.report.check(ANSWERABLE) is not None

    def replaces(self, best: Attempt) -> bool:
        """
        Decides whether this attempt takes its slot from the slot's best attempt so far.

        It must rank strictly better (rank()), and an unverified attempt never replaces a verified
        one: once the verifier server has failed, a repair item checked by code alone would otherwise
        overturn the verifier's rejection of the earlier item and count as passed.

        @param best the slot's best attempt so far
        @return true if this attempt should be kept instead
        """
        return self.rank() > best.rank() and (self.verified or not best.verified)


@dataclass
class JobResult:
    """
    Everything a job produced, ready for the CLI, the inspector page and the scorecard.

    @param lesson_id the request's lesson id
    @param lang the lesson language used
    @param chunks the lesson's chunks
    @param slots the plan
    @param calls every generation call, first-round calls then repair calls
    @param reports the kept item of every slot that produced one, in slot order (passing or not)
    @param trace one StageTrace per stage, in order
    @param title the lesson title used in the prompts
    @param text the normalized lesson text; chunk offsets and evidence spans refer to it
    @param attempts every attempt at every slot, in round then slot order
    @param call_rounds the round of each call in calls (0 first, r for repair round r)
    @param errors job-level problems that did not stop it, e.g. the verifier server failing
    @param request the request that produced this result
    @param scenarios a scenario set's scenarios (qgen.scenarios.ScenarioReport), in set order;
           empty for a standalone set. Each kept question's item carries its scenario's id
    """

    lesson_id: str
    lang: str
    chunks: list[Chunk]
    slots: list[Slot]
    calls: list[GenerationCall]
    reports: list[ItemReport]
    trace: list[StageTrace]
    title: str | None = None
    text: str = ""
    attempts: list[Attempt] = field(default_factory=list)
    call_rounds: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    request: JobRequest | None = None
    scenarios: list[Any] = field(default_factory=list)

    @property
    def question_lang(self) -> str:
        """
        @return the language the questions are written in: the request's question_lang, else the
                lesson's (lang)
        """
        return self.request.question_language(self.lang) if self.request is not None else self.lang

    @property
    def question_style(self) -> str:
        """
        @return "scenario" for a scenario set, else "standalone"
        """
        return (QuestionStyle.SCENARIO if self.request is not None and self.request.is_scenario
                else QuestionStyle.STANDALONE).value

    @property
    def seconds(self) -> float:
        """
        @return the job's total wall-clock seconds, summed over the stages
        """
        return sum(stage.seconds for stage in self.trace)

    @property
    def kept_attempts(self) -> list[Attempt]:
        """
        @return the kept attempt of every slot that produced an item, in slot order
        """
        kept = [a for a in self.attempts if a.kept and a.report is not None]
        return sorted(kept, key=lambda a: a.slot_index)

    @property
    def passed_reports(self) -> list[ItemReport]:
        """
        @return the kept items that passed every reject check, in slot order
        """
        return [report for report in self.reports if report.passed]

    def summary(self) -> dict[str, Any]:
        """
        Sums up the job in the numbers the scorecard reports.

        The first-round figures come from the "check" stage, recorded before a repair round could
        refresh any duplicate verdict, so they always describe the first round as it was.

        @return counts (requested, planned, with an item, passing after round 0 and at the end,
                and n_unverified: kept items without the verifier checks, which with a verifier
                requested means the verifier server failed and they passed the code checks only),
                the planner's note when the lesson held fewer items than requested, pass counts
                per check for the first round and the final set, the length-cue rates (how often
                the key is the longest or the shortest option, and how often that happens by
                chance), the key-position spread (key_positions) and the counts per question type
                (by_type: planned, with an item, passing in round 0 and at the end, pass rate)
        """
        first = [a.report for a in self.attempts if a.round == 0 and a.report is not None]
        check_stage = next((stage.info for stage in self.trace if stage.name == "check"), {})
        plan_stage = next((stage.info for stage in self.trace if stage.name == "plan"), {})
        final = self.reports
        n_planned = len(self.slots)
        n_passed = len(self.passed_reports)
        items = [r.item for r in final]
        extra = {}
        if self.question_style == QuestionStyle.SCENARIO:
            from qgen.scenarios import scenario_summary

            extra = {"question_style": self.question_style, "scenario": scenario_summary(self)}
        return {
            **extra,
            "n_requested": self.request.n_questions if self.request else None,
            "n_planned": n_planned,
            "n_with_item": len(final),
            "n_passed_first_round": check_stage.get("items_passed", sum(r.passed for r in first)),
            "n_passed": n_passed,
            "n_unverified": sum(r.check(ANSWERABLE) is None for r in final),
            "pass_rate": n_passed / n_planned if n_planned else None,
            "note": plan_stage.get("note"),
            "first_round_checks": check_stage.get("checks", check_pass_counts(first)),
            "checks": check_pass_counts(final),
            **length_cue_rates(items),
            **length_cue_expected(items),
            "key_positions": key_position_counts(items),
            "by_type": type_counts(self.slots, final, first),
            **form_summary(self.slots, final, first),
        }

    def to_dict(self) -> dict[str, Any]:
        """
        @return the whole result as JSON-ready values: request, summary, lesson text, chunks,
                slots, items (with checks and evidence spans), every attempt, every call (messages
                and raw reply) and the trace
        """
        chunk_ids = [chunk.id for chunk in self.chunks]
        items = []
        for attempt in self.kept_attempts:
            report = attempt.report
            entry = {"slot": attempt.slot_index, "round": attempt.round}
            entry |= report.to_dict()
            entry["chunk_id"] = chunk_ids[report.chunk_index]
            span = report.evidence_span
            entry["evidence_text"] = None if span is None else self.text[span.start : span.end]
            items.append(entry)
        return {
            "lesson_id": self.lesson_id,
            "title": self.title,
            "lang": self.lang,
            "question_lang": self.question_lang,
            "prompt_version": PROMPT_VERSION,
            "verifier_prompt_version": VERIFIER_PROMPT_VERSION,
            "request": self.request.to_dict() if self.request else None,
            "summary": self.summary(),
            "seconds": self.seconds,
            "errors": list(self.errors),
            "text": self.text,
            "chunks": [
                {
                    "id": chunk.id,
                    "index": chunk.index,
                    "start": chunk.start,
                    "end": chunk.end,
                    "heading": chunk.heading,
                    "n_tokens": chunk.n_tokens,
                    "text": chunk.text,
                }
                for chunk in self.chunks
            ],
            "slots": [slot_to_dict(slot) for slot in self.slots],
            "items": items,
            "attempts": [
                {
                    "slot": a.slot_index,
                    "round": a.round,
                    "kept": a.kept,
                    "passed": a.passed,
                    "failures": [c.name for c in a.report.failures] if a.report else [],
                    "warnings": [c.name for c in a.report.warnings] if a.report else [],
                    "stem": a.report.item.stem if a.report else None,
                    "error": a.error,
                }
                for a in self.attempts
            ],
            "calls": [
                call_to_dict(call, round_no)
                for call, round_no in zip(self.calls, self.call_rounds or [0] * len(self.calls),
                                          strict=True)
            ],
            "trace": [asdict(stage) for stage in self.trace],
            **({"question_style": self.question_style,
                "scenarios": [report.to_dict() for report in self.scenarios]}
               if self.question_style == QuestionStyle.SCENARIO else {}),
        }


def call_to_dict(call: GenerationCall, round_no: int = 0) -> dict[str, Any]:
    """
    @param call a generation call
    @param round_no the round it belongs to
    @return the call as JSON-ready values: what was asked, the raw reply, tokens, timings, errors
    """
    result = call.result
    return {
        "round": round_no,
        "chunk_index": call.chunk_index,
        "slots": [slot.index for slot in call.slots],
        "error": call.error,
        "item_errors": list(call.item_errors),
        "messages": list(call.messages),
        "reply": result.text if result else None,
        "model": result.model if result else None,
        "prompt_tokens": result.prompt_tokens if result else None,
        "completion_tokens": result.completion_tokens if result else None,
        "wall_s": result.wall_s if result else None,
        "timings": dict(result.timings) if result else {},
    }


def check_pass_counts(reports: Sequence[ItemReport]) -> dict[str, dict[str, int]]:
    """
    Counts, per check, how many items passed and failed it.

    @param reports item reports
    @return {check name: {"passed": n, "failed": n}} in CHECK_ORDER order, for checks that ran
    """
    counts: dict[str, Counter] = {}
    for report in reports:
        for check in report.checks:
            counts.setdefault(check.name, Counter())["passed" if check.passed else "failed"] += 1
    ordered = [name for name in CHECK_ORDER if name in counts]
    ordered += sorted(set(counts) - set(CHECK_ORDER))
    return {name: {"passed": counts[name]["passed"], "failed": counts[name]["failed"]}
            for name in ordered}


def slot_to_dict(slot: Slot) -> dict[str, Any]:
    """
    @param slot a planned slot
    @return it as JSON-ready values (qgen.regenerate.planned_slot reads them back)
    """
    return {
        "index": slot.index,
        "chunk_index": slot.chunk_index,
        "bloom": slot.bloom.value,
        "difficulty": slot.difficulty.value,
        "type": slot.type.value,
        "n_options": slot.n_options,
        "key_position": slot.key_position,
        "form": None if slot.form is None else slot.form.value,
        "form_cue": slot.form_cue,
    }


def form_summary(slots: Sequence[Slot], reports: Sequence[ItemReport],
                 first: Sequence[ItemReport] = ()) -> dict[str, Any]:
    """
    The question-form figures of a set (qgen.forms; single-answer items only).

    @param slots the plan
    @param reports the kept items' reports
    @param first the first round's reports
    @return "form_mix" (the classified form of every kept single-answer stem, per form, the same
            classifier as the form check), "what_share", "form_follow_rate" (kept items whose stem
            has the planned form, over kept items with a planned form) and "by_form" (per planned
            form: planned, followed, passed in round 0 and at the end, pass rate)
    """
    singles = [r for r in reports
               if getattr(r.item, "type", QuestionType.SINGLE) is QuestionType.SINGLE]
    mix = Counter(classify(r.item.stem)[1] for r in singles)
    planned = Counter(slot.form.value for slot in slots if slot.form is not None)
    with_form = [r for r in singles if getattr(r.item, "form", None) is not None]
    followed = Counter(r.item.form.value for r in with_form
                       if classify(r.item.stem)[1] == r.item.form.value)
    passed = Counter(r.item.form.value for r in with_form if r.passed)
    passed_first = Counter(r.item.form.value for r in first
                           if getattr(r.item, "form", None) is not None and r.passed)
    by_form = {}
    for form in FORM_ORDER:
        if not planned[form.value]:
            continue
        by_form[form.value] = {
            "planned": planned[form.value], "followed": followed[form.value],
            "passed_first_round": passed_first[form.value], "passed": passed[form.value],
            "pass_rate": passed[form.value] / planned[form.value],
        }
    return {
        "form_mix": dict(mix.most_common()),
        "what_share": mix["what"] / len(singles) if singles else None,
        "form_follow_rate": sum(followed.values()) / len(with_form) if with_form else None,
        "by_form": by_form,
    }


def _with_options(items: Sequence[MCQItem]) -> list[MCQItem]:
    """
    @param items items of any type
    @return the single and multi items (a true/false item has no answer options to compare)
    """
    return [item for item in items if getattr(item, "type", QuestionType.SINGLE)
            is not QuestionType.TRUE_FALSE]


def length_cue_rates(items: Sequence[MCQItem]) -> dict[str, float | None]:
    """
    Measures the length cue: how often a key is strictly the longest option, or strictly the
    shortest (single: the key; multi: one of the keys). True/false items have no options to compare
    and are left out.

    With no cue the longest option is a key about m / k of the time for m keys among k options: 1
    in 4 for four-option single answer (the generation scorecard, evaluation/scorecard.py);
    length_cue_expected gives the chance share of a set.

    @param items the items
    @return {"key_longest_share": share, "key_shortest_share": share}, None for no items with
            options
    """
    items = _with_options(items)
    if not items:
        return {"key_longest_share": None, "key_shortest_share": None}
    longest = shortest = 0
    for item in items:
        keys = [visible_length(o) for o in item.correct_answers]
        others = [visible_length(d) for d in item.distractors]
        longest += max(keys) > max(others)
        shortest += min(keys) < min(others)
    return {"key_longest_share": longest / len(items), "key_shortest_share": shortest / len(items)}


def length_cue_expected(items: Sequence[MCQItem]) -> dict[str, float | None]:
    """
    The length-cue shares a set would show by chance: the mean of m / k over its single and multi
    items (m keys among k options), so 0.25 for four-option single answer and 0.5 for two options.

    @param items the items
    @return {"key_longest_expected": share, "key_shortest_expected": share} (the same number), None
            for no items with options
    """
    items = _with_options(items)
    if not items:
        return {"key_longest_expected": None, "key_shortest_expected": None}
    share = statistics.fmean(len(item.answer_indices) / item.n_options for item in items)
    return {"key_longest_expected": share, "key_shortest_expected": share}


def key_position_counts(items: Sequence[MCQItem]) -> dict[str, dict[str, int]]:
    """
    The key-position spread: how often each letter holds a key, per question type and option
    count ("single-4": {"A": 3, "B": 2, ...}; multi counts every key), and how many true/false
    statements are true and false ("true_false": {"true": n, "false": n}). With the planner's
    balanced positions the letters of a group differ by about one.

    @param items the items
    @return group name -> counts, groups in QuestionType then option-count order
    """
    counts: dict[tuple[int, int], Counter] = {}
    order = list(QuestionType)
    for item in items:
        qtype = getattr(item, "type", QuestionType.SINGLE)
        counter = counts.setdefault((order.index(qtype), item.n_options), Counter())
        if qtype is QuestionType.TRUE_FALSE:
            counter["true" if item.is_true else "false"] += 1
        else:
            counter.update(OPTION_LETTERS[i] for i in item.answer_indices)
    spread = {}
    for (type_index, n_options), counter in sorted(counts.items()):
        qtype = order[type_index]
        if qtype is QuestionType.TRUE_FALSE:
            spread[qtype.value] = {"true": counter["true"], "false": counter["false"]}
        else:
            spread[f"{qtype.value}-{n_options}"] = {letter: counter[letter]
                                                    for letter in OPTION_LETTERS[:n_options]}
    return spread


def type_counts(
    slots: Sequence[Slot], reports: Sequence[ItemReport], first: Sequence[ItemReport] = ()
) -> dict[str, dict[str, Any]]:
    """
    Counts per question type: what was planned, what has an item, what passed.

    @param slots the plan
    @param reports the kept items' reports (the final set)
    @param first the first round's reports, for the first-round pass count
    @return type -> {"planned", "with_item", "passed_first_round", "passed", "pass_rate"}, in
            QuestionType order, for every type planned or present
    """
    def type_of(report: ItemReport) -> QuestionType:
        """
        @param report an item report
        @return its item's type
        """
        return getattr(report.item, "type", QuestionType.SINGLE)

    planned = Counter(slot.type for slot in slots)
    with_item = Counter(type_of(r) for r in reports)
    passed = Counter(type_of(r) for r in reports if r.passed)
    passed_first = Counter(type_of(r) for r in first if r.passed)
    result = {}
    for qtype in QuestionType:
        if not planned[qtype] and not with_item[qtype]:
            continue
        result[qtype.value] = {
            "planned": planned[qtype],
            "with_item": with_item[qtype],
            "passed_first_round": passed_first[qtype],
            "passed": passed[qtype],
            "pass_rate": passed[qtype] / planned[qtype] if planned[qtype] else None,
        }
    return result


def generation_info(calls: Sequence[GenerationCall], model: str | None = None) -> dict[str, Any]:
    """
    Sums up a list of generation calls for a StageTrace.

    @param calls the calls
    @param model the generator's name, reported when no call returned a result (every call
           failed), so the trace still says which model failed
    @return model, call and item counts, schema pass rate, token totals, tokens/s (generated
            tokens over the server's generation seconds) and the server time breakdown
    """
    results = [call.result for call in calls if call.result is not None]
    completion_tokens = sum(r.completion_tokens or 0 for r in results)
    generate_s = sum(r.timings.get("generate_s", 0.0) for r in results)
    requested = sum(len(call.slots) for call in calls)
    valid = sum(len(call.valid_items) for call in calls)
    by_type: dict[str, dict[str, int]] = {}
    for call in calls:
        entry = by_type.setdefault(call.question_type.value,
                                   {"calls": 0, "items_requested": 0, "items_valid": 0})
        entry["calls"] += 1
        entry["items_requested"] += len(call.slots)
        entry["items_valid"] += len(call.valid_items)
    return {
        "model": results[0].model if results else model,
        "calls": len(calls),
        "failed_calls": sum(call.error is not None for call in calls),
        "call_errors": [call.error for call in calls if call.error],
        "items_requested": requested,
        "items_valid": valid,
        "schema_pass_rate": valid / requested if requested else None,
        "by_type": by_type,
        "label_mismatches": sum(len(call.label_mismatches) for call in calls),
        "truth_mismatches": sum(len(call.truth_mismatches) for call in calls),
        "prompt_tokens": sum(r.prompt_tokens or 0 for r in results),
        "completion_tokens": completion_tokens,
        "tokens_per_s": completion_tokens / generate_s if generate_s else None,
        "wall_s": sum(r.wall_s for r in results),
        "load_s": sum(r.timings.get("load_s", 0.0) for r in results),
        "prompt_s": sum(r.timings.get("prompt_s", 0.0) for r in results),
        "generate_s": generate_s,
    }


def slot_rng(seed: int, slot_index: int, round_no: int = 0) -> random.Random:
    """
    Builds the random source that shuffles one attempt's options.

    Each slot and round gets its own stream, so regenerating one item never moves the answer
    positions of the others, and the same seed always gives the same set.

    @param seed the job seed
    @param slot_index the slot
    @param round_no the round (0 first, r for repair round r)
    @return a seeded random.Random
    """
    return random.Random(f"{seed}:{slot_index}:{round_no}")


def items_from_calls(
    calls: Sequence[GenerationCall], seed: int, round_no: int = 0, lang: str | None = None
) -> list[tuple[Slot, MCQItem | None, str | None]]:
    """
    Turns generation calls into items in display order, one entry per slot.

    The key goes to the slot's planned key_position (balanced over the set by qgen.planner) and
    the other options are shuffled with slot_rng; a slot without a planned position shuffles every
    option with slot_rng, as before positions were planned. A single-answer item stores the form
    its slot asked for (the form check compares its stem with it).

    @param calls generation calls
    @param seed the job seed, for slot_rng
    @param round_no the round the calls belong to
    @param lang the lesson language, for a true/false item's options (None: detected from the
           statement)
    @return (slot, item or None, why there is no item) per slot, in slot order
    """
    entries = []
    for call in calls:
        for slot, generated, error in zip(call.slots, call.items, call.item_errors, strict=True):
            if generated is None:
                entries.append((slot, None, error or call.error or "no item"))
                continue
            key_position = slot.key_position
            if key_position is not None and not 0 <= key_position < generated.n_options:
                key_position = None
            item = to_mcq_item(generated, slot_rng(seed, slot.index, round_no),
                               key_position=key_position, lang=lang, form=slot.form)
            entries.append((slot, item, None))
    return sorted(entries, key=lambda entry: entry[0].index)


def recheck_duplicates(kept: Sequence[MCQItem], reports: Sequence[ItemReport], embedder, *,
                       earlier: Sequence[MCQItem] = ()) -> None:
    """
    Replaces each new report's duplicate check with one against the kept items (and the
    questions earlier sets asked, when given).

    Items are compared in priority order: the kept items, then the new items that pass every other
    reject check, then the rest (each group in the given order). An item fails only against an
    earlier one, so a new item that repeats a kept one (or a better new one) fails, the kept item
    is never displaced, and an item rejected for another reason never makes a good one a
    duplicate. The "item N" in a detail counts in that comparison order; the quoted stem names it.
    The earlier sets' questions (the question bank) go before everything, so a new item that
    repeats one fails like any duplicate and a repair round asks for another.

    @param kept items already accepted, in job order
    @param reports reports of new items, in order; their duplicate result is replaced in place
    @param embedder a qgen.embed.Embedder, or None to compare stems only
    @param earlier questions earlier sets from the same lesson asked (JobRequest.avoid_items)
    @throws LLMError if the embedder fails
    """
    if not reports:
        return
    order = sorted(range(len(reports)), key=lambda i: not _passes_except_duplicate(reports[i]))
    results = check_duplicates([*earlier, *kept, *(reports[i].item for i in order)], embedder,
                               earlier=len(earlier))
    for i, result in zip(order, results[len(earlier) + len(kept):], strict=True):
        reports[i].checks = [c for c in reports[i].checks if c.name != DUPLICATE] + [result]


def _passes_except_duplicate(report: ItemReport) -> bool:
    """
    @param report an item report
    @return true if no reject check other than duplicate failed
    """
    return all(check.name == DUPLICATE for check in report.failures)


def rank_chunks(topic: str, chunks: Sequence[Chunk], embedder) -> list[tuple[int, float]]:
    """
    Ranks chunks by cosine similarity between the topic (as a query) and each chunk's text.

    Dense retrieval only, within one lesson: the "dense" baseline of TOPIC_RETRIEVAL. Topic jobs
    rank with qgen.retrieve.rank_lesson_chunks, and across lessons with qgen.rag.

    @param topic the topic query
    @param chunks the lesson's chunks
    @param embedder a qgen.embed.Embedder
    @return (chunk position, cosine) pairs, best first
    @throws ValueError if the topic is blank
    @throws LLMError if the embedder fails
    """
    if not topic.strip():
        raise ValueError("topic must not be blank")
    query = embedder.embed_queries([topic])
    documents = embedder.embed_documents([chunk.text for chunk in chunks])
    scores = cosine_matrix(query, documents)[0]
    order = sorted(range(len(chunks)), key=lambda i: (-float(scores[i]), i))
    return [(i, float(scores[i])) for i in order]


def topic_weights(
    ranking: Sequence[tuple[int, float]], n_chunks: int, n_items: int,
    max_per_chunk: int = DEFAULT_MAX_PER_CHUNK,
) -> list[float]:
    """
    Turns a chunk ranking into planner weights: the top k chunks keep their score, the rest get 0.

    @param ranking (chunk position, score) pairs, best first
    @param n_chunks how many chunks the lesson has
    @param n_items how many items the job asks for
    @param max_per_chunk the planner's per-chunk cap
    @return one weight per chunk, k = max(TOPIC_MIN_CHUNKS, ceil(n_items / max_per_chunk)) of them
            positive (a score at or below 0 becomes a tiny positive weight)
    """
    k = min(n_chunks, max(TOPIC_MIN_CHUNKS, math.ceil(n_items / max_per_chunk)))
    weights = [0.0] * n_chunks
    for position, score in ranking[:k]:
        weights[position] = max(score, 1e-6)
    return weights


def run_job(
    request: JobRequest,
    *,
    on_progress: ProgressCallback | None = None,
    generator_client: LLMClient | None = None,
    verifier_client: LLMClient | None = None,
    embedder_client=None,
    chunk_weights: Sequence[float] | None = None,
) -> JobResult:
    """
    Runs one job: normalize, chunk, (retrieve), plan, generate, check, repair.

    @param request what to produce
    @param on_progress called as on_progress(stage, fraction of that stage done, message)
    @param generator_client a ready generator, replacing the one built from request.generator
    @param verifier_client a ready verifier, replacing the one built from request.verifier
    @param embedder_client a ready embedder, replacing the one built from request.embedder
    @param chunk_weights topic mode with the ranking done by the caller (qgen.rag ranks chunks
           across lessons): one weight per chunk of this lesson as chunk_lesson splits it with
           CHUNK_MAX_TOKENS / CHUNK_MIN_TOKENS. Items go to the positive-weight chunks in
           proportion (strategy "top"), none to weight 0; the job's own ranking is skipped and
           request.topic is only recorded in the trace. None to rank by request.topic, if any
    @return the result, with a StageTrace per stage
    @throws ValueError if the request is invalid (empty text, unknown language or style,
            n_items < 1, repair_rounds < 0, a topic without an embedder or chunk_weights), or
            chunk_weights don't fit the chunks (wrong count, negative, not finite, all zero)
    """
    _validate(request, embedder_client, chunk_weights)
    progress = on_progress or (lambda stage, fraction, message: None)
    trace: list[StageTrace] = []
    errors: list[str] = []

    started = time.perf_counter()
    progress("normalize", 0.0, "normalizing")
    text = normalize(request.text)
    detected = detect_language(text)
    lang = request.lang or detected
    if lang not in LANGUAGES:
        raise ValueError(f"lang must be 'th' or 'en', got {lang!r}")
    title = request.title or first_heading(text)
    trace.append(StageTrace("normalize", time.perf_counter() - started, {
        "chars_in": len(request.text), "chars": len(text), "lang": lang,
        "detected_lang": detected, "lang_given": request.lang is not None, "title": title,
        "question_lang": request.question_language(lang),
    }))

    started = time.perf_counter()
    chunks = chunk_lesson(
        text, request.lesson_id, lang, max_tokens=CHUNK_MAX_TOKENS, min_tokens=CHUNK_MIN_TOKENS
    )
    if not chunks:
        raise ValueError("the lesson has no text to ask about")
    if chunk_weights is not None and len(chunk_weights) != len(chunks):
        raise ValueError(f"got {len(chunk_weights)} chunk weights for {len(chunks)} chunks (the "
                         "caller chunked the lesson with other sizes?)")
    sizes = [chunk.n_tokens for chunk in chunks]
    trace.append(StageTrace("chunk", time.perf_counter() - started, {
        "chunks": len(chunks), "tokens_min": min(sizes), "tokens_mean": statistics.fmean(sizes),
        "tokens_max": max(sizes), "max_tokens": CHUNK_MAX_TOKENS, "min_tokens": CHUNK_MIN_TOKENS,
    }))
    progress("chunk", 1.0, f"{len(chunks)} chunks")

    services = Services(
        generator=generator_client or make_generator(request),
        verifier=verifier_client if verifier_client is not None else make_verifier(request),
        embedder=embedder_client if embedder_client is not None else make_embedder(request),
        owns_embedder=embedder_client is None,
    )
    try:
        return _run_stages(request, text, lang, title, chunks, services, progress, trace, errors,
                           chunk_weights)
    finally:
        services.close()


@dataclass
class Services:
    """
    The model clients of one job; a server that fails is dropped for the rest of the job.

    @param generator the generator
    @param verifier the verifier, or None
    @param embedder the embedder, or None
    @param owns_embedder true if the job built the embedder and must close it
    @param embedder_failed true once the embedder server failed and was dropped
    """

    generator: LLMClient
    verifier: LLMClient | None
    embedder: Any
    owns_embedder: bool = False
    embedder_failed: bool = False

    def close(self) -> None:
        """Closes the embedder's connections if the job opened them."""
        if self.owns_embedder and self.embedder is not None:
            self.embedder.close()


def _run_stages(
    request: JobRequest,
    text: str,
    lang: str,
    title: str | None,
    chunks: list[Chunk],
    services: Services,
    progress: ProgressCallback,
    trace: list[StageTrace],
    errors: list[str],
    chunk_weights: Sequence[float] | None = None,
) -> JobResult:
    """
    Runs every stage after chunking.

    @param request the job request
    @param text the normalized lesson text
    @param lang the lesson language
    @param title the lesson title for the prompts
    @param chunks the lesson's chunks
    @param services the model clients
    @param progress the progress callback
    @param trace where stage traces are appended
    @param errors where job-level problems are appended
    @param chunk_weights planner weights from the caller (see run_job), or None
    @return the job result
    """
    strategy, weights = "spread", None
    if chunk_weights is not None:
        weights, strategy = [float(w) for w in chunk_weights], "top"
        trace.append(StageTrace("retrieve", 0.0, {
            "topic": request.topic, "source": "caller", "chunks_used": sum(w > 0 for w in weights),
            "ranking": [{"chunk": chunks[i].id, "weight": round(weights[i], 6)}
                        for i in sorted(range(len(chunks)), key=lambda i: (-weights[i], i))
                        if weights[i] > 0],
        }))
    elif request.topic:
        started = time.perf_counter()
        before = _embed_stats(services.embedder)
        info: dict[str, Any] = {"topic": request.topic, "embedder": model_name(services.embedder),
                                "mode": TOPIC_RETRIEVAL}
        progress("retrieve", 0.0, "ranking chunks")
        try:
            hits = rank_lesson_chunks(request.topic, chunks, lang, services.embedder,
                                      mode=TOPIC_RETRIEVAL)
            position = {chunk.id: i for i, chunk in enumerate(chunks)}
            ranking = [(position[hit.chunk.id], hit.score) for hit in hits]
            # A scenario set needs about one chunk per scenario.
            wanted = (request.n_scenarios * request.max_per_chunk if request.is_scenario
                      else request.n_items)
            weights = topic_weights(ranking, len(chunks), wanted, request.max_per_chunk)
            strategy = "top"
            info["ranking"] = [
                {"chunk": hit.chunk.id, "score": round(hit.score, 4),
                 "weight": round(weights[position[hit.chunk.id]], 4),
                 "bm25_rank": hit.bm25_rank, "dense_rank": hit.dense_rank,
                 "dense_score": None if hit.dense_score is None else round(hit.dense_score, 4)}
                for hit in hits
            ]
            info["chunks_used"] = sum(w > 0 for w in weights)
        except LLMError as e:
            errors.append(f"retrieve: embedder failed, covering the whole lesson instead ({e})")
            info["error"] = str(e)
            services.embedder = None
            services.embedder_failed = True
        info["embed"] = _embed_delta(before, _embed_stats(services.embedder))
        trace.append(StageTrace("retrieve", time.perf_counter() - started, info))

    if request.is_scenario:
        from qgen.scenarios import run_scenario_stages  # it builds on this module

        return run_scenario_stages(request, text, lang, title, chunks, services, progress, trace,
                                   errors, strategy, weights)

    started = time.perf_counter()
    # A chunk of nothing but headings (a lesson ending in a heading) has nothing to ask about.
    askable = [i for i, chunk in enumerate(chunks) if has_body_text(chunk.text)]
    askable = askable or list(range(len(chunks)))
    plan = plan_set(
        [chunks[i] for i in askable],
        request.n_items,
        bloom_mix=request.bloom_mix,
        difficulty_mix=request.difficulty_mix,
        strategy=strategy,
        weights=None if weights is None else [weights[i] for i in askable],
        # A whole-lesson job stretches the per-chunk cap (qgen.planner.elastic_cap) when the
        # lesson has too few chunks for the request; a topic job keeps it and adds chunks.
        max_per_chunk=(elastic_cap(request.n_items, len(askable), request.max_per_chunk)
                       if strategy == "spread" else request.max_per_chunk),
        seed=request.seed,
        types=request.types,
        n_options=request.n_options,
        lang=lang,
        forms=request.forms,
    )
    slots = [replace(slot, chunk_index=askable[slot.chunk_index]) for slot in plan.slots]
    per_chunk = Counter(slot.chunk_index for slot in slots)
    trace.append(StageTrace("plan", time.perf_counter() - started, {
        "strategy": strategy,
        "slots": len(slots),
        "requested": request.n_items,
        "capacity": plan.capacity,
        "note": plan.note,
        "chunks_covered": len(per_chunk),
        "chunks_without_text": len(chunks) - len(askable),
        "slots_per_chunk": {chunks[i].id: n for i, n in sorted(per_chunk.items())},
        "bloom": dict(Counter(slot.bloom.value for slot in slots)),
        "difficulty": dict(Counter(slot.difficulty.value for slot in slots)),
        "types": dict(Counter(slot.type.value for slot in slots)),
        "n_options": request.n_options,
        "key_positions": _planned_positions(slots),
        "forms": dict(Counter(slot.form.value for slot in slots if slot.form is not None)),
        "form_cues": [{"slot": slot.index, "form": slot.form.value, "cue": slot.form_cue}
                      for slot in slots if slot.form is not None],
    }))
    progress("plan", 1.0, f"{len(slots)} slots on {len(per_chunk)} chunks")

    started = time.perf_counter()
    calls = generate(
        services.generator,
        chunks,
        slots,
        lang,
        style=request.style,
        temperature=request.temperature,
        seed=request.seed,
        lesson_title=title,
        on_progress=lambda done, total: progress(
            "generate", done / total if total else 1.0, f"call {done}/{total}"
        ),
        question_lang=request.question_lang,
    )
    trace.append(StageTrace("generate", time.perf_counter() - started, {
        **generation_info(calls, model_name(services.generator)), "style": request.style, "temperature": request.temperature,
        "prompt_version": PROMPT_VERSION,
    }))

    started = time.perf_counter()
    entries = items_from_calls(calls, request.seed, 0, request.question_language(lang))
    attempts, check_info = check_entries(
        entries, 0, [], chunks, lang, request, services, progress, "check", errors
    )
    trace.append(StageTrace("check", time.perf_counter() - started, check_info))

    best: dict[int, Attempt] = {attempt.slot_index: attempt for attempt in attempts}
    all_attempts = list(attempts)
    all_calls = list(calls)
    call_rounds = [0] * len(calls)
    for round_no in range(1, request.repair_rounds + 1):
        failing = [slot for slot in slots if not best[slot.index].passed]
        if not failing:
            break
        if all(call.error is not None for call, r in zip(all_calls, call_rounds) if r == round_no - 1):
            errors.append(f"repair-{round_no}: skipped, every generation call of the last round failed")
            break
        started = time.perf_counter()
        repair_calls, new_attempts, info = _repair_round(
            round_no, failing, slots, best, chunks, lang, title, request, services, progress, errors
        )
        for attempt in new_attempts:
            if attempt.replaces(best[attempt.slot_index]):
                best[attempt.slot_index] = attempt
        info["improved"] = sum(best[a.slot_index] is a for a in new_attempts)
        info["kept_duplicates"] = refresh_duplicates(best, slots, services, errors,
                                                      earlier=request.avoid_items)
        info["passing_after"] = sum(best[slot.index].passed for slot in slots)
        all_attempts += new_attempts
        all_calls += repair_calls
        call_rounds += [round_no] * len(repair_calls)
        trace.append(StageTrace(f"repair-{round_no}", time.perf_counter() - started, info))

    # A slot with no item at all (every reply invalid, e.g. a select-all question with the wrong
    # number of options) leaves the set short of what was asked (observed: 18 of 20 in a
    # 20-question select-all set). Such slots get EMPTY_SLOT_EXTRA_ROUNDS more tries of their own, unless the job
    # asked for no repairs or the generator is down (every call of the last round failed).
    for extra in range(1, (EMPTY_SLOT_EXTRA_ROUNDS if request.repair_rounds > 0 else 0) + 1):
        empty = [slot for slot in slots if best[slot.index].report is None]
        if not empty:
            break
        last_round = max(call_rounds) if call_rounds else 0
        if all(call.error is not None for call, r in zip(all_calls, call_rounds) if r == last_round):
            errors.append(f"fill-{extra}: skipped, every generation call of the last round failed")
            break
        round_no = request.repair_rounds + extra
        started = time.perf_counter()
        repair_calls, new_attempts, info = _repair_round(
            round_no, empty, slots, best, chunks, lang, title, request, services, progress, errors
        )
        for attempt in new_attempts:
            if attempt.replaces(best[attempt.slot_index]):
                best[attempt.slot_index] = attempt
        info["filled"] = sum(best[slot.index].report is not None for slot in empty)
        info["kept_duplicates"] = refresh_duplicates(best, slots, services, errors,
                                                      earlier=request.avoid_items)
        all_attempts += new_attempts
        all_calls += repair_calls
        call_rounds += [round_no] * len(repair_calls)
        trace.append(StageTrace(f"fill-{extra}", time.perf_counter() - started, info))

    for attempt in best.values():
        attempt.kept = True
        if attempt.report is not None:
            form_warns(attempt.report)
    reports = [best[slot.index].report for slot in slots if best[slot.index].report is not None]
    progress("done", 1.0, f"{sum(r.passed for r in reports)} of {len(slots)} items passed")
    return JobResult(
        lesson_id=request.lesson_id,
        lang=lang,
        chunks=chunks,
        slots=slots,
        calls=all_calls,
        reports=reports,
        trace=trace,
        title=title,
        text=text,
        attempts=all_attempts,
        call_rounds=call_rounds,
        errors=errors,
        request=request,
    )


EMPTY_SLOT_EXTRA_ROUNDS = 2
"""Extra tries, after the repair rounds, for slots that still have no item at all."""


def _repair_round(
    round_no: int,
    failing: list[Slot],
    slots: list[Slot],
    best: dict[int, Attempt],
    chunks: list[Chunk],
    lang: str,
    title: str | None,
    request: JobRequest,
    services: Services,
    progress: ProgressCallback,
    errors: list[str],
) -> tuple[list[GenerationCall], list[Attempt], dict[str, Any]]:
    """
    Regenerates the failing slots, one call per chunk, and checks the new items.

    @param round_no the repair round, from 1
    @param failing the slots to regenerate, in slot order
    @param slots every slot of the job
    @param best the best attempt so far per slot index
    @param chunks the lesson's chunks
    @param lang the lesson language
    @param title the lesson title
    @param request the job request
    @param services the model clients
    @param progress the progress callback
    @param errors where job-level problems are appended
    @return the repair calls, one new attempt per failing slot, and the stage info
    """
    stage = f"repair-{round_no}"
    failing_indexes = {slot.index for slot in failing}
    kept = [best[slot.index] for slot in slots
            if slot.index not in failing_indexes and best[slot.index].passed]
    # The short prompt is what the fine-tuned model was trained on, and no training row has the
    # avoid or feedback sections, so for it a repair is a plain re-sample with a new seed.
    steered = request.style != "short"
    avoid_stems = [attempt.report.item.stem for attempt in kept] if steered else []

    by_call: dict[tuple[int, int, int], list[Slot]] = {}
    types = list(QuestionType)
    for slot in failing:
        key = (types.index(slot.type), slot.n_options, slot.chunk_index)
        by_call.setdefault(key, []).append(slot)
    started = time.perf_counter()
    calls = []
    for done, (key, call_slots) in enumerate(sorted(by_call.items()), 1):
        chunk_index = key[2]
        feedback = ([_slot_feedback(best[slot.index], request.question_language(lang))
                     for slot in call_slots] if steered else [])
        if len(feedback) > 1:
            feedback = [f"Question {k}: {text}" for k, text in enumerate(feedback, 1)]
        calls.append(generate_for_chunk(
            services.generator,
            chunks[chunk_index],
            call_slots,
            lang,
            style=request.style,
            temperature=request.temperature,
            seed=request.seed + round_no * REPAIR_SEED_STRIDE + chunk_index,
            lesson_title=title,
            avoid_stems=avoid_stems,
            feedback="\n\n".join(feedback) or None,
            question_lang=request.question_lang,
        ))
        progress(stage, 0.5 * done / len(by_call), f"regenerated chunk {done}/{len(by_call)}")
    generate_s = time.perf_counter() - started

    started = time.perf_counter()
    entries = items_from_calls(calls, request.seed, round_no, request.question_language(lang))
    kept_items = [attempt.report.item for attempt in kept]
    attempts, check_info = check_entries(
        entries, round_no, kept_items, chunks, lang, request, services, progress, stage, errors
    )
    info = {
        "slots": [slot.index for slot in failing],
        "steered": steered,
        "generate": generation_info(calls, model_name(services.generator)),
        "generate_s": generate_s,
        "check": check_info,
        "check_s": time.perf_counter() - started,
    }
    return calls, attempts, info


def check_entries(
    entries: list[tuple[Slot, MCQItem | None, str | None]],
    round_no: int,
    kept: list[MCQItem],
    chunks: list[Chunk],
    lang: str,
    request: JobRequest,
    services: Services,
    progress: ProgressCallback,
    stage: str,
    errors: list[str],
    final: bool | None = None,
) -> tuple[list[Attempt], dict[str, Any]]:
    """
    Checks one round's items and wraps every slot's outcome in an Attempt.

    run_checks runs without the duplicate check; recheck_duplicates then compares the items with the
    kept ones (none in round 0) and with each other. If the verifier server fails, the round reruns the
    code-level checks without it; if the embedder fails, duplicates are compared by stem only.
    Either way the failed server is dropped for the rest of the job.

    @param entries (slot, item or None, error) per slot, from items_from_calls
    @param round_no the round
    @param kept items already accepted (repair rounds only)
    @param chunks the lesson's chunks
    @param lang the lesson language
    @param request the job request
    @param services the model clients
    @param progress the progress callback
    @param stage the stage name for progress messages
    @param errors where job-level problems are appended
    @param final whether no repair round follows (the form check then only warns); None decides
           from round_no and request.repair_rounds
    @return one Attempt per entry, and the stage info
    """
    if final is None:
        final = round_no >= request.repair_rounds
    with_items = [(slot, item) for slot, item, _ in entries if item is not None]
    items = [item for _, item in with_items]
    chunk_indexes = [slot.chunk_index for slot, _ in with_items]
    phases = ["code"]
    if services.verifier is not None:
        phases += ["verify"] + (["closed_book"] if request.closed_book else [])
    phases.append("duplicate")
    base = 0.5 if round_no > 0 else 0.0
    span = 1.0 - base

    def on_check(phase: str, done: int, total: int) -> None:
        """
        @param phase the run_checks phase
        @param done steps done in it
        @param total steps in it
        """
        position = phases.index(phase) if phase in phases else len(phases) - 1
        fraction = (position + (done / total if total else 1.0)) / len(phases)
        progress(stage, base + span * fraction, f"{phase} {done}/{total}")

    stats = CheckStats()
    before = _embed_stats(services.embedder)
    stage_errors = []
    try:
        reports = run_checks(
            items, chunk_indexes, chunks, lang, verifier=services.verifier, embedder=None,
            closed_book=request.closed_book, on_progress=on_check, stats=stats, duplicates=False,
            final_attempt=final, question_lang=request.question_lang,
        )
    except LLMError as e:
        stage_errors.append(f"{stage}: verifier failed, its checks are missing ({e})")
        services.verifier = None
        stats = CheckStats()
        reports = run_checks(items, chunk_indexes, chunks, lang, stats=stats, duplicates=False,
                             final_attempt=final, question_lang=request.question_lang)
    # Duplicates run here, not inside run_checks, so a repair round compares new items with the
    # kept ones and an embedder failure doesn't throw away the verifier's verdicts.
    started = time.perf_counter()
    try:
        recheck_duplicates(kept, reports, services.embedder, earlier=request.avoid_items)
        if services.embedder is not None:
            stats.embedded_texts += (2 * (len(request.avoid_items) + len(kept) + len(reports))
                                     if reports else 0)
    except LLMError as e:
        stage_errors.append(f"{stage}: embedder failed, duplicates compared by stem only ({e})")
        services.embedder = None
        services.embedder_failed = True
        recheck_duplicates(kept, reports, None, earlier=request.avoid_items)
    stats.add_seconds("duplicate", time.perf_counter() - started)
    progress(stage, 1.0, f"{sum(r.passed for r in reports)} of {len(reports)} items passed")
    errors += stage_errors

    attempts = []
    report_iter = iter(reports)
    for slot, item, item_error in entries:
        report = next(report_iter) if item is not None else None
        attempts.append(Attempt(slot.index, round_no, report, item_error))
    info = {
        "verifier": model_name(services.verifier),
        "embedder": model_name(services.embedder),
        "closed_book": request.closed_book and services.verifier is not None,
        "items_in": len(items),
        "items_passed": sum(report.passed for report in reports),
        "checks": check_pass_counts(reports),
        "stats": asdict(stats),
        "embed": _embed_delta(before, _embed_stats(services.embedder)),
    }
    if stage_errors:
        info["errors"] = stage_errors
    return attempts, info


def refresh_duplicates(
    best: dict[int, Attempt], slots: list[Slot], services: Services, errors: list[str], *,
    earlier: Sequence[MCQItem] = (),
) -> dict[str, Any]:
    """
    Runs the duplicate check again on the kept set, after a repair round.

    Each round judged duplicates against the items kept at the time, so a kept item could still
    fail "duplicate" against an item a later round replaced. Kept items are compared by round,
    then slot (recheck_duplicates puts those passing every other check first), so an item kept
    from an earlier round keeps the priority it had. If the embedder failed during the job, the
    verdicts stay as they are: a stem-only check would not compare like with like. The texts were
    embedded before, so qgen.embed.Embedder's cache answers without a server call.

    @param best the best attempt per slot index; kept reports are updated in place
    @param slots every slot of the job
    @param services the model clients
    @param errors where job-level problems are appended
    @param earlier the questions earlier sets asked (JobRequest.avoid_items), still compared first
    @return whether the refresh ran, and how many verdicts it cleared and flagged
    """
    if services.embedder_failed:
        note = "kept items' duplicates were not re-checked after repair: the embedder failed"
        if note not in errors:
            errors.append(note)
        return {"ran": False}
    kept = sorted((best[slot.index] for slot in slots if best[slot.index].report is not None),
                  key=lambda attempt: (attempt.round, attempt.slot_index))
    before = [attempt.report.check(DUPLICATE) for attempt in kept]
    try:
        recheck_duplicates([], [attempt.report for attempt in kept], services.embedder,
                           earlier=earlier)
    except LLMError as e:
        errors.append(f"kept items' duplicates were not re-checked after repair: embedder failed ({e})")
        services.embedder, services.embedder_failed = None, True
        for attempt, check in zip(kept, before):
            if check is not None:
                attempt.report.checks = [
                    c for c in attempt.report.checks if c.name != DUPLICATE] + [check]
        return {"ran": False}
    after = [attempt.report.check(DUPLICATE) for attempt in kept]
    return {
        "ran": True,
        "cleared": sum(b is not None and not b.passed and a.passed for b, a in zip(before, after)),
        "flagged": sum(b is not None and b.passed and not a.passed for b, a in zip(before, after)),
    }


def form_warns(report: ItemReport) -> None:
    """
    Turns a kept item's failed form check into a warning: the item is kept, because a good
    question is never dropped for its form alone (the reject only drove the repair rounds).

    @param report a kept item's report (changed in place)
    """
    report.checks = [replace(check, severity=WARN) if check.name == FORM else check
                     for check in report.checks]


def _slot_feedback(attempt: Attempt, lang: str) -> str:
    """
    @param attempt the slot's best attempt so far
    @param lang the question language (the lesson's unless the request asked for another)
    @return repair feedback for that slot: the failed checks, or why no item came back
    """
    if attempt.report is not None:
        return repair_feedback(attempt.report, lang)
    return (
        f"The previous attempt gave no usable question ({attempt.error}). Write one complete "
        "question with every field filled in."
    )


def first_heading(text: str) -> str | None:
    """
    @param text a lesson text with Markdown headings
    @return the text of its first heading, without the # marks, or None if it has none
    """
    match = _HEADING.search(text)
    return match.group(1).strip() if match else None


def _validate(request: JobRequest, embedder_client,
              chunk_weights: Sequence[float] | None = None) -> None:
    """
    @param request the job request
    @param embedder_client the embedder passed to run_job, if any
    @param chunk_weights the caller's chunk weights, if any (their count is checked after chunking)
    @throws ValueError if the request can't run
    """
    if chunk_weights is not None:
        if any(not math.isfinite(w) or w < 0 for w in chunk_weights):
            raise ValueError("chunk weights must be finite and >= 0")
        if not any(w > 0 for w in chunk_weights):
            raise ValueError("no chunk has a positive weight")
    if not request.text or not request.text.strip():
        raise ValueError("the lesson text is empty")
    if request.lang is not None and request.lang not in LANGUAGES:
        raise ValueError(f"lang must be 'th', 'en' or None, got {request.lang!r}")
    if request.question_lang is not None and request.question_lang not in LANGUAGES:
        raise ValueError(f"question_lang must be 'th', 'en' or None, got {request.question_lang!r}")
    check_request_shape(request.n_items, request.types, request.n_options, request.max_per_chunk)
    if request.style not in STYLES:
        raise ValueError(f"unknown style {request.style!r} (expected one of {STYLES})")
    check_style_shape(request.question_style, request.n_scenarios, request.per_scenario,
                      request.scenario_source, request.style)
    if request.repair_rounds < 0:
        raise ValueError("repair_rounds must be >= 0")
    if request.topic is not None and not request.topic.strip():
        raise ValueError("topic must not be blank")
    if (request.topic and request.embedder is None and embedder_client is None
            and chunk_weights is None):
        raise ValueError("topic mode needs an embedder")


def check_request_shape(
    n_items: int,
    types: Mapping[QuestionType | str, float] | Sequence[QuestionType | str] | None,
    n_options: int,
    max_per_chunk: int = DEFAULT_MAX_PER_CHUNK,
) -> None:
    """
    Validates what a set asks for, with messages a form can show.

    @param n_items how many items
    @param types the question types (see JobRequest.types)
    @param n_options options per single or multi question
    @param max_per_chunk most items per chunk
    @throws ValueError if n_items is outside 1..MAX_ITEMS, a type is unknown, n_options doesn't
            fit a requested type (single 2-6, multi 3-6), or max_per_chunk < 1
    """
    if isinstance(n_items, bool) or not isinstance(n_items, int) or not 1 <= n_items <= MAX_ITEMS:
        raise ValueError(f"n_items must be between 1 and {MAX_ITEMS}, got {n_items!r}")
    for qtype in checked_types(types):
        if qtype is not QuestionType.TRUE_FALSE:
            check_option_count(qtype, n_options)
    if isinstance(max_per_chunk, bool) or not isinstance(max_per_chunk, int) or max_per_chunk < 1:
        raise ValueError(f"max_per_chunk must be >= 1, got {max_per_chunk!r}")


def check_style_shape(question_style: str, n_scenarios: int, per_scenario: int,
                      scenario_source: str, style: str = "full") -> None:
    """
    Validates the question style and, for scenario sets, their size and source, with messages a
    form can show.

    @param question_style "standalone" or "scenario"
    @param n_scenarios scenarios asked for (scenario sets)
    @param per_scenario questions per scenario (scenario sets)
    @param scenario_source "new" or "lesson" (scenario sets)
    @param style the prompt style: scenario sets have the full style only so far
    @throws ValueError if anything is outside its limits (qgen.planner.check_scenario_shape)
    """
    styles = [s.value for s in QuestionStyle]
    if question_style not in styles:
        raise ValueError(f"unknown question style {question_style!r} (expected one of {styles})")
    if question_style != QuestionStyle.SCENARIO:
        return
    check_scenario_shape(n_scenarios, per_scenario)
    sources = [s.value for s in ScenarioSource]
    if scenario_source not in sources:
        raise ValueError(f"unknown scenario source {scenario_source!r} (expected one of {sources})")
    if style != "full":
        raise ValueError("scenario sets use the full prompt style (the short style is not built yet)")


def _planned_positions(slots: Sequence[Slot]) -> dict[str, dict[str, int]]:
    """
    @param slots the plan
    @return the planned key positions per (type, option count), as key_position_counts shows the
            kept items' (true/false: planned true and false statements)
    """
    spread: dict[str, Counter] = {}
    for slot in slots:
        if slot.key_position is None:
            continue
        if slot.type is QuestionType.TRUE_FALSE:
            spread.setdefault(slot.type.value, Counter())[
                "true" if slot.key_position == 0 else "false"] += 1
        else:
            spread.setdefault(f"{slot.type.value}-{slot.n_options}", Counter())[
                OPTION_LETTERS[slot.key_position]] += 1
    return {group: dict(sorted(counter.items())) for group, counter in spread.items()}


def make_generator(request: JobRequest) -> LLMClient:
    """
    @param request the job request
    @return the generator client for the request's backend
    """
    if request.backend == "ollama":
        return make_client(request.generator, "ollama", request.base_url or DEFAULT_OLLAMA_URL,
                           num_ctx=GENERATOR_NUM_CTX)
    return make_client(request.generator, request.backend, request.base_url)


def make_verifier(request: JobRequest) -> LLMClient | None:
    """
    @param request the job request
    @return an Ollama client for the verifier, or None if the request has none
    """
    if request.verifier is None:
        return None
    return OllamaClient(request.verifier, DEFAULT_OLLAMA_URL, num_ctx=VERIFIER_NUM_CTX)


def make_embedder(request: JobRequest) -> Embedder | None:
    """
    @param request the job request
    @return an embedder, or None if the request has none
    """
    if request.embedder is None:
        return None
    return Embedder(request.embedder, DEFAULT_OLLAMA_URL)


def model_name(client) -> str | None:
    """
    @param client a model client, an embedder, or None
    @return its model name, or None
    """
    return None if client is None else getattr(client, "model", type(client).__name__)


def _embed_stats(embedder) -> dict[str, float]:
    """
    @param embedder an embedder or None
    @return a snapshot of its stats (qgen.embed.EmbedStats), empty if it has none
    """
    stats = getattr(embedder, "stats", None)
    if stats is None:
        return {}
    return {name: value for name, value in asdict(stats).items()}


def _embed_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """
    @param before an earlier _embed_stats snapshot
    @param after a later one
    @return what changed between them, per field
    """
    return {name: after[name] - before.get(name, 0) for name in after}


# Former private names, kept as aliases for code written against them.
_Services = Services
_refresh_duplicates = refresh_duplicates
_form_warns = form_warns
_model_name = model_name
_check_entries = check_entries
_make_generator = make_generator
_make_verifier = make_verifier
_make_embedder = make_embedder
