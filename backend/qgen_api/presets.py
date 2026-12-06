"""
What the composer (the New question set form) offers and the library job each choice becomes.

A job is a whole-lesson job (the planner spreads the items over every chunk of one lesson) or a
topic job (hybrid search picks chunks across the chosen lessons, qgen.rag). The model setup is one
of PRESETS; the verifier is on or off; repair rounds default to one; the embedder is always
EMBEDDER (topic retrieval and the duplicate check). The question type is one of QUESTION_TYPES
(single answer, select all that apply, true or false) or a mix of them, with 2-6 options per
question (select-all 3-6; true/false always 2). Question forms (What, Why, How, ...; qgen.forms)
are planned unless the form turns them off: the pipeline's own default is off, so the app always
says which it wants. Everything else keeps the pipeline's defaults: the closed-book check (with
the stand-alone check), temperature 0.7.

The fields come from POST /api/jobs (JSON, schemas.JobCreate), and parse_job_spec checks each one
and says what is wrong.

Tuning knobs: PRESETS, REMOTE_DEFAULT_PRESET, DEFAULT_N_ITEMS, MAX_N_ITEMS, MAX_REPAIR_ROUNDS,
SECONDS_PER_ITEM, DEFAULT_MIX, FORMS_ON.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from qgen.planner import MAX_ITEMS
from qgen.rag import TopicRequest
from qgen.remote import RemoteConfig
from qgen.retrieve import DEFAULT_MODE
from qgen.schema import (
    DEFAULT_OPTIONS,
    DEFAULT_QUESTIONS_PER_SCENARIO,
    DEFAULT_SCENARIOS,
    OPTION_LIMITS,
    QUESTIONS_PER_SCENARIO_LIMITS,
    SCENARIO_LIMITS,
    QuestionStyle,
    QuestionType,
    ScenarioSource,
)


@dataclass(frozen=True)
class Preset:
    """
    A model setup the composer offers.

    @param key its form value
    @param label its exact name, for the inspector and the exports
    @param generator the generator model or qgen.llm alias
    @param style the prompt style, "full" or "short" (qgen.prompts)
    @param name its plain name on the composer, the question set pages and the sidebar
    @param hint one line on the composer saying when to pick it
    """

    key: str
    label: str
    generator: str
    style: str
    name: str = ""
    hint: str = ""


PRESETS: tuple[Preset, ...] = (
    Preset("typhoon-full", "Typhoon 4B, full prompt", "typhoon", "full",
           "Typhoon, full prompt", "Best for Thai lessons. Typhoon 2.5 4B with every instruction."),
    Preset("sft-short", "Fine-tuned Typhoon, short prompt", "qgen-typhoon-sft", "short",
           "Fine-tuned, fast",
           "Typhoon fine-tuned for this app, with its short prompt: shorter calls."),
    Preset("qwen-full", "Qwen3 4B, full prompt", "qwen", "full",
           "Qwen baseline", "Qwen3 4B, no Thai pretraining. For comparison."),
)
"""
The model setups, default first. The fine-tuned model is served the short prompt it was trained
with (training/runpod/README.md); Qwen3 4B is the baseline without Thai pretraining.
"""

DEFAULT_PRESET = PRESETS[0].key
"""
Typhoon 2.5 4B with the full prompt: the generator the plan builds on
(docs/design/decisions.md).
"""

REMOTE_DEFAULT_PRESET = "sft-short"
"""
The preset the composer starts on while the models run on a remote server (QGEN_OLLAMA_URL names
another machine): the fine-tuned generator, which that deployment is set up to serve
(docs/deploy-runpod.md).
"""


def default_preset(config: RemoteConfig | None = None) -> str:
    """
    @param config the remote-inference settings (default RemoteConfig.from_env())
    @return the key of the preset a new question set starts on: REMOTE_DEFAULT_PRESET while the
            configured Ollama server is another machine, DEFAULT_PRESET otherwise
    """
    config = config or RemoteConfig.from_env()
    return REMOTE_DEFAULT_PRESET if config.remote else DEFAULT_PRESET


VERIFIER = "typhoon"
"""
The verifier the form's checkbox turns on: Typhoon 2.5 4B. It replaced Gemma 3 4B
(evaluation/reports/checker_comparison.md): judged against DeepSeek V4 Pro on 560 calibrated
questions, Thai false rejects fell from 64% to 24% at the same false-accept rate (9% to 8%),
kappa 0.30 to 0.60, for about the same memory (3.0 GB) and less time per question (3.6 s against
4.1 s). Gemma was chosen first as a different model family from the generators; its rejects
turned out mostly wrong (evaluation/reports/checker_calibration.md), and they were systematic, so
regenerating met them again.
"""

EMBEDDER = "bge-m3"
"""
The embedder of every app job and of the vector index: topic retrieval and the duplicate check.
BGE-M3 beat Qwen3-Embedding in 5 of 6 (set, method) pairs of the retrieval benchmark
(evaluation/reports/retrieval.md).
"""

DEFAULT_N_ITEMS = 5
"""
Items the form asks for by default: about a minute on the RTX 4060 with the default preset (a
6-item whole-lesson Thai job took 92 s, one repair round included, runs/scorecard-quick).
"""

MAX_N_ITEMS = MAX_ITEMS
"""
Most items one job may ask for: the planner's limit (qgen.planner.MAX_ITEMS, 50), about 12
minutes on the RTX 4060 at the pace measured for DEFAULT_N_ITEMS (about 15 s per item). A lesson
too short for the request gets fewer, with the planner's note on the set page.
"""

SECONDS_PER_ITEM = 15
"""
The composer's time estimate per question: a 6-item whole-lesson Thai job took 92 s on the RTX
4060 with the default preset, one repair round included (runs/scorecard-quick).
"""

DEFAULT_REPAIR_ROUNDS = 1
"""Repair rounds a job runs unless More settings asks otherwise (qgen.pipeline's default)."""

MAX_REPAIR_ROUNDS = 10
"""
Most repair rounds the composer offers. Each round rewrites only the items that still fail a
reject check; 3 was too few for teachers whose sets kept a few failures.
"""

MODES = ("lesson", "topic")
"""Job modes: a whole lesson, or a topic across lessons."""

QUESTION_TYPES = {
    "single": ("Single answer", "One right option"),
    "multi": ("Select all", "Several right options"),
    "true_false": ("True or false", "A statement to judge"),
    "mixed": ("Mixed", "Some of each"),
}
"""
The composer's question type choices (form field "qtype"): name and one line on each. The first
three are qgen.schema.QuestionType values; "mixed" sends the shares the form gives (DEFAULT_MIX
to start with).
"""

TYPE_NAMES = {"single": "single answer", "multi": "select all", "true_false": "true/false"}
"""How a question type is named inside a sentence ("Mixed: 50% single answer, ...")."""

DEFAULT_TYPE = "single"
"""The question type the composer starts with: the format every set had before types existed."""

DEFAULT_MIX = {"single": 50, "multi": 25, "true_false": 25}
"""
Percent of each type a Mixed set starts with: half single answer, a quarter each of select-all and
true/false (the split of the distillation plan, docs/design/question-types.md section 7).
"""

FORMS_ON = True
"""
Whether the composer plans question forms unless told otherwise. The pipeline's default is off
(qgen.pipeline.FORMS_DEFAULT), so requests made before forms existed plan as they did; new sets
ask for a mix of What, Why, How, ... (docs/design/question-forms.md).
"""

AVOID_REPEATS_ON = True
"""
Whether a new whole-lesson set avoids the questions earlier sets from the same lesson asked
(qgen.rag.earlier_questions), unless the composer's switch is off. Topic sets don't use it.
"""


QUESTION_STYLES = {QuestionStyle.STANDALONE.value: ("Standalone questions",
                                                   "Each question stands on its own."),
                   QuestionStyle.SCENARIO.value: ("Scenario sets",
                                                 "A short case, then questions about it.")}
"""The composer's question styles: key -> (name, one-line hint)."""

SCENARIO_SOURCES = {ScenarioSource.NEW.value: ("Write new scenarios",
                                               "A made-up case that applies the lesson."),
                    ScenarioSource.LESSON.value: ("Use the lesson's examples",
                                                  "A worked example or case from the lesson, as "
                                                  "written.")}
"""The composer's scenario sources: key -> (name, one-line hint)."""

QUESTION_LANGUAGES = {"": "Same as the lesson", "th": "Thai", "en": "English"}
"""
The composer's question languages: JobRequest.question_lang ("" for None, the lesson's language)
-> its name. The evidence always stays a quote of the lesson, in the lesson's language.
"""


@dataclass
class JobSpec:
    """
    What the New job form (or POST /api/jobs) asked for.

    @param mode "lesson" (one whole lesson) or "topic"
    @param lesson_ids lesson mode: the one lesson; topic mode: the lessons to search, empty for
           the whole library
    @param topic the topic (topic mode), else None
    @param n_items how many items to ask for
    @param preset the PRESETS key
    @param verifier whether the verifier checks run
    @param seed the job's seed (the same seed gives the same set)
    @param repair_rounds how many repair rounds the job runs (0 to MAX_REPAIR_ROUNDS)
    @param types the question types as qgen.pipeline.JobRequest.types takes them: None for single
           answer only, a one-type list, or a mix of shares
    @param n_options options per single or select-all question (true/false ignores it)
    @param forms whether the planner gives the single-answer questions a question form
    @param avoid_repeats whether a whole-lesson set avoids the questions earlier sets from its
           lesson asked (the question bank; topic sets ignore it)
    @param question_style "standalone" (n_items questions) or "scenario" (n_scenarios scenarios
           of per_scenario questions each; lesson mode only)
    @param n_scenarios scenarios of a scenario set (SCENARIO_LIMITS)
    @param per_scenario questions per scenario (QUESTIONS_PER_SCENARIO_LIMITS)
    @param scenario_source "new" or "lesson" (SCENARIO_SOURCES)
    @param question_lang the language the questions are written in, "th" or "en", or None for the
           lesson's own (QUESTION_LANGUAGES)
    """

    mode: str = "lesson"
    lesson_ids: list[str] = field(default_factory=list)
    topic: str | None = None
    n_items: int = DEFAULT_N_ITEMS
    preset: str = DEFAULT_PRESET
    verifier: bool = True
    seed: int = 0
    repair_rounds: int = DEFAULT_REPAIR_ROUNDS
    types: list[str] | dict[str, float] | None = None
    n_options: int = DEFAULT_OPTIONS
    forms: bool = FORMS_ON
    avoid_repeats: bool = AVOID_REPEATS_ON
    question_style: str = QuestionStyle.STANDALONE.value
    n_scenarios: int = DEFAULT_SCENARIOS
    per_scenario: int = DEFAULT_QUESTIONS_PER_SCENARIO
    scenario_source: str = ScenarioSource.NEW.value
    question_lang: str | None = None

    @property
    def is_scenario(self) -> bool:
        """
        @return true for a scenario set
        """
        return self.question_style == QuestionStyle.SCENARIO.value

    def kind(self) -> str:
        """
        @return the library job kind: "lesson" or "topic"
        """
        return self.mode

    def request(self) -> dict[str, Any]:
        """
        @return the library job's request JSON: for a lesson job {"lesson_id", JobRequest
                fields}, for a topic job TopicRequest.to_dict(); only a scenario set names
                question_style and its scenario fields (n_items is then their product); a
                lesson job says "avoid_repeats" when the question bank is on
        """
        preset = preset_by_key(self.preset)
        settings = {"generator": preset.generator, "style": preset.style,
                    "verifier": VERIFIER if self.verifier else None, "embedder": EMBEDDER,
                    "seed": self.seed, "repair_rounds": self.repair_rounds,
                    "types": self.types, "n_options": self.n_options, "forms": self.forms}
        bank = {"avoid_repeats": True} if self.avoid_repeats else {}
        if self.question_lang:
            settings["question_lang"] = self.question_lang
        if self.mode == "lesson" and self.is_scenario:
            return {"lesson_id": self.lesson_ids[0], **bank,
                    "n_items": self.n_scenarios * self.per_scenario, **settings,
                    "question_style": self.question_style, "n_scenarios": self.n_scenarios,
                    "per_scenario": self.per_scenario, "scenario_source": self.scenario_source}
        if self.mode == "lesson":
            return {"lesson_id": self.lesson_ids[0], "n_items": self.n_items, **settings,
                    **bank}
        return TopicRequest(topic=self.topic or "", lesson_ids=list(self.lesson_ids) or None,
                            n_items=self.n_items, mode=DEFAULT_MODE, **settings).to_dict()


def preset_by_key(key: str) -> Preset:
    """
    @param key a PRESETS key
    @return that preset
    @throws ValueError if there is none
    """
    for preset in PRESETS:
        if preset.key == key:
            return preset
    raise ValueError(f"Unknown model setup {key!r}.")


def preset_for(request: Mapping[str, Any]) -> Preset | None:
    """
    @param request a library job's request JSON
    @return the preset with its generator and style, or None (a job made outside the app)
    """
    generator, style = request.get("generator", "typhoon"), request.get("style", "full")
    return next((p for p in PRESETS if (p.generator, p.style) == (generator, style)), None)


def setup_label(request: Mapping[str, Any]) -> str:
    """
    @param request a library job's request JSON
    @return its model setup in words, e.g. "Typhoon 4B, full prompt; verifier gemma"
    """
    preset = preset_for(request)
    label = preset.label if preset else (f"{request.get('generator', 'typhoon')}, "
                                         f"{request.get('style', 'full')} prompt")
    verifier = request.get("verifier", VERIFIER)
    return f"{label}; verifier {verifier}" if verifier else f"{label}; no verifier"


def setup_name(request: Mapping[str, Any]) -> str:
    """
    @param request a library job's request JSON
    @return its model setup in plain words for the question set pages, e.g. "Typhoon, full
            prompt" or "Fine-tuned, fast · no answer check" (setup_label is the exact one)
    """
    preset = preset_for(request)
    name = preset.name if preset else (f"{request.get('generator', 'typhoon')}, "
                                       f"{request.get('style', 'full')} prompt")
    return name if request.get("verifier", VERIFIER) else f"{name} · no answer check"


def type_shares(types: Any) -> dict[str, float]:
    """
    @param types a request's types: None (single answer only), a name, a list (equal shares) or a
           mix of shares
    @return each type's share of the set, 0 to 1, in QuestionType order, without zero shares
            (unknown names are left out: the request was checked when it was made)
    """
    if types is None:
        return {DEFAULT_TYPE: 1.0}
    if isinstance(types, str):
        types = [types]
    if not isinstance(types, Mapping):
        types = {str(name): 1.0 for name in types}
    shares = {str(name): float(share) for name, share in types.items()
              if str(name) in TYPE_NAMES and float(share) > 0}
    total = sum(shares.values()) or 1.0
    return {qtype.value: shares[qtype.value] / total for qtype in QuestionType
            if qtype.value in shares}


def types_label(request: Mapping[str, Any]) -> str:
    """
    @param request a library job's request JSON
    @return its question types in words, e.g. "Single answer, 4 options", "True or false" or
            "Mixed: 50% single answer, 25% select all, 25% true/false; 4 options"
    """
    shares = type_shares(request.get("types"))
    options = int(request.get("n_options") or DEFAULT_OPTIONS)
    if len(shares) == 1:
        (qtype,) = shares
        name = QUESTION_TYPES[qtype][0]
        return name if qtype == "true_false" else f"{name}, {options} options"
    parts = ", ".join(f"{round(share * 100)}% {TYPE_NAMES[qtype]}" for qtype, share in
                      shares.items())
    return f"Mixed: {parts}" + ("" if set(shares) == {"true_false"} else f"; {options} options")


def composer_values(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """
    @param request a library job's request JSON
    @return the composer fields that make the same job again (for Try again), or None if the job
            used a model setup the composer doesn't offer
    """
    preset = preset_for(request)
    if preset is None:
        return None
    shares = type_shares(request.get("types"))
    values = {"n_items": request.get("n_items", DEFAULT_N_ITEMS), "preset": preset.key,
              "verifier": "1" if request.get("verifier", VERIFIER) else "0",
              "seed": request.get("seed", 0),
              "repair_rounds": request.get("repair_rounds", DEFAULT_REPAIR_ROUNDS),
              "qtype": next(iter(shares)) if len(shares) == 1 else "mixed",
              "n_options": request.get("n_options", DEFAULT_OPTIONS),
              "forms": "1" if request.get("forms", False) else "0",
              "avoid_repeats": "1" if request.get("avoid_repeats", False) else "0",
              "question_lang": request.get("question_lang") or ""}
    if request.get("question_style") == QuestionStyle.SCENARIO.value:
        values |= {"question_style": QuestionStyle.SCENARIO.value,
                   "n_scenarios": request.get("n_scenarios", DEFAULT_SCENARIOS),
                   "per_scenario": request.get("per_scenario", DEFAULT_QUESTIONS_PER_SCENARIO),
                   "scenario_source": request.get("scenario_source", ScenarioSource.NEW.value)}
    if len(shares) > 1:
        values |= {f"mix_{qtype}": round(shares.get(qtype, 0.0) * 100) for qtype in TYPE_NAMES}
    if "lesson_id" in request:
        return {**values, "mode": "lesson", "lesson_id": request["lesson_id"]}
    return {**values, "mode": "topic", "topic": request.get("topic", ""),
            "lesson_ids": list(request.get("lesson_ids") or [])}


def parse_job_spec(data: Mapping[str, Any], known_lessons: Sequence[str]) -> JobSpec:
    """
    Checks what the composer sent.

    @param data mode, lesson_id (lesson mode), topic and lesson_ids (topic mode), n_items,
           preset, verifier, seed, repair_rounds, qtype (a QUESTION_TYPES key) with mix_single,
           mix_multi and mix_true_false (percent, for "mixed") or types (the API may give
           JobRequest.types itself: a list or a mix), n_options, forms, avoid_repeats,
           question_style with n_scenarios, per_scenario and scenario_source, question_lang
           ("", "th" or "en"); strings from a form or JSON values
    @param known_lessons the library's lesson ids
    @return the checked spec
    @throws ValueError with a message for the person filling in the form
    """
    if not known_lessons:
        raise ValueError("The library has no lessons yet. Upload one first.")
    mode = str(data.get("mode") or "lesson")
    if mode not in MODES:
        raise ValueError("Choose a whole lesson or a topic.")
    n_items = _whole_number(data.get("n_items"), DEFAULT_N_ITEMS, "Number of items")
    if not 1 <= n_items <= MAX_N_ITEMS:
        raise ValueError(f"Number of items must be between 1 and {MAX_N_ITEMS}.")
    seed = _whole_number(data.get("seed"), 0, "Seed")
    if seed < 0:
        raise ValueError("Seed must be 0 or more.")
    repair_rounds = _whole_number(data.get("repair_rounds"), DEFAULT_REPAIR_ROUNDS,
                                  "Repair rounds")
    if not 0 <= repair_rounds <= MAX_REPAIR_ROUNDS:
        raise ValueError(f"Repair rounds must be between 0 and {MAX_REPAIR_ROUNDS}.")
    preset = str(data.get("preset") or default_preset())
    preset_by_key(preset)
    verifier = _flag(data.get("verifier"), default=True)
    types = _types(data)
    n_options = _whole_number(data.get("n_options"), DEFAULT_OPTIONS, "Options per question")
    for qtype in type_shares(types):
        low, high = OPTION_LIMITS[QuestionType(qtype)]
        if qtype != "true_false" and not low <= n_options <= high:
            raise ValueError(f"{QUESTION_TYPES[qtype][0]} questions take {low} to {high} "
                             "options.")
    forms = _flag(data.get("forms"), default=FORMS_ON)
    avoid_repeats = _flag(data.get("avoid_repeats"), default=AVOID_REPEATS_ON)
    question_lang = str(data.get("question_lang") or "")
    if question_lang not in QUESTION_LANGUAGES:
        raise ValueError("Choose the question language: the lesson's, Thai or English.")
    if question_lang and preset_by_key(preset).style != "full":
        # The fine-tune never saw a cross-language row: in a check most of its
        # English items from a Thai lesson came out in Thai and failed the language check.
        raise ValueError("Questions in a chosen language need a model with the full prompt: "
                         "choose Typhoon or the Qwen baseline, or keep Same as the lesson.")
    shape = {"types": types, "n_options": n_options, "forms": forms,
             "avoid_repeats": avoid_repeats,
             **_scenario_shape(data, mode, preset), "question_lang": question_lang or None}
    known = set(known_lessons)
    if mode == "lesson":
        lesson_id = str(data.get("lesson_id") or "")
        if lesson_id not in known:
            raise ValueError("Choose a lesson from the library.")
        return JobSpec("lesson", [lesson_id], None, n_items, preset, verifier, seed,
                       repair_rounds, **shape)
    # A blank topic asks about the chosen lessons whole (qgen.rag.whole_lessons_allocation).
    topic = str(data.get("topic") or "").strip()
    lesson_ids = [str(lesson_id) for lesson_id in data.get("lesson_ids") or []]
    unknown = [lesson_id for lesson_id in lesson_ids if lesson_id not in known]
    if unknown:
        raise ValueError(f"Unknown lesson(s): {', '.join(unknown)}.")
    return JobSpec("topic", list(dict.fromkeys(lesson_ids)), topic, n_items, preset, verifier,
                   seed, repair_rounds, **shape)


def _scenario_shape(data: Mapping[str, Any], mode: str, preset: str) -> dict[str, Any]:
    """
    @param data the composer fields: question_style, n_scenarios, per_scenario, scenario_source
    @param mode "lesson" or "topic"
    @param preset the chosen PRESETS key
    @return the JobSpec's style fields: empty for standalone questions
    @throws ValueError with a message for the form if a scenario set can't be made as asked
    """
    style = str(data.get("question_style") or QuestionStyle.STANDALONE.value)
    if style not in QUESTION_STYLES:
        raise ValueError("Choose standalone questions or scenario sets.")
    if style != QuestionStyle.SCENARIO.value:
        return {}
    if mode != "lesson":
        raise ValueError("Scenario sets are made from one whole lesson. Choose The whole lesson.")
    if preset_by_key(preset).style != "full":
        raise ValueError("Scenario sets need a model with the full prompt: choose Typhoon or the "
                         "Qwen baseline.")
    low, high = SCENARIO_LIMITS
    n_scenarios = _whole_number(data.get("n_scenarios"), DEFAULT_SCENARIOS, "Scenarios")
    if not low <= n_scenarios <= high:
        raise ValueError(f"Scenarios must be between {low} and {high}.")
    low, high = QUESTIONS_PER_SCENARIO_LIMITS
    per_scenario = _whole_number(data.get("per_scenario"), DEFAULT_QUESTIONS_PER_SCENARIO,
                                 "Questions per scenario")
    if not low <= per_scenario <= high:
        raise ValueError(f"Questions per scenario must be between {low} and {high}.")
    if n_scenarios * per_scenario > MAX_N_ITEMS:
        raise ValueError(f"{n_scenarios} scenarios of {per_scenario} questions make "
                         f"{n_scenarios * per_scenario}; a set holds at most {MAX_N_ITEMS}.")
    source = str(data.get("scenario_source") or ScenarioSource.NEW.value)
    if source not in SCENARIO_SOURCES:
        raise ValueError("Choose to write new scenarios or use the lesson's examples.")
    return {"question_style": style, "n_scenarios": n_scenarios, "per_scenario": per_scenario,
            "scenario_source": source}


def _types(data: Mapping[str, Any]) -> list[str] | dict[str, float] | None:
    """
    @param data the composer fields: qtype and the mix_* percents, or the API's own types
    @return JobRequest.types: None for single answer only, a one-type list, or the mix's shares
            (0 to 1, zero shares left out)
    @throws ValueError for an unknown type, a share that is not a number of 0 or more, or a mix
            whose shares are all 0
    """
    given = data.get("types")
    if given is not None:  # the JSON API may send JobRequest.types as it is
        if isinstance(given, str):
            given = [given]
        if isinstance(given, Mapping):
            mix = {str(name): _share(share, str(name)) for name, share in given.items()}
        elif isinstance(given, Sequence):
            mix = {str(name): 1.0 for name in given}
        else:
            raise ValueError("types must be a list of question types or a mix of shares.")
    else:
        qtype = str(data.get("qtype") or DEFAULT_TYPE)
        if qtype not in QUESTION_TYPES:
            raise ValueError("Choose a question type.")
        if qtype != "mixed":
            return None if qtype == DEFAULT_TYPE else [qtype]
        mix = {name: _share(data.get(f"mix_{name}"), name, DEFAULT_MIX[name])
               for name in TYPE_NAMES}
    unknown = [name for name in mix if name not in TYPE_NAMES]
    if unknown:
        raise ValueError(f"Unknown question type(s): {', '.join(unknown)}.")
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("Give at least one question type a share above 0.")
    shares = {name: share / total for name, share in mix.items() if share > 0}
    if len(shares) == 1:
        (name,) = shares
        return None if name == DEFAULT_TYPE else [name]
    return {name: round(share, 4) for name, share in shares.items()}


def _share(value: Any, name: str, default: float = 0.0) -> float:
    """
    @param value a share (a percent from the form, or any relative weight), or None / "" for the
           default
    @param name its question type, for the message
    @param default what an empty value means
    @return the share
    @throws ValueError if it isn't a finite number of 0 or more
    """
    if value is None or value == "":
        return float(default)
    try:
        share = float(value)
    except (TypeError, ValueError):
        share = -1.0
    if isinstance(value, bool) or not math.isfinite(share) or share < 0:
        raise ValueError(f"The share of {TYPE_NAMES.get(name, name)} questions must be a number of "
                         "0 or more.")
    return share


def _whole_number(value: Any, default: int, label: str) -> int:
    """
    @param value a number, or text from a form, or None / "" for the default
    @param default what an empty value means
    @param label the field's name, for the message
    @return the whole number
    @throws ValueError if it isn't one
    """
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a whole number.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a whole number.") from None
    if not number.is_integer():
        raise ValueError(f"{label} must be a whole number.")
    return int(number)


def _flag(value: Any, *, default: bool) -> bool:
    """
    @param value a JSON bool, form text ("1", "0", "on", "true", ...), a list of form values (the
           last one counts: a hidden "0" before a checkbox), or None
    @param default what None means
    @return the flag
    """
    if isinstance(value, (list, tuple)):
        value = value[-1] if value else None
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "on", "yes"}
