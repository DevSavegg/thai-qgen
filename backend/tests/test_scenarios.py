"""Tests for scenario sets (docs/design/scenario-sets.md): schema, planner, prompts, checks, the pipeline
with fake models, the library and the CLI. Offline: every model is a fake."""

import json
import random
import re
import sqlite3
import zlib

import numpy as np
import pytest
from pydantic import ValidationError

from qgen import library as library_module
from qgen import prompts
from qgen.checks import REJECT, CheckResult
from qgen.cli import parse_args
from qgen.library import Library, NewItem, NewScenario
from qgen.llm import LLMResult
from qgen.pipeline import JobRequest, check_style_shape, run_job
from qgen.planner import (
    EXAMPLE_CAPACITY_NOTE,
    NO_EXAMPLE_NOTE,
    check_scenario_shape,
    example_cue,
    plan_scenarios,
)
from qgen.prompts import scenario_messages, scenario_question_messages
from qgen.scenario_checks import (
    SCENARIO_COPY,
    SCENARIO_GROUNDED,
    SCENARIO_LENGTH,
    ScenarioContext,
    check_leaks,
    check_question_evidence,
    check_scenarios_distinct,
    run_question_checks,
    scenario_code_checks,
    scenario_feedback,
    verify_scenario_grounded,
)
from qgen.schema import (
    GeneratedScenario,
    MCQItem,
    Scenario,
    ScenarioSource,
    scenario_item_model,
    scenario_questions_schema,
    to_scenario_item,
)
from qgen.text import Chunk

LESSON = (
    "# Plants\n\n"
    "## Leaves\n\n"
    "Photosynthesis takes place in the chloroplasts of leaf cells. Chlorophyll absorbs mostly red "
    "and blue light. The process releases oxygen as a by-product.\n\n"
    "## Roots\n\n"
    "Roots absorb water and minerals from the soil. Root hairs increase the surface area for "
    "absorption. Some roots store food such as starch."
)

SCENARIO_TEXT = (
    "Mali grows two bean plants for a school project. She keeps the first plant on a sunny "
    "windowsill and waters it every morning. She puts the second plant inside a dark cupboard and "
    "gives it the same amount of water. After one week she compares them. The windowsill plant "
    "has grown taller and its leaves are a deep green. The cupboard plant has stopped growing and "
    "its leaves have turned pale. Mali also notices tiny bubbles on the leaves of a pond weed she "
    "keeps in a jar on the same sunny windowsill. She writes down every change in her notebook "
    "and asks her teacher why the two plants differ so much."
)

SCENARIO = {
    "concepts": ["photosynthesis in chloroplasts", "oxygen as a by-product"],
    "lesson_evidence": ["Photosynthesis takes place in the chloroplasts of leaf cells.",
                        "The process releases oxygen as a by-product."],
    "title": "Mali's two bean plants",
    "scenario": SCENARIO_TEXT,
}

OTHER_SCENARIO = {**SCENARIO, "title": "Ton's garden pond",
                  "scenario": SCENARIO_TEXT.replace("Mali", "Ton").replace("bean", "pepper")}


def question(stem, key, distractors, scenario_quote, lesson_quote, bloom="apply"):
    return {"bloom": bloom, "difficulty": "medium", "evidence_scenario": scenario_quote,
            "evidence_lesson": lesson_quote, "stem": stem, "correct_answer": key,
            "distractors": list(distractors), "rationale": "The lesson explains it."}


Q_GAS = question("Which gas most likely forms the bubbles on Mali's pond weed?", "oxygen",
                 ["nitrogen", "hydrogen", "methane"], "tiny bubbles on the leaves of a pond weed",
                 "The process releases oxygen as a by-product.")
Q_PLACE = question("In which part of the windowsill plant's leaf cells is its food made?",
                   "chloroplasts", ["mitochondria", "ribosomes", "vacuoles"],
                   "The windowsill plant has grown taller",
                   "Photosynthesis takes place in the chloroplasts of leaf cells.")
Q_ROOTS = question("What do the roots of Mali's plants take up from the soil?",
                   "water and minerals", ["sugar and starch", "oxygen and light", "salt and sand"],
                   "waters it every morning", "Roots absorb water and minerals from the soil.")

TRUE_ANSWERS = {"oxygen", "chloroplasts", "water and minerals"}


def result(text):
    return LLMResult(text=text, model="fake", prompt_tokens=100, completion_tokens=50, wall_s=1.0,
                     timings={"generate_s": 0.5, "total_s": 0.8})


class ScenarioGenerator:
    """Scenario calls pop the next scripted scenario; questions calls take the next n questions."""

    def __init__(self, scenarios, questions=(Q_GAS, Q_PLACE, Q_ROOTS)):
        self.model = "fake-gen"
        self.scenarios = list(scenarios)
        self.questions = list(questions)
        self.requests = []

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        self.requests.append({"messages": messages, "schema": schema})
        if "concepts" in schema["properties"]:
            reply = self.scenarios.pop(0)
            return result(reply if isinstance(reply, str) else json.dumps(reply))
        n = schema["properties"]["items"]["minItems"]
        items = [self.questions[i % len(self.questions)] for i in range(n)]
        self.questions = self.questions[n:] + self.questions[:n]
        return result(json.dumps({"items": items}))

    def scenario_calls(self):
        return [r for r in self.requests if "concepts" in r["schema"]["properties"]]


class ScenarioVerifier:
    """Judges options by TRUE_ANSWERS; scripted contradictions, leaks and lesson-only answers."""

    def __init__(self, contradict=(), leaks=(), lesson_only=()):
        self.model = "fake-verifier"
        self.contradict, self.lesson_only = set(contradict), set(lesson_only)
        self.leaks = dict(leaks)  # stem -> the sentence the checker quotes as stating its answer
        self.calls = []

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        system, user = messages[0]["content"], messages[-1]["content"]
        props = schema["properties"]
        self.calls.append(system[:40])
        if "contradicts_lesson" in props:
            reply = {"reasoning": "checked", "uses_lesson": True,
                     "contradicts_lesson": any(text in user for text in self.contradict)}
        elif "states_answer" in props:
            stem = re.search(r"^Question: (.+)$", user, re.MULTILINE).group(1)
            reply = {"reasoning": "checked", "quote": self.leaks.get(stem, ""),
                     "states_answer": stem in self.leaks}
        else:
            options = dict(re.findall(r"^([A-F])\. (.+)$", user, re.MULTILINE))
            correct = [label for label, text in options.items() if text in TRUE_ANSWERS]
            best = correct[0] if correct else "A"
            stem = re.search(r"^Question: (.+)$", user, re.MULTILINE).group(1)
            if "you are not shown" in system:
                reply = {"reasoning": "lesson only", "best_option": best,
                         "confidence": "high" if stem in self.lesson_only else "low"}
            elif "confidence" in props:
                reply = {"reasoning": "guess", "best_option": best, "confidence": "low",
                         "context_reason": "fine", "self_contained": True, "example_trivia": False}
            else:
                reply = {"reasoning": "checked", "supported": {k: k in correct for k in options},
                         "best_option": best}
        return result(json.dumps(reply))


def stable_bucket(text, size=64):
    """
    Maps a text to a fixed bucket that does not depend on the interpreter's hash seed.

    @param text the text to place
    @param size the number of buckets
    @return a bucket index in [0, size)
    """
    return zlib.crc32(text.encode("utf-8")) % size


class FakeEmbedder:
    """Embeds texts by their first word, so texts that start alike are near-duplicates.

    Buckets come from CRC-32, not the built-in str hash, whose per-process seed would sometimes put
    two different first words on the same axis and make distinct texts look like duplicates."""

    model = "fake-embed"

    def embed_documents(self, texts):
        vectors = []
        for text in texts:
            vector = np.zeros(64)
            vector[stable_bucket(text.split()[0])] = 1.0
            vector[stable_bucket(text)] += 0.01
            vectors.append(vector / np.linalg.norm(vector))
        return np.array(vectors)

    def close(self):
        pass


def chunk(text, index=0, heading="Leaves", n_tokens=300):
    return Chunk("plants", index, 0, len(text), text, heading, n_tokens)


def scenario_job(generator, verifier, **overrides):
    request = JobRequest(text=LESSON, lesson_id="plants", lang="en", question_style="scenario",
                         n_scenarios=1, per_scenario=3, embedder=None, **overrides)
    return run_job(request, generator_client=generator, verifier_client=verifier)


# --- schema ----------------------------------------------------------------------------------


def test_scenario_schema_round_trip():
    scenario = GeneratedScenario.model_validate(SCENARIO)
    assert list(GeneratedScenario.model_fields) == ["concepts", "lesson_evidence", "title", "scenario"]
    stored = Scenario(id="s1", position=0, title=scenario.title, text=scenario.scenario,
                      concepts=scenario.concepts, lesson_evidence=scenario.lesson_evidence)
    assert Scenario.model_validate_json(stored.model_dump_json()) == stored
    model = scenario_item_model("single", 4)
    assert list(model.model_fields)[:5] == ["form", "bloom", "difficulty", "evidence_scenario",
                                            "evidence_lesson"]
    item = to_scenario_item(model.model_validate(Q_GAS), random.Random(0), scenario_id="s1",
                            key_position=2)
    assert item.options[2] == "oxygen" and item.scenario_id == "s1"
    assert item.evidence == Q_GAS["evidence_lesson"]
    assert item.evidence_scenario == Q_GAS["evidence_scenario"]
    assert MCQItem.model_validate(item.model_dump()) == item
    for qtype in ("multi", "true_false"):
        assert "items" in scenario_questions_schema(2, qtype, 4)["properties"]


def test_old_items_dump_without_scenario_fields_and_need_evidence():
    old = MCQItem(bloom="remember", difficulty="easy", evidence="It says so.", stem="What?",
                  options=["a", "b"], answer_indices=[0], rationale="r")
    assert "scenario_id" not in old.model_dump() and "evidence_scenario" not in old.model_dump()
    with pytest.raises(ValidationError):
        MCQItem(bloom="remember", difficulty="easy", evidence="", stem="What?", options=["a", "b"],
                answer_indices=[0], rationale="r")
    scenario_only = MCQItem(bloom="apply", difficulty="easy", evidence="", stem="What?",
                            options=["a", "b"], answer_indices=[0], rationale="r",
                            scenario_id="s1", evidence_scenario="Mali waters it")
    assert scenario_only.evidence == ""
    with pytest.raises(ValidationError):
        scenario_item_model("single", 4).model_validate({**Q_GAS, "evidence_scenario": "",
                                                         "evidence_lesson": ""})


# --- planner ---------------------------------------------------------------------------------


@pytest.mark.parametrize("text, lang, cue", [
    ("Case study: a farm in Chiang Mai lost its crop.", "en", "case study"),
    ("Example 2: Somchai books a room.", "en", "example"),
    ("Consider the following case of a small shop.", "en", "case"),
    ("In this scenario the user forgets a password.", "en", "scenario"),
    ("For example, plants need light. In this case it is dark.", "en", None),
    ("กรณีศึกษา: ร้านค้าเล็ก ๆ แห่งหนึ่ง", "th", "กรณีศึกษา"),
    ("ตัวอย่างที่ 1 นายสมชายจองห้องประชุม", "th", "ตัวอย่าง"),
    ("พิจารณาสถานการณ์ต่อไปนี้ แล้วตอบคำถาม", "th", "สถานการณ์"),
    ("ตัวอย่างเช่น พืชต้องการแสง สถานการณ์ทางการเมืองเปลี่ยนไป", "th", None),
])
def test_example_cues_are_conservative(text, lang, cue):
    assert example_cue(text, lang) == cue


def test_planner_falls_back_to_new_when_the_lesson_has_no_example():
    chunks = [chunk("Plants need light to make food. " * 20, i, n_tokens=400) for i in range(3)]
    plan = plan_scenarios(chunks, 2, 3, source="lesson", lang="en")
    assert plan.source is ScenarioSource.NEW and plan.source_requested is ScenarioSource.LESSON
    assert plan.note == NO_EXAMPLE_NOTE
    assert len(plan.scenarios) == 2 and all(len(s.questions) == 3 for s in plan.scenarios)
    assert [s.chunk_indexes[0] for s in plan.scenarios] == [0, 2]


def test_planner_makes_fewer_lesson_scenarios_and_says_so():
    chunks = [chunk("Plants need light. " * 20, 0), chunk("Case study: a farm lost its crop. " * 5, 1)]
    plan = plan_scenarios(chunks, 3, 2, source="lesson", lang="en", types=["single", "true_false"])
    assert len(plan.scenarios) == 1 and plan.scenarios[0].chunk_indexes == (1,)
    assert plan.scenarios[0].example_cue == "case study"
    assert plan.note == EXAMPLE_CAPACITY_NOTE.format(n=1, examples="example", scenarios="scenario")


def test_planner_capacity_and_chunk_pairs():
    chunks = [chunk("Plants need light. " * 10, i, n_tokens=300) for i in range(2)]
    plan = plan_scenarios(chunks, 4, 3, lang="en")
    assert len(plan.scenarios) == 2 and "supports about 2 scenarios" in plan.note
    big = [chunk("Plants need light. " * 40, 0, n_tokens=700)]
    assert len(plan_scenarios(big, 2, 2, lang="en").scenarios) == 2
    short = [chunk("Plants need light. " * 10, i, n_tokens=300) for i in range(4)]
    paired = plan_scenarios(short, 1, 2, lang="en")
    assert paired.scenarios[0].chunk_indexes == (2, 3)
    slots = paired.slots
    assert [s.index for s in slots] == [0, 1] and slots[0].chunk_index == 2


@pytest.mark.parametrize("n, per", [(0, 3), (11, 3), (2, 1), (2, 7), (10, 6)])
def test_scenario_shape_limits(n, per):
    with pytest.raises(ValueError):
        check_scenario_shape(n, per)


# --- prompts ---------------------------------------------------------------------------------


def test_scenario_prompts():
    assert prompts.PROMPT_REVISION >= 6
    chunks = [chunk(LESSON)]
    messages = scenario_messages(chunks, "en", "new", lesson_title="Plants",
                                 avoid=[("Ton's pond", "Ton keeps fish.")], feedback="Too short.")
    assert "Write one new scenario" in messages[1]["content"]
    assert "Ton's pond: Ton keeps fish." in messages[1]["content"]
    assert messages[1]["content"].endswith("Too short.")
    assert "copied character for character" in scenario_messages(chunks, "en", "lesson")[0]["content"]
    plan = plan_scenarios(chunks, 1, 3, lang="th", forms=True)
    slots = plan.scenarios[0].questions
    th = scenario_question_messages(chunks, "แปลงผัก", "มาลีปลูกผัก", slots, "th")
    assert '"evidence_scenario"' in th[0]["content"] and '"evidence_lesson"' in th[0]["content"]
    assert '<scenario title="แปลงผัก">' in th[1]["content"]
    request = th[1]["content"].split("in this order:")[1]
    assert "…" not in request and " / " not in request and "..." not in th[0]["content"]
    declared = prompts.scenario_question_system_prompt("true_false", 2, "declared")
    assert declared.index('"evidence_scenario"') < declared.index('"statement"')


# --- checks ----------------------------------------------------------------------------------


def test_scenario_code_checks():
    chunks = [chunk(LESSON)]
    good = GeneratedScenario.model_validate(SCENARIO)
    assert all(c.passed for c in scenario_code_checks(good, chunks, "en", "new"))
    copied = GeneratedScenario.model_validate({**SCENARIO, "scenario": LESSON * 3})
    checks = {c.name: c for c in scenario_code_checks(copied, chunks, "en", "new")}
    assert not checks[SCENARIO_COPY].passed
    lesson_checks = {c.name: c for c in scenario_code_checks(good, chunks, "en", "lesson")}
    assert not lesson_checks[SCENARIO_COPY].passed  # not a span of the lesson
    short = GeneratedScenario.model_validate({**SCENARIO, "scenario": "Mali grows beans."})
    failed = {c.name for c in scenario_code_checks(short, chunks, "en", "new") if not c.passed}
    assert SCENARIO_LENGTH in failed
    feedback = scenario_feedback(scenario_code_checks(short, chunks, "en", "new"), "en", "new")
    assert "80 to 220 words" in feedback
    invented = GeneratedScenario.model_validate({**SCENARIO, "lesson_evidence": ["Leaves are blue."]})
    assert not scenario_code_checks(invented, chunks, "en", "new")[0].passed


def test_grounded_and_distinct_checks():
    chunks = [chunk(LESSON)]
    good = GeneratedScenario.model_validate(SCENARIO)
    assert verify_scenario_grounded(ScenarioVerifier(), good, chunks, "en").passed
    contradicting = verify_scenario_grounded(ScenarioVerifier(contradict={"Mali"}), good, chunks, "en")
    assert contradicting.name == SCENARIO_GROUNDED and not contradicting.passed
    results = check_scenarios_distinct(["Mali grows beans.", "Mali grows peppers.", "Ton keeps fish."],
                                       FakeEmbedder())
    assert [r.passed for r in results] == [True, False, True]
    assert [r.passed for r in check_scenarios_distinct(["A b.", "A b."], None)] == [True, False]


def test_a_question_about_the_scenarios_own_case_counts_as_using_it():
    from qgen.scenario_checks import references_scenario
    context = ScenarioContext("s1", SCENARIO["title"], SCENARIO_TEXT, (chunk(LESSON),), 0)
    model = scenario_item_model("single", 4)

    def refers(stem):
        item = to_scenario_item(model.model_validate({**Q_GAS, "stem": stem}), random.Random(0),
                                scenario_id="s1")
        return references_scenario(item, context, "en")

    assert refers("Why has the cupboard plant stopped growing while the windowsill plant grew?")
    assert refers("In this case, which process makes the leaves green?")
    assert not refers("In which part of the windowsill plant's leaf cells is its food made?")
    assert not refers("Where does photosynthesis take place?")


def test_thai_scenario_names_count_as_references():
    from qgen.scenario_checks import references_scenario
    lesson = "แผ่นดินไหวเกิดจากการเคลื่อนตัวของแผ่นเปลือกโลก"
    text = "เมื่อคืนเกิดแผ่นดินไหวใกล้เมืองภูเก็ต ชาวบ้านรู้สึกถึงการสั่นไหว"
    context = ScenarioContext("s1", "แผ่นดินไหวใกล้ภูเก็ต", text, (chunk(lesson),), 0)
    model = scenario_item_model("single", 4)
    item = to_scenario_item(model.model_validate({**Q_GAS, "stem": "แผ่นดินไหวใกล้เมืองภูเก็ตเกิดจากกลไกใด"}),
                            random.Random(0), scenario_id="s1")
    generic = to_scenario_item(model.model_validate({**Q_GAS, "stem": "แผ่นดินไหวเกิดจากอะไร"}),
                               random.Random(0), scenario_id="s1")
    assert references_scenario(item, context, "th")
    assert not references_scenario(generic, context, "th")


def test_question_checks_uses_scenario_and_leak():
    leaky = SCENARIO_TEXT + " Her teacher says the bubbles are oxygen."
    context = ScenarioContext("s1", SCENARIO["title"], leaky, (chunk(LESSON),), 0)
    model = scenario_item_model("single", 4)
    items = [to_scenario_item(model.model_validate(q), random.Random(i), scenario_id="s1")
             for i, q in enumerate((Q_GAS, Q_PLACE, Q_ROOTS))]
    # Q_GAS leaks with a real sentence holding its answer; the sentence quoted for Q_PLACE only
    # mentions the plant; the one quoted for Q_ROOTS is not in the scenario.
    verifier = ScenarioVerifier(lesson_only={Q_PLACE["stem"]},
                                leaks={Q_GAS["stem"]: "Her teacher says the bubbles are oxygen.",
                                       Q_PLACE["stem"]: "The windowsill plant has grown taller",
                                       Q_ROOTS["stem"]: "Somchai eats rice every day."})
    reports = run_question_checks(items, [context] * 3, "en", verifier=verifier)
    assert reports[0].check("uses_scenario").passed
    assert not reports[1].check("uses_scenario").passed
    assert reports[0].check("answerable").passed and reports[0].check("standalone").passed
    leaks = check_leaks(verifier, items, context)
    assert [r.passed for r in leaks] == [False, True, True]
    assert "holds only 0%" in leaks[1].detail and "not counted" in leaks[2].detail
    wrong_quote = items[0].model_copy(update={"evidence_scenario": "Somchai rides a bicycle home"})
    evidence, span, _ = check_question_evidence(wrong_quote, context, "en")
    assert not evidence.passed and "scenario quote" in evidence.detail and span is not None


# --- pipeline --------------------------------------------------------------------------------


def test_scenario_job_end_to_end():
    generator = ScenarioGenerator([SCENARIO])
    job = scenario_job(generator, ScenarioVerifier())
    assert [stage.name for stage in job.trace][:5] == ["normalize", "chunk", "plan", "scenario",
                                                       "generate"]
    assert len(job.scenarios) == 1 and job.scenarios[0].status == "ok"
    assert len(job.passed_reports) == 3
    assert all(r.item.scenario_id == "s1" for r in job.reports)
    data = job.to_dict()
    assert data["question_style"] == "scenario"
    assert data["scenarios"][0]["scenario"]["title"] == SCENARIO["title"]
    assert data["items"][0]["item"]["scenario_id"] == "s1"
    summary = job.summary()["scenario"]
    assert summary["grounded_share"] == 1.0 and summary["uses_scenario_pass_rate"] == 1.0
    assert summary["questions_passed_per_scenario"] == 3
    json.dumps(data)  # JSON-ready


def test_failed_scenario_is_regenerated_before_questions():
    bad = {**SCENARIO, "title": "Contradiction", "scenario": SCENARIO_TEXT.replace("Mali", "Nok")}
    generator = ScenarioGenerator([bad, SCENARIO])
    job = scenario_job(generator, ScenarioVerifier(contradict={"Nok"}))
    assert len(generator.scenario_calls()) == 2
    second = generator.scenario_calls()[1]["messages"][1]["content"]
    assert "contradicts" in second
    report = job.scenarios[0]
    assert report.kept.round == 1 and report.status == "ok"
    assert job.trace[3].info["regenerated"] == 1


def test_scenario_that_keeps_failing_needs_review():
    bad = {**SCENARIO, "scenario": SCENARIO_TEXT.replace("Mali", "Nok")}
    generator = ScenarioGenerator([bad, bad])
    job = scenario_job(generator, ScenarioVerifier(contradict={"Nok"}))
    assert len(generator.scenario_calls()) == 2
    assert job.scenarios[0].status == "needs_review"
    assert job.summary()["scenario"]["status"] == {"needs_review": 1}


def test_whole_scenario_is_regenerated_when_too_few_questions_pass():
    stems = {Q_GAS["stem"], Q_PLACE["stem"], Q_ROOTS["stem"]}
    generator = ScenarioGenerator([SCENARIO, OTHER_SCENARIO])
    verifier = ScenarioVerifier(lesson_only=stems)
    job = scenario_job(generator, verifier, repair_rounds=1)
    names = [stage.name for stage in job.trace]
    assert "repair-1" in names and "scenario-retry" in names
    assert len(generator.scenario_calls()) == 2
    retry_prompt = generator.scenario_calls()[1]["messages"][1]["content"]
    assert "questions written on the previous scenario passed" in retry_prompt
    assert job.scenarios[0].status == "needs_review"
    assert len(job.scenarios[0].attempts) == 2


def test_lesson_source_falls_back_with_a_note():
    generator = ScenarioGenerator([SCENARIO])
    job = scenario_job(generator, ScenarioVerifier(), scenario_source="lesson")
    assert job.summary()["note"] == NO_EXAMPLE_NOTE
    assert job.scenarios[0].slot.source is ScenarioSource.NEW


def test_style_validation():
    check_style_shape("standalone", 0, 0, "nope")  # scenario fields are ignored
    with pytest.raises(ValueError):
        check_style_shape("scenario", 2, 3, "nope")
    with pytest.raises(ValueError):
        check_style_shape("scenario", 2, 3, "new", style="short")
    with pytest.raises(ValueError):
        check_style_shape("essay", 2, 3, "new")


# --- library ---------------------------------------------------------------------------------


def stored_scenario():
    return Scenario(id="s1", position=0, title="Mali's beans", text=SCENARIO_TEXT,
                    concepts=["photosynthesis"], lesson_evidence=["The process releases oxygen."])


def test_library_stores_scenarios_with_their_items(tmp_path):
    with Library(tmp_path / "lib.sqlite") as lib:
        job = lib.create_job("lesson", {"question_style": "scenario"})
        [scenario_id] = lib.add_scenarios(job, [NewScenario(stored_scenario(), [
            CheckResult("scenario_grounded", True, REJECT, "ok", 1.0)], evidence_spans=[(10, 30)])])
        model = scenario_item_model("single", 4)
        item = to_scenario_item(model.model_validate(Q_GAS), random.Random(0), scenario_id="s1")
        old = MCQItem(bloom="remember", difficulty="easy", evidence="It says so.", stem="What?",
                      options=["a", "b"], answer_indices=[0], rationale="r")
        ids = lib.add_items(job, [NewItem(item, [], True, scenario_id=scenario_id),
                                  NewItem(old, [], True)])
        stored = lib.items(job)
        assert [s.scenario_id for s in stored] == [scenario_id, None]
        assert stored[0].item.evidence_scenario == Q_GAS["evidence_scenario"]
        [scenario] = lib.scenarios(job)
        assert scenario.scenario.title == "Mali's beans" and scenario.evidence_spans == [(10, 30)]
        edited = lib.edit_scenario(scenario_id, title="Mali's bean plants", status="needs_review")
        assert edited.edited and edited.original.title == "Mali's beans"
        assert edited.scenario.status == "needs_review"
        lib.delete_scenario(scenario_id)
        assert lib.scenarios(job) == [] and [s.id for s in lib.items(job)] == [ids[1]]
        with pytest.raises(ValueError):
            lib.add_items(job, [NewItem(item, [], True, scenario_id=999)])


def test_library_migrates_an_older_file_on_open(tmp_path):
    path = tmp_path / "old.sqlite"
    old_schema = library_module._SCHEMA.replace(
        "    scenario_id INTEGER REFERENCES scenarios(id) ON DELETE SET NULL,\n", "")
    old_schema = re.sub(r"CREATE TABLE IF NOT EXISTS scenarios \(.*?\);\nCREATE INDEX IF NOT "
                        r"EXISTS scenarios_by_job[^;]*;\n", "", old_schema, flags=re.DOTALL)
    assert "scenario" not in old_schema
    conn = sqlite3.connect(path)
    conn.executescript(old_schema)
    conn.execute("INSERT INTO meta VALUES ('schema_version', '1')")
    conn.execute("INSERT INTO meta VALUES ('revision', '0')")
    conn.execute("INSERT INTO jobs (kind, request, status, created_at, updated_at) "
                 "VALUES ('lesson', '{}', 'done', 'now', 'now')")
    item = {"bloom": "remember", "difficulty": "easy", "evidence": "It says so.", "stem": "What?",
            "options": ["a", "b"], "answer_index": 0, "rationale": "r"}
    conn.execute("INSERT INTO items (job_id, position, item, original, checks, passed, created_at, "
                 "updated_at) VALUES (1, 0, ?, ?, '[]', 1, 'now', 'now')",
                 (json.dumps(item), json.dumps(item)))
    conn.commit()
    conn.close()
    with Library(path) as lib:
        [stored] = lib.items(1)
        assert stored.scenario_id is None and stored.item.stem == "What?"
        assert lib.scenarios(1) == []
        lib.add_scenarios(1, [NewScenario(stored_scenario())])
        assert len(lib.scenarios(1)) == 1


# --- CLI -------------------------------------------------------------------------------------


def test_cli_scenario_arguments():
    args = parse_args(["generate", "lesson.md", "--question-style", "scenario", "--scenarios", "3",
                       "--per-scenario", "4", "--scenario-source", "lesson"])
    assert (args.question_style, args.scenarios, args.per_scenario, args.scenario_source) == (
        "scenario", 3, 4, "lesson")
    defaults = parse_args(["generate", "lesson.md"])
    assert defaults.question_style == "standalone" and defaults.scenarios == 2


def test_a_scenario_with_an_earlier_scenarios_title_is_sent_back():
    texts = ["Mali grows beans on a windowsill.", "Ton keeps a pond weed in a jar."]
    same = check_scenarios_distinct(texts, None, titles=["The Valley Bloom", "the valley bloom"])
    assert [r.passed for r in same] == [True, False]
    assert "title" in same[1].detail
    assert all(r.passed for r in check_scenarios_distinct(texts, None, titles=["Beans", "Pond"]))
