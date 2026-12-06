"""
Scenario sets through the JSON API, offline with fake clients (docs/design/scenario-sets.md, "App"
and "Exports"): the composer's question style, a finished set grouped under its scenarios,
editing and regenerating a scenario, a scenario question's own actions, every export format and
the practice view.
"""

import csv
import io
import json
import re

import docx
import pytest
from fastapi.testclient import TestClient
from fixtures.app import lesson_json, problem, set_view, xlsx_cells
from signin import sign_in_owner
from test_scenarios import (
    LESSON,
    OTHER_SCENARIO,
    SCENARIO,
    FakeEmbedder,
    ScenarioGenerator,
    ScenarioVerifier,
)

import qgen_api.worker as worker_module
from qgen_api.exports import CSV_COLUMNS, SCENARIO_COLUMNS
from qgen_api.jobview import load_job_view, numbers_phrase
from qgen_api.server import create_app
from qgen_api.worker import Clients
from qgen import extract as qextract
from qgen import pipeline
from qgen.library import Library
from qgen.retrieve import VectorIndex


class Fakes:
    """The clients the app hands out: a scripted scenario generator, verifier and embedder."""

    def __init__(self):
        self.generator = ScenarioGenerator([SCENARIO, OTHER_SCENARIO, SCENARIO])
        self.verifier = ScenarioVerifier()
        self.embedder = FakeEmbedder()

    def __call__(self, settings):
        return Clients(generator=self.generator,
                       verifier=self.verifier if settings.get("verifier") else None,
                       embedder=self.embedder if settings.get("embedder") else None, ocr=None)


@pytest.fixture(autouse=True)
def no_real_servers(monkeypatch):
    """Any attempt to build a real model client fails the test."""

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to build a real model client")

    for name in ("make_generator", "make_verifier", "make_embedder"):
        monkeypatch.setattr(pipeline, name, refuse)
    monkeypatch.setattr(worker_module, "Embedder", refuse)
    monkeypatch.setattr(qextract, "OllamaOcr", refuse)


@pytest.fixture
def fakes():
    return Fakes()


@pytest.fixture
def store(tmp_path):
    with Library(tmp_path / "library.sqlite") as library:
        yield library


@pytest.fixture
def client(store, fakes, tmp_path):
    vectors = VectorIndex(":memory:")
    app = create_app(store, index=vectors, clients=fakes, start_worker=False,
                     dist=tmp_path / "no-dist")
    with TestClient(app) as test_client:
        test_client.qgen = app.state.qgen
        sign_in_owner(test_client)
        yield test_client
    vectors.close()


def run(client):
    return client.qgen.worker.run_pending()


def upload_lesson(client):
    response = client.post("/api/lessons", files=[("files", ("plants.json",
                                                             lesson_json("plants", LESSON)))])
    assert response.status_code == 200, response.text
    run(client)


@pytest.fixture
def scenario_job(client):
    """A finished scenario set on "plants": one scenario of three questions."""
    upload_lesson(client)
    response = client.post("/api/jobs", json={
        "mode": "lesson", "lesson_id": "plants", "question_style": "scenario",
        "n_scenarios": 1, "per_scenario": 3, "scenario_source": "new"})
    assert response.status_code == 201, response.text
    run(client)
    return response.json()["job_id"]


def test_the_composer_offers_scenario_sets_behind_the_question_style(client):
    meta = client.get("/api/meta").json()
    styles = {style["key"]: style for style in meta["question_styles"]}
    assert list(styles) == ["standalone", "scenario"]
    assert "Scenario sets" in styles["scenario"]["label"]
    assert (meta["scenarios"]["min"], meta["scenarios"]["max"]) == (1, 10)
    assert (meta["per_scenario"]["min"], meta["per_scenario"]["max"]) == (2, 6)
    sources = {source["key"]: source["label"] for source in meta["scenario_sources"]}
    assert sources["new"] == "Write new scenarios"
    assert sources["lesson"] == "Use the lesson's examples"
    assert meta["question_types"] and meta["options"]  # types and options as before


def test_the_composer_form_starts_a_scenario_set(client, store):
    upload_lesson(client)
    response = client.post("/api/jobs", json={
        "mode": "lesson", "lesson_id": "plants", "n_items": 5, "question_style": "scenario",
        "n_scenarios": 2, "per_scenario": 3, "scenario_source": "lesson"})
    assert response.status_code == 201
    job = store.list_jobs()[0]
    assert {key: job.request[key] for key in ("question_style", "n_scenarios", "per_scenario",
                                              "scenario_source", "n_items")} == {
        "question_style": "scenario", "n_scenarios": 2, "per_scenario": 3,
        "scenario_source": "lesson", "n_items": 6}
    assert response.json()["request"]["n_items"] == 6
    refused = client.post("/api/jobs", json={"mode": "lesson", "lesson_id": "plants",
                                             "question_style": "scenario", "n_scenarios": 9,
                                             "per_scenario": 6})
    assert "at most 50" in problem(refused, 400, "invalid_request")["detail"]


@pytest.mark.parametrize("fields, message", [
    ({"n_scenarios": 10, "per_scenario": 6}, "a set holds at most 50"),
    ({"n_scenarios": 11}, "Scenarios must be between 1 and 10"),
    ({"per_scenario": 1}, "Questions per scenario must be between 2 and 6"),
    ({"preset": "sft-short"}, "full prompt"),
    ({"mode": "topic", "topic": "leaves"}, "one whole lesson"),
    ({"scenario_source": "web"}, "new scenarios or use the lesson"),
])
def test_scenario_requests_outside_the_limits_are_refused(client, fields, message):
    upload_lesson(client)
    body = {"mode": "lesson", "lesson_id": "plants", "question_style": "scenario", **fields}
    response = client.post("/api/jobs", json=body)
    assert message in problem(response, 400, "invalid_request")["detail"]


def test_a_scenario_set_runs_and_groups_its_questions_under_the_scenario(client, store,
                                                                         scenario_job):
    job = store.get_job(scenario_job)
    assert job.request["question_style"] == "scenario" and job.request["n_items"] == 3
    [scenario] = store.scenarios(scenario_job)
    items = store.items(scenario_job)
    assert len(items) == 3 and {item.scenario_id for item in items} == {scenario.id}
    view = set_view(client, scenario_job)
    assert view["question_style"] == "scenario"
    [shown] = view["scenarios"]
    assert shown["id"] == scenario.id and shown["title"] == SCENARIO["title"]
    assert shown["numbers_phrase"] == "Questions 1–3" and shown["item_numbers"] == [1, 2, 3]
    assert shown["source"] == "new"  # a new scenario, not drawn from the lesson
    assert {item["scenario_id"] for item in view["items"]} == {scenario.id}  # its questions
    for item in view["items"]:  # each question keeps its own actions
        assert item["actions"]["regenerate"] and item["actions"]["edit"]
    assert any(item["evidence_scenario"] for item in view["items"])  # from the scenario
    context = client.get(f"/api/scenarios/{scenario.id}").json()
    assert context["scenario"]["id"] == scenario.id and len(context["items"]) == 3
    assert context["job_id"] == scenario_job
    store._conn().execute("UPDATE scenarios SET original = json_set(original, '$.source', "
                          "'lesson')")
    store._conn().commit()
    assert set_view(client, scenario_job)["scenarios"][0]["source"] == "lesson"


def test_editing_the_scenario_checks_it_and_its_questions_again(client, store, scenario_job, fakes):
    [scenario] = store.scenarios(scenario_job)
    empty = problem(client.patch(f"/api/scenarios/{scenario.id}", json={"title": "", "text": "x"}),
                    400, "invalid_request")
    assert empty["field"] == "title"
    calls = len(fakes.verifier.calls)
    text = scenario.scenario.text + " Her teacher smiles."
    response = client.patch(f"/api/scenarios/{scenario.id}",
                            json={"title": scenario.scenario.title, "text": text})
    assert response.status_code == 200
    assert response.json()["task"]["kind"] == "scenario-recheck"
    assert set_view(client, scenario_job)["scenarios"][0]["task"]["kind"] == "scenario-recheck"
    run(client)
    edited = store.get_scenario(scenario.id)
    assert edited.edited and edited.scenario.text == text and edited.original.text != text
    assert {c["name"] for c in edited.checks} >= {"scenario_grounded", "scenario_length"}
    assert len(fakes.verifier.calls) > calls  # the scenario and its questions went to the verifier
    for item in store.items(scenario_job):
        [entry] = store.item_history(item_id=item.id)
        assert entry.kind == "recheck" and entry.data["scenario_id"] == scenario.id
        assert not item.edited  # the questions themselves did not change
    [shown] = set_view(client, scenario_job)["scenarios"]
    assert shown["edited"] and shown["text"].endswith("Her teacher smiles.")
    assert shown["original"]["text"] == scenario.scenario.text  # the generated original


def test_regenerating_the_scenario_rewrites_it_and_its_questions(client, store, scenario_job,
                                                                 fakes):
    [scenario] = store.scenarios(scenario_job)
    store.edit_scenario(scenario.id, text=scenario.scenario.text + " An edit.")
    response = client.post(f"/api/scenarios/{scenario.id}/regenerations")
    assert response.status_code == 202
    assert response.json()["task"]["kind"] == "scenario-regenerate"
    run(client)
    [new] = store.scenarios(scenario_job)
    assert new.id == scenario.id and new.scenario.title == OTHER_SCENARIO["title"]
    assert not new.edited and new.original.title == OTHER_SCENARIO["title"]
    items = store.items(scenario_job)
    assert len(items) == 3 and all(item.scenario_id == scenario.id for item in items)
    assert all(store.item_history(item_id=item.id)[0].kind == "regenerate" for item in items)
    request = fakes.generator.scenario_calls()[-1]["messages"][-1]["content"]
    assert request  # the scenario call was made again
    problem(client.post("/api/scenarios/9999/regenerations"), 404, "not_found")


def test_a_scenario_question_keeps_its_own_regenerate_and_edit(client, store, scenario_job):
    first = store.items(scenario_job)[0]
    assert client.post(f"/api/items/{first.id}/regenerations").status_code == 202
    run(client)
    again = store.get_item(first.id)
    assert again.scenario_id == first.scenario_id and again.item.scenario_id == "s1"
    [entry] = store.item_history(item_id=first.id)
    assert entry.kind == "regenerate" and entry.data["scenario_id"] == first.scenario_id
    response = client.patch(f"/api/items/{first.id}", json={"stem": again.item.stem + " Why?"})
    assert response.status_code == 200, response.text
    assert response.json()["item"]["scenario_id"] == first.scenario_id  # the row id
    run(client)
    checked = store.get_item(first.id)
    assert checked.edited and checked.scenario_id == first.scenario_id
    assert store.item_history(item_id=first.id)[-1].data["scenario_id"] == first.scenario_id


def test_exports_carry_the_scenario(client, store, scenario_job):
    [scenario] = store.scenarios(scenario_job)
    title, text = scenario.scenario.title, scenario.scenario.text
    url = f"/api/jobs/{scenario_job}/exports"

    document = docx.Document(io.BytesIO(client.get(f"{url}/docx").content))
    lines = [p.text for p in document.paragraphs]
    intro = lines.index("Questions 1–3 refer to the following scenario.")
    assert lines[intro + 1] == title and lines[intro + 2] == text
    assert lines[intro + 3].startswith("1. ")

    rows = list(csv.DictReader(io.StringIO(client.get(f"{url}/csv").content.decode("utf-8-sig"))))
    assert list(rows[0]) == list(CSV_COLUMNS + SCENARIO_COLUMNS)
    assert {(r["scenario_id"], r["scenario_title"], r["scenario_text"]) for r in rows} == {
        (str(scenario.id), title, text)}  # the scenario's id, as the API gives it

    data = json.loads(client.get(f"{url}/json").content)
    assert data["job"]["question_style"] == "scenario"
    assert data["job"]["scenarios"][0]["title"] == title
    assert all(item["scenario_title"] == title for item in data["items"])
    assert all(item["scenario_id"] == scenario.id for item in data["items"])

    moodle = client.get(f"{url}/moodle").text
    types = re.findall(r'<question type="(\w+)">', moodle)
    assert types == ["category", "description", "multichoice", "multichoice", "multichoice"]
    assert "Questions 1–3 refer to the following scenario." in moodle

    gift = client.get(f"{url}/gift").text
    blocks = gift.split("\n\n")
    assert blocks[2].startswith("::S01:: Questions 1–3 refer to the following scenario.")
    assert "{" not in blocks[2] and blocks[3].startswith("::Q01::")

    sheets = xlsx_cells(client.get(f"{url}/kahoot").content)
    kahoot, left = sheets["Kahoot"], sheets["Left out"]
    assert kahoot["B8"] == "Question - max 120 characters" and "A9" not in kahoot
    assert any("Scenario sets are left out" in str(value) for value in kahoot.values())
    assert sum("scenario set" in str(value) for value in left.values()) == 3


def test_standalone_sets_export_and_group_as_before(store):
    assert not set(SCENARIO_COLUMNS) & set(CSV_COLUMNS)
    job = store.create_job("lesson", {"lesson_id": "x", "n_items": 1})
    view = load_job_view(store, job)
    assert view.scenarios == [] and view.groups([]) == []
    assert numbers_phrase([4]) == "Question 4" and numbers_phrase([1, 2, 3]) == "Questions 1–3"
    assert numbers_phrase([1, 3, 4]) == "Questions 1, 3 and 4"


def test_practice_shows_the_scenario_above_its_questions(client, store, scenario_job):
    token = client.qgen.accounts.create_share(client.qgen.accounts.users()[0].id, scenario_job)
    client.cookies.clear()
    practice = client.get(f"/api/practice/{token}").json()
    [scenario] = practice["scenarios"]
    assert scenario["title"] == SCENARIO["title"] and scenario["number"] == 1
    assert len(practice["questions"]) == 3
    assert {question["scenario_id"] for question in practice["questions"]} == {scenario["id"]}
    assert practice["preview"] is False
