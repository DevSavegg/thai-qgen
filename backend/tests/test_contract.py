"""
The contract test: the API as served is the one docs/api/openapi.yaml describes.

- The app serves exactly the documented operations (method and path), no more and no fewer.
- Two walk-throughs call every documented operation at least once with fake models: a standard set
  (accounts, admin, lessons, jobs, items, exports, sharing, tasks) and a scenario set (the
  scenario routes). They make the module pass when it runs alone.
- Every /api answer any test received in the session (fixtures.recording, filled by conftest.py;
  this module runs last) is checked against the document: a 2xx is a documented status whose body
  matches its schema (a Server-Sent Event's data matches the schema of its event), and every
  4xx or 5xx is an application/problem+json Problem whose code is one of the documented codes.
- Every operation got at least one successful answer that matched.
- Every request schema refuses unknown fields, and so does its model (qgen_api.schemas).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from fixtures.app import SOIL, lesson_json, refuse_real_servers, run, upload
from fixtures.recording import Recorded
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012
from signin import OWNER, PASSWORD, accounts_of, sign_in_owner
from test_api_scenarios import Fakes as ScenarioFakes
from test_api_scenarios import upload_lesson
from test_keep_reroll import fail

from qgen.library import Library
from qgen.retrieve import VectorIndex
from qgen_api import schemas
from qgen_api.server import create_app

SPEC_FILE = Path(__file__).resolve().parents[2] / "docs" / "api" / "openapi.yaml"
"""The API's contract."""

SPEC: dict[str, Any] = yaml.safe_load(SPEC_FILE.read_text(encoding="utf-8"))
"""The contract, parsed."""

SPEC_URI = "urn:thai-qgen:openapi"
"""The id the whole document has in the schema registry (its #/... references resolve in it)."""

REGISTRY = Registry().with_resource(
    SPEC_URI, Resource.from_contents(SPEC, default_specification=DRAFT202012))
"""Resolves every $ref of the document."""

METHODS = ("get", "post", "put", "patch", "delete")
"""The HTTP methods an operation of the document can have."""

PROBLEM = "application/problem+json"
"""The media type of every error answer."""

PROBLEM_CODES = frozenset(SPEC["components"]["schemas"]["Problem"]["properties"]["code"]["enum"])
"""The documented problem codes."""

BINARY_MEDIA = frozenset({
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
})
"""Export media types whose body is a file, not text (checked for their status and type only)."""

UNDOCUMENTED_ROUTES = frozenset({("GET", "/api/openapi.json")})
"""API routes the app serves that are not operations of the document (the document itself)."""

NEW_PASSWORD = "another long passphrase"
"""A password that passes the rules, different from signin.PASSWORD."""


def documented_operations() -> set[tuple[str, str]]:
    """
    @return every (METHOD, path template) the document describes
    """
    return {(method.upper(), path) for path, item in SPEC["paths"].items()
            for method in item if method in METHODS}


def served_operations(app) -> set[tuple[str, str]]:
    """
    @param app the FastAPI app
    @return every (METHOD, path) of its API routes (paths under /api)
    """
    return {(method, route.path) for route in app.routes if isinstance(route, APIRoute)
            and route.path.startswith("/api/") for method in route.methods - {"HEAD"}}


def path_pattern(template: str) -> re.Pattern[str]:
    """
    @param template a path template, e.g. /api/jobs/{job_id}
    @return a pattern that matches its concrete paths
    """
    parts = re.split(r"(\{[^}]+\})", template)
    return re.compile("^" + "".join("[^/]+" if part.startswith("{") else re.escape(part)
                                    for part in parts) + "$")


TEMPLATES = sorted(SPEC["paths"], key=lambda template: (template.count("{"), template))
"""The document's paths, literal ones first (/api/lessons/samples before /api/lessons/{id})."""

PATTERNS = [(template, path_pattern(template)) for template in TEMPLATES]
"""Each path template with its pattern, in TEMPLATES order."""


def operation_of(method: str, path: str) -> tuple[str, dict[str, Any]] | None:
    """
    @param method a request's method
    @param path its concrete path
    @return (path template, operation) of the documented operation it called, or None
    """
    for template, pattern in PATTERNS:
        if pattern.match(path) and method.lower() in SPEC["paths"][template]:
            return template, SPEC["paths"][template][method.lower()]
    return None


def pointer(*parts: str) -> str:
    """
    @param parts the keys from the document's root
    @return a JSON pointer to them within SPEC_URI
    """
    escaped = (str(part).replace("~", "~0").replace("/", "~1") for part in parts)
    return f"{SPEC_URI}#/" + "/".join(escaped)


def validator(ref: str) -> Draft202012Validator:
    """
    @param ref a pointer to a schema of the document (pointer())
    @return a validator for it
    """
    return Draft202012Validator({"$ref": ref}, registry=REGISTRY)


def response_spec(operation: dict[str, Any], status: int) -> tuple[dict[str, Any], str] | None:
    """
    @param operation a documented operation
    @param status an answer's status
    @return (response object, the pointer prefix of its content) for that status, the $ref of a
            shared response followed, or None if the status is not documented
    """
    found = operation["responses"].get(str(status))
    if found is None:
        return None
    if "$ref" in found:
        name = found["$ref"].rsplit("/", 1)[1]
        return SPEC["components"]["responses"][name], f"components/responses/{name}"
    return found, ""


def json_errors(ref: str, body: Any) -> list[str]:
    """
    @param ref a pointer to a schema
    @param body a decoded JSON body
    @return what in the body breaks the schema (empty if nothing)
    """
    return [f"{'/'.join(map(str, error.absolute_path)) or '(body)'}: {error.message}"
            for error in validator(ref).iter_errors(body)]


def sse_errors(operation: dict[str, Any], text: str) -> list[str]:
    """
    @param operation an operation with x-sse-events
    @param text the event stream
    @return what in its events breaks the schema of each event's name
    """
    events = operation["x-sse-events"]
    errors = []
    for block in text.split("\n\n"):
        lines = block.splitlines()
        data = [line[5:].strip() for line in lines if line.startswith("data:")]
        if not data:
            continue  # a comment (heartbeat) or the retry line
        names = [line[6:].strip() for line in lines if line.startswith("event:")]
        name = names[0] if names else "message"
        if name not in events:
            errors.append(f"undocumented event {name!r}")
            continue
        schema = Draft202012Validator(events[name], registry=REGISTRY)
        if "$ref" in events[name]:
            schema = validator(SPEC_URI + events[name]["$ref"])
        errors += [f"event {name}: {error.message}"
                   for error in schema.iter_errors(json.loads("\n".join(data)))]
    return errors


def problem_errors(recorded: Recorded) -> list[str]:
    """
    @param recorded an error answer
    @return what about it is not a documented Problem
    """
    if recorded.media_type != PROBLEM:
        return [f"an error answered as {recorded.media_type or 'no type'}, not {PROBLEM}"]
    body = json.loads(recorded.body)
    errors = json_errors(pointer("components", "schemas", "Problem"), body)
    if body.get("status") != recorded.status:
        errors.append(f"the body's status {body.get('status')} is not {recorded.status}")
    code = body.get("code")
    expected = f"urn:thai-qgen:problem:{str(code).replace('_', '-')}"
    if code in PROBLEM_CODES and body.get("type") != expected:
        errors.append(f"type {body.get('type')!r} does not name code {code!r}")
    return errors


def answer_errors(recorded: Recorded) -> list[str]:
    """
    @param recorded one recorded /api answer
    @return how it breaks the document (empty if it does not)
    """
    if recorded.status >= 400:
        return problem_errors(recorded)
    if (recorded.method, recorded.path) in UNDOCUMENTED_ROUTES:
        return []
    found = operation_of(recorded.method, recorded.path)
    if found is None:
        return ["a success from an undocumented operation"]
    template, operation = found
    spec = response_spec(operation, recorded.status)
    if spec is None:
        return [f"status {recorded.status} is not documented"]
    response, base = spec
    content = response.get("content")
    if not content:
        return [] if not recorded.body else ["a body where none is documented"]
    if recorded.media_type not in content:
        return [f"media type {recorded.media_type!r} is not one of {sorted(content)}"]
    if recorded.media_type in BINARY_MEDIA:
        return []
    if "x-sse-events" in operation:
        return sse_errors(operation, recorded.body.decode("utf-8"))
    if recorded.media_type.endswith("json"):
        parts = base.split("/") if base else ["paths", template, recorded.method.lower(),
                                              "responses", str(recorded.status)]
        ref = pointer(*parts, "content", recorded.media_type, "schema")
        return json_errors(ref, json.loads(recorded.body))
    return []


def recorded_label(recorded: Recorded) -> str:
    """
    @param recorded an answer
    @return a short label for it in a failure message
    """
    return f"{recorded.method} {recorded.path} -> {recorded.status}"


# --- walk-throughs ----------------------------------------------------------------------------


def code_in(link: str) -> str:
    """
    @param link an invite or reset link
    @return its code query parameter
    """
    return parse_qs(urlsplit(link).query)["code"][0]


def ok(response, status: int = 200):
    """
    @param response an API response
    @param status the status it should have
    @return the response
    """
    assert response.status_code == status, f"{response.request.method} " \
                                           f"{response.request.url.path}: {response.text}"
    return response


def test_a_walk_through_calls_every_standard_operation(client, done_job, store, fakes, tmp_path):
    # accounts and sessions
    ok(client.get("/api/health"))
    ok(client.get("/api/auth/session"))
    ok(client.delete("/api/auth/session"), 204)
    ok(client.post("/api/auth/session", json={"username": OWNER, "password": PASSWORD}), 201)
    ok(client.get("/api/account"))
    ok(client.get("/api/meta"))
    ok(client.get("/api/how-it-works"))

    with TestClient(create_app(clients=fakes, start_worker=False,
                               dist=tmp_path / "no-dist")) as fresh:
        code = accounts_of(fresh).setup_code()
        ok(fresh.get("/api/auth/setup", params={"code": code}))
        ok(fresh.post("/api/auth/setup", json={"code": code, "username": "head",
                                               "password": PASSWORD, "confirm": PASSWORD}), 201)

    # admin: an invite, a tester who signs up, changes, resets and unlocks
    invite = ok(client.post("/api/admin/invites", json={"note": "class", "days": 7}), 201).json()
    visitor = TestClient(client.app)
    ok(visitor.get("/api/auth/signup", params={"code": code_in(invite["link"])}))
    ok(visitor.post("/api/auth/signup", json={"code": code_in(invite["link"]), "username": "reader",
                                              "password": PASSWORD, "confirm": PASSWORD}), 201)
    ok(visitor.put("/api/account/password", json={"current": PASSWORD, "password": NEW_PASSWORD,
                                                  "confirm": NEW_PASSWORD}), 204)
    users = ok(client.get("/api/admin/users")).json()["items"]
    tester = next(entry["user"]["id"] for entry in users if entry["user"]["username"] == "reader")
    ok(client.patch(f"/api/admin/users/{tester}", json={"disabled": True}))
    ok(client.patch(f"/api/admin/users/{tester}", json={"disabled": False}))
    reset = ok(client.post(f"/api/admin/users/{tester}/password-resets"), 201).json()
    ok(client.get("/api/admin/password-resets"))
    stranger = TestClient(client.app)
    ok(stranger.get("/api/auth/reset", params={"code": code_in(reset["link"])}))
    ok(stranger.post("/api/auth/reset", json={"code": code_in(reset["link"]),
                                              "password": PASSWORD, "confirm": PASSWORD}))
    ok(client.delete(f"/api/admin/users/{tester}/lock"))
    spare = ok(client.post("/api/admin/invites", json={}), 201).json()
    ok(client.get("/api/admin/invites"))
    ok(client.delete(f"/api/admin/invites/{spare['id']}"))
    ok(client.get("/api/admin/limits"))

    # lessons
    ok(client.get("/api/lessons"))
    upload(client, ("soil.json", lesson_json("soil", SOIL)))
    run(client)
    ok(client.get("/api/lessons/soil"))
    ok(client.delete("/api/lessons/soil"), 204)
    samples = client.post("/api/lessons/samples", json={"lang": "th"})
    assert samples.status_code in (200, 201), samples.text

    # a finished set and everything read from it
    ok(client.get("/api/jobs", params={"limit": 5}))
    ok(client.get(f"/api/jobs/{done_job}"))
    ok(client.get(f"/api/jobs/{done_job}/events"))
    ok(client.get(f"/api/jobs/{done_job}/view", params={"show": "all"}))
    ok(client.get(f"/api/jobs/{done_job}/items", params={"include_deleted": True}))
    ok(client.get(f"/api/jobs/{done_job}/result"))
    ok(client.get(f"/api/jobs/{done_job}/inspector"))
    for fmt in SPEC["components"]["parameters"]["ExportFormat"]["schema"]["enum"]:
        ok(client.get(f"/api/jobs/{done_job}/exports/{fmt}"))

    # sharing and practice
    share = ok(client.put(f"/api/jobs/{done_job}/share")).json()
    ok(client.get(f"/api/jobs/{done_job}/share"))
    ok(client.get(f"/api/jobs/{done_job}/practice"))
    ok(TestClient(client.app).get(f"/api/practice/{share['token']}"))
    ok(client.delete(f"/api/jobs/{done_job}/share"))

    # each question's actions
    first, kept, deleted, rerolled = store.items(done_job)
    ok(client.get(f"/api/items/{first.id}"))
    ok(client.patch(f"/api/items/{first.id}", json={"rationale": "A reason of my own."}))
    run(client)
    ok(client.post(f"/api/items/{first.id}/revert"))
    run(client)
    fail(store, kept.id)
    ok(client.put(f"/api/items/{kept.id}/keep"))
    ok(client.delete(f"/api/items/{kept.id}/keep"))
    ok(client.delete(f"/api/items/{deleted.id}"))
    ok(client.post(f"/api/items/{deleted.id}/restore"))
    fail(store, rerolled.id)
    ok(client.post(f"/api/jobs/{done_job}/reroll", json={"items": [rerolled.id]}), 202)
    ok(client.get(f"/api/jobs/{done_job}/reroll"))
    ok(client.delete(f"/api/jobs/{done_job}/reroll"))
    ok(client.post(f"/api/items/{first.id}/regenerations"), 202)
    tasks = ok(client.get("/api/tasks", params={"job_id": done_job})).json()["items"]
    ok(client.get(f"/api/tasks/{tasks[0]['id']}"))
    run(client)

    # a few refusals (each must be a documented Problem)
    assert client.get("/api/jobs/999999").status_code == 404
    assert client.post("/api/jobs", json={"mode": "lesson", "nope": 1}).status_code == 400
    assert client.post("/api/jobs", content=b"mode=lesson",
                       headers={"content-type": "text/plain"}).status_code == 415
    assert TestClient(client.app).get("/api/lessons").status_code == 401
    assert client.get("/api/no-such-path").status_code == 404

    # a new set through the composer
    ok(client.post("/api/jobs", json={"mode": "lesson", "lesson_id": "plants", "n_items": 4}), 201)
    run(client)


@pytest.fixture
def scenario_client(monkeypatch, tmp_path):
    """A client signed in as the owner of an app whose fake models write scenario sets."""
    refuse_real_servers(monkeypatch)
    vectors = VectorIndex(":memory:")
    with Library(tmp_path / "library.sqlite") as library:
        app = create_app(library, index=vectors, clients=ScenarioFakes(), start_worker=False,
                         dist=tmp_path / "no-dist")
        with TestClient(app) as test_client:
            test_client.qgen = app.state.qgen
            sign_in_owner(test_client)
            yield test_client
    vectors.close()


def test_a_walk_through_calls_every_scenario_operation(scenario_client):
    client = scenario_client
    upload_lesson(client)
    made = ok(client.post("/api/jobs", json={
        "mode": "lesson", "lesson_id": "plants", "question_style": "scenario", "n_scenarios": 1,
        "per_scenario": 3, "scenario_source": "new"}), 201)
    job_id = made.json()["job_id"]
    run(client)
    [scenario] = ok(client.get(f"/api/jobs/{job_id}/view")).json()["scenarios"]
    ok(client.get(f"/api/scenarios/{scenario['id']}"))
    ok(client.patch(f"/api/scenarios/{scenario['id']}",
                    json={"title": scenario["title"], "text": scenario["text"] + " More."}))
    run(client)
    ok(client.post(f"/api/scenarios/{scenario['id']}/regenerations"), 202)
    run(client)
    for fmt in ("json", "csv"):
        ok(client.get(f"/api/jobs/{job_id}/exports/{fmt}"))


# --- the checks -------------------------------------------------------------------------------


def test_the_app_serves_exactly_the_documented_operations(tmp_path):
    app = create_app(start_worker=False, dist=tmp_path / "no-dist")
    with TestClient(app):  # the lifespan removes the temp library at the end
        served = served_operations(app) - UNDOCUMENTED_ROUTES
    documented = documented_operations()
    assert served - documented == set(), "served but not documented"
    assert documented - served == set(), "documented but not served"
    assert len(documented) == 58


def test_every_recorded_answer_matches_the_document(api_responses):
    assert api_responses, "no /api answer was recorded"
    broken = {}
    for recorded in api_responses:
        errors = answer_errors(recorded)
        if errors:
            broken.setdefault(recorded_label(recorded), errors[:3])
    assert broken == {}, json.dumps(dict(list(broken.items())[:20]), indent=1)


def test_every_error_is_a_problem_with_a_documented_code(api_responses):
    errors = [recorded for recorded in api_responses if recorded.status >= 400]
    assert errors, "no error answer was recorded"
    codes = {json.loads(recorded.body).get("code") for recorded in errors
             if recorded.media_type == PROBLEM}
    assert codes <= PROBLEM_CODES
    assert all(recorded.media_type == PROBLEM for recorded in errors), \
        sorted({recorded_label(recorded) for recorded in errors if recorded.media_type != PROBLEM})


def test_every_operation_answered_successfully_as_documented(api_responses):
    answered = set()
    for recorded in api_responses:
        found = operation_of(recorded.method, recorded.path)
        if found and recorded.status < 400 and not answer_errors(recorded):
            answered.add((recorded.method, found[0]))
    assert documented_operations() - answered == set()


def test_request_schemas_and_models_refuse_unknown_fields():
    documented = SPEC["components"]["schemas"]
    used = set()
    for path, item in SPEC["paths"].items():
        for method, operation in item.items():
            body = operation.get("requestBody") if method in METHODS else None
            schema = (body or {}).get("content", {}).get("application/json", {}).get("schema")
            if schema:
                assert "$ref" in schema, f"{method.upper()} {path}: an inline request schema"
                used.add(schema["$ref"].rsplit("/", 1)[1])
    assert used == set(schemas.REQUEST_MODELS)
    for name in used:
        assert documented[name].get("additionalProperties") is False, name
        assert schemas.REQUEST_MODELS[name].model_config.get("extra") == "forbid", name
