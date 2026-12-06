"""
Shared set-up for the backend tests.

- Every test: the health check's model server probe is faked (qgen_api.health.inference_status
  answers OFFLINE), so no test reaches a model server.
- The web server's tests: `no_real_servers` (two chunks per lesson, and building a real model
  client fails the test), `fakes` (the fake clients, fixtures.app.Fakes), `store` (a temp
  library), `index` (an in-memory vector index), `client` (a TestClient signed in as the owner,
  with the worker run by hand) and two finished sets, `done_job` and `mixed_job`.
- The contract test: every response to an /api path that a TestClient receives in the session is
  recorded (`api_responses`), and the tests in test_contract.py run last, so they check the
  answers of the whole suite against docs/api/openapi.yaml.

The fakes themselves are in fixtures/app.py, which test modules import.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from fixtures.app import (
    OFFLINE,
    PLANTS,
    Fakes,
    TypedGenerator,
    TypedVerifier,
    lesson_json,
    refuse_real_servers,
    run,
    start_job,
    upload,
)
from fixtures.recording import API_RESPONSES, Recorded
from signin import sign_in_owner

import qgen_api.health as health
from qgen.library import Library
from qgen.retrieve import VectorIndex
from qgen_api.server import create_app

CONTRACT_MODULE = "test_contract.py"
"""The module whose tests run after every other one."""


def pytest_collection_modifyitems(session, config, items):
    """
    Moves the contract tests to the end, so they see the answers of every other test.

    @param session the session
    @param config the configuration
    @param items the collected tests, reordered in place
    """
    contract = [item for item in items if item.path.name == CONTRACT_MODULE]
    if contract:
        items[:] = [item for item in items if item.path.name != CONTRACT_MODULE] + contract


@pytest.fixture(autouse=True, scope="session")
def record_api_responses():
    """Records every /api response a TestClient receives (API_RESPONSES)."""
    original = TestClient.request

    def request(self, method, url, *args, **kwargs):
        response = original(self, method, url, *args, **kwargs)
        path = response.request.url.path
        if path.startswith("/api/"):
            API_RESPONSES.append(Recorded(
                method=response.request.method, path=path, status=response.status_code,
                media_type=response.headers.get("content-type", "").split(";")[0].strip(),
                headers={k.lower(): v for k, v in response.headers.items()},
                body=response.content))
        return response

    TestClient.request = request
    yield
    TestClient.request = original


@pytest.fixture
def api_responses() -> list[Recorded]:
    """@return the /api answers recorded so far in this session"""
    return API_RESPONSES


@pytest.fixture(autouse=True)
def fake_inference(monkeypatch):
    """The health check reports an unreachable local model server without asking one."""
    calls: list[Any] = []

    def status(timeout_s: float = health.PROBE_TIMEOUT_S) -> dict[str, Any]:
        calls.append(timeout_s)
        return dict(OFFLINE)

    monkeypatch.setattr(health, "inference_status", status)
    return calls


@pytest.fixture
def no_real_servers(monkeypatch):
    """Two chunks per lesson, and building a real model client fails the test."""
    refuse_real_servers(monkeypatch)


@pytest.fixture
def fakes():
    return Fakes()


@pytest.fixture
def store(tmp_path):
    with Library(tmp_path / "library.sqlite") as library:
        yield library


@pytest.fixture
def index():
    vectors = VectorIndex(":memory:")
    yield vectors
    vectors.close()


@pytest.fixture
def client(no_real_servers, store, index, fakes, tmp_path):
    """A client signed in as the owner, whose space is the store; no built web app."""
    app = create_app(store, index=index, clients=fakes, start_worker=False,
                     dist=tmp_path / "no-dist")
    with TestClient(app) as test_client:
        test_client.qgen = app.state.qgen
        sign_in_owner(test_client)
        yield test_client


@pytest.fixture
def done_job(client):
    """A finished 4-item whole-lesson job on "plants" with the default preset (verifier on)."""
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    job_id = start_job(client)
    run(client)
    return job_id


@pytest.fixture
def mixed_job(client, store, fakes):
    """A finished 6-item Mixed set on "plants" (5 options, forms on)."""
    fakes.generator = TypedGenerator()
    fakes.verifier = TypedVerifier()
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    job_id = start_job(client, n_items=6, preset="typhoon-full", verifier=True, qtype="mixed",
                       mix_single=40, mix_multi=30, mix_true_false=30, n_options=5, forms=True)
    run(client)
    return job_id
