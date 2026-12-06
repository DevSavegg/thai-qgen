"""
Keep anyway and Reroll until it passes through the JSON API (qgen_api.routes.items,
qgen_api.routes.jobs, qgen_api.worker), with the fake models of fixtures/app.py (no model runs).
"""

import asyncio
import json
import re

from fixtures.app import KeyVerifier, item_for, problem, run, set_view, start_job

from qgen_api.events import job_events
from qgen_api.worker import CANCELLED, REROLL_MAX_TRIES
from qgen.checks import ANSWERABLE
from qgen.library import KEPT
from qgen.llm import LLMResult


class WrongVerifier(KeyVerifier):
    """Always picks an option that is not the key, so every question fails the answerable
    check."""

    def chat(self, messages, *, schema=None, temperature=0.0, max_tokens=None, seed=None):
        """
        @param messages the verifier prompt
        @param schema the reply schema
        @return a reply naming a wrong option
        """
        self.calls += 1
        content = messages[-1]["content"]
        options = dict(re.findall(r"^([ABCD])\. (.+)$", content, re.MULTILINE))
        found = re.search(r"statement '(.+)'\?", content)
        key = item_for(found.group(1), "remember", "easy")["correct_answer"] if found else None
        wrong = next(label for label, text in options.items() if text != key)
        if "confidence" in schema["properties"]:
            reply = {"reasoning": "a guess", "best_option": wrong, "confidence": "high"}
        else:
            reply = {"reasoning": "checked", "supported": {k: k == wrong for k in "ABCD"},
                     "best_option": wrong}
        return LLMResult(json.dumps(reply), self.model, 80, 20, 0.5, {"total_s": 0.4})


def fail(store, item_id):
    """
    @param store the library
    @param item_id an item to make fail the answerable check (as a stored verdict)
    """
    stored = store.get_item(item_id)
    checks = [c for c in stored.checks if c["name"] != ANSWERABLE]
    checks.append({"name": ANSWERABLE, "passed": False, "severity": "reject",
                   "detail": "the second model chose B", "score": None})
    store.edit_item(item_id, stored.item, checks=checks, passed=False)


def regenerations(store, item_id):
    """
    @return how many regenerate history rows the item has
    """
    return sum(entry.kind == "regenerate" for entry in store.item_history(item_id=item_id))


def card(client, job_id, item_id):
    """@return the item with that id in the set's view (live or deleted)"""
    view = set_view(client, job_id)
    return next(item for item in [*view["items"], *view["deleted"]] if item["item_id"] == item_id)


def test_keep_anyway_passes_a_failing_question_until_undone_or_rewritten(client, done_job, store):
    first, second = store.items(done_job)[:2]
    fail(store, first.id)
    assert card(client, done_job, first.id)["actions"]["keep"] is True
    assert card(client, done_job, second.id)["actions"]["keep"] is False  # it passes
    problem(client.put(f"/api/items/{second.id}/keep"), 409, "conflict")

    reply = client.put(f"/api/items/{first.id}/keep")
    assert reply.status_code == 200, reply.text
    assert reply.json()["item"]["kept"] is True and reply.json()["item"]["passed"] is True
    kept = store.get_item(first.id)
    assert kept.passed
    [note] = [c for c in kept.checks if c["name"] == KEPT]
    assert note == {"name": KEPT, "passed": True, "severity": "warn", "score": None,
                    "detail": f"Kept by the teacher; it had failed: {ANSWERABLE}"}
    assert any(c["name"] == ANSWERABLE and not c["passed"] for c in kept.checks)  # still there
    problem(client.put(f"/api/items/{first.id}/keep"), 409, "conflict")  # already kept
    shown = card(client, done_job, first.id)
    assert shown["kept"] and shown["actions"]["unkeep"] and shown["verdict"] == "passed"
    exported = client.get(f"/api/jobs/{done_job}/exports/json", params={"show": "passed"}).json()
    assert first.id in [item["item_id"] for item in exported["items"]]

    assert client.delete(f"/api/items/{first.id}/keep").status_code == 200
    back = store.get_item(first.id)
    assert not back.passed and all(c["name"] != KEPT for c in back.checks)
    problem(client.delete(f"/api/items/{first.id}/keep"), 409, "conflict")

    # kept again, then a new version: its own checks replace the kept mark
    assert client.put(f"/api/items/{first.id}/keep").status_code == 200
    client.post(f"/api/items/{first.id}/regenerations")
    run(client)
    assert all(c["name"] != KEPT for c in store.get_item(first.id).checks)

    client.delete(f"/api/items/{second.id}")
    fail(store, second.id)
    problem(client.put(f"/api/items/{second.id}/keep"), 409, "conflict")  # deleted


def test_reroll_runs_each_question_up_to_the_cap(client, done_job, store, fakes):
    items = store.items(done_job)
    for stored in items[:2]:
        fail(store, stored.id)
    view = set_view(client, done_job)
    assert view["can_reroll"] is True and view["reroll"] is None
    assert [item["actions"]["reroll"] for item in view["items"]].count(True) == 2
    assert client.get("/api/meta").json()["reroll_max_tries"] == REROLL_MAX_TRIES

    fakes.verifier = WrongVerifier()
    reply = client.post(f"/api/jobs/{done_job}/reroll")
    assert reply.status_code == 202, reply.text
    state = reply.json()["reroll"]
    assert state["running"] and state["targets"] == 2 and state["try"] == 1
    assert state["cap"] == REROLL_MAX_TRIES and state["failing"] == 2
    assert client.get(f"/api/jobs/{done_job}").json()["reroll"]["running"]
    assert client.get(f"/api/jobs/{done_job}/reroll").json()["reroll"]["running"]
    view = set_view(client, done_job)
    assert view["can_reroll"] is False and view["reroll"]["running"]  # hidden while it runs
    rerolling = card(client, done_job, items[0].id)["task"]
    assert rerolling["kind"] == "regenerate" and rerolling["reroll"] is True

    run(client)
    state = client.get(f"/api/jobs/{done_job}").json()["reroll"]
    assert not state["running"] and state["failing"] == 2 and state["try"] == REROLL_MAX_TRIES
    for stored in items[:2]:
        assert regenerations(store, stored.id) == REROLL_MAX_TRIES
        assert not store.get_item(stored.id).passed
    assert all(regenerations(store, stored.id) == 0 for stored in items[2:])


def test_reroll_ends_when_the_question_passes(client, done_job, store, fakes):
    stored = store.items(done_job)[0]
    fail(store, stored.id)
    fakes.verifier = WrongVerifier()
    client.post(f"/api/jobs/{done_job}/reroll", json={"items": [stored.id]})
    worker = client.qgen.worker
    assert worker._step() and worker._step()  # two tries that still fail
    fakes.verifier = KeyVerifier()
    run(client)
    state = client.get(f"/api/jobs/{done_job}").json()["reroll"]
    assert not state["running"] and state["passed"] == 1 and state["failing"] == 0
    tries = regenerations(store, stored.id)
    assert 3 <= tries < REROLL_MAX_TRIES and store.get_item(stored.id).passed
    assert state["items"] == {str(stored.id): tries}


def test_stop_cancels_the_waiting_tries(client, done_job, store, fakes):
    first, second = store.items(done_job)[:2]
    fail(store, first.id)
    fail(store, second.id)
    fakes.verifier = WrongVerifier()
    assert client.post(f"/api/jobs/{done_job}/reroll").status_code == 202
    assert client.qgen.worker._step()  # the first question's try ran and queued the next
    waiting = [t for t in client.get(f"/api/jobs/{done_job}").json()["tasks"] if t["reroll"]]
    assert len(waiting) == 2
    state = client.delete(f"/api/jobs/{done_job}/reroll").json()["reroll"]
    assert state["stopped"] and not state["running"]
    assert all(client.get(f"/api/tasks/{t['id']}").json()["status"] == CANCELLED
               for t in waiting)
    assert run(client) == 0
    assert regenerations(store, first.id) == 1 and regenerations(store, second.id) == 0
    assert set_view(client, done_job)["reroll"]["running"] is False


def test_reroll_leaves_deleted_kept_and_edited_questions_alone(client, done_job, store, fakes):
    plain, kept, edited, deleted = store.items(done_job)
    for stored in (plain, kept, edited, deleted):
        fail(store, stored.id)
    client.put(f"/api/items/{kept.id}/keep")
    client.delete(f"/api/items/{deleted.id}")
    client.patch(f"/api/items/{edited.id}", json={"rationale": "My own reason."})
    run(client)  # its re-check
    fail(store, edited.id)
    assert store.get_item(edited.id).edited
    assert card(client, done_job, edited.id)["actions"]["reroll"] is False  # not on an edit
    for picked in (kept, edited, deleted):
        reply = client.post(f"/api/jobs/{done_job}/reroll", json={"items": [picked.id]})
        assert "left as they are" in problem(reply, 409, "conflict")["detail"]
    problem(client.post(f"/api/jobs/{done_job}/reroll", json={"items": "x"}), 400,
            "invalid_request")
    problem(client.post("/api/jobs/9999/reroll"), 404, "not_found")

    fakes.verifier = WrongVerifier()
    state = client.post(f"/api/jobs/{done_job}/reroll").json()["reroll"]
    assert state["targets"] == 1 and list(state["items"]) == [str(plain.id)]
    # an edit while a try waits: the try is not needed any more, and the edit stays
    client.qgen.worker._step()
    client.patch(f"/api/items/{plain.id}", json={"rationale": "Mine now."})
    run(client)
    assert store.get_item(plain.id).item.rationale == "Mine now."
    assert regenerations(store, plain.id) == 1
    assert not client.get(f"/api/jobs/{done_job}").json()["reroll"]["running"]


def test_a_queued_job_runs_before_the_next_reroll_try(client, done_job, store, fakes):
    stored = store.items(done_job)[0]
    fail(store, stored.id)
    fakes.verifier = WrongVerifier()
    client.post(f"/api/jobs/{done_job}/reroll", json={"items": [stored.id]})
    new_job = start_job(client)
    client.qgen.worker._step()
    assert store.get_job(new_job).status == "done"
    assert regenerations(store, stored.id) == 0
    client.delete(f"/api/jobs/{done_job}/reroll")


def test_the_event_stream_stays_open_while_a_reroll_runs():
    states = iter([{"status": "done", "reroll": {"running": True, "try": 1}},
                   {"status": "done", "reroll": {"running": True, "try": 2}},
                   {"status": "done", "reroll": {"running": False, "try": 2}}])

    async def never():
        return False

    async def collect():
        stream = job_events(lambda: next(states), never, tick=0, heartbeat=99, max_seconds=99)
        return [part async for part in stream]

    parts = asyncio.run(collect())
    assert sum(part.startswith("data:") for part in parts) == 3
