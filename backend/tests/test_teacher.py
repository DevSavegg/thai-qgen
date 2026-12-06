"""
The teacher features through the JSON API: live progress over Server-Sent Events
(qgen_api.events), the question bank that keeps a new set from repeating earlier ones, practice
links and their share actions, and the Wayground (Quizizz) export. Offline: the fixtures come
from conftest.py and fixtures/app.py (fake model clients, a temp library, an in-memory vector
index).
"""

import asyncio
import json

from fixtures.app import PLANTS, lesson_json, problem, run, start_job, upload, xlsx_cells

import qgen_api.events as events
from qgen_api.events import job_events, sse_event
from qgen_api.practice import PRACTICE_WINDOW_S, RateLimit
from qgen_api.quizexports import WAYGROUND_HEADINGS, wayground_problem
from qgen.checks import check_duplicates
from qgen.rag import earlier_questions
from qgen.schema import MCQItem

PRACTICE_KEYS = {"name", "lang", "preview", "job_id", "questions", "scenarios"}
"""Everything a practice link's answer holds: the set's name and its questions, nothing else."""


def events_of(text):
    """
    @param text a Server-Sent Events body
    @return its events as (name, data) pairs; comments and the retry line are left out
    """
    out = []
    for block in text.split("\n\n"):
        lines = [line for line in block.split("\n") if line and not line.startswith(":")]
        if not lines or lines[0].startswith("retry:"):
            continue
        name = next((line[7:] for line in lines if line.startswith("event: ")), "message")
        data = "".join(line[6:] for line in lines if line.startswith("data: "))
        out.append((name, json.loads(data)))
    return out


# --- live progress ----------------------------------------------------------------------------


def test_events_of_a_finished_set_send_its_state_once_and_end(client, done_job):
    response = client.get(f"/api/jobs/{done_job}/events")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"  # a proxy passes each event on
    assert response.text.startswith("retry: ")
    sent = events_of(response.text)
    assert [name for name, _ in sent] == ["message"]
    assert sent[0][1]["status"] == "done"
    assert sent[0][1] == client.get(f"/api/jobs/{done_job}").json()


def test_events_of_a_queued_set_end_after_the_streams_longest_life(client, monkeypatch):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    job_id = start_job(client)
    monkeypatch.setattr(events, "STREAM_MAX_S", 0.0)
    sent = events_of(client.get(f"/api/jobs/{job_id}/events").text)
    assert [data["status"] for _, data in sent] == ["queued"]


def test_events_need_a_session_and_a_set_in_this_space(client, done_job):
    problem(client.get("/api/jobs/999/events"), 404, "not_found")
    client.cookies.clear()
    problem(client.get(f"/api/jobs/{done_job}/events"), 401, "not_signed_in")


def collect(stream):
    """
    @param stream an async iterator of text
    @return everything it yields, as a list
    """
    async def run_all():
        return [part async for part in stream]
    return asyncio.run(run_all())


def test_job_events_send_changes_only_with_heartbeats_and_stop_when_finished():
    states = iter([{"status": "running", "progress": 0.1}, {"status": "running", "progress": 0.1},
                   {"status": "running", "progress": 0.5}, {"status": "done", "progress": 1.0}])
    ticks = iter(range(100))

    async def connected():
        return False

    parts = collect(job_events(lambda: next(states), connected, tick=0, heartbeat=1,
                               clock=lambda: next(ticks)))
    data = [p for p in parts if p.startswith("data: ")]
    assert [json.loads(p[6:])["progress"] for p in data] == [0.1, 0.5, 1.0]
    assert any(p.startswith(":") for p in parts)  # a heartbeat while nothing changed


def test_job_events_stop_when_the_browser_leaves_or_the_set_is_gone():
    async def gone():
        return True

    parts = collect(job_events(lambda: {"status": "running"}, gone, tick=0))
    assert len([p for p in parts if p.startswith("data: ")]) == 1
    parts = collect(job_events(lambda: None, gone, tick=0))
    assert parts[-1] == sse_event({}, event="gone")


# --- the question bank ------------------------------------------------------------------------


def duplicate_checks(client, job_id):
    """
    @param client the signed-in client
    @param job_id a finished set
    @return its items' duplicate checks, in order
    """
    items = client.get(f"/api/jobs/{job_id}/items").json()["items"]
    return [next(c for c in item["checks"] if c["name"] == "duplicate") for item in items]


def test_a_second_set_from_a_lesson_rejects_the_first_sets_questions(client, done_job):
    second = start_job(client)
    run(client)
    result = client.get(f"/api/jobs/{second}/result").json()
    first_items = client.get(f"/api/jobs/{done_job}/items").json()["items"]
    assert result["request"]["avoid_items"] == len(first_items)
    checks = duplicate_checks(client, second)
    repeats = [c for c in checks if not c["passed"] and "an earlier set asked" in c["detail"]]
    assert repeats, checks  # the fake generator writes the same questions again


def test_the_bank_can_be_switched_off(client, done_job):
    second = start_job(client, avoid_repeats=False)
    run(client)
    assert "avoid_repeats" not in client.get(f"/api/jobs/{second}").json()["request"]
    assert "avoid_items" not in client.get(f"/api/jobs/{second}/result").json()["request"]
    details = [c["detail"] for c in duplicate_checks(client, second)]
    assert not any("an earlier set asked" in detail for detail in details)


def test_the_composer_has_the_bank_switch_on_by_default(client):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    assert client.get("/api/meta").json()["toggles"]["avoid_repeats"] is True
    on = start_job(client, n_items=2)  # left out: on
    assert client.get(f"/api/jobs/{on}").json()["request"]["avoid_repeats"] is True
    off = start_job(client, n_items=2, avoid_repeats=False)
    assert "avoid_repeats" not in client.get(f"/api/jobs/{off}").json()["request"]


def test_earlier_questions_count_this_lesson_before_the_job_and_skip_deleted(client, done_job):
    library = client.qgen.library
    items = library.items(done_job)
    assert len(earlier_questions(library, "plants")) == len(items)
    assert earlier_questions(library, "plants", before_job=done_job) == []
    assert earlier_questions(library, "other") == []
    library.delete_item(items[0].id)
    assert len(earlier_questions(library, "plants")) == len(items) - 1
    assert len(earlier_questions(library, "plants", limit=1)) == 1


def test_check_duplicates_names_a_bank_question_and_counts_the_rest_after_it():
    def mcq(stem):
        return MCQItem(stem=stem, options=["a", "b", "c", "d"], answer_index=0, rationale="r",
                       evidence="e", bloom="remember", difficulty="easy")

    results = check_duplicates([mcq("What is X?"), mcq("What is Y?"), mcq("What is X?"),
                                mcq("What is Y?")], None, earlier=1)
    assert not results[2].passed and "an earlier set asked" in results[2].detail
    assert not results[3].passed and "item 0's" in results[3].detail


# --- practice and its share link --------------------------------------------------------------


def share_link(client, job_id):
    """
    @param client the owner's client
    @param job_id a finished set
    @return the token of its practice link
    """
    response = client.put(f"/api/jobs/{job_id}/share")
    assert response.status_code == 200, response.text
    share = response.json()
    assert share["available"] and share["url"] == f"http://testserver/p/{share['token']}"
    assert client.get(f"/api/jobs/{job_id}/share").json() == share  # the set shows the link
    assert client.get(f"/api/jobs/{job_id}/view").json()["practice"] == share
    return share["token"]


def test_a_practice_link_opens_the_set_without_an_account(client, done_job):
    token = share_link(client, done_job)
    assert len(token) >= 22  # secrets.token_urlsafe(16) or longer
    items = client.get(f"/api/jobs/{done_job}/items").json()["items"]
    client.cookies.clear()
    response = client.get(f"/api/practice/{token}")
    assert response.status_code == 200
    assert response.headers["x-robots-tag"].startswith("noindex")
    practice = response.json()
    assert set(practice) == PRACTICE_KEYS and practice["preview"] is False
    assert practice["job_id"] is None and practice["name"] == "Plants"  # no ids of the space
    questions = practice["questions"]
    assert [q["stem"] for q in questions] == [item["stem"] for item in items]
    assert [q["answers"] for q in questions] == [item["answer_indices"] for item in items]
    assert [q["rationale"] for q in questions] == [item["rationale"] for item in items]
    assert all(q["source"] for q in questions)
    # Questions and answers only: no lesson, checks, other sets or item ids.
    text = response.text
    for absent in ("checks", "item_id", "lesson_id", "chunk", PLANTS[:200]):
        assert absent not in text, absent
    page = client.get(f"/p/{token}")  # the web app's page for the link
    assert page.status_code == 200 and page.headers["x-robots-tag"].startswith("noindex")


def test_the_link_stays_the_same_until_revoked_then_answers_404(client, done_job):
    token = share_link(client, done_job)
    assert share_link(client, done_job) == token  # making it again keeps the working one
    revoked = client.delete(f"/api/jobs/{done_job}/share")
    assert revoked.status_code == 200 and revoked.json()["token"] is None
    assert revoked.json()["url"] is None and revoked.json()["available"] is True
    gone = problem(client.get(f"/api/practice/{token}"), 404, "not_found")
    assert gone["detail"]
    assert client.get(f"/api/practice/{token}").headers["x-robots-tag"].startswith("noindex")
    assert share_link(client, done_job) != token  # a new link after revoking


def test_unknown_links_and_unfinished_sets_give_404(client):
    problem(client.get("/api/practice/not-a-real-token"), 404, "not_found")
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    job_id = start_job(client)
    problem(client.put(f"/api/jobs/{job_id}/share"), 409, "conflict")  # not finished: no link
    owner = client.qgen.accounts.users()[0]
    assert client.qgen.accounts.share_token(owner.id, job_id) is None
    assert client.get(f"/api/jobs/{job_id}/share").json()["available"] is False
    problem(client.get(f"/api/jobs/{job_id}/practice"), 404, "not_found")


def test_practice_links_are_rate_limited_per_client(client, done_job):
    token = share_link(client, done_job)
    client.app.state.practice_limit.requests = 2
    first = {"X-Forwarded-For": "1.2.3.4"}
    path = f"/api/practice/{token}"
    assert client.get(path, headers=first).status_code == 200
    assert client.get(path, headers=first).status_code == 200
    third = client.get(path, headers=first)
    problem(third, 429, "rate_limited")
    assert third.headers["retry-after"] == str(int(PRACTICE_WINDOW_S))
    assert third.headers["x-robots-tag"].startswith("noindex")
    assert client.get(path, headers={"X-Forwarded-For": "5.6.7.8"}).status_code == 200


def test_rate_limit_window_slides_and_forgets_quiet_clients():
    now = [0.0]
    limit = RateLimit(2, 10.0, clock=lambda: now[0], max_clients=2)
    assert limit.allow("a") and limit.allow("a") and not limit.allow("a")
    now[0] = 10.0
    assert limit.allow("a")
    assert limit.allow("b") and limit.allow("c")  # past max_clients, the quiet ones go
    assert len(limit._seen) <= 2


def test_the_preview_and_the_share_actions_need_the_sets_owner(client, done_job):
    preview = client.get(f"/api/jobs/{done_job}/practice").json()
    assert preview["preview"] is True and preview["job_id"] == done_job  # what students see
    assert len(preview["questions"]) == 4
    problem(client.get("/api/jobs/999/practice"), 404, "not_found")
    owner = client.qgen.accounts.users()[0]
    client.cookies.clear()
    problem(client.get(f"/api/jobs/{done_job}/practice"), 401, "not_signed_in")
    problem(client.put(f"/api/jobs/{done_job}/share"), 401, "not_signed_in")
    assert client.qgen.accounts.share_token(owner.id, done_job) is None


def test_a_disabled_owners_link_stops_working(client, done_job):
    accounts = client.qgen.accounts
    owner = accounts.users()[0]
    token = accounts.create_share(owner.id, done_job)
    assert accounts.shared_set(token)[1] == done_job
    accounts._conn().execute("UPDATE users SET disabled_at = '2026-01-01' WHERE id = ?",
                             (owner.id,))
    assert accounts.shared_set(token) is None
    problem(client.get(f"/api/practice/{token}"), 404, "not_found")


# --- the Wayground (Quizizz) export -----------------------------------------------------------


def test_the_wayground_sheet_follows_the_template(client, done_job, mixed_job, store):
    response = client.get(f"/api/jobs/{done_job}/exports/wayground")
    assert response.status_code == 200
    assert f'filename="qgen-job-{done_job}-wayground.xlsx"' in response.headers[
        "content-disposition"]
    sheets = xlsx_cells(response.content)
    sheet = sheets["Wayground"]
    assert [sheet[f"{col}1"] for col in "ABCDEFGHIJK"] == list(WAYGROUND_HEADINGS)
    items = [stored.item for stored in store.items(done_job)]
    for row, item in enumerate(items, 2):
        assert sheet[f"A{row}"] == item.stem and sheet[f"B{row}"] == "Multiple Choice"
        assert [sheet[f"{col}{row}"] for col in "CDEF"] == item.options
        assert sheet[f"H{row}"] == str(item.answer_index + 1) and sheet[f"I{row}"] == 30
        assert sheet[f"K{row}"] == item.rationale
    assert f"A{2 + len(items)}" not in sheet
    assert "C2" not in sheets["Left out"]  # every question fits

    sheet = xlsx_cells(client.get(f"/api/jobs/{mixed_job}/exports/wayground").content)[
        "Wayground"]
    stored = [s.item for s in store.items(mixed_job)]
    rows = {sheet[f"A{row}"]: row for row in range(2, 2 + len(stored))}
    for item in stored:
        row = rows[item.stem]
        expected = "Checkbox" if item.type.value == "multi" else "Multiple Choice"
        assert sheet[f"B{row}"] == expected
        assert sheet[f"H{row}"] == ",".join(str(i + 1) for i in item.answer_indices)


def test_a_question_with_more_options_than_the_template_is_left_out():
    six = MCQItem(stem="Which?", options=["a", "b", "c", "d", "e", "f"], answer_index=0,
                  rationale="r", evidence="e", bloom="remember", difficulty="easy")
    assert "5 option columns" in wayground_problem(six)
    assert wayground_problem(six.model_copy(update={"options": ["a", "b", "c", "d", "e"]})) is None


def test_the_export_menu_offers_wayground(client, done_job):
    formats = {fmt["key"]: fmt for fmt in client.get("/api/meta").json()["export_formats"]}
    assert formats["wayground"]["suffix"] == "-wayground.xlsx"
    assert "Wayground" in formats["wayground"]["label"]
    assert client.get(f"/api/jobs/{done_job}/exports/wayground").status_code == 200
