"""
Tests for the web server's JSON API (backend/qgen_api/, docs/api/openapi.yaml): uploading lessons
(and the sample lesson), the lessons with how each was read, jobs run through the worker (lesson
and topic) from the composer's fields, the question set view, item edit / regenerate / delete /
restore / revert, every export, the inspector and How it works, the stage in words, startup
recovery, the same-site guard and how lesson and model text comes back. A FastAPI TestClient on a
temp library, signed in as the owner (whose space is that library), with fake generator, verifier
and embedder clients given to the app's client factory (conftest.py, fixtures/app.py); Qdrant
runs in memory. No network, no GPU. Accounts, testers and their spaces: test_accounts.py.

    uv run pytest backend/tests/test_api.py -q -p no:cacheprovider
"""

import csv
import importlib
import io
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import replace

import docx
import pytest
from fastapi.testclient import TestClient
from fixtures.app import (
    FORM_STEMS,
    HOSTILE,
    PLANTS,
    SOIL,
    SPECIAL,
    THAI,
    lesson_json,
    moodle_text,
    parse_gift,
    problem,
    run,
    set_view,
    start_job,
    upload,
    xlsx_cells,
)
from pdf_fixtures import FakeOcr, image_pdf, text_pdf
from signin import sign_in_owner

import qgen_api.worker as worker_module
from qgen_api.exports import CSV_COLUMNS, csv_safe, xml_safe
from qgen_api.inspector import PLAN_STAGES, WHERE_TO_TUNE, knob_names
from qgen_api.jobview import CHECK_LABELS, busy_text, load_job_view, stage_text
from qgen_api.server import create_app
from qgen_api.spa import NOT_BUILT
from qgen import extract as qextract
from qgen import remote
from qgen.checks import BANNED_OPTION, CHECK_NAMES, CHECK_ORDER, FORM, STANDALONE
from qgen.library import FAILED
from qgen.llm import LLMError

TAGS = re.compile(r"(What|Which|Why|How|When|Where|Who|How much|What if) · "
                  r"(remember|understand|apply|analyze) · (easy|medium|hard)")
"""An item's tags: its question form, Bloom's level and difficulty."""


def export(client, job_id, fmt, **params):
    """
    @param client a signed-in TestClient
    @param job_id a question set
    @param fmt an export format key
    @param params query parameters (show)
    @return the export's response
    """
    return client.get(f"/api/jobs/{job_id}/exports/{fmt}", params=params)


def csv_rows(client, job_id):
    """@return the set's CSV export as dicts"""
    response = export(client, job_id, "csv")
    return list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))


def item_of(view, item_id):
    """@return the item of a SetView (live or deleted) with that id"""
    return next(item for item in [*view["items"], *view["deleted"]] if item["item_id"] == item_id)


# --- library ----------------------------------------------------------------------------------


def test_upload_lists_a_lesson_shows_its_chunks_and_indexes_it(client, store, index):
    markdown = "# Rivers\n\n## Water\n\nRivers carry sand to the sea. Deltas form at river mouths."
    outcomes = upload(client, ("plants.json", lesson_json("plants", PLANTS), "application/json"),
                      ("rivers.md", markdown.encode(), "text/markdown"))
    assert [o["file"] for o in outcomes] == ["plants.json", "rivers.md"]
    assert [o["status"] for o in outcomes] == ["added", "added"]
    assert outcomes[1]["lesson"]["title"] == "Rivers" and outcomes[1]["lesson"]["id"] == "rivers"
    assert [lesson.id for lesson in store.list_lessons()] == ["plants", "rivers"]
    assert run(client) == 2  # one index task per new lesson
    assert index.count("bge-m3", "plants") == store.get_lesson("plants").n_chunks == 2

    detail = client.get("/api/lessons/plants").json()
    assert detail["lesson"]["n_chunks"] == 2 and detail["indexed_chunks"] == 2
    assert [chunk["heading"] for chunk in detail["chunks"]][1] == "Roots"
    assert "Leaves" in detail["chunks"][0]["text"] and detail["chunks"][0]["n_tokens"] > 0
    assert detail["index_line"] == "Topic search: 2 of 2 sections indexed with bge-m3."
    assert "text" not in detail["lesson"]  # the summary leaves the lesson text out
    listing = client.get("/api/lessons").json()["items"]
    assert [lesson["id"] for lesson in listing] == ["rivers", "plants"]  # newest first
    assert listing[1]["facts"].startswith("English · ")


def test_bad_and_repeated_uploads_are_reported(client):
    outcomes = upload(client, ("virus.exe", b"MZ\x00", "application/octet-stream"),
                      ("empty.json", b'{"id": "x"}', "application/json"),
                      ("plants.json", lesson_json("plants", PLANTS), "application/json"))
    assert [o["status"] for o in outcomes] == ["skipped", "skipped", "added"]
    assert "not a lesson JSON" in outcomes[1]["error"]
    again = upload(client, ("copy.json", lesson_json("plants", PLANTS), "application/json"))
    assert again[0]["status"] == "exists" and again[0]["lesson"]["id"] == "plants"
    taken = upload(client, ("other.json", lesson_json("plants", SOIL), "application/json"))
    assert taken[0]["status"] == "skipped" and "taken" in taken[0]["error"]
    no_files = client.post("/api/lessons", files={"ocr": (None, "auto")})  # multipart, no file
    empty = problem(no_files, 400, "invalid_request")
    assert empty["field"] == "files"


def test_a_scanned_pdf_is_read_with_ocr_in_the_background(client, store, index, fakes):
    outcomes = upload(client, ("Plants+Week1.pdf", image_pdf(3), "application/pdf"))
    assert outcomes[0]["status"] == "extracting" and outcomes[0]["ocr_pages"] == 3
    task_id = outcomes[0]["extract_task"]
    assert store.list_lessons() == [] and fakes.ocr.images == []  # the request did not wait
    [waiting] = client.get("/api/lessons").json()["extracting"]
    assert waiting["id"] == task_id and waiting["active"] and waiting["progress"] == 0.0
    queued = client.get(f"/api/tasks/{task_id}").json()
    assert queued["kind"] == "extract" and queued["status"] == "queued"
    active = client.get("/api/tasks", params={"active": "true", "kind": "extract"}).json()
    assert [task["id"] for task in active["items"]] == [task_id]

    assert run(client) == 2  # the extract task, then the index task it queued
    task = client.get(f"/api/tasks/{task_id}").json()
    assert task["status"] == "done" and task["progress"] == 1.0, task
    lesson_id = task["result"]["lesson_id"]
    assert task["result"]["ocr_pages"] == 2 and task["result"]["empty_pages"] == 1
    assert len(fakes.ocr.images) == 3
    lesson = store.get_lesson(lesson_id)
    assert lesson.title == "Plants Week1" and "## Slide 3: Roots" in lesson.text
    assert "forest" not in lesson.text  # the photo's description is not lesson text
    assert index.count("bge-m3", lesson_id) == lesson.n_chunks

    record = store.extraction(lesson_id)
    assert [page["method"] for page in record["page_info"]] == ["ocr", "empty", "ocr"]
    assert record["ocr_model"] == "fake-ocr" and record["source"] == "Plants+Week1.pdf"
    detail = client.get(f"/api/lessons/{lesson_id}").json()
    assert detail["extraction_line"].startswith(
        "3 pages of slides: 0 from the text layer, 2 by OCR, 1 empty; OCR with fake-ocr")
    assert [page["method"] for page in detail["extraction"]["page_info"]] == [
        "ocr", "empty", "ocr"]
    assert detail["extraction"]["ocr_pages"] == 2
    listing = client.get("/api/lessons").json()
    [finished] = listing["extracting"]  # shown as done for a while, no longer active
    assert finished["id"] == task_id and finished["status"] == "done" and not finished["active"]
    assert listing["items"][0]["how_read"] == "PDF, 2 of 3 slides by OCR"  # how it was read
    assert client.get("/api/tasks", params={"active": "true"}).json()["items"] == []


def test_a_text_pdf_is_added_at_once_with_its_page_record(client, store, fakes):
    pdf = text_pdf([["Rivers carry sand to the sea and build deltas at their mouths."],
                    ["Floods spread silt over the plain, which makes the soil fertile."]])
    outcomes = upload(client, ("rivers.pdf", pdf, "application/pdf"))
    assert outcomes[0]["status"] == "added" and outcomes[0]["extract_task"] is None
    record = store.extraction("rivers")
    assert record["pages"] == 2 and record["ocr_pages"] == 0 and not record["slides"]
    assert record["ocr"] == "auto"  # no page needed OCR: what "auto" would have read
    assert fakes.ocr.images == []
    detail = client.get("/api/lessons/rivers").json()
    assert detail["extraction_line"].startswith("2 pages: 2 from the text layer, 0 by OCR")
    assert detail["lesson"]["how_read"] == "PDF, 2 pages from the text layer"


def test_the_upload_ocr_choice_is_honoured(client, store, fakes):
    [never] = upload(client, ("scan.pdf", image_pdf(2)), ocr="never")
    assert never["status"] == "skipped" and "read them with OCR" in never["error"]
    pdf = text_pdf([["Rivers carry sand to the sea and build deltas at their mouths."]])
    [always] = upload(client, ("rivers.pdf", pdf), ocr="always")
    assert always["status"] == "extracting" and always["ocr_pages"] == 0
    bad = client.post("/api/lessons", files=[("files", ("rivers.pdf", pdf))], data={"ocr": "maybe"})
    assert problem(bad, 400, "invalid_request")["field"] == "ocr"
    meta = client.get("/api/meta").json()
    assert [choice["key"] for choice in meta["ocr_choices"]] == ["auto", "always", "never"]
    assert meta["default_ocr"] == "auto"


def test_an_extract_task_that_fails_shows_why(client, store, fakes):
    fakes.ocr = FakeOcr(fail=qextract.UnsupportedFileError("boom"))
    outcomes = upload(client, ("scan.pdf", image_pdf(2), "application/pdf"))
    run(client)
    task = client.get(f"/api/tasks/{outcomes[0]['extract_task']}").json()
    assert task["status"] == "failed" and "OCR failed" in task["error"]
    assert store.list_lessons() == []
    [shown] = client.get("/api/lessons").json()["extracting"]  # a failure stays in view a while
    assert shown["status"] == "failed" and "OCR failed" in shown["error"]


def test_a_job_on_a_lesson_read_with_ocr_shows_the_extract_stage(client, store, fakes):
    outcomes = upload(client, ("plants.pdf", image_pdf(3), "application/pdf"))
    run(client)
    lesson_id = client.get(f"/api/tasks/{outcomes[0]['extract_task']}").json()["result"][
        "lesson_id"]
    job_id = start_job(client, lesson_id=lesson_id, n_items=2)
    run(client)
    trace = store.get_job(job_id).result["trace"]
    assert trace[0]["name"] == "extract" and trace[0]["seconds"] == 0.0
    assert trace[0]["info"]["at_upload"] is True and trace[0]["info"]["ocr_pages"] == 2
    rows = client.get(f"/api/jobs/{job_id}/inspector").json()["stages"]["job"]["rows"]
    extract = next(row for row in rows if row["name"] == "extract")
    assert "2 by OCR (fake-ocr" in extract["describe"] and "(read at upload)" in extract["describe"]


def test_deleting_a_lesson_removes_its_vectors_but_keeps_the_finished_set(client, done_job, store,
                                                                          index):
    assert index.count("bge-m3", "plants") == 2
    response = client.delete("/api/lessons/plants")
    assert response.status_code == 204 and store.get_lesson("plants") is None
    assert index.count("bge-m3", "plants") == 0
    view = set_view(client, done_job)  # sources come from the result
    assert len(view["items"]) == 4 and all(item["highlight"] for item in view["items"])
    problem(client.get("/api/lessons/plants"), 404, "not_found")
    problem(client.delete("/api/lessons/plants"), 404, "not_found")


def test_the_sample_lesson_and_how_each_lesson_was_read(client, store):
    empty = client.get("/api/lessons").json()
    assert empty["items"] == [] and "th" in empty["samples"]
    response = client.post("/api/lessons/samples", json={"lang": "th"})
    assert response.status_code == 201 and response.json()["lesson_id"] == "th-photosynthesis"
    assert response.json()["outcome"]["status"] == "added"
    assert store.get_lesson("th-photosynthesis").lang == "th"
    again = client.post("/api/lessons/samples", json={"lang": "th"})
    assert again.status_code == 200 and again.json()["lesson_id"] == "th-photosynthesis"
    assert problem(client.post("/api/lessons/samples", json={"lang": "xx"}), 400,
                   "invalid_request")["field"] == "lang"
    upload(client, ("notes.md", b"# Notes\n\nRivers carry sand to the sea.", "text/markdown"))
    listing = {lesson["id"]: lesson for lesson in client.get("/api/lessons").json()["items"]}
    assert listing["th-photosynthesis"]["how_read"] == "Lesson file (JSON)"
    assert listing["notes"]["how_read"] == "Markdown file"
    assert listing["th-photosynthesis"]["lang"] == "th"
    assert listing["th-photosynthesis"]["facts"].startswith("Thai · ")


# --- jobs -------------------------------------------------------------------------------------


def test_the_composer_starts_on_the_fine_tuned_preset_while_the_models_are_remote(
        client, store, monkeypatch):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    run(client)
    monkeypatch.setenv(remote.URL_ENV, "https://gpu.example.com")
    assert client.get("/api/meta").json()["default_preset"] == "sft-short"
    remote_job = store.get_job(start_job(client))
    assert remote_job.request["generator"] == "qgen-typhoon-sft"
    assert remote_job.request["style"] == "short"
    chosen = store.get_job(start_job(client, preset="typhoon-full"))
    assert chosen.request["generator"] == "typhoon" and chosen.request["style"] == "full"

    monkeypatch.setenv(remote.URL_ENV, "http://127.0.0.1:11434")
    assert client.get("/api/meta").json()["default_preset"] == "typhoon-full"
    assert store.get_job(start_job(client)).request["generator"] == "typhoon"


def test_a_whole_lesson_job_from_the_form_runs_through_the_worker(client, store, fakes):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    run(client)
    meta = client.get("/api/meta").json()
    names = [preset["name"] for preset in meta["presets"]]
    assert names == ["Typhoon, full prompt", "Fine-tuned, fast", "Qwen baseline"]
    assert meta["default_preset"] == "typhoon-full" and meta["n_items"]["default"] == 5
    assert meta["repair_rounds"]["default"] == 1
    job_id = start_job(client, preset="typhoon-full", verifier=True, seed=0)
    job = store.get_job(job_id)
    assert job.status == "queued" and job.request["generator"] == "typhoon"
    assert job.request["style"] == "full" and job.request["verifier"] == "typhoon"
    assert job.request["embedder"] == "bge-m3" and job.request["repair_rounds"] == 1
    queued = client.get(f"/api/jobs/{job_id}").json()
    assert queued["status"] == "queued" and queued["stage_text"] is None
    assert set_view(client, job_id)["progress"] is not None  # the view waits on progress

    assert run(client) == 1
    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["status"] == "done" and status["progress"] == 1.0 and status["items"] == 4
    assert fakes.verifier.calls == 8  # with the chunk and closed-book, per item
    view = set_view(client, job_id)
    assert len(view["items"]) == 4 and all(item["key"] for item in view["items"])
    assert all(item["highlight"] and item["source_sentence"] for item in view["items"])
    checks = view["items"][0]["checks"]
    assert "answerable" in [check["name"] for check in checks]
    assert meta["check_labels"]["answerable"] == "A second model finds the same answer"
    evidence = next(check for check in checks if check["name"] == "evidence")
    assert evidence["detail"].startswith("Found in the excerpt")  # with its detail
    assert all(item["rationale"] for item in view["items"])
    assert all(TAGS.fullmatch(item["tags"]) for item in view["items"]), [
        item["tags"] for item in view["items"]]
    assert view["result_line"]["passed"] == view["result_line"]["all"] == 4
    assert {"docx", "csv", "json"} <= {fmt["key"] for fmt in meta["export_formats"]}


def test_form_errors_come_back_with_a_message(client):
    first = problem(client.post("/api/jobs", json={"mode": "lesson", "lesson_id": "nope"}), 400,
                    "invalid_request")
    assert "Upload one first" in first["detail"]
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    for fields, message in [
        ({"mode": "lesson", "lesson_id": "nope"}, "Choose a lesson"),
        ({"mode": "lesson", "lesson_id": "plants", "n_items": 0}, "between 1 and"),
        ({"mode": "topic", "topic": "roots", "lesson_ids": ["nope"]}, "Unknown lesson"),
        ({"mode": "lesson", "lesson_id": "plants", "preset": "gpt"}, "Unknown model setup"),
    ]:
        body = problem(client.post("/api/jobs", json=fields), 400, "invalid_request")
        assert message in body["detail"], fields
    problem(client.post("/api/jobs", json={"lesson_id": "plants"}), 400, "invalid_request")
    extra = problem(client.post("/api/jobs", json={"mode": "lesson", "colour": "red"}), 400,
                    "invalid_request")
    assert extra["field"] == "colour"  # a field the contract does not name


def test_presets_and_the_verifier_switch_become_the_job_request(client, store):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    sft = store.get_job(start_job(client, preset="sft-short", verifier=False, seed=7))
    assert (sft.request["generator"], sft.request["style"]) == ("qgen-typhoon-sft", "short")
    assert sft.request["verifier"] is None and sft.request["seed"] == 7
    qwen = store.get_job(start_job(client, preset="qwen-full"))
    assert qwen.request["generator"] == "qwen" and qwen.request["verifier"] == "typhoon"
    topic = store.get_job(start_job(client, mode="topic", topic="roots", lesson_ids=["plants"],
                                    repair_rounds=0))
    assert topic.kind == "topic" and topic.request["lesson_ids"] == ["plants"]
    assert topic.request["mode"] == "hybrid" and topic.request["repair_rounds"] == 0
    rows = {row["id"]: row for row in client.get("/api/jobs").json()["items"]}
    assert rows[sft.id]["setup_name"] == "Fine-tuned, fast · no answer check"  # plain words
    assert rows[qwen.id]["setup_name"] == "Qwen baseline"
    assert rows[topic.id]["title"] == "Topic: roots" and rows[topic.id]["name"] == "roots"
    inspector = client.get(f"/api/jobs/{sft.id}/inspector").json()  # the exact setup there
    assert inspector["summary"]["setup"] == "Fine-tuned Typhoon, short prompt; no verifier"
    for bad in ({"repair_rounds": 11}, {"repair_rounds": -1}, {"repair_rounds": "x"}):
        reply = client.post("/api/jobs", json={"mode": "lesson", "lesson_id": "plants", **bad})
        assert "Repair rounds" in problem(reply, 400, "invalid_request")["detail"], bad


def test_a_topic_job_and_its_inspector(client, store, fakes):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)),
           ("soil.json", lesson_json("soil", SOIL)))
    fakes.generator.extra_option = "all of the above"  # every item fails banned_option
    job_id = start_job(client, mode="topic", topic="roots absorb water from the soil", n_items=2)
    run(client)
    job = store.get_job(job_id)
    assert job.status == "done" and len(store.items(job_id)) == 2
    inspector = client.get(f"/api/jobs/{job_id}/inspector").json()
    retrieval = inspector["retrieval"]
    assert retrieval["mode_used"] == "hybrid" and retrieval["hits"]
    assert all(hit["bm25_rank"] or hit["dense_rank"] for hit in retrieval["hits"])
    assert {"from_bm25", "from_dense", "score"} <= set(retrieval["hits"][0])
    assert sorted(retrieval["allocation"]) == ["plants", "soil"]  # items per lesson
    assert sorted(lesson["lesson_id"] for lesson in inspector["lessons"]) == ["plants", "soil"]
    assert all(lesson["calls"] and lesson["attempts"] for lesson in inspector["lessons"])
    assert any(attempt["round"] == 1 for lesson in inspector["lessons"]
               for attempt in lesson["attempts"])  # the repair round
    job_rows = [row["name"] for row in inspector["stages"]["job"]["rows"]]
    assert "retrieve" in job_rows and "merge" in job_rows
    # The failing check names its where-to-tune entry, and each failing item is listed.
    row = next(row for row in inspector["checks"]["rows"] if row["name"] == BANNED_OPTION)
    assert row["hint_key"] == BANNED_OPTION
    assert len(inspector["checks"]["failing_items"]) == 2
    tune = client.get("/api/how-it-works").json()["where_to_tune"][BANNED_OPTION]
    assert "qgen.checks.BANNED_OPTION_EXAMPLES" in tune["knobs"]
    hits = job.result["retrieve"]["hits"]
    assert hits and all(hit["bm25_rank"] or hit["dense_rank"] for hit in hits)


def test_a_blank_topic_makes_a_set_over_the_chosen_lessons_whole(client, store, fakes):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)),
           ("soil.json", lesson_json("soil", SOIL)))
    job_id = start_job(client, mode="topic", topic="", lesson_ids=["plants", "soil"], n_items=2)
    run(client)
    job = store.get_job(job_id)
    assert job.status == "done", job.error
    assert job.result["retrieve"] == {"whole_lessons": ["plants", "soil"]}
    assert len(store.items(job_id)) == 2
    for path in (f"/api/jobs/{job_id}/view", f"/api/jobs/{job_id}/inspector", "/api/jobs"):
        assert client.get(path).status_code == 200, path
    assert set_view(client, job_id)["name"] == "Whole lessons"
    inspector = client.get(f"/api/jobs/{job_id}/inspector").json()
    assert inspector["retrieval"]["whole_lessons"] == ["plants", "soil"]


def test_the_inspector_shows_stage_numbers_calls_and_attempts(client, done_job):
    inspector = client.get(f"/api/jobs/{done_job}/inspector").json()
    rows = {row["name"]: row for row in inspector["stages"]["job"]["rows"]}
    assert {"normalize", "chunk", "plan", "generate", "check"} <= set(rows)
    generate = rows["generate"]
    assert (generate["tokens_in"], generate["tokens_out"]) == (200, 100)  # two calls
    assert generate["speed"] == 100.0 and generate["describe"].startswith("fake-gen: 2 calls")
    assert generate["if_slow"].startswith("quantization, shorter prompt")  # stage 7's knob
    assert generate["plan_row"] == 7 and generate["timing"]["load_s"] == 0.2
    [lesson] = inspector["lessons"]
    assert len(lesson["calls"]) == 2
    assert lesson["calls"][0]["messages"][0]["role"] == "system" and lesson["calls"][0]["reply"]
    assert lesson["attempts"] and all(attempt["round"] == 0 for attempt in lesson["attempts"])
    assert all("first" in row and "final" in row for row in inspector["checks"]["rows"])
    result = client.get(f"/api/jobs/{done_job}/result").json()
    assert [stage["name"] for stage in result["trace"]][:3] == ["normalize", "chunk", "plan"]


def test_a_job_whose_generator_is_down_finishes_with_errors(client, fakes):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    fakes.generator.fail = LLMError("can't reach the server")
    job_id = start_job(client)
    run(client)
    view = set_view(client, job_id)
    assert view["items"] == [] and view["counts"]["all"] == 0  # no questions came back
    assert view["job_errors"] and all("skipped" in error for error in view["job_errors"])
    assert view["practice"]["available"] is False  # nothing to share or export
    # Try again sends the same settings back to the composer
    assert view["retry"]["lesson_id"] == "plants" and view["retry"]["mode"] == "lesson"
    inspector = client.get(f"/api/jobs/{job_id}/inspector").json()
    calls = [call for lesson in inspector["lessons"] for call in lesson["calls"]]
    assert calls and all("can't reach the server" in call["error"] for call in calls)
    assert inspector["checks"]["no_item"] > 0


def test_a_job_that_raises_is_shown_as_failed(client, store):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    job_id = store.create_job("lesson", {"lesson_id": "plants", "colour": "red"})
    run(client)
    assert store.get_job(job_id).status == FAILED
    view = set_view(client, job_id)
    assert view["job"]["status"] == "failed"
    assert "unknown lesson job field" in view["job"]["error"]
    inspector = client.get(f"/api/jobs/{job_id}/inspector").json()
    assert "unknown lesson job field" in inspector["job"]["error"]


# --- items ------------------------------------------------------------------------------------


def test_edit_keeps_the_original_and_checks_the_edited_item(client, done_job, store):
    stored = store.items(done_job)[0]
    assert stored.passed
    options = list(stored.item.options)
    wrong = next(i for i in range(4) if i != stored.item.answer_index)
    options[wrong] = "all of the above"
    context = client.get(f"/api/items/{stored.id}").json()  # what the edit form starts from
    assert context["item"]["stem"] == stored.item.stem and context["job_id"] == done_job
    reply = client.patch(f"/api/items/{stored.id}", json={
        "stem": stored.item.stem + " (edited)", "rationale": "Changed by hand.",
        "answer_index": stored.item.answer_index, "options": options})
    assert reply.status_code == 200, reply.text
    assert reply.json()["task"]["kind"] == "recheck"
    edited = store.get_item(stored.id)
    assert edited.edited and edited.original == stored.original
    assert edited.item.stem.endswith("(edited)") and edited.passed  # not checked yet
    waiting = item_of(set_view(client, done_job), stored.id)
    assert waiting["task"]["kind"] == "recheck" and waiting["edited"]

    assert run(client) == 1
    checked = store.get_item(stored.id)
    assert not checked.passed and checked.original == stored.original
    assert next(c for c in checked.checks if c["name"] == BANNED_OPTION)["passed"] is False
    review = set_view(client, done_job, show="failed")
    [card] = review["items"]
    assert card["item_id"] == stored.id and card["edited"] and card["stem"].endswith("(edited)")
    assert card["original"]["stem"] == stored.item.stem  # the generated original
    assert card["actions"]["revert"] is True
    assert review["counts"]["failed"] == 1  # the Needs review tab counts it
    assert [e.kind for e in store.item_history(item_id=stored.id)] == ["recheck"]


def test_revert_restores_the_generated_original_and_its_checks(client, done_job, store):
    stored = store.items(done_job)[0]
    before = (list(stored.checks), stored.passed)
    options = list(stored.item.options)
    options[next(i for i in range(4) if i != stored.item.answer_index)] = "all of the above"
    client.patch(f"/api/items/{stored.id}", json={"options": options})
    run(client)  # the re-check fails the edit
    assert not store.get_item(stored.id).passed

    reply = client.post(f"/api/items/{stored.id}/revert")
    assert reply.status_code == 200
    reverted = store.get_item(stored.id)
    assert reverted.item == stored.original and not reverted.edited
    assert (reverted.checks, reverted.passed) == before  # the checks the original had
    assert reply.json()["item"]["edited"] is False and reply.json()["task"] is None
    assert run(client) == 0  # nothing to check again: the original's checks came back
    again = problem(client.post(f"/api/items/{stored.id}/revert"), 409, "conflict")
    assert "no edits to undo" in again["detail"]

    # Undo of a revert: the edit comes back through the edit API and is checked again
    reply = client.patch(f"/api/items/{stored.id}", json={"options": options})
    assert reply.json()["task"]["kind"] == "recheck" and store.get_item(stored.id).edited
    run(client)
    reply = client.post(f"/api/items/{stored.id}/revert").json()
    assert reply["item"]["edited"] is False and reply["item"]["passed"] is True
    assert reply["item"]["options"] == list(stored.original.options) and reply["task"] is None


def test_revert_after_a_regeneration_restores_the_regenerated_checks(client, done_job, store):
    stored = store.items(done_job)[1]
    assert client.post(f"/api/items/{stored.id}/regenerations").status_code == 202
    run(client)
    regenerated = store.get_item(stored.id)
    client.patch(f"/api/items/{stored.id}", json={"rationale": "Changed by hand."})
    client.delete(f"/api/items/{stored.id}")  # an edit of a deleted item reverts too
    run(client)
    client.post(f"/api/items/{stored.id}/revert")
    back = store.get_item(stored.id)
    assert back.item == regenerated.original and not back.edited
    assert back.checks == regenerated.checks and back.passed == regenerated.passed


def test_the_edit_form_refuses_empty_or_repeated_options(client, done_job, store):
    stored = store.items(done_job)[0]
    base = {"stem": "A question?", "rationale": "Why.", "answer_index": 0,
            "options": ["one", "two", "three", "four"]}
    for change, message, field in [
            ({"stem": " "}, "question can", "stem"),
            ({"options": ["one", "two", "", "four"]}, "four options", "options"),
            ({"options": ["one", "two", "three", "One"]}, "all be different", "options"),
            ({"answer_index": 7}, "which option is the key", "answer_index")]:
        body = problem(client.patch(f"/api/items/{stored.id}", json={**base, **change}), 400,
                       "invalid_request")
        assert message in body["detail"] and body["field"] == field, change
    assert store.get_item(stored.id).item == stored.item


def test_regenerate_runs_through_the_worker_and_shows_in_the_inspector(client, done_job, store,
                                                                       fakes):
    stored = store.items(done_job)[1]
    calls_before = len(fakes.generator.calls)
    response = client.post(f"/api/items/{stored.id}/regenerations")
    assert response.status_code == 202
    task = response.json()["task"]
    assert task["kind"] == "regenerate" and task["status"] == "queued"
    assert [t["id"] for t in client.get(f"/api/jobs/{done_job}").json()["tasks"]] == [task["id"]]
    assert item_of(set_view(client, done_job), stored.id)["task"]["id"] == task["id"]
    again = client.post(f"/api/items/{stored.id}/regenerations").json()["task"]
    assert again["id"] == task["id"]  # the same queued task, not a second one

    assert run(client) == 1
    finished = client.get(f"/api/tasks/{task['id']}").json()
    assert finished["status"] == "done" and finished["result"]["changed"]
    assert len(fakes.generator.calls) == calls_before + 1
    assert fakes.generator.calls[-1]["seed"] >= 50_000  # a regeneration round's seed
    [entry] = store.item_history(item_id=stored.id)
    assert entry.kind == "regenerate" and entry.data["call"]["messages"]
    [shown] = client.get(f"/api/jobs/{done_job}/inspector").json()["history"]
    assert shown["kind"] == "regenerate" and shown["number"] == 2 and shown["round"] == 50
    assert shown["call"]["messages"]


def test_delete_and_restore_move_an_item_out_of_the_set_and_back(client, done_job, store):
    stored = store.items(done_job)[2]
    response = client.delete(f"/api/items/{stored.id}")
    assert response.status_code == 200 and response.json()["item"]["deleted"] is True
    assert len(store.items(done_job)) == 3
    view = set_view(client, done_job)
    assert view["counts"]["deleted"] == 1 and len(view["items"]) == 3
    [deleted] = view["deleted"]
    assert deleted["item_id"] == stored.id and deleted["actions"]["restore"] is True
    assert deleted["number"] == 4  # deleted items are numbered after the live ones
    exported = export(client, done_job, "json").json()
    assert stored.id not in [item["item_id"] for item in exported["items"]]
    problem(client.post(f"/api/items/{stored.id}/regenerations"), 409, "conflict")
    restored = client.post(f"/api/items/{stored.id}/restore")
    assert restored.status_code == 200 and restored.json()["item"]["deleted"] is False
    assert len(store.items(done_job)) == 4
    problem(client.delete("/api/items/99999"), 404, "not_found")


def test_api_edit_and_items(client, done_job, store):
    stored = store.items(done_job)[0]
    reply = client.patch(f"/api/items/{stored.id}", json={"rationale": "A new reason."})
    assert reply.status_code == 200 and reply.json()["task"]["kind"] == "recheck"
    assert reply.json()["item"]["rationale"] == "A new reason."
    problem(client.patch(f"/api/items/{stored.id}", json={"options": ["a", "a", "b", "c"]}), 400,
            "invalid_request")
    problem(client.patch(f"/api/items/{stored.id}", json={"colour": "red"}), 400,
            "invalid_request")
    items = client.get(f"/api/jobs/{done_job}/items").json()["items"]
    assert len(items) == 4 and items[0]["source_sentence"] and items[0]["answer"] in "ABCD"
    assert all(item["deleted"] is False for item in items)
    assert client.get(f"/api/items/{stored.id}").json()["item"]["rationale"] == "A new reason."


# --- exports ----------------------------------------------------------------------------------


def test_exports_hold_the_set_in_docx_csv_and_json(client, store):
    upload(client, ("dna.json", lesson_json("th-dna", THAI)))
    job_id = start_job(client, lesson_id="th-dna", n_items=2)
    run(client)
    items = store.items(job_id)

    response = export(client, job_id, "docx")
    assert response.status_code == 200
    assert 'filename="qgen-job-%d.docx"' % job_id in response.headers["content-disposition"]
    document = docx.Document(io.BytesIO(response.content))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Questions" in text and "Answer key" in text
    for item in items:
        assert f"{'ABCD'[item.item.answer_index]}  {item.item.correct_answer}" in text
        assert item.item.stem in text
    assert "A. " in text and "D. " in text and "Source: ดีเอ็นเอ" in text
    fonts = document.styles["Normal"].element.rPr.rFonts
    assert fonts.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}cs") \
        == "Leelawadee UI"

    response = export(client, job_id, "csv")
    assert response.content.startswith(b"\xef\xbb\xbf")  # BOM, so Excel reads Thai
    rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
    assert tuple(rows[0]) == CSV_COLUMNS and len(rows) == len(items)
    assert rows[0]["key"] == items[0].item.correct_answer and "ดีเอ็นเอ" in rows[0]["stem"]

    data = export(client, job_id, "json").json()
    assert data["job"]["id"] == job_id and len(data["items"]) == len(items)
    assert data["items"][0]["options"] == items[0].item.options
    assert data["items"][0]["source_sentence"] in THAI

    client.patch(f"/api/items/{items[0].id}", json={"options": [
        "all of the above", *items[0].item.options[1:]], "answer_index": 1})
    run(client)  # the re-check rejects it
    passed = export(client, job_id, "json", show="passed").json()
    assert items[0].id not in [item["item_id"] for item in passed["items"]]
    problem(export(client, job_id, "pdf"), 404, "not_found")


def test_exports_defuse_formulas_and_control_characters(client, done_job, store):
    assert csv_safe("=1+2") == "'=1+2" and csv_safe("@SUM(A1)") == "'@SUM(A1)"
    assert csv_safe("-5") == "-5" and csv_safe("+3.2") == "+3.2" and csv_safe(7) == 7
    assert csv_safe("-273 °C") == "'-273 °C" and csv_safe("โอโซน") == "โอโซน"
    assert xml_safe("a\x00b\x0bc\td\ne") == "abc\td\ne"
    stored = store.items(done_job)[0]
    options = list(stored.item.options)
    wrong = next(i for i in range(4) if i != stored.item.answer_index)
    options[wrong] = '=HYPERLINK("http://example.invalid","x")'
    reply = client.patch(f"/api/items/{stored.id}",
                         json={"stem": "Which one\x01 is it?", "options": options})
    assert reply.status_code == 200
    rows = csv_rows(client, done_job)
    cells = [rows[0][f"option_{letter}"] for letter in "abcd"]
    assert "'=HYPERLINK(\"http://example.invalid\",\"x\")" in cells
    document = docx.Document(io.BytesIO(export(client, done_job, "docx").content))
    assert any(p.text == "1. Which one is it?" for p in document.paragraphs)


# --- the app itself ---------------------------------------------------------------------------


def test_the_worker_thread_runs_a_queued_job(no_real_servers, store, index, fakes, tmp_path):
    app = create_app(store, index=index, clients=fakes, start_worker=True, dist=tmp_path)
    with TestClient(app) as client:
        sign_in_owner(client)
        upload(client, ("plants.json", lesson_json("plants", PLANTS)))
        job_id = start_job(client, n_items=2)
        deadline = time.monotonic() + 30
        while client.get(f"/api/jobs/{job_id}").json()["status"] != "done":
            assert time.monotonic() < deadline, "the worker did not finish the job"
            time.sleep(0.05)
        assert app.state.qgen.worker.alive
    assert not app.state.qgen.worker.alive and app.state.qgen.worker_stopped
    assert len(store.items(job_id)) == 2


def test_a_second_click_reuses_a_task_but_a_new_edit_gets_a_new_check(store):
    worker = worker_module.Worker(store)
    regenerate = worker.submit("regenerate", 5, job_id=1)
    assert worker.submit("regenerate", 5, job_id=1) is regenerate
    regenerate.status = "running"
    assert worker.submit("regenerate", 5, job_id=1) is regenerate
    recheck = worker.submit("recheck", 5, job_id=1)
    assert worker.submit("recheck", 5, job_id=1) is recheck      # queued: sees the latest edit
    recheck.status = "running"                                     # read the item before the edit
    assert worker.submit("recheck", 5, job_id=1) is not recheck
    with pytest.raises(ValueError, match="unknown task kind"):
        worker.submit("translate", 5)


def test_jobs_left_running_are_marked_failed_at_startup(no_real_servers, store, index, fakes,
                                                        tmp_path):
    store.add_lesson(PLANTS, lesson_id="plants")
    job_id = store.create_job("lesson", {"lesson_id": "plants", "n_items": 2})
    store.claim_job(job_id)
    with TestClient(create_app(store, index=index, clients=fakes, start_worker=False,
                               dist=tmp_path)):
        pass
    job = store.get_job(job_id)
    assert job.status == FAILED and job.error.startswith("Interrupted")


def test_posts_from_another_site_are_refused(client):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    refused = client.delete("/api/lessons/plants", headers={"Origin": "http://evil.example"})
    assert problem(refused, 403, "cross_site")["detail"] == \
        "Refused: the request came from another site."
    refused = client.post("/api/jobs", json={"mode": "lesson", "lesson_id": "plants"},
                          headers={"Sec-Fetch-Site": "cross-site"})
    problem(refused, 403, "cross_site")
    signing_in = client.post("/api/auth/session", json={"username": "a", "password": "b"},
                             headers={"Origin": "http://evil.example"})
    problem(signing_in, 403, "cross_site")  # signing in is covered too
    same = client.delete("/api/lessons/plants", headers={"Origin": "http://testserver",
                                                         "Sec-Fetch-Site": "same-origin"})
    assert same.status_code == 204
    assert client.get("/api/openapi.json").status_code == 200
    for docs in ("/docs", "/redoc"):  # no docs UI (it would load from a CDN): the app page
        assert client.get(docs).text == NOT_BUILT, docs


def test_json_bodies_must_be_sent_as_json(client):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    body = '{"mode": "lesson", "lesson_id": "plants"}'
    for media_type in ("text/plain", "application/x-www-form-urlencoded"):
        refused = client.post("/api/jobs", content=body, headers={"Content-Type": media_type})
        problem(refused, 415, "unsupported_media_type")
    signing_in = client.post("/api/auth/session", content='{"username": "a", "password": "b"}',
                             headers={"Content-Type": "text/plain"})
    problem(signing_in, 415, "unsupported_media_type")  # public paths too
    # no body, no rule: a POST without one is not refused for its type
    stored = client.qgen.library
    job_id = start_job(client, n_items=1)
    run(client)
    item_id = stored.items(job_id)[0].id
    assert client.post(f"/api/items/{item_id}/regenerations",
                       headers={"Content-Type": "text/plain"}).status_code == 202
    malformed = client.post("/api/jobs", content="{not json",
                            headers={"Content-Type": "application/json"})
    problem(malformed, 400, "invalid_request")


def test_lesson_and_model_text_comes_back_as_data_never_as_markup(client, store, fakes):
    title = f'Plants {HOSTILE} "quoted"'
    text = PLANTS.replace("Some roots store food such as starch.",
                          f"Some roots store food such as {HOSTILE} starch.")
    upload(client, ("x.json", lesson_json("plants", text, title)))
    fakes.generator.extra_option = '<img src=x onerror="alert(2)">'
    job_id = start_job(client, mode="topic", topic=f"roots {HOSTILE}")
    run(client)
    stored = store.items(job_id)[0]
    client.patch(f"/api/items/{stored.id}", json={"stem": f"Edited {HOSTILE}?"})
    paths = ["/api/lessons", "/api/lessons/plants", "/api/jobs", f"/api/jobs/{job_id}/view",
             f"/api/jobs/{job_id}/inspector", f"/api/items/{stored.id}", "/api/how-it-works",
             f"/api/jobs/{job_id}/items"]
    for path in paths:
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"] == "application/json", path
        assert response.headers["x-content-type-options"] == "nosniff", path
        assert response.headers["content-security-policy"] == "frame-ancestors 'none'", path
    # the text is kept exactly as written; the web app renders it as text
    assert client.get("/api/lessons/plants").json()["lesson"]["title"] == title
    assert any(HOSTILE in chunk["text"]
               for chunk in client.get("/api/lessons/plants").json()["chunks"])
    view = set_view(client, job_id)
    assert item_of(view, stored.id)["stem"] == f"Edited {HOSTILE}?"
    assert any('<img src=x onerror="alert(2)">' in item["options"] for item in view["items"])
    assert view["name"] == f"roots {HOSTILE}"
    missing = problem(client.get("/api/jobs/12345/view"), 404, "not_found")
    assert missing["detail"] == "There is no question set 12345 here."


# --- the words the API sends ------------------------------------------------------------------


def test_a_running_job_is_described_in_plain_words():
    assert stage_text("check: verify 3/6") == "Checking the answer to question 4 of 6"
    assert stage_text("check: code 6/6") == "Checking question 6 of 6"
    assert stage_text("check: closed_book 0/2") == "Checking that question 1 of 2 needs the lesson"
    assert stage_text("check: duplicate 0/1") == "Looking for repeated questions"
    assert stage_text("generate: call 0/3") == "Writing the questions (part 1 of 3)"
    assert stage_text("repair-1: code 0/2") == "Checking rewritten question 1 of 2"
    assert stage_text("repair-1: regenerated chunk 1/2") == \
        "Rewriting the questions that failed a check (part 2 of 2)"
    assert stage_text("lessons: plants generate: call 1/2") == \
        "plants: writing the questions (part 2 of 2)"
    assert stage_text("retrieve: searching 2 lessons") == "Searching 2 lessons for the topic"
    assert stage_text("chunk: 5 chunks") == "Splitting the lesson into 5 sections"
    assert stage_text("plan: 6 slots on 4 chunks") == "Planning 6 questions across 4 sections"
    assert stage_text("merge: checking duplicates across lessons") == \
        "Looking for repeated questions across lessons"
    assert stage_text("an unknown stage") == "an unknown stage"
    assert stage_text(None) == "Starting"
    assert busy_text("job 3") == "question set 3" and busy_text(None) is None
    assert busy_text("extract file deck.pdf") == "reading deck.pdf"


def test_a_card_says_passed_needs_review_or_failed(client, done_job, store):
    item = load_job_view(store, done_job).items[0]
    assert item.verdict == "passed"

    def failing(name):
        checks = [{**check, "passed": check["name"] != name} for check in item.stored.checks]
        return replace(item, stored=replace(item.stored, checks=checks, passed=False)).verdict

    assert failing("answerable") == "review"  # a judgement a teacher can overrule
    assert failing("duplicate") == "review"
    assert failing("evidence") == "failed"  # broken as written
    assert failing("banned_option") == "failed"
    stored = store.items(done_job)[3]
    options = list(stored.item.options)
    options[next(i for i in range(4) if i != stored.item.answer_index)] = "all of the above"
    client.patch(f"/api/items/{stored.id}", json={"options": options})
    run(client)
    view = set_view(client, done_job)
    assert [item["verdict"] for item in view["items"]].count("passed") == 3
    assert item_of(view, stored.id)["verdict"] == "failed"
    verdicts = {v["key"]: v["label"] for v in client.get("/api/meta").json()["verdicts"]}
    assert verdicts["passed"] == "Passed" and verdicts["failed"] == "Failed"
    review = set_view(client, done_job, show="failed")
    assert review["show"] == "failed" and [i["item_id"] for i in review["items"]] == [stored.id]
    assert review["items"][0]["failed_checks"] == [BANNED_OPTION]
    problem(client.get(f"/api/jobs/{done_job}/view", params={"show": "some"}), 400,
            "invalid_request")


def test_how_it_works_shows_the_stages_and_the_sets_to_open(client, done_job):
    how = client.get("/api/how-it-works").json()
    assert [(s["number"], s["name"], s["if_slow"]) for s in how["plan_stages"]] == [
        (number, stage.name, stage.if_slow) for number, stage in PLAN_STAGES.items()]
    assert done_job in [row["id"] for row in client.get("/api/jobs").json()["items"]]
    inspector = client.get(f"/api/jobs/{done_job}/inspector").json()
    trace = client.get(f"/api/jobs/{done_job}/result").json()["trace"]
    assert len(inspector["stages"]["job"]["rows"]) == len(trace)  # a timeline row per stage
    assert inspector["finished"] is True and inspector["job"]["id"] == done_job


# --- the where-to-tune map --------------------------------------------------------------------


def test_where_to_tune_covers_every_check_and_names_real_knobs():
    assert set(CHECK_NAMES) <= set(WHERE_TO_TUNE)
    assert set(CHECK_ORDER) <= set(WHERE_TO_TUNE)  # the form and standalone checks too
    assert {FORM, STANDALONE} <= set(CHECK_LABELS)
    for knob in knob_names():
        module, _, name = knob.rpartition(".")
        assert hasattr(importlib.import_module(module), name), knob
    assert all(stage in PLAN_STAGES for hint in WHERE_TO_TUNE.values() for stage in hint.stages)


# --- question types, forms and slides ---------------------------------------------------------


def test_the_composer_offers_types_options_forms_and_fifty_questions(client):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    meta = client.get("/api/meta").json()
    assert [qtype["key"] for qtype in meta["question_types"]] == [
        "single", "multi", "true_false", "mixed"]
    assert meta["default_type"] == "single"
    assert meta["options"]["max"] == 6 and meta["n_items"]["max"] == 50
    assert meta["n_items"]["min"] == 1
    assert meta["toggles"]["forms"] is True  # question forms on by default
    assert set(meta["default_mix"]) == {"single", "multi", "true_false"}
    job_id = start_job(client, n_items=50)
    request = client.qgen.library.get_job(job_id).request
    assert request["n_items"] == 50 and request["forms"] is True
    assert request["types"] is None and request["n_options"] == 4


def test_the_composer_checks_types_and_option_counts(client):
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    bad = [({"n_items": 51}, "between 1 and 50"),
           ({"qtype": "multi", "n_options": 2}, "Select all questions take 3 to 6 options."),
           ({"qtype": "single", "n_options": 7}, "Single answer questions take 2 to 6 options."),
           ({"qtype": "mixed", "mix_single": 0, "mix_multi": 0, "mix_true_false": 0},
            "at least one question type"),
           ({"qtype": "essay"}, "Choose a question type."),
           ({"types": ["single", "poem"]}, "Unknown question type")]
    for fields, message in bad:
        response = client.post("/api/jobs", json={"mode": "lesson", "lesson_id": "plants",
                                                  **fields})
        assert message in problem(response, 400, "invalid_request")["detail"], fields
    true_false = start_job(client, qtype="true_false", n_options=2, forms=False)
    request = client.qgen.library.get_job(true_false).request
    assert request["types"] == ["true_false"] and request["forms"] is False
    api_mix = start_job(client, types={"single": 2, "multi": 1, "true_false": 1})
    assert client.qgen.library.get_job(api_mix).request["types"] == {
        "single": 0.5, "multi": 0.25, "true_false": 0.25}


def test_a_mixed_set_shows_every_type_its_tags_and_the_key_spread(client, mixed_job, store):
    job = store.get_job(mixed_job)
    assert job.status == "done", job.error
    assert job.request["types"] == {"single": 0.4, "multi": 0.3, "true_false": 0.3}
    assert job.request["n_options"] == 5 and job.request["forms"] is True
    items = [stored.item for stored in store.items(mixed_job)]
    types = {item.type.value for item in items}
    assert types == {"single", "multi", "true_false"}, types
    multi = next(item for item in items if item.type.value == "multi")
    assert len(multi.answer_indices) == 2 and multi.n_options == 5
    view = set_view(client, mixed_job)
    assert view["types_label"] == \
        "Mixed: 40% single answer, 30% select all, 30% true/false; 5 options"
    assert re.fullmatch(r"Keys: A \d+ · B \d+ · C \d+ · D \d+ · E \d+ · True \d+ · False \d+\.?",
                        view["key_spread"]), view["key_spread"]
    by_type = {item["type"]: item for item in view["items"]}
    assert re.match(r"Select all · \w+ · \w+", by_type["multi"]["tags"])
    assert re.match(r"True or false · \w+ · \w+", by_type["true_false"]["tags"])
    assert len(by_type["multi"]["keys"]) == 2 and by_type["multi"]["answer_index"] is None
    assert by_type["true_false"]["options"] in (["True", "False"], ["ถูก", "ผิด"])


def test_select_all_and_true_false_questions_can_be_edited_and_regenerated(client, mixed_job,
                                                                            store, fakes):
    stored = store.items(mixed_job)
    multi = next(s for s in stored if s.item.type.value == "multi")
    true_false = next(s for s in stored if s.item.type.value == "true_false")
    context = client.get(f"/api/items/{multi.id}").json()["item"]
    assert len(context["options"]) == 5 and context["type"] == "multi"
    base = {"stem": multi.item.stem, "rationale": "Two of them are filed with it.",
            "options": list(multi.item.options)}
    url = f"/api/items/{multi.id}"
    none = problem(client.patch(url, json={**base, "answer_indices": []}), 400, "invalid_request")
    assert none["detail"] == "Tick at least one right answer."
    every = problem(client.patch(url, json={**base, "answer_indices": [0, 1, 2, 3, 4]}), 400,
                    "invalid_request")
    assert every["detail"] == "Leave at least one option wrong."
    saved = client.patch(url, json={**base, "answer_indices": [0, 4]})
    assert saved.status_code == 200 and saved.json()["item"]["answer_indices"] == [0, 4]
    assert saved.json()["item"]["answer_index"] is None  # null for select-all
    assert store.get_item(multi.id).item.answer_indices == [0, 4]

    flipped = 1 - true_false.item.answer_indices[0]
    response = client.patch(f"/api/items/{true_false.id}", json={
        "stem": true_false.item.stem, "answer_index": flipped,
        "rationale": true_false.item.rationale})
    assert response.status_code == 200
    changed = store.get_item(true_false.id).item
    assert changed.answer_indices == [flipped] and changed.options == true_false.item.options
    api = client.patch(f"/api/items/{true_false.id}", json={"is_true": True}).json()
    assert api["item"]["answer_indices"] == [0] and api["item"]["type"] == "true_false"
    run(client)  # the re-checks of the edits

    for target in (multi, true_false):
        task = client.post(f"/api/items/{target.id}/regenerations").json()["task"]
        assert task["kind"] == "regenerate"
        run(client)
        assert client.get(f"/api/tasks/{task['id']}").json()["status"] == "done"
        assert store.get_item(target.id).item.type == target.item.type  # the type stays


def test_exports_carry_every_type_the_form_and_the_instructions(client, mixed_job):
    rows = csv_rows(client, mixed_job)
    assert {row["type"] for row in rows} == {"single", "multi", "true_false"}
    multi = next(row for row in rows if row["type"] == "multi")
    assert multi["option_e"] and ", " in multi["answer"] and "; " in multi["key"]
    assert next(row for row in rows if row["type"] == "true_false")["option_c"] == ""
    assert any(row["form"] for row in rows if row["type"] == "single")
    data = export(client, mixed_job, "json").json()
    single = next(item for item in data["items"] if item["type"] == "single")
    assert single["form"] in FORM_STEMS and len(single["answers"]) == 1
    assert next(item for item in data["items"] if item["type"] == "multi")["answer_index"] is None
    assert data["job"]["types"].startswith("Mixed")
    document = docx.Document(io.BytesIO(export(client, mixed_job, "docx").content))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Choose all that apply." in text and "True or false." in text
    assert re.search(r"Level: (What|Which|Why|How|When|Where|Who|How much|What if) · ", text)


def test_a_slide_deck_question_shows_its_slide(client, store, fakes):
    outcomes = upload(client, ("Plants+Week1.pdf", image_pdf(3), "application/pdf"))
    run(client)
    lesson_id = client.get(f"/api/tasks/{outcomes[0]['extract_task']}").json()["result"][
        "lesson_id"]
    assert store.extraction(lesson_id)["slides"]
    job_id = start_job(client, lesson_id=lesson_id, n_items=2)
    run(client)
    view = load_job_view(store, job_id)
    text = store.get_lesson(lesson_id).text
    for item in view.items:
        start = item.stored.evidence_start
        assert item.page in (1, 3)  # slide 2 is a photo: no text
        assert text.rfind("## Slide", 0, start + 1) == text.find(f"## Slide {item.page}")
    assert [item["page"] for item in set_view(client, job_id)["items"]] == [
        item.page for item in view.items]
    pages = [item["page"] for item in export(client, job_id, "json").json()["items"]]
    assert pages == [item.page for item in view.items]
    # a lesson that is not a slide deck has no slide numbers
    upload(client, ("plants.json", lesson_json("plants", PLANTS)))
    other = start_job(client, n_items=2)
    run(client)
    assert all(item.page is None for item in load_job_view(store, other).items)


# --- quiz platform exports --------------------------------------------------------------------


def test_moodle_xml_parses_back_with_every_type(client, mixed_job, store):
    response = export(client, mixed_job, "moodle")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/xml")
    assert f'filename="qgen-job-{mixed_job}-moodle.xml"' in response.headers[
        "content-disposition"]
    quiz = ET.fromstring(response.content)
    questions = quiz.findall("question")
    assert questions[0].get("type") == "category"
    category = questions[0].find("category/text").text
    assert category == f"$course$/top/Thai-QGen/Plants (set {mixed_job})"
    items = [stored.item for stored in store.items(mixed_job)]
    assert len(questions) == len(items) + 1
    for question, item in zip(questions[1:], items):
        assert moodle_text(question.find("questiontext")) == item.stem
        assert moodle_text(question.find("generalfeedback")) == item.rationale
        answers = question.findall("answer")
        grades = [float(answer.get("fraction")) for answer in answers]
        if item.type.value == "true_false":
            assert question.get("type") == "truefalse"
            assert [answer.find("text").text for answer in answers] == ["true", "false"]
            assert grades == ([100, 0] if item.is_true else [0, 100])
            continue
        assert question.get("type") == "multichoice"
        assert [moodle_text(answer) for answer in answers] == item.options
        if item.type.value == "single":
            assert question.find("single").text == "true"
            assert grades == [100 if i == item.answer_index else 0 for i in range(item.n_options)]
        else:
            assert question.find("single").text == "false"
            assert abs(sum(g for g in grades if g > 0) - 100) < 0.001
            assert abs(sum(g for g in grades if g < 0) + 100) < 0.001
            assert [i for i, g in enumerate(grades) if g > 0] == item.answer_indices


def test_gift_is_valid_and_escapes_its_special_characters(client, mixed_job, store):
    single = next(s for s in store.items(mixed_job) if s.item.type.value == "single")
    edited = client.patch(f"/api/items/{single.id}", json={"stem": SPECIAL})
    assert edited.status_code == 200, edited.text
    response = export(client, mixed_job, "gift")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/plain")
    content = response.content.decode("utf-8")
    assert f"$CATEGORY: $course$/top/Thai-QGen/Plants (set {mixed_job})" in content
    assert "\\{curly\\} \\= \\#1 \\~ tilde \\\\ back?" in content
    questions = parse_gift(content)
    items = [stored.item for stored in store.items(mixed_job)]
    assert len(questions) == len(items)
    for question, item in zip(questions, items):
        assert question["stem"] == item.stem and question["feedback"] == item.rationale
        answers = [answer.strip() for answer in question["answers"]]
        if item.type.value == "true_false":
            assert answers == ["TRUE" if item.is_true else "FALSE"]
            continue
        assert answers[0] == "" and question["signs"][0] is None
        if item.type.value == "single":
            assert answers[1:] == item.options
            assert question["signs"][1:] == ["=" if i == item.answer_index else "~"
                                             for i in range(item.n_options)]
        else:
            weights = [float(answer.split("%")[1]) for answer in answers[1:]]
            assert [answer.split("%", 2)[2] for answer in answers[1:]] == item.options
            assert set(question["signs"][1:]) == {"~"}
            assert [i for i, w in enumerate(weights) if w > 0] == item.answer_indices
            assert abs(sum(w for w in weights if w > 0) - 100) < 0.001


def test_the_kahoot_sheet_follows_the_template_and_names_what_is_left_out(client, done_job,
                                                                           mixed_job, store):
    first = store.items(done_job)[0]
    assert client.patch(f"/api/items/{first.id}",
                        json={"stem": "Which one? " + "x" * 125}).status_code == 200
    response = export(client, done_job, "kahoot")
    assert response.status_code == 200
    assert f'filename="qgen-job-{done_job}-kahoot.xlsx"' in response.headers["content-disposition"]
    sheets = xlsx_cells(response.content)
    kahoot, left = sheets["Kahoot"], sheets["Left out"]
    assert kahoot["B8"] == "Question - max 120 characters" and kahoot["F8"].startswith("Answer 4")
    items = [stored.item for stored in store.items(done_job)][1:]
    for row, item in enumerate(items, 9):
        assert kahoot[f"A{row}"] == row - 8 and kahoot[f"B{row}"] == item.stem
        assert [kahoot[f"{col}{row}"] for col in "CDEF"] == item.options
        assert kahoot[f"G{row}"] == 30 and kahoot[f"H{row}"] == str(item.answer_index + 1)
    assert f"A{9 + len(items)}" not in kahoot
    assert left["C2"] == "the question has 136 characters; Kahoot takes 120" and left["B2"] == 1

    sheets = xlsx_cells(export(client, mixed_job, "kahoot").content)
    stored = [s.item for s in store.items(mixed_job)]
    true_false = [item for item in stored if item.type.value == "true_false"]
    kahoot = sheets["Kahoot"]
    assert [kahoot[f"B{row}"] for row in range(9, 9 + len(true_false))] == [
        item.stem for item in true_false]  # two answers fit; five do not
    assert kahoot["E9" if "E9" in kahoot else "C9"] in ("True", "False", "ถูก", "ผิด")
    reasons = [value for ref, value in sheets["Left out"].items() if ref.startswith("C")][1:]
    assert reasons == ["5 options; Kahoot takes 2 to 4"] * (len(stored) - len(true_false))


def test_the_export_menu_offers_the_quiz_platforms(client, done_job):
    formats = {fmt["key"]: fmt for fmt in client.get("/api/meta").json()["export_formats"]}
    for key, label in (("moodle", "Moodle XML"), ("gift", "GIFT"), ("kahoot", "Kahoot")):
        assert label in formats[key]["label"], key
        assert export(client, done_job, key).status_code == 200, key
    problem(export(client, done_job, "quizlet"), 404, "not_found")
