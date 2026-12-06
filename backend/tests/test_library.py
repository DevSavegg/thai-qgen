"""
Tests for qgen.library: lessons and chunks, re-chunking, jobs and their status changes, items and
edits, and use from several threads. Every test uses its own SQLite file in a temp folder.

    uv run pytest backend/tests/test_library.py -q -p no:cacheprovider
"""

import sqlite3
import threading

import pytest

from qgen import library as library_module
from qgen import pipeline
from qgen.checks import CheckResult
from qgen.library import (
    DONE,
    FAILED,
    QUEUED,
    RUNNING,
    Library,
    NewItem,
    check_lesson_id,
    slugify,
    text_sha256,
)
from qgen.schema import MCQItem
from qgen.text import normalize, words

LESSON = (
    "# Plants\n\n"
    "## Leaves\n\n"
    "Photosynthesis takes place in the chloroplasts of leaf cells. Chlorophyll absorbs mostly red "
    "and blue light. The process releases oxygen as a by-product.\n\n"
    "## Roots\n\n"
    "Roots absorb water and minerals from the soil. Root hairs increase the surface area for "
    "absorption. Some roots store food such as starch."
)

THAI_LESSON = (
    "# พืช\n\n"
    "การสังเคราะห์ด้วยแสงเกิดขึ้นในคลอโรพลาสต์ของเซลล์ใบ คลอโรฟิลล์ดูดกลืนแสงสีแดงและสีน้ำเงิน\n\n"
    "## ราก\n\n"
    "รากดูดน้ำและแร่ธาตุจากดิน ขนรากช่วยเพิ่มพื้นที่ผิวในการดูดซึม"
)


def mcq(stem="Which gas does the process give off?", key="oxygen"):
    options = [key, "nitrogen", "hydrogen", "methane"]
    return MCQItem(bloom="remember", difficulty="easy", evidence="The process releases oxygen.",
                   stem=stem, options=options, answer_index=0, rationale="The excerpt says so.")


@pytest.fixture
def lib(tmp_path):
    with Library(tmp_path / "library.sqlite") as store:
        yield store


@pytest.fixture
def small_chunks(monkeypatch):
    """Two chunks per lesson (title + Leaves, Roots), read from the pipeline at call time."""
    monkeypatch.setattr(pipeline, "CHUNK_MAX_TOKENS", 60)
    monkeypatch.setattr(pipeline, "CHUNK_MIN_TOKENS", 20)


# --- lessons and chunks ----------------------------------------------------------------------


def test_add_lesson_stores_normalized_text_chunks_and_words(lib, small_chunks):
    lesson, created = lib.add_lesson(LESSON + "\n\n\n", source="plants.md")
    assert created and lesson.id == "plants" and lesson.title == "Plants" and lesson.lang == "en"
    assert lesson.text == normalize(LESSON) and lesson.sha256 == text_sha256(lesson.text)
    assert (lesson.chunk_max_tokens, lesson.chunk_min_tokens) == (60, 20)
    chunks = lib.chunks("plants")
    assert len(chunks) == lesson.n_chunks == 2
    assert all(chunk.text == lesson.text[chunk.start:chunk.end] for chunk in chunks)
    assert [chunk.heading for chunk in chunks] == ["Plants", "Roots"]
    assert lib.chunk_words("plants") == [words(chunk.text, "en") for chunk in chunks]
    row_id = lib.chunk_id("plants", 1)
    assert lib.get_chunk(row_id) == chunks[1] and lib.chunk_id("plants", 9) is None


def test_the_same_text_twice_returns_the_stored_lesson(lib):
    first, created = lib.add_lesson(LESSON, source="a.md")
    again, created_again = lib.add_lesson(LESSON.replace("\n\n", "\n\n\n"), source="b.md")
    assert created and not created_again and again == first
    assert lib.find_lesson(LESSON) == first and len(lib.list_lessons()) == 1


def test_ids_come_from_the_file_name_and_get_a_suffix_when_taken(lib):
    a, _ = lib.add_lesson(LESSON, source="Unit 1 - Plants.docx")
    b, _ = lib.add_lesson(LESSON + " More.", source="unit-1-plants.pdf")
    c, _ = lib.add_lesson(THAI_LESSON, source="บทที่ 1 พืช.txt")
    assert a.id == "unit-1-plants" and b.id == "unit-1-plants-2"
    assert c.id == "บทที่-1-พืช" and c.lang == "th" and c.title == "พืช"
    d, _ = lib.add_lesson("Rivers carry sand.", title="Rivers & Seas")
    assert d.id == "rivers-seas"


def test_a_given_id_must_be_free_and_well_formed(lib):
    lib.add_lesson(LESSON, lesson_id="en-plants")
    with pytest.raises(ValueError, match="taken"):
        lib.add_lesson("Another text.", lesson_id="en-plants")
    with pytest.raises(ValueError, match="#"):
        lib.add_lesson("Another text.", lesson_id="a#b")
    with pytest.raises(ValueError, match="empty"):
        lib.add_lesson("  \n ")
    with pytest.raises(ValueError, match="lang"):
        lib.add_lesson("Text.", lang="fr")


def test_slugify_and_check_lesson_id():
    assert slugify("  Photosynthesis (Grade 10)!! ") == "photosynthesis-grade-10"
    assert slugify("###") == "lesson" and slugify("การสังเคราะห์ด้วยแสง") == "การสังเคราะห์ด้วยแสง"
    assert len(slugify("x" * 500)) == library_module.MAX_LESSON_ID_LENGTH
    assert check_lesson_id("th-cell") == "th-cell"
    for bad in ("", "a b", "x" * 81):
        with pytest.raises(ValueError):
            check_lesson_id(bad)


def test_list_and_delete_lessons_and_the_revision(lib, small_chunks):
    start = lib.revision()
    lib.add_lesson(LESSON, lesson_id="plants")
    lib.add_lesson(THAI_LESSON, lesson_id="th-plants")
    assert lib.revision() == start + 2
    listed = lib.list_lessons()
    assert [info.id for info in listed] == ["plants", "th-plants"]
    assert listed[0].chars == len(normalize(LESSON)) and not hasattr(listed[0], "text")
    assert lib.delete_lesson("plants") and not lib.delete_lesson("plants")
    assert lib.get_lesson("plants") is None and lib.chunks("plants") == []
    assert lib.revision() == start + 3


def test_ensure_chunking_rechunks_only_when_the_sizes_changed(lib, monkeypatch):
    lesson, _ = lib.add_lesson(LESSON, lesson_id="plants")
    assert lesson.n_chunks == 1 and not lib.ensure_chunking("plants")
    revision = lib.revision()
    monkeypatch.setattr(pipeline, "CHUNK_MAX_TOKENS", 60)
    monkeypatch.setattr(pipeline, "CHUNK_MIN_TOKENS", 20)
    assert lib.ensure_chunking("plants")
    assert lib.get_lesson("plants").n_chunks == 2 and lib.revision() == revision + 1
    assert not lib.ensure_chunking("plants")
    with pytest.raises(ValueError, match="unknown"):
        lib.ensure_chunking("nope")


# --- jobs --------------------------------------------------------------------------------------


def test_a_job_goes_queued_running_done(lib):
    job_id = lib.create_job("topic", {"topic": "roots", "n_items": 4})
    job = lib.get_job(job_id)
    assert job.status == QUEUED and job.request == {"topic": "roots", "n_items": 4}
    assert job.started_at is None and job.result is None
    with pytest.raises(ValueError, match="not running"):
        lib.update_progress(job_id, 0.5, "early")

    claimed = lib.claim_job()
    assert claimed.id == job_id and claimed.status == RUNNING and claimed.started_at
    assert lib.claim_job() is None and lib.claim_job(job_id) is None
    lib.update_progress(job_id, 1.7, "generate: call 2/2")
    assert lib.get_job(job_id).progress == 1.0 and lib.get_job(job_id).message.startswith("generate")

    lib.finish_job(job_id, {"summary": {"n_passed": 3}, "text": "ไทย"})
    done = lib.get_job(job_id)
    assert done.status == DONE and done.progress == 1.0 and done.finished_at
    assert done.result == {"summary": {"n_passed": 3}, "text": "ไทย"}
    with pytest.raises(ValueError):
        lib.fail_job(job_id, "too late")
    with pytest.raises(ValueError):
        lib.finish_job(job_id, {})


def test_failing_jobs_and_listing(lib):
    first = lib.create_job("lesson", {"lesson_id": "x"})
    second = lib.create_job("topic", {"topic": "y"})
    lib.fail_job(first, "ValueError: unknown lesson")
    assert lib.get_job(first).status == FAILED and lib.get_job(first).error.startswith("ValueError")
    listed = lib.list_jobs()
    assert [job.id for job in listed] == [second, first] and all(j.result is None for j in listed)
    assert [job.id for job in lib.list_jobs(status=FAILED)] == [first]
    assert lib.claim_job().id == second
    with pytest.raises(ValueError):
        lib.create_job("essay", {})
    with pytest.raises(ValueError):
        lib.list_jobs(status="paused")


def test_each_queued_job_is_claimed_by_exactly_one_thread(lib):
    job_ids = {lib.create_job("topic", {"topic": f"t{i}"}) for i in range(12)}
    claimed: list[int] = []
    lock = threading.Lock()

    def worker():
        while (job := lib.claim_job()) is not None:
            with lock:
                claimed.append(job.id)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(claimed) == sorted(job_ids)


def test_another_thread_sees_writes_and_wal_is_on(lib):
    job_id = lib.create_job("topic", {"topic": "roots"})
    lib.claim_job(job_id)
    seen = {}

    def other_thread():
        lib.update_progress(job_id, 0.25, "from the worker")
        seen["progress"] = lib.get_job(job_id).progress
        seen["mode"] = lib._conn().execute("PRAGMA journal_mode").fetchone()[0]

    thread = threading.Thread(target=other_thread)
    thread.start()
    thread.join()
    assert seen == {"progress": 0.25, "mode": "wal"}
    assert lib.get_job(job_id).message == "from the worker"


# --- items -------------------------------------------------------------------------------------


def test_items_link_to_their_lesson_and_chunk_and_keep_positions(lib, small_chunks):
    lib.add_lesson(LESSON, lesson_id="plants")
    job_id = lib.create_job("topic", {"topic": "roots"})
    checks = [CheckResult("evidence", True, "reject", "found", 1.0)]
    ids = lib.add_items(job_id, [
        NewItem(mcq(), checks, True, "plants", 1, 10, 40),
        NewItem(mcq("What do roots take up?", "water"), [{"name": "evidence", "passed": False,
                                                          "severity": "reject"}], False, "gone", 0),
    ])
    more = lib.add_items(job_id, [NewItem(mcq("Third?"), [], True)])
    items = lib.items(job_id)
    assert [item.id for item in items] == ids + more and [i.position for i in items] == [0, 1, 2]
    first = items[0]
    assert first.lesson_id == "plants" and first.chunk_index == 1
    assert first.chunk_id == lib.chunk_id("plants", 1)
    assert first.checks[0]["name"] == "evidence" and first.passed and not first.edited
    assert (first.evidence_start, first.evidence_end) == (10, 40) and first.item == first.original
    assert items[1].lesson_id is None and items[1].chunk_id is None and not items[1].passed
    with pytest.raises(ValueError, match="unknown job"):
        lib.add_items(999, [])


def test_edit_keeps_the_original_and_regenerate_replaces_both(lib):
    job_id = lib.create_job("topic", {"topic": "gas"})
    (item_id,) = lib.add_items(job_id, [NewItem(mcq(), [], True)])
    edited = lib.edit_item(item_id, {**mcq().model_dump(), "stem": "Which gas is released?"})
    assert edited.edited and edited.item.stem == "Which gas is released?"
    assert edited.original.stem == "Which gas does the process give off?"
    reverted = lib.edit_item(item_id, mcq(), passed=False)
    assert not reverted.edited and not reverted.passed

    new = mcq("What is released?", "O2")
    regenerated = lib.replace_item(item_id, new, [CheckResult("evidence", True, "reject")], True,
                                   evidence_start=3, evidence_end=9)
    assert regenerated.item == regenerated.original == new and not regenerated.edited
    assert regenerated.checks[0]["passed"] and regenerated.evidence_start == 3
    with pytest.raises(ValueError):
        lib.edit_item(12345, mcq())
    with pytest.raises(Exception):
        lib.edit_item(item_id, {"stem": "missing fields"})


def test_delete_is_a_mark_and_can_be_undone(lib):
    job_id = lib.create_job("topic", {"topic": "gas"})
    first, second = lib.add_items(job_id, [NewItem(mcq(), [], True), NewItem(mcq("B?"), [], True)])
    lib.delete_item(first)
    assert [item.id for item in lib.items(job_id)] == [second]
    assert [item.id for item in lib.items(job_id, include_deleted=True)] == [first, second]
    assert lib.get_item(first).deleted
    lib.restore_item(first)
    assert len(lib.items(job_id)) == 2
    with pytest.raises(ValueError):
        lib.delete_item(999)


def test_item_history_records_runs_per_item_and_job(lib):
    job_id = lib.create_job("topic", {"topic": "gas"})
    first, second = lib.add_items(job_id, [NewItem(mcq(), [], True), NewItem(mcq("B?"), [], True)])
    lib.add_item_history(first, "regenerate", {"round": 50, "stem": "ออกซิเจน"})
    lib.add_item_history(second, "recheck", {"passed": False})
    lib.add_item_history(first, "recheck", {"passed": True})
    assert [entry.kind for entry in lib.item_history(item_id=first)] == ["regenerate", "recheck"]
    entries = lib.item_history(job_id=job_id)
    assert [entry.item_id for entry in entries] == [first, second, first]
    assert entries[0].data == {"round": 50, "stem": "ออกซิเจน"} and entries[0].job_id == job_id
    assert lib.item_history(job_id=job_id + 1) == [] and len(lib.item_history()) == 3
    with pytest.raises(ValueError, match="kind"):
        lib.add_item_history(first, "rewrite", {})
    with pytest.raises(ValueError, match="unknown item"):
        lib.add_item_history(999, "recheck", {})


def test_a_library_file_made_before_item_history_gets_the_table(tmp_path):
    path = tmp_path / "old.sqlite"
    with Library(path) as store:
        store._conn().execute("DROP TABLE item_history")
    with Library(path) as again:
        job_id = again.create_job("topic", {"topic": "gas"})
        (item_id,) = again.add_items(job_id, [NewItem(mcq(), [], True)])
        again.add_item_history(item_id, "recheck", {})
        assert len(again.item_history(item_id=item_id)) == 1


def test_deleting_a_lesson_keeps_its_items_without_the_links(lib, small_chunks):
    lib.add_lesson(LESSON, lesson_id="plants")
    job_id = lib.create_job("lesson", {"lesson_id": "plants"})
    (item_id,) = lib.add_items(job_id, [NewItem(mcq(), [], True, "plants", 0)])
    lib.delete_lesson("plants")
    item = lib.get_item(item_id)
    assert item.lesson_id is None and item.chunk_id is None and item.item == mcq()


# --- the file ----------------------------------------------------------------------------------


def test_the_file_persists_and_a_wrong_schema_version_is_refused(tmp_path):
    path = tmp_path / "lib" / "library.sqlite"
    with Library(path) as store:
        store.add_lesson(LESSON, lesson_id="plants")
    with Library(path) as again:
        assert again.get_lesson("plants").title == "Plants"
        again._conn().execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    with pytest.raises(ValueError, match="schema version 99"):
        Library(path)


def test_memory_databases_and_use_after_close_are_refused(tmp_path):
    with pytest.raises(ValueError, match="file"):
        Library(":memory:")
    store = Library(tmp_path / "x.sqlite")
    store.close()
    with pytest.raises(sqlite3.ProgrammingError):
        store.list_lessons()


def test_a_lessons_extraction_record_is_stored_replaced_and_deleted_with_it(lib):
    lesson, _ = lib.add_lesson("# Rivers\n\nRivers carry sand to the sea.", source="rivers.pdf")
    assert lib.extraction(lesson.id) is None
    record = {"format": "pdf", "pages": 3, "ocr_pages": 1, "ocr_model": "m",
              "page_info": [{"number": 1, "method": "ocr", "chars": 12}], "source": "rivers.pdf"}
    lib.set_extraction(lesson.id, record)
    assert lib.extraction(lesson.id) == record
    lib.set_extraction(lesson.id, {**record, "ocr_pages": 2})
    assert lib.extraction(lesson.id)["ocr_pages"] == 2
    with pytest.raises(ValueError, match="unknown lesson"):
        lib.set_extraction("nope", record)
    with pytest.raises(TypeError):
        lib.set_extraction(lesson.id, {"bad": object()})
    lib.delete_lesson(lesson.id)
    assert lib.extraction(lesson.id) is None
    count = lib._conn().execute("SELECT count(*) FROM lesson_extraction").fetchone()[0]
    assert count == 0


def test_an_older_library_file_gets_the_extraction_table(tmp_path):
    path = tmp_path / "old.sqlite"
    with Library(path) as old:
        old._conn().execute("DROP TABLE lesson_extraction")
        lesson, _ = old.add_lesson("Soil holds water between its grains.", source="soil.txt")
    with Library(path) as reopened:
        assert reopened.extraction(lesson.id) is None
        reopened.set_extraction(lesson.id, {"format": "txt"})
        assert reopened.extraction(lesson.id) == {"format": "txt"}
