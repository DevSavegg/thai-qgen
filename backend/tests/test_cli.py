"""
Tests for qgen.cli, the `qgen` command: lesson loading (files and uploaded bytes), `chunk`,
`generate` with a fake generator (no verifier, no embedder), including the --out JSON and a job
whose calls all fail, the library commands (`ingest`, `lessons`, `search`, `generate --library`)
on a temp library with a fake embedder, and `serve` handing its options to the app. No network,
no GPU.

    uv run pytest backend/tests/test_cli.py -q -p no:cacheprovider
"""

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from qgen import cli, pipeline
from qgen.library import Library
from qgen.llm import LLMError, LLMResult
from qgen.pipeline import JobRequest, JobResult, StageTrace

ROOT = Path(__file__).resolve().parents[2]
TEST_LESSON = ROOT / "data" / "test" / "lessons" / "en-photosynthesis.json"

LESSON = (
    "# Plants\n\n"
    "Photosynthesis takes place in the chloroplasts of leaf cells. The process releases oxygen as "
    "a by-product. Roots absorb water and minerals from the soil."
)


def item(stem, key, distractors, evidence):
    return {"bloom": "remember", "difficulty": "easy", "evidence": evidence, "stem": stem,
            "correct_answer": key, "distractors": list(distractors),
            "rationale": "The excerpt says so."}


OXYGEN = item("Which gas does the process give off?", "oxygen", ["nitrogen", "hydrogen", "methane"],
              "The process releases oxygen as a by-product.")
ROOTS = item("What do roots take up from the soil?", "water and minerals",
             ["sugar and starch", "oxygen and light", "salt and sand"],
             "Roots absorb water and minerals from the soil.")


class FakeGenerator:
    """Answers each call with the next scripted reply: a list of items or an exception."""

    model = "fake-gen"

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(json.dumps({"items": reply}), self.model, 100, 50, 1.0,
                         {"load_s": 0.1, "prompt_s": 0.2, "generate_s": 0.5, "total_s": 0.8})


@pytest.fixture
def lesson_file(tmp_path):
    path = tmp_path / "plants.json"
    path.write_text(json.dumps({"id": "plants", "title": "Plants", "lang": "en", "text": LESSON}),
                    encoding="utf-8")
    return path


@pytest.fixture
def fake_generator(monkeypatch):
    """Replaces the generator the job would build; the verifier and embedder must stay off."""
    def install(replies):
        generator = FakeGenerator(replies)
        monkeypatch.setattr(pipeline, "make_generator", lambda request: generator)
        return generator

    def refuse(request):
        raise AssertionError("a test tried to build a real verifier or embedder")

    monkeypatch.setattr(pipeline, "make_verifier",
                        lambda request: None if request.verifier is None else refuse(request))
    monkeypatch.setattr(pipeline, "make_embedder",
                        lambda request: None if request.embedder is None else refuse(request))
    return install


def test_load_lesson_reads_a_test_lesson_json_and_a_markdown_file(tmp_path):
    lesson = cli.load_lesson(TEST_LESSON)
    assert lesson.lesson_id == "en-photosynthesis" and lesson.lang == "en" and lesson.text
    markdown = tmp_path / "notes.md"
    markdown.write_text("# Rivers\n\nRivers carry sand to the sea.", encoding="utf-8")
    loaded = cli.load_lesson(markdown)
    assert loaded.lesson_id == "notes" and loaded.title == "Rivers" and loaded.info["format"] == "md"


def test_a_json_file_without_text_is_refused(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"id": "x"}), encoding="utf-8")
    assert cli.main(["chunk", str(bad)]) == 1
    assert "not a lesson JSON" in capsys.readouterr().err


def test_chunk_prints_the_chunk_table(capsys):
    assert cli.main(["chunk", str(TEST_LESSON), "--max-tokens", "300", "--min-tokens", "100"]) == 0
    out = capsys.readouterr().out
    assert "en-photosynthesis.json" in out and "chunks (max_tokens 300, min_tokens 100)" in out
    assert "tokens" in out and "offsets" in out


def test_generate_prints_items_checks_and_trace_and_writes_the_result(lesson_file, tmp_path,
                                                                      fake_generator, capsys):
    fake_generator([[OXYGEN, ROOTS]])
    out = tmp_path / "result.json"

    status = cli.main(["generate", str(lesson_file), "-n", "2", "--verifier", "none",
                       "--embedder", "none", "--out", str(out), "--quiet"])

    assert status == 0
    printed = capsys.readouterr().out
    assert "Q: Which gas does the process give off?" in printed and "<- key" in printed
    assert "evidence +" in printed and "Passed 2 of 2 planned items" in printed
    for stage in ("extract", "normalize", "chunk", "plan", "generate", "check", "total"):
        assert stage in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["source"] == "plants.json" and data["summary"]["n_passed"] == 2
    assert {"request", "summary", "text", "chunks", "slots", "items", "attempts", "calls",
            "trace"} <= set(data)
    assert data["trace"][0]["name"] == "extract"


def test_generate_when_every_call_fails_names_the_model_and_the_missing_items(lesson_file,
                                                                            fake_generator, capsys):
    down = LLMError("can't reach the server")
    fake_generator([down])

    assert cli.main(["generate", str(lesson_file), "-n", "2", "--verifier", "none",
                     "--embedder", "none", "--quiet"]) == 0
    printed = capsys.readouterr().out
    assert "no usable item" in printed and "can't reach the server" in printed
    assert "fake-gen: 1 calls, 1 failed" in printed
    assert "Passed 0 of 2 planned items" in printed


def test_summary_warns_when_kept_items_lack_verifier_checks():
    request = JobRequest(text="x", lesson_id="x", verifier="gemma")
    result = JobResult("x", "en", [], [], [], [], [StageTrace("check", 0.0, {})], request=request)
    result.summary = lambda: {"n_passed": 1, "n_planned": 1, "n_passed_first_round": 1,
                              "n_with_item": 1, "n_unverified": 1, "key_longest_share": None,
                              "first_round_checks": {}, "checks": {}}
    assert "1 kept items have no verifier checks" in cli.format_summary(result)


def test_describe_stage_covers_every_stage_kind():
    generation = {"model": "m", "calls": 1, "failed_calls": 0, "prompt_tokens": 10,
                  "completion_tokens": 5, "tokens_per_s": 2.5, "load_s": 0.1, "items_valid": 1,
                  "items_requested": 1}
    check = {"verifier": None, "embedder": None, "items_passed": 1, "items_in": 1,
             "stats": {"verifier_calls": 0}}
    stages = [
        StageTrace("extract", 0.1, {"format": "pdf", "chars": 1000, "pages": 3}),
        StageTrace("normalize", 0.1, {"lang": "th", "lang_given": False, "chars": 10}),
        StageTrace("chunk", 0.1, {"chunks": 2, "tokens_min": 1, "tokens_mean": 2.0, "tokens_max": 3}),
        StageTrace("retrieve", 0.1, {"error": "down"}),
        StageTrace("plan", 0.1, {"strategy": "spread", "slots": 2, "chunks_covered": 2}),
        StageTrace("generate", 0.1, generation),
        StageTrace("check", 0.1, check),
        StageTrace("repair-1", 0.1, {"slots": [0], "generate": generation, "check": check,
                                     "improved": 1, "passing_after": 2}),
    ]
    lines = [cli.describe_stage(stage) for stage in stages]
    assert lines[0] == "pdf, 1,000 chars, 3 pages" and lines[1] == "th (detected), 10 chars"
    assert lines[3] == "failed: down" and "2.5 tok/s" in lines[5]
    assert "no verifier + no embedder: 1/1 passed" in lines[6] and "improved 1" in lines[7]
    assert "total" in cli.format_trace(stages)


# --- the library commands ----------------------------------------------------------------------

SOIL = ("# Soil\n\nSoil holds water between its grains. Earthworms mix the soil and dig tunnels. "
        "Clay soil keeps more water than sandy soil.")


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing no word get cosine 0."""

    model = "fake-embed"

    def _vectors(self, texts):
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 256] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def embed_documents(self, texts):
        return self._vectors(texts)

    def embed_queries(self, texts):
        return self._vectors(texts)

    def close(self):
        pass


@pytest.fixture
def two_lessons(tmp_path, lesson_file):
    soil = tmp_path / "soil.json"
    soil.write_text(json.dumps({"id": "soil", "title": "Soil", "lang": "en", "text": SOIL}),
                    encoding="utf-8")
    return [lesson_file, soil]


def test_ingest_lessons_and_a_bm25_search(tmp_path, two_lessons, capsys):
    library = tmp_path / "lib"
    bad = tmp_path / "notes.xyz"
    bad.write_text("not a lesson", encoding="utf-8")
    args = ["--embedder", "none", "--library-dir", str(library)]
    assert cli.main(["ingest", *map(str, two_lessons), str(bad), *args]) == 1
    printed = capsys.readouterr().out
    assert "added plants (en, 1 chunks" in printed and "added soil" in printed
    assert "notes.xyz: skipped" in printed
    assert cli.main(["ingest", str(two_lessons[0]), *args]) == 0
    assert "already in the library: plants" in capsys.readouterr().out

    assert cli.main(["lessons", "--library-dir", str(library)]) == 0
    listing = capsys.readouterr().out
    assert "plants" in listing and "Soil (soil.json)" in listing and "2 lessons, 2 chunks" in listing

    assert cli.main(["search", "earthworms in clay soil", "--mode", "bm25", "-k", "2",
                     "--library-dir", str(library)]) == 0
    printed = capsys.readouterr().out
    assert "2 hits from 2 chunks of all lessons, bm25" in printed
    assert re.search(r"^\s+1\s+\S+\s+1 \(", printed, re.MULTILINE) and "soil#0" in printed


def test_ingest_indexes_and_a_hybrid_search_shows_both_ranks(tmp_path, two_lessons, monkeypatch,
                                                             capsys):
    monkeypatch.setattr(cli, "Embedder", lambda model, base_url: FakeEmbedder())
    library = tmp_path / "lib"
    assert cli.main(["ingest", *map(str, two_lessons), "--library-dir", str(library)]) == 0
    assert "embedded 1 chunks with fake-embed" in capsys.readouterr().out
    assert cli.main(["search", "chloroplasts release oxygen", "--lesson", "plants",
                     "--library-dir", str(library)]) == 0
    printed = capsys.readouterr().out
    assert "hybrid (RRF k" in printed and "with fake-embed" in printed
    assert "0 chunks embedded first" in printed and "of plants" in printed
    assert "1 (" in printed.split("chunk / heading")[1]


def test_lessons_on_an_empty_library_and_bad_searches(tmp_path, capsys):
    library = tmp_path / "empty"
    assert cli.main(["lessons", "--library-dir", str(library)]) == 0
    assert "no lessons" in capsys.readouterr().out
    assert cli.main(["search", "x", "--embedder", "none", "--library-dir", str(library)]) == 1
    assert "needs an embedder" in capsys.readouterr().err
    assert cli.main(["search", "x", "--mode", "bm25", "--lesson", "nope",
                     "--library-dir", str(library)]) == 1
    assert "unknown lesson" in capsys.readouterr().err


def test_generate_from_the_library_on_a_topic_records_the_job(tmp_path, two_lessons,
                                                              fake_generator, capsys):
    library = tmp_path / "lib"
    cli.main(["ingest", *map(str, two_lessons), "--embedder", "none", "--library-dir", str(library)])
    capsys.readouterr()
    fake_generator([[OXYGEN, ROOTS]])
    out = tmp_path / "topic.json"

    status = cli.main(["generate", "--library", "--topic", "roots water oxygen chloroplasts",
                       "-n", "2", "--lesson", "plants", "--mode", "bm25", "--verifier", "none",
                       "--embedder", "none", "--repair-rounds", "0", "--library-dir", str(library),
                       "--out", str(out), "--quiet"])

    assert status == 0
    printed = capsys.readouterr().out
    assert "Topic 'roots water oxygen chloroplasts' (job 1)" in printed
    assert "Items planned per lesson: plants 2" in printed and "Q: Which gas" in printed
    assert "Passed 2 of 2 planned items" in printed and "lesson plants" in printed
    assert "weights from the library search, 1 chunks" in printed and "merge" in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["kind"] == "topic" and data["job_id"] == 1 and len(data["items"]) == 2
    with Library(library / "library.sqlite") as store:
        job = store.get_job(1)
        assert job.status == "done" and job.kind == "topic"
        assert [item.lesson_id for item in store.items(1)] == ["plants", "plants"]


def test_generate_from_the_library_on_one_whole_lesson(tmp_path, two_lessons, fake_generator,
                                                       capsys):
    library = tmp_path / "lib"
    cli.main(["ingest", *map(str, two_lessons), "--embedder", "none", "--library-dir", str(library)])
    fake_generator([[OXYGEN, ROOTS]])
    assert cli.main(["generate", "--library", "--lesson", "plants", "-n", "2", "--verifier",
                     "none", "--embedder", "none", "--library-dir", str(library), "--quiet"]) == 0
    printed = capsys.readouterr().out
    assert "library lesson plants (job 1)" in printed and "Passed 2 of 2 planned items" in printed
    with Library(library / "library.sqlite") as store:
        assert store.get_job(1).kind == "lesson" and len(store.items(1)) == 2


@pytest.mark.parametrize("argv, message", [
    (["generate"], "needs a lesson file"),
    (["generate", "x.json", "--library"], "not both"),
    (["generate", "x.json", "--lesson", "plants"], "--library only"),
    (["generate", "--library", "--topic", "x", "--lang", "th"], "--lang does not apply"),
    (["generate", "--library", "--topic", "x", "--lesson", "nope"], "unknown lesson"),
    (["generate", "--library", "--lesson", "plants", "--lesson", "soil"], "exactly one"),
])
def test_generate_option_mistakes_exit_with_a_message(tmp_path, two_lessons, argv, message,
                                                      capsys):
    library = tmp_path / "lib"
    cli.main(["ingest", *map(str, two_lessons), "--embedder", "none", "--library-dir", str(library)])
    capsys.readouterr()
    assert cli.main([*argv, "--library-dir", str(library)]) == 1
    assert message in capsys.readouterr().err
    with Library(library / "library.sqlite") as store:
        assert store.list_jobs() == []


def test_generate_from_an_empty_library_says_so(tmp_path, capsys):
    assert cli.main(["generate", "--library", "--topic", "x",
                     "--library-dir", str(tmp_path / "none")]) == 1
    assert "no lessons" in capsys.readouterr().err


def test_load_lesson_bytes_reads_uploads_like_files():
    data = ("\ufeff" + json.dumps({"id": "plants", "title": "Plants", "text": LESSON})).encode()
    lesson = cli.load_lesson_bytes(data, r"C:\uploads\plants.json")  # a BOM, a Windows path
    assert lesson.lesson_id == "plants" and lesson.source == "plants.json" and lesson.lang == "en"
    notes = cli.load_lesson_bytes(b"# Rivers\n\nRivers carry sand to the sea.", "notes.md")
    assert notes.lesson_id == "notes" and notes.title == "Rivers" and notes.info["format"] == "md"
    with pytest.raises(ValueError, match="not UTF-8 JSON"):
        cli.load_lesson_bytes(b"{not json", "bad.json")


def test_serve_runs_the_app_on_the_library_dir(tmp_path, monkeypatch):
    import qgen_api.server

    seen = {}
    monkeypatch.setattr(qgen_api.server, "serve", lambda directory, **kwargs: seen.update(
        directory=directory, **kwargs))
    assert cli.main(["serve", "--port", "8123", "--library-dir", str(tmp_path / "lib")]) == 0
    assert seen == {"directory": tmp_path / "lib", "host": cli.SERVE_HOST, "port": 8123}


def test_serve_exits_with_a_message_when_the_index_is_locked(tmp_path, monkeypatch, capsys):
    import qgen_api.server
    from qgen.retrieve import IndexLockedError

    def locked(directory, **kwargs):
        raise IndexLockedError("the vector index is open in another process")

    monkeypatch.setattr(qgen_api.server, "serve", locked)
    assert cli.main(["serve", "--library-dir", str(tmp_path)]) == 1
    assert "open in another process" in capsys.readouterr().err


# --- PDF pages and OCR ----------------------------------------------------------------------------


@pytest.fixture
def photo_deck(tmp_path):
    """A 4-slide PDF: two text slides, a picture with a caption, a photo without text."""
    from pdf_fixtures import text_pdf

    pages = [["Thai food", "- Tom yum is a sour soup", "- Curry uses coconut milk"],
             ["Ingredients", "- Lemongrass and galangal", "- Fish sauce for salt"],
             ["Market photo"], []]
    path = tmp_path / "food.pdf"
    path.write_bytes(text_pdf(pages, size=(960, 540),
                              images={3: (0, 0, 960, 480), 4: (0, 0, 960, 540)}))
    return path


@pytest.fixture
def fake_ocr(monkeypatch):
    """Replaces the OCR client qgen.extract would make; records the models asked for."""
    from pdf_fixtures import FakeOcr

    from qgen import extract

    made = []

    def make(model=None):
        client = FakeOcr(["Market photo\nPrices: 10 baht a bunch", "NO_TEXT"],
                         model=model or "default-ocr")
        made.append(client)
        return client

    monkeypatch.setattr(extract, "OllamaOcr", make)
    return made


def test_chunk_prints_how_each_pdf_page_was_read(photo_deck, fake_ocr, capsys):
    assert cli.main(["chunk", str(photo_deck), "--ocr-model", "fake-vlm"]) == 0
    captured = capsys.readouterr()
    assert [client.model for client in fake_ocr] == ["fake-vlm"] and fake_ocr[0].closed
    assert "4 pages (slide deck): 2 text layer, 1 OCR, 1 empty" in captured.out
    assert "OCR read 2 pages in" in captured.out and "with fake-vlm" in captured.out
    assert "text from OCR on pages 3" in captured.out
    assert "warning: OCR found no text on page 4 (photos?)" in captured.out
    assert "## Slide 1: Thai food" in captured.out
    assert "[extract]" in captured.err and "OCR page 4 (2 of 2)" in captured.err


def test_chunk_with_ocr_off_says_which_pages_ocr_would_read(photo_deck, fake_ocr, capsys):
    assert cli.main(["chunk", str(photo_deck), "--ocr", "never"]) == 0
    out = capsys.readouterr().out
    assert fake_ocr == [] and "2 pages show pictures with almost no text layer" in out
    with pytest.raises(SystemExit):
        cli.parse_args(["chunk", str(photo_deck), "--ocr", "sometimes"])


def test_generate_puts_pages_and_ocr_in_the_extract_stage(photo_deck, fake_ocr, fake_generator,
                                                          tmp_path, capsys):
    fake_generator([LLMError("can't reach the server")])
    out = tmp_path / "result.json"
    assert cli.main(["generate", str(photo_deck), "-n", "1", "--verifier", "none",
                     "--embedder", "none", "--repair-rounds", "0", "--quiet",
                     "--out", str(out)]) == 0
    printed = capsys.readouterr()
    assert f"4 pages (slides), 1 by OCR ({cli.DEFAULT_OCR_MODEL}" in printed.out
    assert "[extract]" not in printed.err  # --quiet
    stage = json.loads(out.read_text(encoding="utf-8"))["trace"][0]
    assert stage["name"] == "extract" and stage["info"]["ocr"] == "auto"
    assert stage["info"]["ocr_pages"] == 1 and len(stage["info"]["page_info"]) == 4


def test_ingest_stores_how_each_page_was_read(photo_deck, fake_ocr, tmp_path, capsys):
    library = tmp_path / "lib"
    assert cli.main(["ingest", str(photo_deck), "--embedder", "none",
                     "--library-dir", str(library)]) == 0
    assert "4 pages (slide deck): 2 text layer, 1 OCR, 1 empty" in capsys.readouterr().out
    with Library(library / cli.LIBRARY_FILE) as store:
        record = store.extraction("food")
    assert record["source"] == "food.pdf" and record["ocr_model"] == cli.DEFAULT_OCR_MODEL
    assert [page["method"] for page in record["page_info"]] == ["text", "text", "ocr", "empty"]


def test_describe_stage_shows_ocr_pages_and_upload_time():
    info = {"format": "pdf", "chars": 1000, "pages": 12, "slides": True, "ocr_pages": 5,
            "ocr_model": "m", "ocr_seconds": 31.25, "empty_pages": 2, "at_upload": True}
    assert cli.describe_stage(StageTrace("extract", 0.0, info)) == (
        "pdf, 1,000 chars, 12 pages (slides), 5 by OCR (m, 31.2 s), 2 empty (read at upload)")
