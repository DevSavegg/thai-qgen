"""
Tests for qgen.rag: allocating items over lessons, topic jobs across the library (retrieve, one
pipeline job per lesson, cross-lesson duplicates), and running library jobs to the end. The
generator is a fake that writes valid items from whatever excerpt it is given; the embedder is a
bag-of-words fake; Qdrant runs in memory. No network, no GPU.

    uv run pytest backend/tests/test_rag.py -q -p no:cacheprovider
"""

import json
import re
import zlib
from dataclasses import fields

import numpy as np
import pytest

from qgen import pipeline
from qgen.checks import DUPLICATE
from qgen.library import DONE, FAILED, Library
from qgen.llm import LLMError, LLMResult
from qgen.pipeline import JobRequest, JobResult
from qgen.rag import (
    LESSON_SEED_STRIDE,
    TopicRequest,
    TopicResult,
    allocate_items,
    chunk_weights,
    job_fraction,
    run_library_job,
    run_topic_job,
)
from qgen.retrieve import Hit, VectorIndex
from qgen.schema import Bloom
from qgen.text import Chunk

PLANTS = (
    "# Plants\n\n"
    "## Leaves\n\n"
    "Photosynthesis takes place in the chloroplasts of leaf cells. Chlorophyll absorbs mostly red "
    "and blue light. The process releases oxygen as a by-product.\n\n"
    "## Roots\n\n"
    "Roots absorb water and minerals from the soil. Root hairs increase the surface area for "
    "absorption. Some roots store food such as starch."
)
SOIL = (
    "# Soil\n\n"
    "## Water in soil\n\n"
    "Roots absorb water and minerals from the soil. Soil holds water between its grains. Clay "
    "soil keeps more water than sandy soil does.\n\n"
    "## Life in soil\n\n"
    "Earthworms mix the soil and dig long tunnels. Fungi break down dead leaves into humus. Ants "
    "carry seeds into their nests."
)
ANIMALS = (
    "# Animals\n\n"
    "## Fish\n\n"
    "Fish breathe through gills that take oxygen from the water. Most fish have scales and fins "
    "for swimming in rivers and seas.\n\n"
    "## Birds\n\n"
    "Birds have feathers and hollow bones. Most birds can fly, and they lay eggs with hard shells "
    "in nests."
)
KEYS = ["amber", "basil", "cedar", "delta", "ember", "fable", "grove", "haven", "ivory", "jewel",
        "karma", "lemon", "maple"]
TOPIC = "roots absorb water from the soil"


def item_for(sentence, bloom, difficulty):
    """One valid item per sentence: the evidence is the sentence, the same sentence gives the
    same item, and keys are five-letter words that never echo the stem."""
    h = zlib.crc32(sentence.encode())
    key = KEYS[h % len(KEYS)]
    others = [KEYS[(h + j) % len(KEYS)] for j in (3, 5, 7)]
    return {"bloom": bloom, "difficulty": difficulty, "evidence": sentence,
            "stem": f"Which code word is filed with the statement '{sentence}'?",
            "correct_answer": key, "distractors": others, "rationale": "The excerpt says so."}


class ExcerptGenerator:
    """Answers each call with items built from the sentences of the excerpt in the prompt."""

    model = "fake-gen"

    def __init__(self):
        self.calls = []

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        content = messages[-1]["content"]
        excerpt = content.split("<excerpt>\n", 1)[1].split("\n</excerpt>", 1)[0]
        n = schema["properties"]["items"]["minItems"]
        labels = re.findall(r"^\d+\. bloom: (\w+) .*?difficulty: (\w+)", content, re.MULTILINE)
        sentences = [s for line in excerpt.split("\n") if line.strip() and not line.startswith("#")
                     for s in re.split(r"(?<=\.)\s+", line.strip())]
        self.calls.append({"excerpt": excerpt, "n": n, "seed": seed})
        items = [item_for(sentences[i % len(sentences)], *labels[i]) for i in range(n)]
        return LLMResult(json.dumps({"items": items}), self.model, 100, 50, 1.0,
                         {"load_s": 0.1, "prompt_s": 0.2, "generate_s": 0.5, "total_s": 0.8})


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing no word get cosine 0."""

    def __init__(self, fail=False):
        self.model = "fake-embed"
        self.fail = fail
        self.calls = 0

    def _vectors(self, texts):
        self.calls += 1
        if self.fail:
            raise LLMError("embedder server is down")
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 256] += 1
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
        return vectors

    def embed_documents(self, texts):
        return self._vectors(texts)

    def embed_queries(self, texts):
        return self._vectors(texts)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def no_real_servers(monkeypatch):
    """Two chunks per lesson, and any attempt to build a real model client fails the test."""
    monkeypatch.setattr(pipeline, "CHUNK_MAX_TOKENS", 60)
    monkeypatch.setattr(pipeline, "CHUNK_MIN_TOKENS", 20)

    def refuse(request):
        raise AssertionError("a test tried to build a real model client")

    monkeypatch.setattr(pipeline, "make_generator", refuse)
    monkeypatch.setattr(pipeline, "make_verifier",
                        lambda request: None if request.verifier is None else refuse(request))
    monkeypatch.setattr(pipeline, "make_embedder",
                        lambda request: None if request.embedder is None else refuse(request))


@pytest.fixture
def library(tmp_path):
    with Library(tmp_path / "library.sqlite") as store:
        for lesson_id, text in (("plants", PLANTS), ("soil", SOIL), ("animals", ANIMALS)):
            store.add_lesson(text, lesson_id=lesson_id)
        yield store


@pytest.fixture
def index():
    vectors = VectorIndex(":memory:")
    yield vectors
    vectors.close()


def topic_request(**overrides):
    fields_ = {"topic": TOPIC, "n_items": 2, "verifier": None, "embedder": "fake",
               "repair_rounds": 0, **overrides}
    return TopicRequest(**fields_)


def hit(lesson_id, index, score, text="Some body text."):
    return Hit(chunk=Chunk(lesson_id, index, 0, len(text), text, None, 5), rank=1, score=score)


# --- allocation and helpers --------------------------------------------------------------------


def test_allocate_items_follows_summed_scores_under_the_caps():
    hits = [hit("a", 0, 1.0), hit("b", 0, 0.5), hit("a", 1, 0.5)]
    assert allocate_items(hits, 4) == {"a": 3, "b": 1}
    assert allocate_items(hits, 20, max_per_chunk=4) == {"a": 8, "b": 4}
    assert allocate_items([hit("a", 0, 1.0), hit("b", 0, 1.0)], 1) == {"a": 1, "b": 0}
    assert allocate_items([hit("a", 0, 1.0), hit("b", 0, 0.9, "## Only a heading")], 3) == {"a": 3}
    assert allocate_items([hit("a", 0, -0.2)], 2) == {"a": 2}
    assert allocate_items([], 5) == {}
    with pytest.raises(ValueError):
        allocate_items(hits, -1)


def test_chunk_weights_and_progress_shares():
    hits = [hit("a", 2, 0.8), hit("b", 0, 0.9), hit("a", 0, 0.0), hit("a", 1, 0.5, "# Title")]
    assert chunk_weights("a", 4, hits) == [1e-6, 0.0, 0.8, 0.0]
    assert job_fraction("plan", 1.0) == 0 and job_fraction("generate", 0.5) == 0.25
    assert job_fraction("check", 1.0) == pytest.approx(0.8)
    assert job_fraction("repair-1", 2.0) == 1.0 and job_fraction("done", 0.0) == 1.0


def test_topic_request_round_trips_and_shares_the_job_defaults():
    request = TopicRequest(topic="roots", lesson_ids=["a"], bloom_mix={Bloom.REMEMBER: 1.0})
    data = json.loads(json.dumps(request.to_dict()))
    assert data["bloom_mix"] == {"remember": 1.0}
    assert TopicRequest.from_dict(data).lesson_ids == ["a"]
    shared = ({f.name for f in fields(TopicRequest)} & {f.name for f in fields(JobRequest)}
              - {"topic", "n_items", "bloom_mix", "difficulty_mix"})
    job_defaults = {f.name: f.default for f in fields(JobRequest)}
    assert shared and all(TopicRequest.__dataclass_fields__[name].default == job_defaults[name]
                          for name in shared)
    assert TopicRequest("x", n_items=10).search_k() == 3 and TopicRequest("x", n_items=20).search_k() == 5
    assert TopicRequest("x", k=7).search_k() == 7
    with pytest.raises(ValueError, match="unknown"):
        TopicRequest.from_dict({"topic": "x", "colour": "red"})
    assert TopicRequest.from_dict({"n_items": 3}).topic == ""  # no topic: whole lessons


# --- topic jobs --------------------------------------------------------------------------------


def test_topic_job_retrieves_runs_each_lesson_and_merges_duplicates(library, index):
    generator = ExcerptGenerator()
    result = run_topic_job(library, topic_request(), index=index, generator_client=generator,
                           embedder_client=FakeEmbedder())

    assert isinstance(result, TopicResult)
    assert result.allocation == {"soil": 1, "plants": 1} or \
        result.allocation == {"plants": 1, "soil": 1}
    lessons = list(result.allocation)
    assert [stage.name for stage in result.trace] == \
        ["retrieve", *(f"lesson {lesson}" for lesson in lessons), "merge"]
    retrieve = result.trace[0].info
    assert retrieve["mode_used"] == "hybrid" and len(retrieve["hits"]) == 3
    assert {"bm25_rank", "dense_rank", "score"} <= set(retrieve["hits"][0])
    assert retrieve["allocation"] == result.allocation and retrieve["rechunked"] == []

    hit_chunks = {h["chunk_id"] for h in retrieve["hits"]}
    for position, job in enumerate(result.lessons):
        assert job.request.seed == position * LESSON_SEED_STRIDE
        assert all(job.chunks[slot.chunk_index].id in hit_chunks for slot in job.slots)
        assert next(s for s in job.trace if s.name == "retrieve").info["source"] == "caller"
    # Both lessons hold "Roots absorb water and minerals from the soil.": the second copy fails.
    assert [r.item.evidence for r in result.reports] == \
        ["Roots absorb water and minerals from the soil."] * 2
    assert [r.check(DUPLICATE).passed for r in result.reports] == [True, False]
    assert result.trace[-1].info["new_duplicates"] == 1 and len(result.passed_reports) == 1
    assert result.report_lessons == lessons

    data = json.loads(json.dumps(result.to_dict(), ensure_ascii=False))
    assert data["kind"] == "topic" and data["summary"]["n_planned"] == 2
    assert data["summary"]["n_passed"] == 1 and len(data["lessons"]) == 2
    assert [item["lesson_id"] for item in data["items"]] == lessons
    assert data["items"][0]["evidence_text"] == "Roots absorb water and minerals from the soil."


def test_more_items_spread_over_the_retrieved_chunks(library, index):
    result = run_topic_job(library, topic_request(n_items=6, k=4), index=index,
                           generator_client=ExcerptGenerator(), embedder_client=FakeEmbedder())
    assert sum(result.allocation.values()) == 6 == sum(len(job.slots) for job in result.lessons)
    weighted = {h["chunk_id"] for h in result.trace[0].info["hits"]}
    planned = {job.chunks[slot.chunk_index].id for job in result.lessons for slot in job.slots}
    assert planned <= weighted
    assert result.summary()["n_with_item"] == 6


def test_bm25_mode_runs_without_index_or_embedder(library):
    result = run_topic_job(library, topic_request(mode="bm25", embedder=None),
                           generator_client=ExcerptGenerator())
    assert result.search.mode_used == "bm25" and result.search.embedder is None
    assert all(hit.dense_rank is None for hit in result.search.hits)
    assert len(result.reports) == 2 and result.trace[-1].info["embedder"] is None


def test_hybrid_falls_back_to_bm25_when_the_embedder_fails(library, index):
    down = FakeEmbedder(fail=True)
    result = run_topic_job(library, topic_request(), index=index,
                           generator_client=ExcerptGenerator(), embedder_client=down)
    assert result.search.mode_used == "bm25"
    assert any(error.startswith("retrieve: embedder failed") for error in result.errors)
    assert any(error.startswith("merge: duplicates across lessons compared by stem only")
               for error in result.errors)
    assert down.calls == 1  # the lesson jobs and the merge don't ask it again
    assert all(job.request.embedder is None for job in result.lessons)
    assert len(result.reports) == 2 and result.trace[-1].info["embedder"] is None
    assert [r.check(DUPLICATE).passed for r in result.reports] == [True, False]


def test_lesson_filter_and_rechunking_when_the_pipeline_sizes_changed(library, index, monkeypatch):
    monkeypatch.setattr(pipeline, "CHUNK_MAX_TOKENS", 40)
    monkeypatch.setattr(pipeline, "CHUNK_MIN_TOKENS", 10)
    result = run_topic_job(library, topic_request(lesson_ids=["plants"]), index=index,
                           generator_client=ExcerptGenerator(), embedder_client=FakeEmbedder())
    assert result.trace[0].info["rechunked"] == ["plants"]
    assert set(result.allocation) == {"plants"} and result.lessons[0].lesson_id == "plants"
    assert len(result.lessons[0].chunks) == library.get_lesson("plants").n_chunks
    assert library.get_lesson("soil").chunk_max_tokens == 60  # not searched, not re-chunked


@pytest.mark.parametrize("overrides, kwargs, message", [
    ({"n_items": 0}, {}, "n_items"),
    ({"mode": "fuzzy"}, {}, "mode"),
    ({"k": 0}, {}, "k"),
    ({"lesson_ids": ["nope"]}, {}, "unknown"),
    ({"lesson_ids": []}, {}, "empty"),
    ({}, {"index": None}, "vector index"),
    ({"embedder": None}, {}, "embedder"),
])
def test_invalid_topic_jobs_raise_before_any_call(library, index, overrides, kwargs, message):
    generator = ExcerptGenerator()
    with pytest.raises(ValueError, match=message):
        run_topic_job(library, topic_request(**overrides), generator_client=generator,
                      **{"index": index, **kwargs})
    assert generator.calls == []


def test_an_empty_library_is_refused(tmp_path, index):
    with Library(tmp_path / "empty.sqlite") as empty:
        with pytest.raises(ValueError, match="no lessons"):
            run_topic_job(empty, topic_request(), index=index, embedder_client=FakeEmbedder())


# --- library jobs ------------------------------------------------------------------------------


def test_run_library_job_stores_items_result_and_progress(library, index):
    job_id = library.create_job("topic", topic_request().to_dict())
    stages = []
    result = run_library_job(library, job_id, index=index, generator_client=ExcerptGenerator(),
                             embedder_client=FakeEmbedder(),
                             on_progress=lambda stage, fraction, message: stages.append(stage))
    job = library.get_job(job_id)
    assert job.status == DONE and job.progress == 1.0 and job.result["kind"] == "topic"
    assert job.result["summary"]["n_passed"] == len(result.passed_reports) == 1
    assert {"retrieve", "lessons", "merge", "done"} <= set(stages)
    items = library.items(job_id)
    assert [item.lesson_id for item in items] == list(result.allocation)
    assert [item.passed for item in items] == [True, False]
    for item in items:
        chunk = library.get_chunk(item.chunk_id)
        assert chunk.lesson_id == item.lesson_id and chunk.index == item.chunk_index
        lesson = library.get_lesson(item.lesson_id)
        assert lesson.text[item.evidence_start:item.evidence_end] == item.item.evidence
    with pytest.raises(ValueError, match="not queued"):
        run_library_job(library, job_id, index=index)


def test_a_lesson_job_covers_one_library_lesson(library):
    job_id = library.create_job("lesson", {"lesson_id": "animals", "n_items": 2, "verifier": None,
                                           "embedder": None, "repair_rounds": 0})
    result = run_library_job(library, job_id, generator_client=ExcerptGenerator())
    assert isinstance(result, JobResult) and result.lesson_id == "animals"
    assert {slot.chunk_index for slot in result.slots} == {0, 1}
    items = library.items(job_id)
    assert len(items) == 2 and {item.chunk_index for item in items} == {0, 1}
    assert library.get_job(job_id).status == DONE


def test_a_job_that_raises_is_marked_failed(library, index):
    bad_topic = library.create_job("topic", {**topic_request().to_dict(), "lesson_ids": ["nope"]})
    with pytest.raises(ValueError, match="unknown lesson"):
        run_library_job(library, bad_topic, index=index, embedder_client=FakeEmbedder())
    failed = library.get_job(bad_topic)
    assert failed.status == FAILED and "unknown lesson" in failed.error
    bad_lesson = library.create_job("lesson", {"lesson_id": "animals", "colour": "red"})
    with pytest.raises(ValueError, match="unknown lesson job field"):
        run_library_job(library, bad_lesson)
    assert library.get_job(bad_lesson).status == FAILED


def test_a_blank_topic_covers_the_chosen_lessons_whole(library, index):
    result = run_topic_job(library, topic_request(topic="", n_items=4, lesson_ids=["plants", "soil"]),
                           index=index, generator_client=ExcerptGenerator(),
                           embedder_client=FakeEmbedder())
    assert set(result.allocation) == {"plants", "soil"}
    assert sum(result.allocation.values()) == 4
    assert result.trace[0].info["whole_lessons"] == ["plants", "soil"]
    assert all(job.request.topic in ("", None) for job in result.lessons)
    saved = json.loads(json.dumps(result.to_dict()))  # what the app stores
    assert saved["retrieve"] == {"whole_lessons": sorted(result.allocation, key=["plants", "soil"].index)}


def test_whole_lessons_allocation_gives_every_lesson_one_then_splits_by_length(library):
    from qgen.rag import whole_lessons_allocation
    shares = whole_lessons_allocation(library, ["plants", "soil"], 6)
    assert sum(shares.values()) == 6 and all(n >= 1 for n in shares.values())
    assert whole_lessons_allocation(library, ["plants", "soil"], 1) in (
        {"plants": 1, "soil": 0}, {"plants": 0, "soil": 1})
