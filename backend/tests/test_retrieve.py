"""
Tests for qgen.retrieve: BM25 scores, reciprocal rank fusion, the Qdrant vector index (local mode,
in memory and on disk) and library search in every mode, with a fake embedder. No network, no GPU.

    uv run pytest backend/tests/test_retrieve.py -q -p no:cacheprovider
"""

import math
import re
import zlib

import numpy as np
import pytest

from qgen import pipeline, retrieve
from qgen.library import Library
from qgen.llm import LLMError
from qgen.retrieve import (
    BM25Index,
    IndexLockedError,
    Retriever,
    VectorIndex,
    collection_name,
    point_id,
    rank_lesson_chunks,
    rrf_fuse,
    top_positions,
)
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
ANIMALS = (
    "# Animals\n\n"
    "## Fish\n\n"
    "Fish breathe through gills that take oxygen from the water. Most fish have scales and fins "
    "for swimming in rivers and seas.\n\n"
    "## Birds\n\n"
    "Birds have feathers and hollow bones. Most birds can fly, and they lay eggs with hard shells "
    "in nests."
)
THAI = (
    "# พืช\n\n"
    "## ใบ\n\n"
    "การสังเคราะห์ด้วยแสงเกิดขึ้นในคลอโรพลาสต์ของเซลล์ใบ คลอโรฟิลล์ดูดกลืนแสงสีแดงและสีน้ำเงินเป็นส่วนใหญ่ "
    "กระบวนการนี้ปล่อยแก๊สออกซิเจนออกมา\n\n"
    "## ราก\n\n"
    "รากดูดน้ำและแร่ธาตุจากดิน ขนรากช่วยเพิ่มพื้นที่ผิวในการดูดซึมน้ำ รากบางชนิดสะสมอาหารไว้ เช่น แป้ง"
)


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing no word get cosine 0. Counts its calls and texts."""

    def __init__(self, model="fake-embed", fail=False):
        self.model = model
        self.fail = fail
        self.calls = 0
        self.texts = 0

    def _vectors(self, texts):
        self.calls += 1
        self.texts += len(texts)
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


def chunks_of(lesson_id, texts):
    return [Chunk(lesson_id, i, 0, len(text), text, None, 5) for i, text in enumerate(texts)]


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    """Two chunks per lesson (title + first section, second section)."""
    monkeypatch.setattr(pipeline, "CHUNK_MAX_TOKENS", 60)
    monkeypatch.setattr(pipeline, "CHUNK_MIN_TOKENS", 20)


@pytest.fixture
def library(tmp_path):
    with Library(tmp_path / "library.sqlite") as store:
        store.add_lesson(PLANTS, lesson_id="plants")
        store.add_lesson(ANIMALS, lesson_id="animals")
        yield store


@pytest.fixture
def index():
    vectors = VectorIndex(":memory:")
    yield vectors
    vectors.close()


# --- BM25 and fusion ---------------------------------------------------------------------------


def test_bm25_matches_the_formula_and_lucene_idf_stays_positive():
    index = BM25Index([["a", "b"], ["a", "c", "c"], ["d"]], k1=1.2, b=0.75)
    idf_c = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / 2)
    assert index.scores(["c"]) == pytest.approx([0, idf_c * 2 * 2.2 / (2 + norm), 0])
    assert index.average_length == 2 and index.vocabulary_size == 4
    a_scores = index.scores(["a"])
    assert a_scores[0] > 0 and a_scores[1] > 0 and a_scores[2] == 0
    assert index.scores(["c", "c"]) == pytest.approx(2 * index.scores(["c"]))
    assert index.top(["zzz"], 5) == [] and index.top(["c", "a"], 5)[0][0] == 1


def test_top_breaks_ties_by_position_and_skips_zero_scores():
    assert top_positions(np.array([0.5, 0.0, 0.5, 0.9]), 3) == [(3, 0.9), (0, 0.5), (2, 0.5)]
    assert top_positions(np.array([0.0, 0.0]), 2) == [] and top_positions(np.array([1.0]), 0) == []
    assert BM25Index([["x"], ["x"], ["y"]]).top(["x"], 2) == [(0, pytest.approx(0.47, abs=0.01)),
                                                             (1, pytest.approx(0.47, abs=0.01))]
    empty = BM25Index([])
    assert empty.scores(["x"]).shape == (0,) and empty.top(["x"], 3) == []
    with pytest.raises(ValueError):
        BM25Index([["x"]], b=1.5)


def test_rrf_sums_reciprocal_ranks_and_breaks_ties_by_best_rank():
    fused = rrf_fuse({"bm25": ["x", "y"], "dense": ["y", "z"]}, k=1)
    assert [key for key, _ in fused] == ["y", "x", "z"]
    assert dict(fused)["y"] == pytest.approx(1 / 3 + 1 / 2)
    assert [key for key, _ in rrf_fuse({"a": ["p"], "b": ["q"]}, k=60)] == ["p", "q"]
    assert rrf_fuse({}, k=1) == []
    with pytest.raises(ValueError):
        rrf_fuse({"a": ["p"]}, k=-1)


def test_collection_names_are_file_safe_and_distinct():
    name = collection_name("qwen3-embedding:0.6b")
    assert name.startswith("chunks-qwen3-embedding_0_6b-") and ":" not in name
    assert collection_name("a:b") != collection_name("a_b")
    assert point_id("plants", 1) == point_id("plants", 1) != point_id("plants", 2)


# --- the vector index --------------------------------------------------------------------------


def test_indexing_embeds_only_new_or_changed_chunks(index):
    embedder = FakeEmbedder()
    first = index.index_chunks(chunks_of("a", ["roots take water", "leaves make sugar"]), embedder)
    assert (first.embedded, first.kept) == (2, 0) and index.count("fake-embed") == 2
    again = index.index_chunks(chunks_of("a", ["roots take water", "leaves make sugar"]), embedder)
    assert (again.embedded, again.kept) == (0, 2) and embedder.texts == 2
    changed = index.index_chunks(chunks_of("a", ["roots take water", "leaves make starch"]),
                                 embedder)
    assert changed.embedded == 1 and embedder.texts == 3 and index.count("fake-embed") == 2
    assert index.index_chunks([], embedder).embedded == 0


def test_index_lesson_drops_points_an_old_chunking_left(index):
    embedder = FakeEmbedder()
    index.index_lesson("a", chunks_of("a", ["one two", "three four", "five six"]), embedder)
    report = index.index_lesson("a", chunks_of("a", ["one two", "three four"]), embedder)
    assert (report.removed, report.embedded, report.kept) == (1, 0, 2)
    assert index.count("fake-embed", "a") == 2
    with pytest.raises(ValueError):
        index.index_lesson("a", chunks_of("b", ["x"]), embedder)


def test_search_filters_by_lesson_and_delete_clears_every_collection(index):
    first, second = FakeEmbedder("model-one"), FakeEmbedder("model:two")
    for embedder in (first, second):
        index.index_lesson("plants", chunks_of("plants", ["roots take water", "leaves"]), embedder)
        index.index_lesson("fish", chunks_of("fish", ["gills take water", "scales"]), embedder)
    query = first.embed_queries(["water"])[0]
    found = index.search("model-one", query, limit=10)
    assert {(lesson, i) for lesson, i, _ in found[:2]} == {("plants", 0), ("fish", 0)}
    only_fish = index.search("model-one", query, lesson_ids=["fish"], limit=10)
    assert {lesson for lesson, _, _ in only_fish} == {"fish"}
    assert index.search("model-one", query, lesson_ids=[]) == []
    assert index.search("never-indexed", query) == []
    assert len(index.collections()) == 2
    assert index.delete_lesson("plants") == 4
    assert index.count("model-one") == index.count("model:two") == 2


def test_the_index_persists_on_disk_and_one_process_holds_the_folder(tmp_path):
    folder = tmp_path / "qdrant"
    embedder = FakeEmbedder()
    first = VectorIndex(folder)
    first.index_chunks(chunks_of("a", ["roots take water"]), embedder)
    with pytest.raises(IndexLockedError, match="another process"):
        VectorIndex(folder)
    first.close()
    reopened = VectorIndex(folder)
    try:
        assert reopened.count("fake-embed") == 1
        assert reopened.index_chunks(chunks_of("a", ["roots take water"]), embedder).kept == 1
    finally:
        reopened.close()


# --- library search ----------------------------------------------------------------------------


def test_hybrid_search_reports_both_ranks_and_indexes_lazily(library, index):
    embedder = FakeEmbedder()
    retriever = Retriever(library, index, embedder)
    result = retriever.search("roots absorb water from the soil", k=3)
    assert result.mode_used == "hybrid" and result.n_chunks == 4 and result.embedded_chunks == 4
    top = result.hits[0]
    assert top.chunk.id == "plants#1" and top.rank == 1
    assert top.bm25_rank == 1 and top.dense_rank == 1
    assert top.score == pytest.approx(2 / (retrieve.RRF_K + 1))
    assert all(hit.dense_rank is not None for hit in result.hits)
    assert set(result.timings) >= {"corpus", "bm25", "index", "embed", "dense", "fuse"}
    again = retriever.search("roots absorb water from the soil", k=3)
    assert again.embedded_chunks == 0 and [h.chunk.id for h in again.hits] == \
        [h.chunk.id for h in result.hits]
    data = result.to_dict()
    assert data["hits"][0]["chunk_id"] == "plants#1" and data["rrf_k"] == retrieve.RRF_K


def test_bm25_and_dense_modes_fill_only_their_own_ranks(library, index):
    bm25 = Retriever(library).search("feathers and hollow bones", mode="bm25", k=2)
    assert bm25.hits[0].chunk.id == "animals#1" and bm25.embedder is None
    assert all(hit.dense_rank is None and hit.bm25_rank == hit.rank for hit in bm25.hits)
    dense = Retriever(library, index, FakeEmbedder()).search("feathers bones", mode="dense", k=2)
    assert dense.hits[0].chunk.id == "animals#1"
    assert all(hit.bm25_rank is None and hit.dense_score == hit.score for hit in dense.hits)


def test_a_lesson_filter_limits_the_search(library, index):
    result = Retriever(library, index, FakeEmbedder()).search("water", ["animals"], k=5)
    assert result.lesson_ids == ["animals"] and result.n_chunks == 2
    assert {hit.lesson_id for hit in result.hits} == {"animals"}


def test_bad_searches_raise(library, index):
    retriever = Retriever(library, index, FakeEmbedder())
    for kwargs, message in [({"query": "  "}, "blank"), ({"query": "x", "k": 0}, "k"),
                            ({"query": "x", "mode": "fuzzy"}, "mode"),
                            ({"query": "x", "lesson_ids": ["nope"]}, "unknown")]:
        with pytest.raises(ValueError, match=message):
            retriever.search(**kwargs)
    with pytest.raises(ValueError, match="vector index"):
        Retriever(library).search("x", mode="hybrid")


def test_hybrid_falls_back_to_bm25_when_the_embedder_fails(library, index):
    result = Retriever(library, index, FakeEmbedder(fail=True)).search("roots soil water", k=2)
    assert result.mode_used == "bm25" and "embedder failed" in result.errors[0]
    assert result.hits[0].chunk.id == "plants#1" and result.hits[0].dense_rank is None
    with pytest.raises(LLMError):
        Retriever(library, index, FakeEmbedder(fail=True)).search("roots", mode="dense")


def test_search_sees_library_changes_and_ignores_stale_points(library, index):
    retriever = Retriever(library, index, FakeEmbedder())
    assert not any(h.lesson_id == "th" for h in retriever.search("ราก", mode="bm25").hits)
    library.add_lesson(THAI, lesson_id="th")
    thai = retriever.search("รากดูดน้ำจากดิน", mode="bm25", k=1)
    assert thai.hits[0].lesson_id == "th" and "รากดูดน้ำ" in thai.hits[0].chunk.text
    assert thai.hits[0].chunk.heading == "ราก"
    retriever.search("birds feathers", k=2)
    library.delete_lesson("animals")  # its points stay in Qdrant: search must skip them
    assert all(hit.lesson_id != "animals" for hit in retriever.search("birds feathers").hits)


def test_retriever_add_and_delete_keep_library_and_index_together(tmp_path, index):
    with Library(tmp_path / "lib.sqlite") as store:
        retriever = Retriever(store, index, FakeEmbedder())
        lesson, created, report = retriever.add_lesson(PLANTS, source="plants.md")
        assert created and report.embedded == lesson.n_chunks == 2
        _, created_again, again = retriever.add_lesson(PLANTS)
        assert not created_again and again.embedded == 0 and again.kept == 2
        assert retriever.ensure_indexed().kept == 2
        assert retriever.delete_lesson(lesson.id) and index.count("fake-embed") == 0
        assert Retriever(store).ensure_indexed() is None


# --- one lesson, in memory ---------------------------------------------------------------------


def test_rank_lesson_chunks_in_each_mode():
    chunks = chunks_of("l", ["leaves make sugar", "roots take water", "stems carry water up"])
    hybrid = rank_lesson_chunks("water roots", chunks, "en", FakeEmbedder())
    assert [hit.chunk.index for hit in hybrid][:1] == [1] and len(hybrid) == 3
    assert hybrid[0].bm25_rank == 1 and hybrid[0].dense_rank == 1
    bm25 = rank_lesson_chunks("water roots", chunks, "en", None, mode="bm25")
    assert [hit.chunk.index for hit in bm25] == [1, 2]
    dense = rank_lesson_chunks("water roots", chunks, "en", FakeEmbedder(), mode="dense")
    expected = pipeline.rank_chunks("water roots", chunks, FakeEmbedder())
    assert [(hit.chunk.index, pytest.approx(hit.score)) for hit in dense] == \
        [(i, pytest.approx(score)) for i, score in expected]
    assert rank_lesson_chunks("x", [], "en", None) == []
    with pytest.raises(ValueError):
        rank_lesson_chunks(" ", chunks, "en", None)
    with pytest.raises(ValueError):
        rank_lesson_chunks("x", chunks, "en", None, mode="sparse")
