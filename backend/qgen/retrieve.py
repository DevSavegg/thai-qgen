"""
Retrieval over lesson chunks: BM25 keyword search, dense search in Qdrant, and hybrid fusion.

Three retrievers, one result shape (SearchResult with Hits):

- **BM25** (BM25Index): Okapi BM25 over qgen.text.words tokens, so Thai is split into newmm words
  and English is lower-cased, the same tokens the rest of the app uses. The index is a numpy
  posting list per term with the term weight precomputed, so a query is one scatter-add per query
  word. IDF is Lucene's ln(1 + (N - df + 0.5) / (df + 0.5)), which never goes negative, so a word
  found in most chunks still counts a little instead of pushing chunks down.
- **Dense** (VectorIndex): chunk vectors from qgen.embed.Embedder (embed_documents for chunks,
  embed_queries for the query) stored in Qdrant local mode (no server): one collection per
  embedding model, one point per chunk, payload lesson_id / chunk_index / text_sha256. Point ids
  are UUID5 of "<lesson_id>#<chunk_index>", so indexing the same chunk again overwrites it, and
  a chunk whose text hash is already stored is not embedded again.
- **Hybrid**: reciprocal rank fusion of the two ranked lists, score(chunk) = sum over retrievers of
  1 / (RRF_K + rank). RRF uses ranks only, so BM25 scores (unbounded) and cosines (0-1) never have
  to be put on one scale.

Retriever ties them to the lesson library (qgen.library.Library): BM25 runs over the chosen
lessons' stored chunk words, dense search filters Qdrant by lesson_id, and every hit says where
each retriever ranked it, which is what the inspector shows. rank_lesson_chunks does the same
inside one lesson in memory (no Qdrant), for qgen.pipeline's single-lesson topic mode.

Where to tune (docs/architecture.md, stage 5; numbers in evaluation/reports/retrieval.md, made by
evaluation/bench_retrieval.py):
- wrong chunks: the mode (hybrid, bm25, dense), RRF_K, FUSION_DEPTH, BM25_K1, BM25_B, and the
  embedding model (qgen.embed.EMBED_ALIASES);
- slow: the query embedding is most of a dense or hybrid query; Qdrant local mode scans every
  point (no HNSW) and filters payloads in Python, so a lesson filter costs more than none, and an
  upsert commits one SQLite row per point (UPSERT_BATCH_SIZE only bounds memory).

Threads and processes: Retriever and VectorIndex may be shared between threads (VectorIndex
serializes calls to Qdrant with a lock). Qdrant local mode locks its folder, so only one process
can open data/library/qdrant at a time; a second one gets IndexLockedError.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from qgen.embed import cosine_matrix
from qgen.library import DEFAULT_LIBRARY_DIR
from qgen.llm import LLMError
from qgen.text import Chunk, detect_language, words

if TYPE_CHECKING:
    from qgen.library import Library

DEFAULT_QDRANT_PATH = DEFAULT_LIBRARY_DIR / "qdrant"
"""
Where Qdrant local mode keeps the chunk vectors, next to the library's SQLite file (inside
qgen.library.DEFAULT_LIBRARY_DIR, so QGEN_LIBRARY_DIR moves both).
"""

MODES = ("hybrid", "bm25", "dense")
"""Search modes: RRF of BM25 and dense, keyword only, or vectors only."""

DEFAULT_MODE = "hybrid"
"""
Search mode when the caller names none.

evaluation/reports/retrieval.md, bge-m3, MRR@10 hybrid / dense / BM25: Thai (190 passages) 0.965 / 0.945 /
0.961, Thai with all iapp splits as corpus (1,903 passages) 0.932 / 0.909 / 0.926, English
SQuAD (2,067 passages) 0.872 / 0.827 / 0.807. Hybrid is best in all three; BM25 by itself is 0.065
lower in English and dense by itself is behind BM25 in Thai.
"""

DEFAULT_K = 10
"""Hits a search returns when the caller names no k."""

RRF_K = 1
"""
The constant k in reciprocal rank fusion, score = sum of 1 / (RRF_K + rank).

A small k lets the top of each list dominate; a large one flattens the ranks so that appearing in
both lists counts more than position. The literature's usual 60 (Cormack, Clarke and Buettcher,
SIGIR 2009) is worse on our benchmark: with bge-m3, MRR@10 at k = 1 vs 60 is 0.932 vs 0.920 (Thai,
1,903 passages) and 0.872 vs 0.857 (English), and 0.965 vs 0.966 on the saturated 190-passage Thai
set. Over the six (set, embedder) columns of the sweep (k = 0, 1, 3, 10, 30, 60, 100), k = 0, 1
and 3 have the best mean MRR@10 (0.9199, 0.9197, 0.9188; 60 gives 0.9110). We take 1 rather than
0 because with k = 0 a chunk only one retriever ranks first ties with one both rank second
(1/1 = 1/2 + 1/2), while k = 1 prefers the one they agree on. The sweep used the same questions
as the report, so the report's held-out check also picks k on one half of the questions and scores
it on the other: the picked k is 0-3 in 11 of 12 folds, and with bge-m3 the held-out MRR@10 is
0.933 vs 0.920 for k = 60 and 0.926 for BM25 alone (Thai, 1,903 passages) and 0.871 vs 0.857 and
0.807 (English), so the small k holds on questions it wasn't tuned on.
"""

FUSION_DEPTH = 50
"""
How many candidates each retriever contributes to hybrid fusion (at least k).

A chunk outside one retriever's top FUSION_DEPTH gets nothing from it. With RRF_K = 1 the depth
barely matters: depths 10, 20, 50 and 100 differ by at most 0.005 MRR@10 in any column of the
sweep (evaluation/reports/retrieval.md), and 50 is within 0.003 of the best in each. Deeper lists cost little:
BM25 is a numpy scatter-add and Qdrant local mode scans every point anyway.
"""

BM25_K1 = 1.2
"""
BM25 term-frequency saturation: how much a word repeated in a chunk adds.

1.2 is Lucene's default. In the benchmark sweep (evaluation/reports/retrieval.md) k1 = 0.9 is at most 0.004
MRR@10 better (English 0.811 vs 0.807, Thai 0.963 vs 0.961, equal on the 1,903-passage Thai set)
and 1.5 and 2.0 are equal or worse, so we keep the standard value rather than tune to 0.004.
"""

BM25_B = 0.75
"""
BM25 length normalization: 0 ignores chunk length, 1 divides fully by it.

Lucene's default; b = 0.4 is worse in every set of the sweep (English MRR@10 0.800 vs 0.807) and
b = 0.9 is 0.001 better in English and worse in both Thai sets (evaluation/reports/retrieval.md).
"""

UPSERT_BATCH_SIZE = 256
"""Points per Qdrant upsert call; bounds memory only, local mode commits each point anyway."""

COLLECTION_PREFIX = "chunks"
"""Every collection this module creates starts with this, then the model name and a hash."""

POINT_NAMESPACE = uuid.UUID("5d1f3c2a-8b47-4e0a-9a51-7c6b2e9f4d10")
"""UUID5 namespace for point ids, so a chunk's point id never changes."""

_COLLECTION_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")


class IndexLockedError(RuntimeError):
    """Raised when another process (the web app, another qgen command) has the Qdrant folder open."""


def collection_name(model: str) -> str:
    """
    Names the Qdrant collection for one embedding model.

    Local mode makes each collection a folder, and model names hold ":" (not allowed in a Windows
    file name), so unsafe characters become "_" and a hash of the exact name keeps two models
    that read alike apart.

    @param model the embedding model's full name, e.g. "qwen3-embedding:0.6b"
    @return e.g. "chunks-qwen3-embedding_0_6b-1a2b3c4d"
    """
    slug = _COLLECTION_UNSAFE.sub("_", model).strip("_") or "model"
    digest = hashlib.sha1(model.encode("utf-8")).hexdigest()[:8]
    return f"{COLLECTION_PREFIX}-{slug}-{digest}"


def point_id(lesson_id: str, chunk_index: int) -> str:
    """
    @param lesson_id the chunk's lesson
    @param chunk_index the chunk's position in the lesson
    @return the chunk's Qdrant point id, a UUID5 string that is the same every time
    """
    return str(uuid.uuid5(POINT_NAMESPACE, f"{lesson_id}#{chunk_index}"))


def text_hash(text: str) -> str:
    """
    @param text a chunk's text
    @return the first 16 hex digits of its SHA-256, stored with the point to spot changed text
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class BM25Index:
    """
    Okapi BM25 over documents that are already split into tokens.

    score(d, q) = sum over query words t of idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| /
    avg |d|)), with idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5)). A word repeated in the query
    counts once per repeat.

    @param documents one token list per document (qgen.text.words output)
    @param k1 term-frequency saturation (BM25_K1)
    @param b length normalization (BM25_B)
    @throws ValueError if k1 < 0 or b is outside [0, 1]
    """

    def __init__(self, documents: Sequence[Sequence[str]], *, k1: float = BM25_K1,
                 b: float = BM25_B):
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be >= 0 and b in [0, 1]")
        self.k1 = k1
        self.b = b
        self.n_documents = len(documents)
        lengths = np.array([len(doc) for doc in documents], dtype=np.float64)
        self.average_length = float(lengths.mean()) if self.n_documents else 0.0
        relative = lengths / self.average_length if self.average_length else np.ones_like(lengths)
        normalizer = k1 * (1 - b + b * relative)

        vocabulary: dict[str, int] = {}
        posting_docs: list[list[int]] = []
        posting_tfs: list[list[int]] = []
        for position, doc in enumerate(documents):
            for term, tf in Counter(doc).items():
                term_id = vocabulary.get(term)
                if term_id is None:
                    term_id = vocabulary[term] = len(vocabulary)
                    posting_docs.append([])
                    posting_tfs.append([])
                posting_docs[term_id].append(position)
                posting_tfs[term_id].append(tf)

        self._vocabulary = vocabulary
        self._postings: list[tuple[np.ndarray, np.ndarray]] = []
        for docs, tfs in zip(posting_docs, posting_tfs):
            doc_array = np.array(docs, dtype=np.int64)
            tf_array = np.array(tfs, dtype=np.float64)
            df = len(docs)
            idf = math.log1p((self.n_documents - df + 0.5) / (df + 0.5))
            weight = idf * tf_array * (k1 + 1) / (tf_array + normalizer[doc_array])
            self._postings.append((doc_array, weight))

    @property
    def vocabulary_size(self) -> int:
        """
        @return how many distinct words the documents hold
        """
        return len(self._vocabulary)

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        """
        Scores every document against a query.

        @param query_tokens the query's tokens (qgen.text.words output)
        @return an (n_documents,) float64 array; 0 for a document sharing no word with the query
        """
        scores = np.zeros(self.n_documents, dtype=np.float64)
        for term, count in Counter(query_tokens).items():
            term_id = self._vocabulary.get(term)
            if term_id is None:
                continue
            docs, weight = self._postings[term_id]
            scores[docs] += count * weight
        return scores

    def top(self, query_tokens: Sequence[str], k: int) -> list[tuple[int, float]]:
        """
        Finds the best-scoring documents for a query.

        @param query_tokens the query's tokens
        @param k how many to return at most
        @return (document position, score) pairs, best first, ties by position; only documents
                with a score above 0, so fewer than k when few documents share a query word
        """
        return top_positions(self.scores(query_tokens), k)


def top_positions(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """
    @param scores one score per position
    @param k how many to return at most
    @return (position, score) for the k highest scores above 0, best first, ties by position
    """
    candidates = np.flatnonzero(scores > 0)
    if k <= 0 or candidates.size == 0:
        return []
    if candidates.size > k:
        # argpartition keeps the k best plus every position tied with the k-th, for a stable order.
        threshold = np.partition(scores[candidates], candidates.size - k)[candidates.size - k]
        candidates = candidates[scores[candidates] >= threshold]
    order = candidates[np.lexsort((candidates, -scores[candidates]))][:k]
    return [(int(position), float(scores[position])) for position in order]


def rrf_fuse(rankings: Mapping[str, Sequence[Hashable]], *, k: int = RRF_K
             ) -> list[tuple[Hashable, float]]:
    """
    Fuses ranked lists by reciprocal rank fusion.

    @param rankings retriever name -> its keys, best first (a key appears at most once per list)
    @param k the RRF constant (RRF_K)
    @return (key, fused score) for every key in any list, best first; ties go to the key with
            the better best rank, then to the key first seen
    @throws ValueError if k < 0
    """
    if k < 0:
        raise ValueError("the RRF constant must be >= 0")
    fused: dict[Hashable, float] = {}
    best_rank: dict[Hashable, int] = {}
    for ranked in rankings.values():
        for rank, key in enumerate(ranked, 1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
            best_rank[key] = min(best_rank.get(key, rank), rank)
    first_seen = {key: i for i, key in enumerate(fused)}
    order = sorted(fused, key=lambda key: (-fused[key], best_rank[key], first_seen[key]))
    return [(key, fused[key]) for key in order]


@dataclass(frozen=True)
class Hit:
    """
    One retrieved chunk, with where each retriever put it.

    @param chunk the chunk (offsets into its lesson's normalized text)
    @param rank 1-based position in the result
    @param score the score the result is ordered by: the RRF score in hybrid mode, the BM25 score
           in bm25 mode, the cosine in dense mode
    @param bm25_rank 1-based rank in BM25's candidate list, None if BM25 did not run or did not
           list the chunk (no shared word, or below its top FUSION_DEPTH)
    @param bm25_score the BM25 score, or None as for bm25_rank
    @param dense_rank 1-based rank in the dense candidate list, or None
    @param dense_score the cosine between query and chunk vectors, or None
    """

    chunk: Chunk
    rank: int
    score: float
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None

    @property
    def lesson_id(self) -> str:
        """
        @return the chunk's lesson id
        """
        return self.chunk.lesson_id

    @property
    def chunk_index(self) -> int:
        """
        @return the chunk's position in its lesson
        """
        return self.chunk.index

    def to_dict(self, preview_chars: int | None = 200) -> dict[str, Any]:
        """
        @param preview_chars how much of the chunk text to include, None for all of it
        @return the hit as JSON-ready values: ids, heading, scores, ranks and a text preview
        """
        text = self.chunk.text if preview_chars is None else self.chunk.text[:preview_chars]
        return {
            "rank": self.rank,
            "chunk_id": self.chunk.id,
            "lesson_id": self.chunk.lesson_id,
            "chunk_index": self.chunk.index,
            "heading": self.chunk.heading,
            "score": self.score,
            "bm25_rank": self.bm25_rank,
            "bm25_score": self.bm25_score,
            "dense_rank": self.dense_rank,
            "dense_score": self.dense_score,
            "text": text,
        }


@dataclass
class SearchResult:
    """
    The answer to one search, with what it cost.

    @param query the query as given
    @param mode the requested mode
    @param mode_used the mode that ran: "bm25" when hybrid fell back because the embedder failed
    @param k how many hits were asked for
    @param hits the hits, best first
    @param lesson_ids the lessons searched, None for the whole library
    @param n_chunks how many chunks were searched
    @param embedder the embedding model used, or None
    @param seconds wall-clock seconds for the whole search
    @param timings seconds per step: corpus (load chunks, build BM25), bm25, index (embed chunks
           that were not indexed yet), embed (the query), dense (Qdrant), fuse
    @param embedded_chunks chunks that had to be embedded first (not yet in the vector index)
    @param errors problems that did not stop the search, e.g. the embedder failing in hybrid mode
    """

    query: str
    mode: str
    mode_used: str
    k: int
    hits: list[Hit]
    lesson_ids: list[str] | None
    n_chunks: int
    embedder: str | None
    seconds: float
    timings: dict[str, float] = field(default_factory=dict)
    embedded_chunks: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self, preview_chars: int | None = 200) -> dict[str, Any]:
        """
        @param preview_chars chunk text per hit, None for the whole chunk
        @return the result as JSON-ready values (the "retrieve" stage info of a topic job)
        """
        return {
            "query": self.query,
            "mode": self.mode,
            "mode_used": self.mode_used,
            "k": self.k,
            "lesson_ids": self.lesson_ids,
            "n_chunks": self.n_chunks,
            "embedder": self.embedder,
            "seconds": self.seconds,
            "timings": dict(self.timings),
            "embedded_chunks": self.embedded_chunks,
            "errors": list(self.errors),
            "rrf_k": RRF_K,
            "fusion_depth": FUSION_DEPTH,
            "hits": [hit.to_dict(preview_chars) for hit in self.hits],
        }


@dataclass
class IndexReport:
    """
    What one indexing call did.

    @param model the embedding model
    @param embedded chunks embedded and stored (new or changed text)
    @param kept chunks already stored with the same text, left as they are
    @param removed stale points deleted (chunks a lesson no longer has)
    @param embed_s seconds spent embedding
    @param upsert_s seconds spent writing to Qdrant
    """

    model: str
    embedded: int = 0
    kept: int = 0
    removed: int = 0
    embed_s: float = 0.0
    upsert_s: float = 0.0


class VectorIndex:
    """
    Chunk vectors in Qdrant local mode: one collection per embedding model, one point per chunk.

    qdrant_client is imported when an index is opened, so modules that only rank in memory
    (qgen.pipeline) don't pay for importing it.

    @param path the folder Qdrant keeps its files in (DEFAULT_QDRANT_PATH), or ":memory:" / None
           for an index that lives only as long as this object (tests, the benchmark)
    @throws IndexLockedError if another process has the folder open
    """

    def __init__(self, path: str | Path | None = DEFAULT_QDRANT_PATH):
        from qdrant_client import QdrantClient, models

        self._models = models
        self._lock = threading.RLock()
        self.path = None if path in (None, ":memory:") else Path(path)
        if self.path is None:
            self._client = QdrantClient(location=":memory:", force_disable_check_same_thread=True)
            return
        self.path.mkdir(parents=True, exist_ok=True)
        try:
            self._client = QdrantClient(path=str(self.path), force_disable_check_same_thread=True)
        except RuntimeError as e:
            if "already accessed" in str(e):
                raise IndexLockedError(
                    f"the vector index {self.path} is open in another process (the web app or "
                    "another qgen command); close it and try again"
                ) from e
            raise

    def collections(self) -> list[str]:
        """
        @return the names of the collections this module made, sorted
        """
        with self._lock:
            names = [c.name for c in self._client.get_collections().collections]
        return sorted(name for name in names if name.startswith(COLLECTION_PREFIX + "-"))

    def count(self, model: str, lesson_id: str | None = None) -> int:
        """
        @param model the embedding model
        @param lesson_id count only this lesson's points, or None for all
        @return how many points the model's collection holds (0 if it doesn't exist)
        """
        name = collection_name(model)
        with self._lock:
            if not self._client.collection_exists(name):
                return 0
            selector = None if lesson_id is None else self._lesson_filter([lesson_id])
            return self._client.count(name, count_filter=selector, exact=True).count

    def index_chunks(self, chunks: Sequence[Chunk], embedder, *, force: bool = False
                     ) -> IndexReport:
        """
        Embeds and stores the chunks that are not stored yet or whose text changed.

        @param chunks chunks of any lessons
        @param embedder a qgen.embed.Embedder (or anything with model and embed_documents)
        @param force embed and store every chunk even if it is stored already
        @return what was embedded and what was kept
        @throws LLMError if the embedder fails (nothing is stored then)
        """
        model = embedder.model
        report = IndexReport(model)
        if not chunks:
            return report
        name = collection_name(model)
        ids = [point_id(chunk.lesson_id, chunk.index) for chunk in chunks]
        hashes = [text_hash(chunk.text) for chunk in chunks]
        stored: dict[str, str | None] = {}
        with self._lock:
            if not force and self._client.collection_exists(name):
                for record in self._client.retrieve(name, ids=ids, with_payload=True,
                                                    with_vectors=False):
                    stored[str(record.id)] = (record.payload or {}).get("text_sha256")
        todo = [i for i in range(len(chunks)) if force or stored.get(ids[i]) != hashes[i]]
        report.kept = len(chunks) - len(todo)
        if not todo:
            return report

        started = time.perf_counter()
        vectors = embedder.embed_documents([chunks[i].text for i in todo])
        report.embed_s = time.perf_counter() - started
        started = time.perf_counter()
        models = self._models
        points = [
            models.PointStruct(
                id=ids[i],
                vector=vectors[row].tolist(),
                payload={"lesson_id": chunks[i].lesson_id, "chunk_index": chunks[i].index,
                         "text_sha256": hashes[i]},
            )
            for row, i in enumerate(todo)
        ]
        with self._lock:
            self._ensure_collection(name, model, int(vectors.shape[1]))
            for start in range(0, len(points), UPSERT_BATCH_SIZE):
                self._client.upsert(name, points=points[start:start + UPSERT_BATCH_SIZE])
        report.upsert_s = time.perf_counter() - started
        report.embedded = len(todo)
        return report

    def index_lesson(self, lesson_id: str, chunks: Sequence[Chunk], embedder, *,
                     force: bool = False) -> IndexReport:
        """
        Makes the model's collection hold exactly this lesson's current chunks. Idempotent: a
        second call with the same chunks embeds nothing.

        @param lesson_id the lesson
        @param chunks all of the lesson's chunks, in order
        @param embedder the embedder whose model names the collection
        @param force embed every chunk again
        @return what was embedded, kept and removed (points past the last chunk, left over from an
                earlier chunking)
        @throws ValueError if a chunk belongs to another lesson
        @throws LLMError if the embedder fails
        """
        if any(chunk.lesson_id != lesson_id for chunk in chunks):
            raise ValueError(f"every chunk must belong to lesson {lesson_id!r}")
        removed = self._delete_points(collection_name(embedder.model), lesson_id, len(chunks))
        report = self.index_chunks(chunks, embedder, force=force)
        report.removed = removed
        return report

    def delete_lesson(self, lesson_id: str) -> int:
        """
        Removes a lesson's points from every collection.

        @param lesson_id the lesson
        @return how many points were removed
        """
        return sum(self._delete_points(name, lesson_id, 0) for name in self.collections())

    def search(self, model: str, vector: np.ndarray | Sequence[float], *,
               lesson_ids: Sequence[str] | None = None, limit: int = DEFAULT_K
               ) -> list[tuple[str, int, float]]:
        """
        Finds the chunks nearest to a query vector.

        @param model the embedding model the vector comes from
        @param vector the query vector (qgen.embed.Embedder.embed_queries row)
        @param lesson_ids search only these lessons, or None for every point
        @param limit how many to return at most
        @return (lesson_id, chunk_index, cosine) triples, best first; empty if the model has no
                collection yet
        """
        name = collection_name(model)
        if limit < 1 or (lesson_ids is not None and not lesson_ids):
            return []
        query = np.asarray(vector, dtype=np.float32).tolist()
        with self._lock:
            if not self._client.collection_exists(name):
                return []
            response = self._client.query_points(
                name, query=query, limit=limit, with_payload=True,
                query_filter=None if lesson_ids is None else self._lesson_filter(lesson_ids),
            )
        return [(point.payload["lesson_id"], int(point.payload["chunk_index"]), float(point.score))
                for point in response.points]

    def close(self) -> None:
        """Closes the Qdrant client and releases the folder lock."""
        with self._lock:
            self._client.close()

    def _ensure_collection(self, name: str, model: str, dimension: int) -> None:
        """
        @param name the collection name
        @param model the embedding model, kept in the collection's metadata
        @param dimension the vector size
        """
        if not self._client.collection_exists(name):
            self._client.create_collection(
                name,
                vectors_config=self._models.VectorParams(size=dimension,
                                                         distance=self._models.Distance.COSINE),
                metadata={"model": model},
            )

    def _lesson_filter(self, lesson_ids: Sequence[str]):
        """
        @param lesson_ids lessons to keep
        @return a Qdrant filter matching points of those lessons
        """
        models = self._models
        return models.Filter(must=[models.FieldCondition(
            key="lesson_id", match=models.MatchAny(any=list(lesson_ids)))])

    def _delete_points(self, name: str, lesson_id: str, from_index: int) -> int:
        """
        @param name a collection name
        @param lesson_id the lesson
        @param from_index delete the lesson's points with chunk_index >= this (0 for all)
        @return how many points were deleted
        """
        models = self._models
        selector = models.Filter(must=[
            models.FieldCondition(key="lesson_id", match=models.MatchValue(value=lesson_id)),
            models.FieldCondition(key="chunk_index", range=models.Range(gte=from_index)),
        ])
        with self._lock:
            if not self._client.collection_exists(name):
                return 0
            n = self._client.count(name, count_filter=selector, exact=True).count
            if n:
                self._client.delete(name, points_selector=models.FilterSelector(filter=selector))
        return n


def rank_lesson_chunks(topic: str, chunks: Sequence[Chunk], lang: str, embedder, *,
                       mode: str = DEFAULT_MODE) -> list[Hit]:
    """
    Ranks one lesson's chunks for a topic, in memory (no Qdrant): single-lesson topic mode.

    Dense is the cosine between embed_queries([topic]) and embed_documents(chunk texts), as
    qgen.pipeline.rank_chunks computes it; BM25 runs over qgen.text.words of each chunk; hybrid
    fuses both full rankings with RRF_K.

    @param topic the topic query
    @param chunks the lesson's chunks
    @param lang the lesson language, for tokenizing the chunks
    @param embedder a qgen.embed.Embedder; unused in bm25 mode
    @param mode "hybrid", "bm25" or "dense"
    @return one Hit per ranked chunk, best first (bm25 mode leaves out chunks sharing no word
            with the topic)
    @throws ValueError if the topic is blank or the mode unknown
    @throws LLMError if the embedder fails
    """
    if not topic.strip():
        raise ValueError("topic must not be blank")
    _require_mode(mode)
    if not chunks:
        return []
    bm25: list[tuple[int, float]] = []
    dense: list[tuple[int, float]] = []
    if mode != "dense":
        index = BM25Index([words(chunk.text, lang) for chunk in chunks])
        bm25 = index.top(words(topic, lang), len(chunks))
    if mode != "bm25":
        query = embedder.embed_queries([topic])
        documents = embedder.embed_documents([chunk.text for chunk in chunks])
        cosines = cosine_matrix(query, documents)[0]
        dense = sorted(((i, float(cosines[i])) for i in range(len(chunks))),
                       key=lambda pair: (-pair[1], pair[0]))
    return _hits(chunks, mode, bm25, dense, len(chunks))


class Retriever:
    """
    Search over the lesson library: BM25 on the stored chunk words, dense in a VectorIndex, hybrid
    by RRF. Safe to share between threads.

    @param library a qgen.library.Library
    @param index the vector index, or None for BM25 only
    @param embedder a qgen.embed.Embedder (or anything with model, embed_documents and
           embed_queries), or None for BM25 only
    """

    BM25_CACHE_ENTRIES = 4
    """Built BM25 indexes kept in memory (per lesson selection and library revision)."""

    def __init__(self, library: Library, index: VectorIndex | None = None, embedder=None):
        self.library = library
        self.index = index
        self.embedder = embedder
        self._lock = threading.Lock()
        self._corpora: OrderedDict[tuple, tuple[list[Chunk], BM25Index]] = OrderedDict()

    @property
    def embedder_name(self) -> str | None:
        """
        @return the embedding model's name, or None without an embedder
        """
        return None if self.embedder is None else getattr(self.embedder, "model", None)

    def add_lesson(self, text: str, *, title: str | None = None, lang: str | None = None,
                   source: str | None = None, lesson_id: str | None = None
                   ) -> tuple[Any, bool, IndexReport | None]:
        """
        Adds a lesson to the library and its chunks to the vector index (idempotent: the same
        text again embeds nothing).

        @param text the lesson text
        @param title the title, or None for the first heading
        @param lang "th" or "en", or None to detect it
        @param source the file name, or None
        @param lesson_id the id, or None to make one from the file name
        @return the stored qgen.library.Lesson, true if it was added now, and what was indexed
                (None without an index or embedder)
        @throws ValueError as qgen.library.Library.add_lesson
        @throws LLMError if the embedder fails; the lesson is stored anyway and gets indexed by
                the next dense or hybrid search
        """
        lesson, created = self.library.add_lesson(text, title=title, lang=lang, source=source,
                                                  lesson_id=lesson_id)
        report = None
        if self.index is not None and self.embedder is not None:
            report = self.index.index_lesson(lesson.id, self.library.chunks(lesson.id),
                                             self.embedder)
        return lesson, created, report

    def delete_lesson(self, lesson_id: str) -> bool:
        """
        Deletes a lesson from the library and its points from every vector collection.

        @param lesson_id the lesson
        @return true if the library had it
        """
        deleted = self.library.delete_lesson(lesson_id)
        if self.index is not None:
            self.index.delete_lesson(lesson_id)
        return deleted

    def ensure_indexed(self, lesson_ids: Sequence[str] | None = None) -> IndexReport | None:
        """
        Embeds and stores every chunk of the given lessons that the vector index lacks.

        @param lesson_ids the lessons, or None for the whole library
        @return what was embedded, or None without an index or embedder
        @throws ValueError if a lesson id is unknown
        @throws LLMError if the embedder fails
        """
        if self.index is None or self.embedder is None:
            return None
        chunks, _ = self._corpus(self._lesson_ids(lesson_ids))
        return self.index.index_chunks(chunks, self.embedder)

    def search(self, query: str, lesson_ids: Sequence[str] | None = None, k: int = DEFAULT_K,
               mode: str = DEFAULT_MODE) -> SearchResult:
        """
        Finds the chunks that best match a query.

        In hybrid and dense mode, chunks of the chosen lessons that are not in the vector index
        yet are embedded first (SearchResult.embedded_chunks). If the embedder fails in hybrid
        mode, the search falls back to BM25 and says so in errors and mode_used.

        @param query the query (a topic or a question)
        @param lesson_ids search only these lessons, or None for the whole library
        @param k how many hits to return
        @param mode "hybrid", "bm25" or "dense"
        @return the hits with each retriever's rank and score, and the timings
        @throws ValueError if the query is blank, k < 1, the mode is unknown, a lesson id is
                unknown, or dense or hybrid mode has no index or embedder
        @throws LLMError if the embedder fails in dense mode
        """
        started = time.perf_counter()
        if not query.strip():
            raise ValueError("the query must not be blank")
        if k < 1:
            raise ValueError("k must be >= 1")
        _require_mode(mode)
        if mode != "bm25" and (self.index is None or self.embedder is None):
            raise ValueError(f"{mode} search needs a vector index and an embedder")
        selected = self._lesson_ids(lesson_ids)
        timings: dict[str, float] = {}

        step = time.perf_counter()
        chunks, bm25_index = self._corpus(selected)
        timings["corpus"] = time.perf_counter() - step
        result = SearchResult(query=query, mode=mode, mode_used=mode, k=k, hits=[],
                              lesson_ids=None if lesson_ids is None else selected,
                              n_chunks=len(chunks), embedder=self.embedder_name, seconds=0.0,
                              timings=timings)
        if not chunks:
            result.seconds = time.perf_counter() - started
            return result

        depth = max(k, FUSION_DEPTH) if mode == "hybrid" else k
        bm25: list[tuple[int, float]] = []
        if mode != "dense":
            step = time.perf_counter()
            bm25 = bm25_index.top(words(query, detect_language(query)), depth)
            timings["bm25"] = time.perf_counter() - step
        dense: list[tuple[int, float]] = []
        if mode != "bm25":
            try:
                dense = self._dense(query, chunks, selected, lesson_ids is None, depth, result)
            except LLMError as e:
                if mode == "dense":
                    raise
                result.errors.append(f"embedder failed, searched with BM25 only ({e})")
                result.mode_used = "bm25"
        step = time.perf_counter()
        result.hits = _hits(chunks, result.mode_used, bm25, dense, k)
        timings["fuse"] = time.perf_counter() - step
        result.seconds = time.perf_counter() - started
        return result

    def _dense(self, query: str, chunks: list[Chunk], lesson_ids: list[str], whole_library: bool,
               depth: int, result: SearchResult) -> list[tuple[int, float]]:
        """
        Runs the dense half of a search: index missing chunks, embed the query, ask Qdrant.

        @param query the query
        @param chunks the searched chunks, in corpus order
        @param lesson_ids the searched lessons
        @param whole_library true to search without a lesson filter (faster in local mode)
        @param depth how many candidates to ask for
        @param result the result being built; its timings and embedded_chunks are filled in
        @return (corpus position, cosine) pairs, best first, for points that match a chunk
        @throws LLMError if the embedder fails
        """
        step = time.perf_counter()
        report = self.index.index_chunks(chunks, self.embedder)
        result.embedded_chunks = report.embedded
        result.timings["index"] = time.perf_counter() - step
        step = time.perf_counter()
        vector = self.embedder.embed_queries([query])[0]
        result.timings["embed"] = time.perf_counter() - step
        step = time.perf_counter()
        found = self.index.search(self.embedder.model, vector, limit=depth,
                                  lesson_ids=None if whole_library else lesson_ids)
        result.timings["dense"] = time.perf_counter() - step
        positions = {(chunk.lesson_id, chunk.index): i for i, chunk in enumerate(chunks)}
        # A point left over from a deleted lesson or an older chunking matches no chunk: skip it.
        return [(positions[(lesson_id, index)], score) for lesson_id, index, score in found
                if (lesson_id, index) in positions]

    def _lesson_ids(self, lesson_ids: Sequence[str] | None) -> list[str]:
        """
        @param lesson_ids lesson ids from the caller, or None for all
        @return the ids to search, in library order
        @throws ValueError if an id is unknown
        """
        known = [lesson.id for lesson in self.library.list_lessons()]
        if lesson_ids is None:
            return known
        known_set = set(known)
        missing = [lesson_id for lesson_id in lesson_ids if lesson_id not in known_set]
        if missing:
            raise ValueError(f"unknown lesson id(s): {', '.join(missing)}")
        wanted = set(lesson_ids)
        return [lesson_id for lesson_id in known if lesson_id in wanted]

    def _corpus(self, lesson_ids: list[str]) -> tuple[list[Chunk], BM25Index]:
        """
        Loads the chunks of the given lessons and their BM25 index, cached per library revision.

        @param lesson_ids the lessons, in library order
        @return the chunks in (lesson, chunk index) order and a BM25Index over their words
        """
        key = (self.library.revision(), tuple(lesson_ids))
        with self._lock:
            cached = self._corpora.get(key)
            if cached is not None:
                self._corpora.move_to_end(key)
                return cached
        chunks: list[Chunk] = []
        documents: list[list[str]] = []
        for lesson_id in lesson_ids:
            chunks += self.library.chunks(lesson_id)
            documents += self.library.chunk_words(lesson_id)
        built = (chunks, BM25Index(documents))
        with self._lock:
            self._corpora[key] = built
            while len(self._corpora) > self.BM25_CACHE_ENTRIES:
                self._corpora.popitem(last=False)
        return built


def _hits(chunks: Sequence[Chunk], mode: str, bm25: list[tuple[int, float]],
          dense: list[tuple[int, float]], k: int) -> list[Hit]:
    """
    Turns candidate lists into the ranked hits of one mode.

    @param chunks the searched chunks; candidate positions index into them
    @param mode the mode that ran ("hybrid", "bm25" or "dense")
    @param bm25 BM25 (position, score) candidates, best first
    @param dense dense (position, cosine) candidates, best first
    @param k how many hits to keep
    @return the hits, best first
    """
    bm25_at = {position: (rank, score) for rank, (position, score) in enumerate(bm25, 1)}
    dense_at = {position: (rank, score) for rank, (position, score) in enumerate(dense, 1)}
    if mode == "hybrid":
        ordered = rrf_fuse({"bm25": [p for p, _ in bm25], "dense": [p for p, _ in dense]})
    else:
        ordered = bm25 if mode == "bm25" else dense
    hits = []
    for rank, (position, score) in enumerate(ordered[:k], 1):
        bm25_rank, bm25_score = bm25_at.get(position, (None, None))
        dense_rank, dense_score = dense_at.get(position, (None, None))
        hits.append(Hit(chunk=chunks[position], rank=rank, score=float(score),
                        bm25_rank=bm25_rank, bm25_score=bm25_score,
                        dense_rank=dense_rank, dense_score=dense_score))
    return hits


def _require_mode(mode: str) -> None:
    """
    @param mode a search mode
    @throws ValueError if it is not one of MODES
    """
    if mode not in MODES:
        raise ValueError(f"unknown search mode {mode!r} (expected one of {MODES})")
