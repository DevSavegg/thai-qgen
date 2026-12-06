# Design: module contracts

How the pieces of `qgen` fit together. Each module owns one pipeline stage from the table in
[docs/architecture.md](../architecture.md). Signatures here are the contract between modules; change this file in the
same commit as the code if a contract changes.

Conventions for every module:

- Self-documenting names. Javadoc-style docstrings on every module, public class and public
  function: a summary sentence, then `@param name ...`, `@return ...`, `@throws Error ...`.
  Inline comments only for a non-obvious "why".
- Character offsets are half-open `[start, end)` into the **normalized** lesson text.
- Languages are the strings `"th"` and `"en"`.
- Tuning knobs are upper-case module constants with a docstring saying what they move and the
  measurement behind their value.
- Tests never need the network or the GPU (use `httpx.MockTransport` or small fakes). Live checks
  against Ollama live in `evaluation/` and `training/`.
- Ollama is reached at `http://127.0.0.1:11434` (`qgen.pipeline.DEFAULT_OLLAMA_URL`, overridable
  with `QGEN_OLLAMA_URL`). On Windows hosts where Ollama listens on IPv4 only, and every new
  connection to `localhost` first waits about 2 s for IPv6 to fail; httpx drops idle connections
  after 5 s, so that cost recurs during a job. The `localhost` defaults in `qgen.llm` and
  `qgen.embed` stay as they are; the pipeline, the CLI and every script that calls Ollama pass
  `DEFAULT_OLLAMA_URL` (evaluation/check_embed.py takes `--base-url http://localhost:11434` to measure
  the IPv6 cost), and each role keeps its one `num_ctx` (below). `QGEN_BASE_URL`, `QGEN_MODEL` and
  `QGEN_BACKEND` are only `qgen.llm.make_client`'s fallbacks when a caller passes nothing; our
  code always passes the address, so `QGEN_OLLAMA_URL` is the one variable that moves Ollama.

## Data flow

```
file ──extract (PDF: text layer + Thai repairs, OCR where a page is a picture)──▶ ExtractedDocument ──normalize──▶ lesson text
lesson text ──chunk_lesson──▶ [Chunk] ──(topic? rank_lesson_chunks)──▶ weights ──plan_slots──▶ [Slot]
[Chunk]+[Slot] ──generate──▶ [GenerationCall] ──to_mcq_item──▶ [MCQItem]
[MCQItem] ──run_checks──▶ [ItemReport] ──(failures? repair_rounds rounds)──▶ JobResult + trace

RAG mode (qgen.rag), across the library:
files ──ingest──▶ Library (SQLite: lessons, chunks + BM25 words) + VectorIndex (Qdrant: chunk vectors)
topic ──Retriever.search (BM25 + dense, RRF)──▶ [Hit] ──allocate_items──▶ items per lesson
each lesson ──run_job(chunk_weights = its hits' scores)──▶ JobResult ──recheck_duplicates──▶ TopicResult

The web app (backend/qgen_api/ and frontend/), on the same library:
upload ──load_lesson_bytes (no OCR)──▶ Library.add_lesson ──worker: index task──▶ VectorIndex
upload of a PDF with picture pages ──worker: extract task (OCR, progress)──▶ Library.add_lesson + set_extraction ──▶ index task
New job ──Library.create_job──▶ queued ──worker: run_library_job──▶ items + result ──▶ set page, inspector (JSON API)
item ──edit (Library.edit_item) ──worker: recheck_item──▶ new verdicts;  ──worker: regenerate_item──▶ replace_item
```

## backend/qgen/schema.py

`Bloom`, `Difficulty`, `GeneratedMCQ`, `GeneratedSet`, `generated_set_schema(n)`, `MCQItem`
(`correct_answer` and `distractors` properties), `to_mcq_item(gen, rng)`, `normalize_option(s)`.

**Field order under Ollama.** `GeneratedMCQ` declares its fields in the order we would like them
written (level, evidence, stem, key, distractors, rationale), and its docstring says so. Ollama
0.40.15 builds its JSON grammar with the properties sorted alphabetically, so the model actually
writes `bloom, correct_answer, difficulty, distractors, evidence, rationale, stem`: the key first
and the stem last (all 16 replies in `evaluation/try_generate.py`). The prompts describe that real
order (`qgen.prompts.FIELD_ORDER`), and the training completions use it too. Getting the declared
order back would need field names that sort in that order.

## backend/qgen/llm.py

`LLMClient` protocol with `chat(messages, *, schema, temperature, max_tokens, seed) -> LLMResult`;
`OllamaClient`, `OpenAICompatClient`, `make_client(model, backend, base_url)`, `LLMError`.
Aliases: `typhoon`, `qwen`, `gemma`. `OllamaClient` takes `num_ctx`: a request with a different
`num_ctx` makes Ollama reload the model, so each role keeps one fixed value
(`qgen.pipeline.GENERATOR_NUM_CTX` = 8192, `VERIFIER_NUM_CTX` = 4096).

`_post` turns only `httpx.ConnectError` into `LLMError`; `ReadTimeout` and other httpx errors, and
a reply without `message` (`KeyError`), escape as they are. `qgen.generate` and `qgen.checks`
catch them; other callers must too.

## backend/qgen/text.py: normalize, segment, chunk

```python
@dataclass(frozen=True)
class Span:
    start: int
    end: int

@dataclass(frozen=True)
class Chunk:
    lesson_id: str
    index: int            # 0-based position in the lesson
    start: int            # offset into the normalized lesson text
    end: int
    text: str             # exactly lesson_text[start:end]
    heading: str | None   # nearest heading above or at the start of the chunk (not the full path)
    n_tokens: int         # estimate_tokens(text, lang)
    # property: id -> f"{lesson_id}#{index}"

def detect_language(text: str) -> str                  # "th" if Thai letters dominate, else "en"
def normalize(text: str) -> str                        # NFC, Thai mark fixes, whitespace cleanup; idempotent
def words(text: str, lang: str) -> list[str]           # Thai-script runs: newmm; the rest: lowercase word tokens
def sentence_spans(text: str, lang: str) -> list[Span] # th: crfcut; en: punctuation rules; spans trimmed of whitespace
def estimate_tokens(text: str, lang: str) -> int       # ceil(len / CHARS_PER_TOKEN[lang])
def visible_length(text: str) -> int                   # length as a reader sees it: no combining marks or zero-width chars
def has_body_text(text: str) -> bool                   # a non-blank line that is not a Markdown heading
def chunk_lesson(text: str, lesson_id: str, lang: str, *, max_tokens: int = 1200,
                 min_tokens: int = 300) -> list[Chunk]
```

Lesson text uses Markdown headings (`# Title`, `## Section`). Chunks are sentence-aligned (never
cut a sentence, unless one sentence alone is over `max_tokens`) and heading-aware (a new section
starts a new chunk once the current one has `min_tokens`; a heading never ends a chunk without its
section). When the sentence under a heading is over `max_tokens`, its first piece is cut short
enough to share the heading's chunk. A heading can still stand alone when no text follows it (a
lesson ending in a heading) or when it and the first sentence below it cannot fit together (only
with `max_tokens` near one sentence's size); the pipeline plans no item on such a chunk. `chunk_lesson` expects **already normalized** text, since every offset refers to it.
Functions that take `lang` raise `ValueError` for anything but `"th"`/`"en"`; `chunk_lesson` also
raises it for `max_tokens < 1` or `min_tokens` outside `[0, max_tokens]`. `words()` routes by
script in both modes, so English terms inside a Thai lesson come out lower-cased.

Tuning knobs: `CHARS_PER_TOKEN` (`{"th": 1.65, "en": 4.35}`, calibrated against the Typhoon
tokenizer in `evaluation/reports/token_ratio.md`; the estimate runs up to 7% low on Thai chunks and 25% low on
English ones), `THAI_SHARE_THRESHOLD`, `THAI_SENTENCE_ENGINE`, `THAI_WORD_ENGINE`,
`EN_ABBREVIATIONS`, `THAI_PUA_TO_STANDARD`.

## backend/qgen/extract.py: files to text

```python
OCR_MODES = ("auto", "always", "never")

@dataclass
class PageInfo:           # one per PDF page
    number: int           # 1-based
    method: str           # "text" (text layer) | "ocr" (OCR text, plus the text layer's lines in auto) | "empty"
    chars: int            # visible characters of the page in the lesson
    text_chars: int       # visible characters of its text layer (after repairs and header/footer removal)
    image_share: float = 0.0     # share of the page its largest picture covers
    needs_ocr: bool = False      # "auto" reads it with OCR, whatever mode ran
    ocr_seconds: float | None = None; ocr_chars: int | None = None
    model: str | None = None; error: str | None = None   # OCR model; why OCR failed or was skipped
    cut_off: bool = False        # Ollama cut the OCR reply off for repeating itself
    def to_dict(self) -> dict

@dataclass
class ExtractedDocument:
    title: str            # first heading, else the HTML <title>, else the file name stem
                          # (a slide deck: the file name stem with "_" and "+" as spaces)
    text: str             # normalize()d, with Markdown headings where the format has them
                          # ("## Slide N: <title line>" per slide of a deck)
    lang: str             # detect_language(text)
    source: str           # file name
    pages: int | None
    warnings: list[str] = []          # e.g. "page 3 has no text layer (scanned?)", "OCR found no
                                      # text on page 4 (photos?)", "dropped N header/footer lines",
                                      # "put back N Thai SARA AM ...", "OCR failed on pages ..."
    pages_without_text: list[int] = []  # 1-based PDF pages under PDF_MIN_PAGE_CHARS, OCR included
    page_info: list[PageInfo] = []      # PDFs only
    slides: bool = False                # read as a slide deck
    repairs: dict[str, int] = {}        # Thai repairs: glyphs, sara_am, sara_aa, aa_space, mark_space
    ocr_mode: str | None = None         # the OCR_MODES value a PDF was read with
    # properties: text_page_share (stage-1 metric "% pages with usable text"), ocr_pages,
    # ocr_seconds, ocr_model; summary() -> dict (JSON-ready: counts, OCR candidates, page_info)

def extract_bytes(data: bytes, filename: str, *, ocr="auto", ocr_client: OcrClient | None = None,
                  ocr_model: str | None = None, on_progress=None) -> ExtractedDocument
def extract_file(path, *, same keywords) -> ExtractedDocument   # .pdf .docx .txt .md .html .htm
def pdf_text_layer(data, source="the PDF", warnings=None) -> (page texts, repairs, metadata)
def repair_thai_splits(text) -> (text, {"sara_am", "aa_space", "mark_space": counts})
class UnsupportedFileError(ValueError)   # also damaged, password-protected, binary or empty files
class NoTextLayerError(UnsupportedFileError)   # a PDF without text that OCR did not read; .ocr_pages
ProgressCallback = Callable[[int, int, str], None]   # (OCR pages done, OCR pages to read, message)
```

**PDF, page by page.** The text layer comes from pypdf (pypdfium2's text scrambles Thai vowel
marks); pypdfium2 renders pages and measures their pictures. Thai repairs run on the text layer
before anything else: glyphs that Chrome/Edge leave unmapped are restored by a unigram vote
(pythainlp's `tnc_freq.txt` and newmm word list); PowerPoint's SARA AM, written as a zero-width
NIKHAHIT glyph mapped to a space plus SARA AA, is put back (`"น ามา"` → `"นำมา"`, `"น ้า"` →
`"น้ำ"`; after SARA E the vowel is เ-า and only the space goes); gaps pypdf leaves before SARA AA
after a tall consonant's tone glyph (`"ป่ า"`) and after MAI HAN-AKAT / MAITAIKHU (`"เป็ น"`) are
closed; and a font whose only SARA AA glyph is mapped to SARA AM (the "Word-exported Thai PDFs swap
SARA AA and SARA AM" we had measured) gets SARA AA back, at the font level, when it also has a
zero-width glyph mapped to a space. These repairs are in the PDF path only: `normalize` stays
format-neutral. Bullets glued to text (`"•Identifier"`) and Symbol/Wingdings bullets become `"- "`.

**Which pages get OCR** (`ocr`): `"auto"` reads a page with the OCR model when its text layer has
fewer than `PDF_OCR_MAX_TEXT_CHARS` (40) visible characters and its largest picture covers at least
`PDF_OCR_MIN_IMAGE_SHARE` (10%) of it, and keeps the text layer's lines plus the OCR lines that do
not match part of the text layer (`PDF_OCR_DUPLICATE_SCORE`); `"always"` reads every page and uses
the OCR text instead of the text layer (the text layer where OCR found nothing); `"never"` reads
the text layer only. Blank pages without pictures never go to OCR. Pages are rendered at
`PDF_OCR_DPI`. A photo gives no text (qgen.ocr cleans descriptions away) and its page is
`"empty"`. A reply Ollama cuts off for repeating itself (`OcrResult.aborted`) is a page without
OCR text (`PageInfo.cut_off`, with a warning); after `PDF_OCR_CUT_OFFS_BEFORE_RESET` of them in a
row the model is reloaded (`qgen.ocr.reset_ocr_client`, `OllamaOcr.reset`: keep_alive 0) and the
page read once more, because once a stuck runner cut off every reply. After
`PDF_OCR_MAX_FAILURES` failed calls in a row the remaining OCR pages are skipped
(they keep their text layer, `error` says why); a PDF that ends with no text raises
`NoTextLayerError` (it says how many pages OCR would read, or why OCR failed) or, when OCR read the
pages and found nothing, `UnsupportedFileError`. An OCR client made here (`ocr_client=None`) is a
`qgen.ocr.OllamaOcr(ocr_model)`, made on the first page that needs it and closed at the end; a
caller's client stays open.

**Slide decks** (`slides`): most pages landscape (`SLIDE_MIN_ASPECT`) and either a presentation
program in `/Creator` or `/Producer` (`SLIDE_PRODUCERS`) or a median page of at most
`SLIDE_MAX_MEDIAN_CHARS` characters. Lines on at least `SLIDE_REPEAT_PAGE_SHARE` of the slides,
anywhere on the slide, are dropped as footers (compared without case, spaces or punctuation, and
apart from numbers when a number follows the page number), as are bare page numbers and lines
without a letter or digit. Each slide with text becomes `"## Slide N: <first line>"` (the first
line becomes the title when it is at most `SLIDE_TITLE_MAX_CHARS`, not a list item and not the
slide's only line; a one-line slide is `"## Slide N"` with the line as text, because the
generator quoted a lone title heading as evidence) followed by its lines, joined only where a
line does not end a sentence and either ran to the margin or continues in lower case. Lines that
would read as Markdown headings (`"# inference path"`, a code comment) lose the space after `#`,
so the only headings are the slide headings. `chunk_lesson`
then starts chunks at slide headings (a heading closes a chunk of `CHUNK_MIN_TOKENS`), so a chunk
holds whole slides; a slide is split only when the slide before and it together pass
`CHUNK_MAX_TOKENS`, which needs a slide of about 900 tokens. **Other PDFs** read as before: lines
repeated at the top or bottom of half the pages are dropped, wrapped lines are joined into
paragraphs, pages are joined with blank lines, and there are no headings.

## backend/qgen/ocr.py: OCR of rendered pages through Ollama

```python
DEFAULT_OCR_MODEL = "scb10x/typhoon-ocr1.5-3b"
OCR_MODELS: dict[str, OcrModel]       # measured candidates: prompt, options, think, max_tokens
OCR_ALIASES = {"typhoon-ocr", "gemma", "qwen-vl", "glm-ocr"} -> model names
class OcrResult:  text, raw, model, seconds, prompt_tokens, completion_tokens, load_s, aborted
class OcrClient(Protocol):  model; read(image_png) -> OcrResult; close()   # reset() optional
class OllamaOcr(model=None, base_url=None, *, timeout=OCR_TIMEOUT_S, transport=None)  # LLMError
    read(image_png) -> OcrResult; reset(); close()
def clean_ocr_text(reply) -> str;  def resolve_ocr_model(model) -> str;  def reset_ocr_client(client)
```

One `/api/chat` request per page with the PNG in `images`, to `QGEN_OLLAMA_URL` or
`qgen.pipeline.DEFAULT_OLLAMA_URL` (never anywhere else). Each listed model gets its own prompt
(Typhoon OCR its training prompt, GLM-OCR `"Text Recognition:"`, general models a transcription
instruction asking for `NO_TEXT`); any other Ollama vision model gets the plain instruction.
`clean_ocr_text` removes `<figure>` descriptions, `<page_number>` tags, Markdown and HTML markup
(tables become `" | "` rows), "no text" answers and picture descriptions, and cuts a line repeated
more than `OCR_MAX_REPEATS` times. The default and the other numbers come from
`evaluation/eval_extract.py` (evaluation/reports/extraction.md). Tuning knobs: `DEFAULT_OCR_MODEL`,
`OCR_MODELS`, `OCR_NUM_CTX`, `OCR_MAX_TOKENS`, `OCR_TIMEOUT_S`, `OCR_KEEP_ALIVE`,
`OCR_MAX_REPEATS`, `OCR_NO_TEXT_ANSWERS`, `OCR_DESCRIPTION_OPENERS`.

## backend/qgen/embed.py: embeddings through Ollama

```python
EMBED_ALIASES = {"bge-m3": "bge-m3", "qwen3-embedding": "qwen3-embedding:0.6b"}

class Embedder:
    def __init__(self, model: str = "bge-m3", base_url: str = "http://localhost:11434", *,
                 batch_size: int = 32, timeout: float = 600.0, transport=None,
                 keep_alive: str = "30m", cache: EmbeddingCache | None = None)
    model: str
    stats: EmbedStats     # requests, texts_embedded, cache_hits, prompt_tokens, wall_s, server_s, load_s
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray   # (n, dim) float32, L2-normalized
    def embed_queries(self, texts: Sequence[str]) -> np.ndarray     # adds the model's query instruction if it has one
    def close(self) -> None

def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray   # rows already normalized
```

An empty list gives a `(0, dim)` array without a request; a blank text raises `ValueError`, a bare
string `TypeError`; server and reply failures raise `LLMError`. Use `embed_queries` only for topic
queries (Qwen3-Embedding measurably needs its instruction) and `embed_documents` for everything
else. Pass the IPv4 `base_url` (see Conventions).

## backend/qgen/library.py: lessons, chunks, jobs, items (SQLite)

```python
DEFAULT_LIBRARY_DIR = Path("data/library")          # git-ignored; also holds qdrant/
DEFAULT_LIBRARY_PATH = DEFAULT_LIBRARY_DIR / "library.sqlite"
JOB_KINDS = ("topic", "lesson");  JOB_STATUSES = ("queued", "running", "done", "failed")

@dataclass(frozen=True)
class LessonInfo:   # id, title, lang, source, sha256, chars, n_chunks, chunk_max_tokens,
                    # chunk_min_tokens, created_at (ISO 8601 UTC)
class Lesson(LessonInfo):  text: str                 # the normalized text; offsets refer to it
class Job:          # id, kind, request: dict, status, progress (0-1), message, created_at,
                    # started_at, finished_at, updated_at, error, result: dict | None
class NewItem:      # item: MCQItem, checks, passed, lesson_id=None, chunk_index=None,
                    # evidence_start=None, evidence_end=None
class StoredItem:   # id, job_id, position, lesson_id, chunk_id, chunk_index, item, original,
                    # checks: list[dict], passed, edited, deleted, evidence_start, evidence_end,
                    # created_at, updated_at
class ItemHistory:  # id, item_id, job_id, kind ("regenerate" | "recheck"), data: dict, created_at
HISTORY_KINDS = ("regenerate", "recheck")

class Library:
    def __init__(self, path=DEFAULT_LIBRARY_PATH)       # creates the file; ":memory:" refused
    def add_lesson(self, text, *, title=None, lang=None, source=None, lesson_id=None,
                   max_tokens=None, min_tokens=None) -> tuple[Lesson, bool]   # (lesson, created)
    def get_lesson(self, lesson_id) -> Lesson | None;  find_lesson(text) -> Lesson | None
    def list_lessons(self) -> list[LessonInfo];        delete_lesson(lesson_id) -> bool
    def chunks(self, lesson_id) -> list[Chunk];        chunk_words(lesson_id) -> list[list[str]]
    def chunk_id(self, lesson_id, chunk_index) -> int | None;  get_chunk(chunk_id) -> Chunk | None
    def ensure_chunking(self, lesson_id, *, max_tokens=None, min_tokens=None) -> bool
    def revision(self) -> int
    def create_job(self, kind, request: Mapping) -> int
    def claim_job(self, job_id=None) -> Job | None     # queued -> running, oldest first
    def update_progress(self, job_id, fraction, message) -> None
    def finish_job(self, job_id, result: Mapping) -> None;  fail_job(job_id, error) -> None
    def get_job(self, job_id) -> Job | None;  list_jobs(*, status=None, limit=100) -> list[Job]
    def add_items(self, job_id, items: Sequence[NewItem]) -> list[int]
    def items(self, job_id, *, include_deleted=False) -> list[StoredItem];  get_item(item_id)
    def edit_item(self, item_id, item, *, checks=None, passed=None) -> StoredItem
    def replace_item(self, item_id, item, checks, passed, *, evidence_start=None,
                     evidence_end=None) -> StoredItem                       # regenerate
    def delete_item(self, item_id) -> None;  restore_item(item_id) -> None  # a mark, not a delete
    def add_item_history(self, item_id, kind, data: Mapping) -> int          # qgen.regenerate's runs
    def item_history(self, *, job_id=None, item_id=None) -> list[ItemHistory]  # oldest first
    def set_extraction(self, lesson_id, info: Mapping) -> None   # how its file was read (replaces)
    def extraction(self, lesson_id) -> dict | None
    def close(self) -> None                                                 # also a context manager
def text_sha256(text) -> str;  slugify(name) -> str;  check_lesson_id(lesson_id) -> str
```

Lessons are stored normalized; `sha256` of that text is unique, so adding the same text again
returns `(stored, False)`. A lesson id is the JSON lesson's `id`, else `slugify` of the file stem
(or title): letters, combining marks and digits kept, everything else one "-", so Thai file names
stay readable; "-2", "-3" ... are added while the id is taken. A given id that is taken by another
text, or holds `#` or whitespace, raises `ValueError`. Chunks come from `chunk_lesson` with the
pipeline's `CHUNK_MAX_TOKENS` / `CHUNK_MIN_TOKENS` (read at call time), which are stored with the
lesson; each chunk row also stores its `qgen.text.words` tokens (JSON), so BM25 never re-tokenizes.
`ensure_chunking` re-chunks a lesson whose stored sizes differ from the current ones and returns
true; chunking and tokenizing run before the write lock is taken. `revision()` grows on every
lesson add, delete or re-chunk (search caches key on it).

Jobs go queued → running (`claim_job`) → done (`finish_job`, stores the result JSON, progress 1)
or failed (`fail_job`, also straight from queued). `update_progress` and `finish_job` need a running
job, `fail_job` a queued or running one; otherwise `ValueError`. `list_jobs` leaves `result` out
(`None`). Items: `add_items` continues the job's positions and links each item to its lesson and
`chunks` row by (lesson_id, chunk_index); an unknown lesson or chunk gives `NULL`. `edit_item` keeps
`original` and sets `edited` when the shown item differs from it; `replace_item` (regenerate) makes
the new item both shown and original. Deleting a lesson cascades to its chunks; its items stay with
`lesson_id` and `chunk_id` set to `NULL`.

`item_history` records each regeneration and re-check of an item (`qgen.regenerate.ItemRun.to_dict()`
as `data`: the item before, the call, the checks, the trace), so a replaced item's earlier version
is never lost and the inspector can show the run; `add_item_history` raises `ValueError` for an
unknown kind or item and `TypeError` for data that is not JSON-ready. Entries are deleted with
their item or job. The table came after `SCHEMA_VERSION` 1 and is additive: `CREATE TABLE IF NOT
EXISTS` adds it to an older file on open and older code ignores it, so the version stays 1.

`lesson_extraction` (additive in the same way) keeps one record per lesson of how its file was
read: `qgen.extract.ExtractedDocument.summary()` plus `format`, `source` and `seconds` (pages, text /
OCR / empty pages, OCR candidates, OCR seconds and model, Thai repairs, warnings, every page's
`PageInfo`). `qgen ingest` and the app write it when they add a lesson (or when the lesson has
none yet); it is deleted with the lesson. `set_extraction` raises `ValueError` for an unknown
lesson and `TypeError` for data that is not JSON-ready.

Threads: one connection per thread (`threading.local`), WAL journal, `synchronous=NORMAL`, foreign
keys on, writes in `BEGIN IMMEDIATE` transactions with `BUSY_TIMEOUT_S` (30 s), so `claim_job`
gives each queued job to exactly one worker. Tuning knobs: `BUSY_TIMEOUT_S`, `MAX_LESSON_ID_LENGTH`.

## backend/qgen/retrieve.py: BM25, Qdrant, hybrid search

```python
DEFAULT_QDRANT_PATH = Path("data/library/qdrant")
MODES = ("hybrid", "bm25", "dense");  DEFAULT_MODE = "hybrid";  DEFAULT_K = 10
RRF_K = 1;  FUSION_DEPTH = 50;  BM25_K1 = 1.2;  BM25_B = 0.75;  UPSERT_BATCH_SIZE = 256

class BM25Index:
    def __init__(self, documents: Sequence[Sequence[str]], *, k1=BM25_K1, b=BM25_B)
    def scores(self, query_tokens) -> np.ndarray          # (n_documents,), 0 = no shared word
    def top(self, query_tokens, k) -> list[tuple[int, float]]   # score > 0 only, ties by position
def top_positions(scores, k) -> list[tuple[int, float]]
def rrf_fuse(rankings: Mapping[str, Sequence[key]], *, k=RRF_K) -> list[tuple[key, float]]

@dataclass(frozen=True)
class Hit:      # chunk, rank (1-based), score, bm25_rank, bm25_score, dense_rank, dense_score
                # properties lesson_id, chunk_index; to_dict(preview_chars=200)
class SearchResult:  # query, mode, mode_used, k, hits, lesson_ids (None = all), n_chunks,
                     # embedder, seconds, timings, embedded_chunks, errors; to_dict()
class IndexReport:   # model, embedded, kept, removed, embed_s, upsert_s

class VectorIndex:
    def __init__(self, path=DEFAULT_QDRANT_PATH)          # ":memory:" / None for tests
    def index_chunks(self, chunks, embedder, *, force=False) -> IndexReport
    def index_lesson(self, lesson_id, chunks, embedder, *, force=False) -> IndexReport
    def delete_lesson(self, lesson_id) -> int              # every collection
    def search(self, model, vector, *, lesson_ids=None, limit=DEFAULT_K) -> list[(lesson_id,
               chunk_index, cosine)]
    def count(self, model, lesson_id=None) -> int;  collections() -> list[str];  close()
class IndexLockedError(RuntimeError)                       # the folder is open in another process

class Retriever:
    def __init__(self, library, index=None, embedder=None)
    def search(self, query, lesson_ids=None, k=DEFAULT_K, mode=DEFAULT_MODE) -> SearchResult
    def ensure_indexed(self, lesson_ids=None) -> IndexReport | None
    def add_lesson(self, text, *, title=None, lang=None, source=None, lesson_id=None)
        -> tuple[Lesson, bool, IndexReport | None]
    def delete_lesson(self, lesson_id) -> bool             # library and every collection
def rank_lesson_chunks(topic, chunks, lang, embedder, *, mode=DEFAULT_MODE) -> list[Hit]
def collection_name(model) -> str;  point_id(lesson_id, chunk_index) -> str;  text_hash(text) -> str
```

BM25 is Okapi over `qgen.text.words` tokens (newmm Thai words, lower-cased English), numpy postings
with the term weight precomputed, IDF `ln(1 + (N - df + 0.5) / (df + 0.5))` (Lucene's; never
negative); a repeated query word counts per repeat. In library search the BM25 corpus is the chosen
lessons' chunks, built from the stored words and cached per (library revision, lessons).

Dense search uses Qdrant local mode (`qdrant_client`, imported when an index is opened): one
collection per embedding model, named `chunks-<model with unsafe characters as _>-<sha1[:8]>`
because local mode makes each collection a folder and `:` is not allowed in a Windows file name;
cosine distance; one point per chunk with id `uuid5(POINT_NAMESPACE, "<lesson_id>#<index>")` and
payload `lesson_id`, `chunk_index`, `text_sha256` (first 16 hex digits). `index_chunks` embeds only
chunks whose id is missing or whose hash differs, so indexing is idempotent; `index_lesson` also
deletes the lesson's points past its last chunk (an older chunking). Chunks go through
`embed_documents`, queries through `embed_queries`.

Hybrid = RRF of each retriever's top `FUSION_DEPTH` (at least k): `score = Σ 1 / (RRF_K + rank)`,
ties to the better best rank, then the BM25 list's order. Every hit carries both retrievers' ranks
and scores (None where that retriever did not list it or did not run), which is what the inspector
shows. bm25 mode runs BM25 only, dense mode dense only. In hybrid and dense mode the chosen lessons'
chunks that the index lacks are embedded first (`embedded_chunks`); dense hits whose
(lesson, chunk) is not in the library (a deleted lesson, an older chunking) are dropped. If the
embedder fails, hybrid falls back to BM25 (`mode_used = "bm25"`, a note in `errors`); dense raises
`LLMError`. A blank query, `k < 1`, an unknown mode or lesson, or dense/hybrid without an index and
embedder raise `ValueError`. `rank_lesson_chunks` is the same in memory for one lesson (cosine from
the embedder, no Qdrant), for single-lesson topic mode; it ranks every chunk (bm25 mode: only those
sharing a word).

Threads and processes: `VectorIndex` serializes Qdrant calls with a lock and embeds outside it;
`Retriever` may be shared. Qdrant local mode locks its folder, so only one process can open
`data/library/qdrant` (the web app, or one CLI command); a second gets `IndexLockedError`. Local
mode scans every point (no HNSW) and evaluates a lesson filter in Python: about 2,000 points took
8-15 ms per unfiltered query across the benchmark runs (it depends on what else the machine runs;
a lesson filter made a query about 2.5x slower in a 2,000-point probe), and an upsert commits one
SQLite row per point (2.5-3.5 ms each). Tuning knobs: `DEFAULT_MODE`, `RRF_K`, `FUSION_DEPTH`,
`BM25_K1`, `BM25_B`, `DEFAULT_K`, `UPSERT_BATCH_SIZE`; the measurements behind each are in their
docstrings and in Evaluation below.

## backend/qgen/planner.py: which chunk and level each item gets

```python
@dataclass(frozen=True)
class Slot:
    index: int            # item number in the job, 0-based
    chunk_index: int      # position in the chunk list passed to plan_slots
    bloom: Bloom
    difficulty: Difficulty

DEFAULT_BLOOM_MIX: dict[Bloom, float]        # remember .3, understand .3, apply .2, analyze .2
DEFAULT_DIFFICULTY_MIX: dict[Difficulty, float]  # easy .3, medium .5, hard .2

def plan_slots(chunks: list[Chunk], n_items: int, *, bloom_mix=None, difficulty_mix=None,
               strategy: str = "spread", weights: list[float] | None = None,
               max_per_chunk: int = 4, seed: int = 0) -> list[Slot]
```

`strategy="spread"` covers the whole lesson (every chunk gets an item before any gets two;
with fewer items than chunks, picks evenly spaced chunks); given `weights`, it uses them only for
the items beyond one per chunk, and once the positive-weight chunks are full the rest goes to the
zero-weight ones by `n_tokens`. `strategy="top"` requires `weights` (retrieval scores) and gives
a chunk with weight 0 no item. Returns at most `len(chunks) * max_per_chunk` slots, grouped by
chunk and, within a chunk, from the lowest Bloom's level up. Mixes accept string keys and need not
sum to 1. Tuning knobs: `DEFAULT_*_MIX`, `DEFAULT_MAX_PER_CHUNK`.

## backend/qgen/prompts.py: generation prompts

```python
PROMPT_VERSION: str   # "r<PROMPT_REVISION>-<sha256 of every template>", e.g. "r4-5f18372f"
FIELD_ORDER: tuple[str, ...]   # the alphabetical order Ollama makes the model write the fields in
def generation_messages(chunk: Chunk, slots: list[Slot], lang: str, *, style: str = "full",
                        lesson_title: str | None = None, avoid_stems: list[str] = (),
                        feedback: str | None = None) -> list[Message]
```

`style="full"` carries every item-writing rule (for prompted models); `style="short"` is the
minimal instruction the fine-tuned model is trained and served with. The excerpt comes first
and per-call instructions last, so Ollama can reuse the cached prefix across calls on a chunk;
`avoid_stems` and `feedback` come at the very end. Tuning knobs: `FULL_SYSTEM_PROMPT`,
`FIELD_GUIDE`, `BLOOM_DEFINITIONS`, `BLOOM_HINTS`, `DIFFICULTY_DEFINITIONS`.

## backend/qgen/generate.py: one call per chunk

```python
@dataclass
class GenerationCall:
    chunk_index: int                    # position in the chunk list (the slots' chunk_index)
    slots: list[Slot]
    messages: list[Message]
    result: LLMResult | None = None
    items: list[GeneratedMCQ | None] = []   # aligned with slots; None where the item failed
    item_errors: list[str | None] = []      # items[i] is None exactly when item_errors[i] is set
    error: str | None = None                # whole-call failure (server error, unparseable JSON)
    # properties: valid_items, label_mismatches

def generate_for_chunk(client, chunk, slots, lang, *, style="full", temperature=0.7, seed=None,
                       lesson_title=None, avoid_stems=(), feedback=None) -> GenerationCall
def generate(client, chunks, slots, lang, *, style="full", temperature=0.7, seed=0,
             lesson_title=None, on_progress=None) -> list[GenerationCall]
```

Model and server failures are recorded, never raised. A reply cut off by the output cap
(`MAX_TOKENS_BASE + MAX_TOKENS_PER_ITEM * n`) keeps its complete leading items; each lost item gets
a "lost: ..." error. `generate()` gives the call on chunk position `i` the seed `seed + i` and calls
`on_progress(0, total)` before the first call, then after every call.

## backend/qgen/checks.py and backend/qgen/ground.py: automatic checks

```python
@dataclass
class CheckResult:
    name: str        # evidence | evidence_length | language | banned_option | length_cue |
                     # stem_echo | answerable | single_answer | needs_lesson | duplicate
    passed: bool
    severity: str    # "reject" or "warn" (evidence_length and needs_lesson warn)
    detail: str = ""
    score: float | None = None

@dataclass
class ItemReport:
    item: MCQItem
    chunk_index: int
    checks: list[CheckResult]
    evidence_span: Span | None   # absolute offsets in the lesson text
    # properties: passed (no failed "reject" check), failures, warnings; check(name); to_dict()

def check_evidence(item, chunk: Chunk, lang) -> tuple[CheckResult, Span | None]
def check_surface(item, lang) -> list[CheckResult]      # language, banned_option, length_cue, stem_echo
def check_duplicates(items, embedder, *, threshold=0.85, key_threshold=0.85) -> list[CheckResult]
def verify_with_chunk(verifier, item, chunk, lang) -> list[CheckResult]   # answerable, single_answer
def verify_closed_book(verifier, item, lang) -> CheckResult               # needs_lesson (warn)
def run_checks(items: list[MCQItem], chunk_indexes: list[int], chunks: list[Chunk], lang, *,
               verifier=None, embedder=None, closed_book=True, on_progress=None,
               stats: CheckStats | None = None, duplicates: bool = True) -> list[ItemReport]
def repair_feedback(report: ItemReport, lang) -> str
# backend/qgen/ground.py
def locate_evidence(evidence, chunk: Chunk, lang) -> EvidenceMatch | None
def copied_evidence(evidence, chunk: Chunk, lang) -> str | None   # the exact chunk text it matches
```

`banned_option` also rejects two options that are the same answer written differently (equal
`ground.match_key`: case, spacing, punctuation and zero-width characters ignored), and catches a
Thai label list ("ก และ ข", "ข้อ 1 และ 2") only when it is the whole option, as the English rules
do, so "วิตามิน A และ D" stays allowed. `language` leaves English technical terms (runs of at most
`LANGUAGE_TERM_MAX_WORDS` Latin words) out of a Thai item's options and rationale.
`duplicates=False` leaves the duplicate check out of `run_checks`, for callers that judge
duplicates against their own kept set (the pipeline and `training/distill.py`). Evidence longer
than its whole chunk scores at most the chunk's share of it, so text wrapped around a short chunk
is not "found".

`run_checks` runs code checks first, then all verifier calls (with-chunk in chunk order, then
closed-book), then all embeddings, so Ollama swaps models as rarely as possible.
`on_progress(phase, done, total)` with phase `code | verify | closed_book | duplicate`. Without a
verifier the verifier checks are absent (not passed); without an embedder duplicates compare
stems only. A duplicate needs both the stem + key cosine (0.85) and the key cosine (0.85) against
one earlier item, or the same stem; the 0.92 first planned missed both measured near-duplicates.
The verifier reply (`VERIFIER_PROMPT_VERSION = "verify-v2"`) is reasoning, then a true/false
verdict per option (`supported`), then `best_option`. Error policy: an unusable verifier reply is a
failed check whose detail starts "Verifier reply unusable"; a server, HTTP or timeout failure raises
`LLMError`. `repair_feedback` writes English instructions for both languages. `ground.py` maps
evidence to sentence spans (`EVIDENCE_MIN_SCORE = 0.85`, calibrated in `evaluation/try_checks.py`).

## backend/qgen/pipeline.py: one job end to end

```python
@dataclass
class JobRequest:
    text: str; lesson_id: str; title: str | None = None; lang: str | None = None
    n_items: int = 10; bloom_mix=None; difficulty_mix=None; topic: str | None = None
    generator: str = "typhoon"; verifier: str | None = "gemma"; embedder: str | None = "bge-m3"
    style: str = "full"; seed: int = 0; repair_rounds: int = 1; closed_book: bool = True
    temperature: float = 0.7; backend: str = "ollama"; base_url: str | None = None
    def to_dict(self) -> dict                    # JSON-ready, text replaced by text_chars

@dataclass
class StageTrace:
    name: str; seconds: float; info: dict        # JSON-ready measurements

@dataclass
class Attempt:
    slot_index: int; round: int                  # round 0 = first generation, r = repair round r
    report: ItemReport | None; error: str | None = None; kept: bool = False
    # properties passed, verified (answerable ran); rank() -> (has item, passed, -failures,
    # -warnings); replaces(best) -> rank is higher and not (unverified vs verified)

@dataclass
class JobResult:
    lesson_id: str; lang: str; chunks: list[Chunk]; slots: list[Slot]
    calls: list[GenerationCall]                  # first-round calls, then repair calls
    reports: list[ItemReport]                    # the kept item of every slot that has one, slot order
    trace: list[StageTrace]
    title: str | None = None; text: str = ""     # normalized lesson text (offsets refer to it)
    attempts: list[Attempt] = []; call_rounds: list[int] = []; errors: list[str] = []
    request: JobRequest | None = None
    # properties: seconds, kept_attempts, passed_reports; summary() -> dict, with n_unverified
    # (kept items without verifier checks) and the first-round figures of the "check" stage
    def to_dict(self) -> dict    # request, summary, text, chunks, slots, items (checks, spans,
                                 # evidence_text), attempts, calls (messages, raw reply), trace

def run_job(request: JobRequest, *, on_progress=None, generator_client=None,
            verifier_client=None, embedder_client=None,
            chunk_weights: Sequence[float] | None = None) -> JobResult
# helpers shared with training/distill.py:
def items_from_calls(calls, seed, round_no=0) -> list[tuple[Slot, MCQItem | None, str | None]]
def recheck_duplicates(kept: list[MCQItem], reports: list[ItemReport], embedder) -> None
def rank_chunks(topic, chunks, embedder) -> list[tuple[int, float]]
def topic_weights(ranking, n_chunks, n_items, max_per_chunk=4) -> list[float]
def generation_info(calls, model=None) -> dict   # model: named even when every call failed
def check_pass_counts(reports) -> dict; length_cue_rates(items) -> dict
def slot_rng(seed, slot_index, round_no=0) -> random.Random
```

Stages and their trace names: `normalize`, `chunk`, `retrieve` (topic or `chunk_weights` only),
`plan`, `generate`, `check`, `repair-1` ... `repair-N`; the CLI puts an `extract` stage in front
(its info is `LoadedLesson.info`: format, pages, slides, OCR mode, text / OCR / empty pages, OCR
seconds and model, Thai repairs, warnings, `page_info`), and `qgen.rag` puts one in front of each
library lesson job from `Library.extraction` (0 seconds, `at_upload: true`, without `page_info`).
Each `info` holds the stage's numbers: chunk token min/mean/max; the topic ranking (each chunk's
fused score, weight, BM25 rank, dense rank and cosine; or `source: "caller"` and the weights); slots
per chunk and the Bloom's
mix; generator model, calls, prompt and output tokens, tokens/s, load/prompt/generate seconds and
the schema pass rate; checker models, pass counts per check, `CheckStats` and the embedder's
`EmbedStats` delta.

`on_progress(stage, fraction, message)`: `fraction` is how much of that stage is done (0 to 1).

Options are shuffled with `slot_rng(seed, slot, round)`, so regenerating one slot never moves
another's answer position. The duplicate check runs outside `run_checks`
(`recheck_duplicates`): new items are compared with every kept item and with each other, in
priority order (kept items, then new items passing every other reject check, then the rest), so a
rejected item never makes a good one a duplicate. After every repair round the kept set is
checked again (kept items by round, then slot), so no verdict refers to an item that was replaced.
Chunks without body text (`qgen.text.has_body_text`) get no slot.

**Topic mode** ranks the lesson's chunks with `qgen.retrieve.rank_lesson_chunks(topic, chunks,
lang, embedder, mode=TOPIC_RETRIEVAL)`, keeps the top `max(TOPIC_MIN_CHUNKS, ceil(n /
max_per_chunk))` chunks with their scores as weights (others 0) and plans with `strategy="top"`.
`TOPIC_RETRIEVAL = "hybrid"`: BM25 over the chunks' `words` fused by RRF with the cosine between
`embed_queries([topic])` and `embed_documents(chunk texts)`. It replaced the dense-only
`rank_chunks` (kept as the `"dense"` option) because hybrid is at least as good as dense on every
metric of every set in evaluation/reports/retrieval.md (bge-m3): MRR@10 0.965 vs 0.945 Thai (190 passages),
0.932 vs 0.909 Thai (1,903 passages), 0.872 vs 0.827 English (2,067 passages); recall@5 0.987 vs
0.968, 0.953 vs 0.926, 0.968 vs 0.941. That benchmark ranks thousands of passages by question
while a lesson has tens of chunks and a topic is a short phrase, so it supports the direction
rather than measuring lessons. If the embedder fails, the job still covers the whole lesson (as
before), and the trace says so.

**Caller-supplied weights.** `run_job(..., chunk_weights=w)` is topic mode with the ranking done
outside (qgen.rag ranks chunks across lessons): one weight per chunk as `chunk_lesson` splits the
lesson with `CHUNK_MAX_TOKENS` / `CHUNK_MIN_TOKENS`, `strategy="top"`, no ranking call, so no
embedder is needed for it; the `retrieve` stage records `source: "caller"` and the positive
weights. A wrong count, a negative or non-finite weight, or all zeros raise `ValueError` before
any model call.

**Repair.** Up to `repair_rounds` rounds. Each round regenerates every slot whose best attempt
failed a reject check or produced no item: one call per chunk, seed
`seed + round * REPAIR_SEED_STRIDE + chunk position`. With `style="full"` the call carries
`repair_feedback` for each failed slot ("Question k: ..." when a call carries several) and the
stems of every kept item as `avoid_stems`. With `style="short"` it is a plain re-sample (no
feedback, no avoid section), because the fine-tuned model is served only prompts it was trained
on and no training row has those sections. The new items go through every check again; a slot
keeps the better-ranked attempt (ties keep the earlier one), and an attempt without verifier
checks never replaces one that has them. Repair stops early when every slot passes, or when every
call of the previous round failed.

**Failures.** Generator failures stay in their `GenerationCall`. A verifier `LLMError` drops the
verifier for the rest of the job and keeps the code checks; items left without verifier checks are
counted in `summary()["n_unverified"]` and cannot displace verified ones. An embedder `LLMError`
falls back to stem-only duplicates (and a topic job covers the whole lesson), and the duplicate
refresh of the kept set is then skipped. Each is noted in `JobResult.errors`. `run_job` raises
`ValueError` only for a bad request.

Tuning knobs: `CHUNK_MAX_TOKENS`, `CHUNK_MIN_TOKENS`, `GENERATOR_NUM_CTX`, `VERIFIER_NUM_CTX`,
`TOPIC_MIN_CHUNKS`, `TOPIC_RETRIEVAL`, `REPAIR_SEED_STRIDE`, `DEFAULT_OLLAMA_URL`.

## backend/qgen/rag.py: topic jobs across lessons (the RAG mode)

```python
LESSON_SEED_STRIDE = 100_000

@dataclass
class TopicRequest:
    topic: str; lesson_ids: list[str] | None = None; n_items: int = 10; k: int | None = None
    mode: str = "hybrid"; max_per_chunk: int = 4
    # plus JobRequest's generation fields with its defaults: bloom_mix, difficulty_mix,
    # generator, verifier, embedder, style, seed, repair_rounds, closed_book, temperature,
    # backend, base_url
    def search_k(self) -> int          # k, or max(TOPIC_MIN_CHUNKS, ceil(n_items / max_per_chunk))
    def job_request(self, lesson, n_items, seed) -> JobRequest
    def to_dict(self) -> dict;  from_dict(data) -> TopicRequest   # the jobs.request JSON

@dataclass
class TopicResult:
    request: TopicRequest; search: SearchResult; allocation: dict[str, int]
    lessons: list[JobResult]           # one per lesson that got items, allocation order
    reports: list[ItemReport]          # merged: lesson by lesson, slot order; report_lessons aligned
    report_lessons: list[str]; trace: list[StageTrace]; errors: list[str] = []
    # properties seconds, passed_reports; summary() -> dict; to_dict() -> dict

def run_topic_job(library, request, *, index=None, on_progress=None, generator_client=None,
                  verifier_client=None, embedder_client=None) -> TopicResult
def run_library_job(library, job_id, *, index=None, on_progress=None, generator_client=None,
                    verifier_client=None, embedder_client=None) -> TopicResult | JobResult
def allocate_items(hits, n_items, max_per_chunk=4) -> dict[str, int]
def chunk_weights(lesson_id, n_chunks, hits) -> list[float]
def job_fraction(stage, fraction) -> float
def new_items(result: TopicResult | JobResult) -> list[NewItem]
def lesson_job_request(library, data) -> JobRequest
```

`run_topic_job` stages (trace names): `retrieve` (every chosen lesson is first re-chunked if the
pipeline's chunk sizes changed, and its stale vectors dropped; then `Retriever.search(topic,
lesson_ids, k=search_k(), mode)`; info = `SearchResult.to_dict()` plus `rechunked` and
`allocation`), one `lesson <id>` per lesson job, and `merge`. `allocate_items` splits the N items
over the hits' lessons in proportion to each lesson's summed hit score (largest remainder, ties to
the better-ranked lesson, at most `max_per_chunk` per hit, hits on heading-only chunks ignored);
a lesson with 0 gets no job. Each lesson job is `run_job(request.job_request(lesson, share, seed +
position * LESSON_SEED_STRIDE), chunk_weights=chunk_weights(...))`, with the same embedder
instance (its cache makes the merge cheap). `merge` runs `recheck_duplicates([], all reports,
embedder)` when there are two or more lessons, so an item repeating another lesson's item fails
`duplicate`; the verdicts are replaced in place (the per-lesson results show them too). Once the
embedder has failed anywhere in the job (hybrid search, a re-index, a lesson job: an error holding
`EMBEDDER_FAILED`), the later lesson jobs run with `embedder=None` and the merge compares stems
only, instead of waiting on it again. Lesson job errors are copied into `errors` with the lesson id
in front. `ValueError` for a blank topic, `n_items < 1`, an unknown mode or lesson, an empty
`lesson_ids` list, an empty library, or dense/hybrid without an index or embedder; `LLMError` only
from dense mode's search (hybrid falls back to BM25).

`run_library_job` claims a queued job (else `ValueError`), runs it (`topic`: the request is
`TopicRequest.to_dict()`; `lesson`: `{"lesson_id", plus JobRequest fields except text}`), stores
`new_items(result)` and `result.to_dict()`, and marks it done; anything raised marks it failed with
`"<Type>: <message>"` and is raised again. Progress goes to the job row as one fraction: retrieve
`RETRIEVE_SHARE` (5%), lesson jobs 90% (each estimated by `job_fraction`: generate 0-0.5, check
0.5-0.8, repair 0.8-1.0), merge `MERGE_SHARE` (5%). `on_progress(stage, fraction, message)` sees
stages `retrieve`, `lessons` (fraction of all lesson jobs; the message names the lesson and its
pipeline stage), `merge`, `done`.

Known costs: each lesson job loads the generator, then the verifier, then the embedder, so on the
8 GB GPU a topic job over L lessons can swap models up to 3L times (visible as `load_s` per lesson
trace); batching the stages across lessons is not done yet.

## backend/qgen/regenerate.py: regenerate or re-check one stored item

```python
REGENERATE_ROUND_BASE = 50
SETTING_FIELDS = ("generator", "verifier", "embedder", "style", "temperature", "closed_book",
                  "backend", "base_url")

@dataclass(frozen=True)
class PlannedSlot:   # seed (the item's lesson job's), index, bloom, difficulty, found
@dataclass
class ItemContext:   # stored, job, lesson, chunk, request (JobRequest), slot, planned, kept,
                     # other_stems
@dataclass
class ItemRun:       # kind, item_id, job_id, lesson_id, chunk_id, slot, round, seed, changed,
                     # passed, before, after, call, checks, trace, errors, seconds; to_dict()

def regenerate_item(library, item_id, *, seed=None, generator_client=None, verifier_client=None,
                    embedder_client=None) -> ItemRun
def recheck_item(library, item_id, *, verifier_client=None, embedder_client=None) -> ItemRun
def item_context(library, item_id) -> ItemContext
def planned_slot(job, stored) -> PlannedSlot
def job_settings(request: Mapping) -> dict;  stored_report(stored) -> ItemReport;  snapshot(stored) -> dict
```

**Regenerate** is one more repair round for one slot. The slot comes from the job's stored result
(`planned_slot`): for a lesson job, `result["items"][position]["slot"]`; for a topic job, the k-th
item of a lesson in the merged list is the k-th kept item of that lesson's job
(`result["lessons"]`), whose own seed is used. Without a usable result it falls back to the job
seed, the item's position and the stored original's level and difficulty (`found = False`). The
chunk is the library's chunk row (`StoredItem.chunk_id`); the settings are the job request's
`SETTING_FIELDS` on top of `JobRequest`'s defaults. The n-th regeneration of an item (n = its
earlier "regenerate" history entries) is round `REGENERATE_ROUND_BASE + n`: sampling seed
`seed + round * REPAIR_SEED_STRIDE + chunk.index`, options shuffled with `slot_rng(seed, slot,
round)`; a `seed` argument replaces the sampling seed. With `style="full"` the call carries
`avoid_stems` (every other non-deleted item of the set) and, if the stored item fails a reject
check, `repair_feedback` for it; a passing item's own stem joins `avoid_stems` instead. With
`style="short"` it is a plain re-sample (as in the pipeline's repair). The new item goes through
the pipeline's check round (`qgen.pipeline._check_entries`: code checks, verifier with and without
the chunk, then `recheck_duplicates` against the set's other passing items) and is stored with
`Library.replace_item` (new evidence offsets, `edited` cleared). No usable item (a failed call, a
schema error) leaves the stored item as it was, with `changed = False` and the reason in `errors`.

**Re-check** runs the same check round on the item as shown (after an edit) and stores the
verdicts with `Library.edit_item(item_id, item, checks=..., passed=...)`, which keeps the original.
If the item was edited again while the checks ran, the verdicts are not stored (`changed = False`,
noted in `errors`), so a re-check never writes an older version back; the newer edit gets its own
re-check. A regeneration's `before` is the item as it was just before the replacement.

Both build missing clients with the pipeline's builders (`_make_generator`, `_make_verifier`,
`_make_embedder`: the same `num_ctx` per role), drop a server that fails for the rest of the run (a
verifier failure keeps the code checks, an embedder failure compares duplicates by stem only), and
record the run with `Library.add_item_history`. `ValueError` for an unknown item, a job that is not
done, or a lesson or chunk no longer in the library (deleted, or re-chunked since the job). Tuning
knob: `REGENERATE_ROUND_BASE` (above the repair rounds; rounds 50-99 stay inside one lesson job's
`LESSON_SEED_STRIDE` range).

## backend/qgen/cli.py: the `qgen` command

```
qgen chunk <file> [--max-tokens 1200] [--min-tokens 300] [--ocr auto|always|never] [--ocr-model M]
qgen generate <file> [-n 10] [--model typhoon] [--backend ollama|openai] [--base-url URL]
              [--verifier gemma|none] [--embedder bge-m3|none] [--style full|short] [--seed 0]
              [--temperature T] [--topic TEXT] [--lang th|en] [--repair-rounds 1]
              [--no-closed-book] [--out result.json] [--quiet] [--ocr ...] [--ocr-model M]
qgen generate --library --topic TEXT [--lesson ID ...] [--mode hybrid|bm25|dense] [-k K]
              [--library-dir data/library] [any generate option above except <file>/--lang]
qgen generate --library --lesson ID [...]                  # one whole library lesson
qgen ingest <files...> [--embedder bge-m3|none] [--ocr ...] [--ocr-model M] [--library-dir data/library]
qgen lessons [--library-dir data/library]
qgen search "<query>" [--lesson ID ...] [--mode hybrid|bm25|dense] [-k 10] [--embedder bge-m3]
            [--library-dir data/library]
qgen serve [--host 127.0.0.1] [--port 8000] [--library-dir data/library]   # the web app (backend/qgen_api/)
```

Files go through `qgen.extract`; a `.json` file is read as a `data/test` lesson (and keeps its `id`
in the library). `load_lesson(path, *, ocr, ocr_client, ocr_model, on_progress)` reads a file and
`load_lesson_bytes(data, filename, same keywords)` an upload's bytes, the same way (the app's
upload uses the latter; a UTF-8 byte-order mark in a JSON lesson is accepted). `--ocr` (default
`auto`) and `--ocr-model` (default `qgen.ocr.DEFAULT_OCR_MODEL`) go to `qgen.extract`; OCR progress
goes to stderr as `[extract]` lines (not with `generate --quiet`). `chunk` prints how a PDF's pages
were read (`describe_extraction`: pages by method, OCR seconds and model, the OCR pages, what `auto`
would read when OCR was off, Thai repairs); `ingest` adds the first of those lines to each file's
line and stores the record (`Library.set_extraction`). `serve` imports `qgen_api.server` only when it runs and calls
`serve(library_dir, host=, port=)`; it exits 1 with a message if the vector index is open in
another process. `generate` prints each item with a mark per check (`+` passed, `x` failed reject,
`!` failed warning), the pass counts per check (first round and final), the length-cue rates and
the stage timing table; `--out` writes `JobResult.to_dict()` plus the source file name.
`generate --library` creates a library job (kind `topic`, or `lesson` for one `--lesson` without
`--topic`), runs it with `run_library_job`, prints the retrieved chunks, the items per lesson,
every item, the merged pass counts and the stage tables (topic job, then each lesson job); `--out`
writes the result's `to_dict()` plus `job_id`. Lesson ids are checked before a job is created.
`ingest` adds each file (an unreadable one is skipped and the exit status is 1) and indexes it with
the embedder; if the embedder fails, the lesson stays stored and the next search indexes it.
`search` prints each hit's fused score, BM25 rank and score, dense rank and cosine, chunk id,
heading and the start of the text, plus the timings. `--library-dir` holds `library.sqlite` and
`qdrant/`. The vector index is opened only by commands that need it (not `lessons`, not bm25
mode). Exit status 1 with a message for a bad file or request, a vector index open in another
process (`IndexLockedError`), or a failing embedder in dense search. Progress goes to stderr;
stdout is UTF-8.

## backend/qgen_api/ and frontend/: the web app

The web app has two halves on one origin. `backend/qgen_api/` is a FastAPI JSON API with one
background worker thread; `frontend/` is a React single-page app (TypeScript, Vite, MUI, TanStack
Query) built into `frontend/dist/`. `uv run qgen serve` opens `<library-dir>/library.sqlite` and
`<library-dir>/qdrant`, serves the API under `/api` and the built app everywhere else, and
starts the worker. The API contract is `docs/api/openapi.yaml`; additive changes to it are logged
in `docs/api/CHANGES.md`.

**Serving.** `/api/**` answers JSON with `Cache-Control: no-store`. Hashed files under `/assets/`
and `/fonts/` are cached for a year; every other GET outside `/api` returns `index.html` (the
client router decides the page). Every response carries `X-Content-Type-Options: nosniff`,
`Referrer-Policy: same-origin`, `X-Frame-Options: DENY` and a Content-Security-Policy that allows
only same-origin scripts, fonts and connections. FastAPI's `/docs` and `/redoc` are off because
they load scripts from a CDN. In development `npm run dev` serves the app on port 5173 and
proxies `/api` to `qgen serve`.

**API conventions.** Cookie sessions (`qgen_session`, HttpOnly, SameSite=Lax); no token is
readable from JavaScript. Every `/api` route needs a session except `/api/auth/*`,
`/api/practice/*` and `/api/health`; owner-only routes answer 403 `owner_only`, and an id from
another account's space is a 404. Unsafe methods are refused with 403 `cross_site` when
`Sec-Fetch-Site` is `cross-site` or the `Origin` host differs from `Host`, and a JSON body must be
sent as `application/json` (415 otherwise). Collections are `{items: [...]}`; timestamps are ISO
8601 UTC. Errors are `application/problem+json` with a stable `code` (`invalid_request`,
`not_signed_in`, `owner_only`, `not_found`, `conflict`, `limit_reached`, ...) and a `detail`
sentence the app shows as it is, next to the field when `field` is set. Actions are
sub-resources: `/restore`, `/revert`, `/keep`, `/regenerations`, `/reroll`, `/share`.

**Modules.** `server.py` builds the app (`create_app`: middleware, routers, the built app, the
worker) and runs it (`serve`). `routes/` holds one thin router per API tag (system, auth,
account, admin, meta, lessons, jobs, items, scenarios, tasks, practice): parse, call a helper,
shape the reply. `views.py` shapes library rows into the JSON of the contract; `schemas.py` holds
the request models (`extra="forbid"`); `problems.py` maps exceptions to problem responses.
`worker.py`, `events.py`, `jobview.py`, `presets.py`, `inspector.py`, `exports.py`,
`quizexports.py`, `practice.py`, `accounts.py`, `access.py`, `limits.py` and `spaces.py` keep the
behaviour described below.

**Worker.** One thread runs everything that calls a model, one thing at a time, because the
generator, verifier, embedder and OCR model share one GPU: first the queued tasks (read an
uploaded PDF with OCR, index a lesson's chunks, regenerate an item, re-check an edited item), then
the oldest queued library job through `qgen.rag.run_library_job`, which writes progress to the job
row and stores the items and result. A task already queued for the same kind and target is
returned instead of a second one. Request threads only read and write the library; they never call
a model. At startup every job still marked running is failed with "Interrupted: ...", so only one
process may run jobs on a library at a time. `clients(settings)` gives each job or task its model
clients; tests pass fakes.

**Uploads and OCR.** `POST /api/lessons` reads every file without OCR. A PDF with pages that need
OCR goes to an extract task instead (`Worker.submit_extract`), which reports pages read out of
pages to read, adds the lesson with its page record and queues the index task. `GET
/api/lessons/{id}` includes the record as `extraction`. An empty library offers sample lessons
(`POST /api/lessons/samples`) from `data/test/lessons`.

**Jobs and live progress.** `POST /api/jobs` takes a whole-lesson or topic request (lessons or a
topic, number of questions, question types and forms, scenario fields, preset, verifier, seed,
repair rounds) and queues it. `GET /api/jobs/{id}/events` streams the job status as Server-Sent
Events: one message at once, then one per change, a comment after 15 s of silence, `event: gone`
when the job is deleted, and the end of the stream when the job finishes. The app closes the
stream on a terminal status and falls back to polling `GET /api/jobs/{id}` if the stream fails.
`stage_text` and `busy_text` describe progress in plain words ("Checking the answer to question 4
of 6").

**Items and scenarios.** Edit keeps the original (`Library.edit_item`) and queues a re-check, so
the verdict describes the edited item (skipped when the lesson is gone). Regenerate queues
`qgen.regenerate.regenerate_item`; delete and restore are `Library.delete_item` and
`restore_item`; revert shows the generated original again with the checks it had, read from the
item history without a model call; keep marks a failed item as accepted. Scenario edits and
regenerations go through `qgen.scenario_edits`. Mutations answer `{item, task}` or
`{scenario, task}`, and the app writes the returned item into its cache at once. An item's
verdict is Passed (every reject check passed; warnings show as notes), Failed (a hard check
failed: evidence not in the lesson, wrong language, a catch-all or repeated option) or Needs
review (only judgement checks failed).

**Inspector.** `GET /api/jobs/{id}/inspector` returns the data behind the How it works view of a
set: the stage timeline and table (seconds, share, tokens, tokens/s, load, prompt and generate
seconds), pass counts per check for the first round, the job's end and now, `WHERE_TO_TUNE` for
every failing check (the stages involved, the usual cause, the module constants to change),
retrieval hits for topic jobs with their BM25 and dense RRF parts, the plan per lesson, every
generation call and attempt, and the item history. `GET /api/how-it-works` lists the nine stages
of [docs/architecture.md](../architecture.md).

**Exports.** The items that are not deleted, optionally filtered like the set page, numbered as
the page numbers them: Word (DOCX, questions then an answer key with rationale, source sentence
and level), CSV (UTF-8 with a BOM; a cell that starts with a formula character gets a leading
apostrophe), JSON (job and items with their checks) and the quiz formats of
[scenario-sets.md](scenario-sets.md#exports). Lesson and model text is untrusted in the files too.

**Frontend structure.** `src/app/` holds the providers, the router and the session guards;
`src/api/` the typed client generated from `docs/api/openapi.yaml` (`npm run gen:api`), query keys
and the problem-to-`ApiError` mapping; `src/lib/` the formatters and the live-update hooks
(`useJobStream`, `usePoll`, `useTaskWatch`); `src/shell/` the sidebar, drawer, top bar and theme
switch; `src/components/` shared controls; `src/glyph/` the decorative background;
`src/features/library/` the composer, lessons and set list; `src/features/inspector/` the
inspector and How it works; `src/features/sets/` the set page and its edit pages;
`src/features/practice/` the practice page. Each feature exports its own routes, which the router
loads lazily. English UI text lives in typed catalogs under `src/i18n/en/`; labels for checks,
presets, stages and verdicts come from `GET /api/meta` and `GET /api/how-it-works`.

**Routes.** `/` and `/jobs/new` (composer), `/lessons`, `/lessons/:lessonId`, `/jobs`,
`/jobs/:jobId` (set page), `/jobs/:jobId/items/:itemId/edit`,
`/jobs/:jobId/scenarios/:scenarioId/edit`, `/jobs/:jobId/inspector`, `/how-it-works`,
`/jobs/:jobId/practice` (owner preview), `/p/:token` (public practice link), `/account`, `/admin`
(owner only), and the sign-in pages `/login`, `/setup`, `/signup` and `/reset`. Invite, reset,
setup and practice links keep the shapes of earlier releases, so links already issued still work.

**Look and motion.** Cream canvas, clay accent, serif headings and sans body, from design tokens
shared by the CSS and the MUI theme; colour pairs were checked against WCAG 2.x contrast. Fonts are
local woff2 subsets (Latin and Thai) under the SIL Open Font License. Thai text carries
`lang="th"`, a line height of 1.8, no letter-spacing and no justification. The decorative glyph
background (`src/glyph/`) draws faint Thai consonants, A-D, `?` and a check mark on a fixed canvas
that reacts to the pointer, keeps a calm zone around what the user reads or types, settles within
1.5 s and draws nothing while idle. It is `aria-hidden` and never takes the pointer. Motion is on
by default and off when the system asks for reduced motion; the visible Motion switch turns it
off, and the choice persists in `localStorage` (WCAG 2.2 SC 2.2.2).

**Accessibility.** A skip link first; a visible focus ring; toasts in an `aria-live="polite"`
region that stay 6 s and carry Undo where it applies; disclosures are buttons with
`aria-expanded`; controls are at least 32 px tall and primary buttons 44 px; status chips pair
colour with an icon and a word. Under 900 px the sidebar becomes a drawer that traps focus and
closes on Esc.

**Tests.** `backend/tests/` runs the API with `TestClient`, a temporary library, an in-memory
Qdrant and fake model clients; `run_pending()` runs the worker's queue in the test thread.
`backend/tests/test_contract.py` checks that the routes equal the contract and validates recorded
responses against its schemas. The frontend runs `npm run typecheck` against the generated types,
Vitest component tests with mocked API handlers, and Playwright end-to-end tests.

## Training data

Wikipedia passages, `data/sft/passages/<lang>-<pageid>.json` (`training/fetch_passages.py`): the
test-lesson fields (`id`, `lang`, `source`, `title`, `url`, `license`, `retrieved_at`, `chars`,
`sha256`, `text`) plus `pageid`, `category` (the subject key), `found_in` (the category or search
that listed the page) and `counterpart` (the page's title in the other language, or null). Only
top-level `*.json` files are passages (`_cache/` also holds JSON). `MANIFEST.tsv`,
`EXCLUSION_LIST.tsv` (test titles, redirects and counterparts) and `EXCLUDED.tsv` sit next to them.

Source item records, `data/sft/items/<source>.jsonl`, one per line:

```json
{"source": "sciq", "passage_id": "sciq-train-123", "lang": "en", "title": null,
 "heading": null, "passage": "...", "items": [{GeneratedMCQ fields}], "license": "CC BY-NC 3.0"}
```

Optional fields: `document_id` (the whole source document, for the split; default: `passage_id`
up to `#`). `training/distill.py` writes `source: "selfgen"`, `passage_id` = the chunk id
(`th-1024194#2`), `document_id` = the passage id, the chunk text as `passage`, and also `url`,
`category`, `generator`, `verifier`, `prompt_version` and `verifier_prompt_version`; each kept
item's evidence is the exact chunk text it matched (`qgen.ground.copied_evidence`). Records may
hold several items (a chunk's kept items; SciQ questions sharing a support paragraph). A builder
may leave `<source>.stats.json` next to its records (SciQ's skip counts); readers take only
`*.jsonl`. SciQ evidence is the support sentence that states the key and repeats the question's
words (or two contiguous sentences when the key's own sentence does not); passages with
OpenStax-style page markers are dropped by default (docs/design/decisions.md).

Training files, `data/sft/train.jsonl` and `val.jsonl` (TRL conversational prompt–completion
format; loss on the completion only), written by `training/build_sft.py`:

```json
{"prompt": [{"role": "system", ...}, {"role": "user", ...}],
 "completion": [{"role": "assistant", "content": "{\"items\": [...]}"}],
 "source": "sciq", "passage_id": "sciq-train-123+sciq-train-480", "document_id": "...",
 "split_group": "...", "lang": "en", "prompt_version": "r4-5f18372f"}
```

The prompt is `generation_messages(..., style="short", lesson_title=title)` on a `Chunk` holding the
record's passage, with slots taken from each target item's Bloom's level and difficulty, so the
request always matches the answer. The completion's item keys are in `FIELD_ORDER` (the order
Ollama makes the model write them), `ensure_ascii=False`. `training/runpod/train_lora.py` keeps only
`prompt` and `completion`.

Nothing from `data/test/` may appear in training data. A record is dropped if its title is a test
title (or a redirect or counterpart of one), if a passage line of 40+ characters hashes like a test
lesson line, or if its passage and items share any English word 8-gram, or any Thai 60-character
shingle (spaces removed; a Thai word 8-gram is often one name), with the test lessons of its
language. Repeated items (same stem and key) are dropped and records repeating a passage are merged.
Then every item goes through the app's code checks: evidence that is not an exact copy becomes the
passage text it matches, and an item failing evidence or a surface check is dropped. SciQ records
are packed into rows of 1-4 items (`PACK_ITEMS_MIX`, at most `PACK_MAX_TOKENS`, items from the
lowest Bloom's level up), and a source keeps at most `SOURCE_MAX_ROWS` rows (SciQ 1,000).
The split is by group: one source document, joined with its other-language counterpart; 5% of each
(source, language) stratum of 20+ records goes to val, by whole groups in a seeded order. Rows are
written shuffled with the seed and carry `document_id` and `split_group`.

**Readiness.** The fine-tune targets a Thai generator, so `build_sft.readiness_problems` says a set is not ready
with fewer than `MIN_THAI_TRAIN_ROWS` (300) Thai train rows, fewer than `MIN_THAI_VAL_ROWS` (10)
Thai val rows, or a Thai share under `MIN_THAI_ROW_SHARE` (20%). A set that is not ready is still
written but marked NOT READY in `build_stats.json` and the data card, and `build_sft.py` exits 2
(`--allow-not-ready` for plumbing runs). `training/check_sft_data.py` applies the same rules, and
also checks that every row is what the app serves: items' keys in `FIELD_ORDER`, `prompt_version`
equal to `PROMPT_VERSION`, the prompt equal to `generation_messages(style="short")` for its
excerpt, title and slots (slots read only after `</excerpt>`), evidence an exact copy of the
excerpt, items passing `check_language`, and no split group in both files. `training/runpod/train_lora.py`
reports eval loss for all of val and per (source, language).

## Evaluation

`th-photosynthesis`, `en-photosynthesis`, `th-cell` and `en-cell` are dev lessons
(`evaluation/try_generate.py` `DEV_LESSON_IDS`): prompt revisions r1-r4 and the duplicate thresholds
were tuned on them. The generation scorecard on the 40 test lessons is reported with and without
them, and future prompt or threshold tuning uses Wikipedia passages (`data/sft/passages`).
`EVIDENCE_MIN_SCORE` was calibrated on synthetic edits of all 40 lessons' sentences, not on
generated items.

**Retrieval** (`evaluation/bench_retrieval.py` → `evaluation/reports/retrieval.md`, raw numbers in
`runs/bench_retrieval.json`, vectors cached in `data/cache/retrieval/`). Corpus = a split's unique
contexts (normalized), query = a question, gold = its context; recall@1/5/10, MRR@10, index build
seconds (embedding time is measured when a vector is made and cached with it) and mean query
milliseconds, for BM25, dense and hybrid with bge-m3 and qwen3-embedding:0.6b. Sets: `th` =
iapp_wiki_qa_squad validation (742 questions, 190 passages), `th-large` = the same questions
against the contexts of all three splits (1,903 passages; 190 passages leave every method near the
ceiling), `en` = SQuAD v1.1 validation (1,000 of 10,570 questions sampled with seed 0, 2,067
passages). Dataset revisions are pinned in the script. The RRF k, fusion depth and BM25 k1/b
sweeps run on the same questions, and `RRF_K = 1` was chosen from them, so the hybrid rows are
slightly optimistic; the other knobs stayed at their standard values because the sweep moved
them by 0.005 MRR@10 or less. Results (bge-m3, MRR@10 hybrid / dense / BM25): th 0.965 / 0.945 /
0.961, th-large 0.932 / 0.909 / 0.926, en 0.872 / 0.827 / 0.807; bge-m3 beats qwen3-embedding in 5
of 6 (set, method) pairs; a hybrid query took 21-34 ms across runs, about 19 ms of it the query
embedding.
