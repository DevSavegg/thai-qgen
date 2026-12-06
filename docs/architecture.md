# Architecture

Thai-QGen is a retrieval-augmented generation (RAG) system for exam writing. Lessons are
extracted, chunked, embedded and stored in a lesson library. A topic query retrieves the chunks
to ask about, or the planner covers a whole lesson so that no section is skipped. A local model
writes the questions in a fixed JSON format, automatic checks reject bad ones, and the inspector
shows what every stage produced and how long it took.

Every stage has a metric and tuning knobs. The table below is the map the inspector follows: it
places each stage of a job's trace on its row, and `qgen_api.inspector.WHERE_TO_TUNE` names the
knobs for each failing check.

## Pipeline stages

| # | Stage | Measured by | If the output is wrong, tune | If it is slow, tune |
|---|---|---|---|---|
| 1 | Extract: PDF, DOCX, TXT, Markdown, HTML to text; slide decks page by page, picture pages by OCR | share of pages with usable text; OCR character error rate (CER) | Thai text-layer repairs, the OCR page rule, the OCR model (Typhoon OCR 1.5 3B) | OCR only picture pages with no text layer; cache by file hash |
| 2 | Normalize and segment (Thai) | spot checks; tokens per character | normalizer rules, `newmm` dictionary, sentence splitter | - |
| 3 | Chunk, keeping character offsets | size distribution; share of chunks that cut a sentence | chunk size, overlap, heading-aware splits | fewer, larger chunks |
| 4 | Embed and index in the vector store | recall@k of the embedder on labelled pairs | embedding model | smaller embedder, batching, cache by hash |
| 5 | Retrieve chunks for a topic | recall@k and MRR@10 on labelled queries | BM25, dense or hybrid (RRF), k | cached vectors, smaller k |
| 6 | Plan: spread N questions over chunks, a Bloom's level and difficulty per slot | chunk coverage; Bloom's mix against the request | allocation weights | - |
| 7 | Generate: language model with JSON-schema-constrained output | schema pass rate; tokens/s | prompt, temperature, model, fine-tune | quantization, shorter prompt, fine-tune |
| 8 | Check, with repair rounds | pass rate per check; verifier agreement with a stronger judge and with human labels | verifier model, thresholds, repair prompt | group calls by model (fewer model swaps) |
| 9 | Ground: locate the source sentence | share of questions with a located sentence | match threshold, embedder | precomputed sentence vectors |
| - | End to end | share of questions usable unedited (rubric); P50 and P95 latency | - | - |

### Checks in stage 8

- **Evidence is in the lesson:** the quoted evidence is found in the chunk (fuzzy match).
- **Answerable from the chunk:** a verifier model reads the chunk and picks the key.
- **Only one right answer:** in the same call, the verifier marks no distractor as correct.
- **Not a duplicate:** embedding similarity against the other questions in the set.
- **Surface:** the question is in the requested language, has no "all of the above", and gives no
  cue: the key does not stand out from the distractors by its length or by repeating the
  question's words.
- **Stand-alone:** the question does not depend on an example or figure that the student cannot
  see.
- **Needs the lesson** (reported, not a reject): the verifier answers without the chunk. Famous
  topics are often answerable from general knowledge, so this is a warning and a metric.

Scenario sets add scenario checks (grounded scenario, uses the scenario, no answer leaked by the
scenario); see [design/scenario-sets.md](design/scenario-sets.md).

The same check code filters training data, scores evaluations and gates the web app.

## Modules

### `backend/qgen`: the pipeline

| Module | Stage | Role |
|---|---|---|
| `extract.py`, `ocr.py`, `loading.py` | 1 | Files to text; Thai text-layer repairs; OCR of picture pages through Ollama |
| `text.py` | 2, 3 | Normalization, Thai word and sentence segmentation, chunks with character offsets |
| `embed.py` | 4 | Embeddings through Ollama, with a cache |
| `library.py` | 4 | SQLite store for lessons, chunks, jobs, items, scenarios and edit history |
| `retrieve.py` | 5 | BM25, Qdrant vector search and reciprocal rank fusion |
| `planner.py` | 6 | Which chunk, type, form, Bloom's level and difficulty each slot gets; balanced key positions |
| `prompts.py`, `forms.py`, `generate.py` | 7 | Prompt templates, question forms and one generation call per chunk |
| `schema.py` | 7 | The output contract (`MCQItem`, question types, scenarios) |
| `llm.py` | 7, 8 | Ollama and OpenAI-compatible clients with JSON-schema output and spend caps |
| `checks.py`, `scenario_checks.py` | 8 | The automatic checks and the repair loop inputs |
| `ground.py` | 9 | Source-sentence location |
| `pipeline.py` | all | One job end to end, with a per-stage trace |
| `rag.py` | 5-9 | Topic jobs across lessons and library jobs for the web app |
| `regenerate.py`, `scenario_edits.py`, `scenarios.py` | 7-9 | Regenerate or re-check one stored question or scenario |
| `describe.py`, `cli.py` | - | Stage descriptions and the `qgen` command |

### `backend/qgen_api`: the JSON API

A FastAPI service with one background worker thread. Request threads read and write the library;
the worker runs everything that calls a model, one thing at a time, because the models share one
GPU. Accounts, per-tester spaces and limits, server-sent progress events, exports and practice
links live here. The contract is [api/openapi.yaml](api/openapi.yaml).

### `frontend`: the web app

A React single-page app (TypeScript, Vite, MUI, TanStack Query) built into `frontend/dist/` and
served by `qgen serve` on the same origin as the API. Its API types are generated from the
contract, so a contract change that the app does not follow fails the type check.

### `training` and `evaluation`

`training/` builds the fine-tuning data (Wikipedia passages, SciQ, distilled Thai items), checks
it against the same rules the app applies, and holds the LoRA kit for a rented GPU.
`evaluation/` holds the measurement scripts for each stage and the reports they wrote.

## Data flow

```
file --extract--> text --normalize--> lesson text --chunk--> chunks --embed--> library + vector index
topic --retrieve (BM25 + dense, RRF)--> chunks to ask about
chunks --plan--> slots --generate--> questions --check (repair rounds)--> kept questions --ground--> set
```

Module contracts and signatures: [design/design.md](design/design.md). Design decisions and their
reasons: [design/decisions.md](design/decisions.md).
