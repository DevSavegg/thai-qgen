# Backend

Two Python packages, installed together by `uv sync` at the repository root:

- `qgen`: the NLP pipeline (extract, normalize, chunk, embed, retrieve, plan, generate, check,
  ground) and the `qgen` command-line tool.
- `qgen_api`: the service behind the web app (FastAPI): accounts and tester spaces, the lesson
  library, the job worker, exports and the JSON API described in
  [docs/api/openapi.yaml](../docs/api/openapi.yaml).

Run every command from the repository root. Paths such as `data/library/` are anchored to the
repository, so they resolve the same wherever the shell is.

## Models

The pipeline calls Ollama at `http://127.0.0.1:11434` (set `QGEN_OLLAMA_URL` for another
address). The default is `127.0.0.1` rather than `localhost`: on hosts where Ollama listens on
IPv4 only, each new `localhost` connection waits about 2 s for IPv6 to fail.

The same models can run on a rented GPU pod instead: set `QGEN_OLLAMA_URL` to the pod's gateway
and `QGEN_OLLAMA_TOKEN` to its token, and every role (generator, checker, embedder, OCR) uses it.
Requests to that server are streamed, retried and authenticated; `QGEN_OLLAMA_FALLBACK_URL`
names a server to use while the pod is down. The runbook is
[docs/deploy-runpod.md](../docs/deploy-runpod.md).

| Role | Model | Pull | Size |
|---|---|---|---|
| Generator | Typhoon 2.5 Qwen3 4B (alias `typhoon`) | `ollama pull hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M` | ~2.5 GB |
| Baseline generator | Qwen3 4B Instruct 2507 (alias `qwen`) | `ollama pull qwen3:4b-instruct-2507-q4_K_M` | ~2.5 GB |
| Verifier | Typhoon 2.5 4B (alias `typhoon`, the same file as the generator; Gemma 3 4B, alias `gemma`, was the previous verifier, see [evaluation/reports/checker_comparison.md](../evaluation/reports/checker_comparison.md)) | as the generator | - |
| Fine-tuned generator (optional) | `qgen-typhoon-sft`, built by the training kit | see [training/README.md](../training/README.md#model-artefacts) | ~2.5 GB |
| Embedder | BGE-M3 | `ollama pull bge-m3` | ~1.2 GB |
| Embedder (comparison) | Qwen3-Embedding 0.6B | `ollama pull qwen3-embedding:0.6b` | ~0.6 GB |
| OCR of PDF pages that are pictures | Typhoon OCR 1.5 3B (`--ocr-model typhoon-ocr`, the default) | `ollama pull scb10x/typhoon-ocr1.5-3b` | ~3.2 GB |
| OCR (comparison) | GLM-OCR, Qwen3-VL 2B (Gemma 3 4B also reads images) | `ollama pull glm-ocr:q8_0`, `ollama pull qwen3-vl:2b` | ~1.8, ~1.9 GB |

To keep the models on another drive, set `OLLAMA_MODELS` to a folder with about 15 GB free before
pulling. On an 8 GB GPU, close other GPU-heavy applications before running jobs. A job loads the
generator, then the verifier, then the embedder; the `load_s` figures in a job's trace show what
each model swap cost.

## Run the server with the web app

The server answers the JSON API under `/api` and serves the built web app (`frontend/dist`) on
the same origin, so the browser needs no CORS and the session cookie stays first-party.

```bash
cd frontend && npm ci && npm run build && cd ..          # once, and after each frontend change
uv run qgen serve                                        # http://127.0.0.1:8000/, library in data/library/
uv run qgen serve --library-dir runs/demo --port 8001    # another library, another port
```

Without a build the API still works; every page path answers a plain notice saying how to build
the web app, and `qgen serve` prints the same at start. To work on the frontend with hot reload,
keep `uv run qgen serve` running and start `npm run dev` in `frontend/`: Vite serves the pages
and forwards `/api` to `http://127.0.0.1:8000`.

How the build is served:

| path | answer | Cache-Control |
|---|---|---|
| `/assets/*`, `/fonts/*` | the file (names change when the content does) | `public, max-age=31536000, immutable` |
| any other file at the root of the build | the file (`mark.svg`, `theme-init.js`) | `no-cache` |
| any other path outside `/api` | `index.html`, with the full Content-Security-Policy | `no-store` |
| `/p/*` (practice links) | as above, plus `X-Robots-Tag: noindex, nofollow` | `no-store` |

One background worker runs every model call, one job at a time, so the generator, verifier and
embedder never compete for the GPU. Ctrl+C stops the server; a job that was still running is
marked failed when the server starts again. The server listens on `127.0.0.1` only unless you pass
`--host`.

Everyone signs in. At the first start the console prints a one-time setup link
(`http://127.0.0.1:8000/setup?code=...`): open it to create the owner account, which keeps the
lessons and sets already in the library. The owner invites testers from Admin; each tester gets a
private space with limits. Roles, rules and the owner's tasks are in
[docs/design/accounts.md](../docs/design/accounts.md).

While the server runs it holds the library's vector index (Qdrant local mode allows one process),
so `qgen ingest`, `qgen search` and `qgen generate --library` on the same library fail until it
stops.

## The JSON API

[docs/api/openapi.yaml](../docs/api/openapi.yaml) is the contract: 58 operations on 41 paths.
`GET /api/openapi.json` serves the schema FastAPI generates; there is no docs UI.
[docs/api/CHANGES.md](../docs/api/CHANGES.md) maps the former HTML routes to the API.

| tag | paths | module (`qgen_api.routes`) |
|---|---|---|
| system | `GET /api/health`: version and where inference runs (`qgen_api.health`) | `system` |
| auth | `/api/auth/session`, `/setup`, `/signup`, `/reset` | `auth` |
| account | `/api/account`, `/api/account/password` | `account` |
| admin | `/api/admin/users`, `/invites`, `/password-resets`, `/limits` (owner only) | `admin` |
| meta | `/api/meta` (the composer's choices), `/api/how-it-works` | `meta` |
| lessons | `/api/lessons`, `/api/lessons/samples`, `/api/lessons/{lesson_id}` | `lessons` |
| jobs | `/api/jobs` and each set's view, items, result, inspector, exports, reroll, share, practice preview and event stream | `jobs` |
| items, scenarios | `/api/items/{item_id}/...`, `/api/scenarios/{scenario_id}/...` | `items`, `scenarios` |
| tasks | `/api/tasks`, `/api/tasks/{task_id}` | `tasks` |
| practice | `GET /api/practice/{token}` (public, rate-limited) | `practice` |

Rules every route shares (`qgen_api.server`, outermost first):

- Security headers on every answer, errors included: `X-Content-Type-Options: nosniff`,
  `Referrer-Policy: same-origin`, `X-Frame-Options: DENY`, a Content-Security-Policy, and
  `Cache-Control: no-store` unless the answer sets its own.
- A request from another site is refused (403 `cross_site`): `Sec-Fetch-Site: cross-site`, or
  an `Origin` that is not this host, on any method other than GET, HEAD and OPTIONS.
- A body under `/api` must be `application/json` (uploads: `multipart/form-data`), else 415
  `unsupported_media_type`. Unknown fields are refused (400 `invalid_request`).
- Every path under `/api` needs a session cookie (401 `not_signed_in`) except `/api/health`,
  `/api/auth/*` and `/api/practice/*`. A tester reaching an owner-only route gets 403
  `owner_only`; an id from another account's space answers 404 `not_found`.
- Every error is `application/problem+json` (RFC 9457) with a `code` from the contract's enum.
  A tester limit answers 429 `limit_reached` (per-day limits add `Retry-After`); the practice
  link answers 429 `rate_limited` with `Retry-After`.
- `GET /api/jobs/{job_id}/events` is a Server-Sent Events stream of the set's state, ending when
  the set finishes; a client that cannot keep a stream open can poll `GET /api/jobs/{job_id}`.

## Environment variables

| Variable | Used by | Purpose | Default |
|---|---|---|---|
| `QGEN_OLLAMA_URL` | pipeline, CLI, scripts, `GET /api/health` | Ollama address; the health check reports `backend: "remote"` when it names another host | `http://127.0.0.1:11434` |
| `QGEN_OLLAMA_TOKEN` (environment or `.env`) | `qgen.remote`: every model client and `GET /api/health` | Bearer token of the remote gateway, sent only to the `QGEN_OLLAMA_URL` host and only when that host is not this machine; never logged | none |
| `QGEN_OLLAMA_FALLBACK_URL` | `qgen.remote` | Server new jobs use while the remote one does not answer (checked at most every 30 s); a job keeps the server it started with | none |
| `QGEN_MODELS_LOCK` | `qgen.remote`, `GET /api/health` | Model digests the remote server is compared with | `deploy/runpod/models.lock.json` |
| `QGEN_HF_MODEL_REPO`, `HF_TOKEN`, `QGEN_HF_READ_TOKEN` (in `.env`) | `deploy/runpod/` scripts | Private model repository the pod downloads from; write token on the host, read-only token for pods | none |
| `QGEN_LIBRARY_DIR` | `qgen.library`, `qgen.retrieve`, CLI, server | Library folder (`library.sqlite`, `qdrant/`, `accounts.sqlite`, tester spaces); `--library-dir` wins over it | `data/library/` in the repository |
| `QGEN_WEB_DIST` | server | Built web app to serve | `frontend/dist/` in the repository |
| `QGEN_PUBLIC_URL` | server | Base of invite, reset and practice links, e.g. `https://qgen.example.org` | the address the owner opened Admin at |
| `QGEN_TESTER_UPLOAD_MB`, `QGEN_TESTER_OCR_PAGES_PER_UPLOAD`, `QGEN_TESTER_OCR_PAGES_PER_DAY`, `QGEN_TESTER_OCR_FILES`, `QGEN_TESTER_ACTIVE_JOBS`, `QGEN_TESTER_JOBS_PER_DAY` | server | Tester limits | 25 MB, 60, 300, 3, 2, 30 |
| `QGEN_BASE_URL`, `QGEN_MODEL`, `QGEN_BACKEND` | `qgen.llm.make_client` | Fallbacks when a caller passes no address, model or backend; the pipeline, CLI and scripts always pass them | Ollama, `typhoon` |
| `QGEN_API_KEY` | `training/distill.py --backend openai` | Key of an OpenAI-compatible server, if it needs one | none |
| `DEEPSEEK_API_KEY` (in `.env`) | `training/distill_deepseek.py`, `evaluation/calibrate_checker.py` | DeepSeek key | none |
| `QGEN_CONTACT` (in `.env`) | `training/fetch_lessons.py`, `training/fetch_passages.py` | Contact for the Wikimedia User-Agent; requests without one are rejected | none |
| `RUNPOD_API_KEY` (in `.env`) | `training/runpod/launch.py`, `deploy/runpod/launch_inference.py` | RunPod key | none |
| `QGEN_DECKS_DIR` | `evaluation/eval_extract.py` | Folder of the private slide decks | `testsets/` |
| `HF_HOME` | tokenizer and dataset downloads | Hugging Face cache directory | the Hugging Face default |
| `OLLAMA_EXE` | `training/check_sft_data.py` | Ollama binary for the template comparison | `ollama` on `PATH` |

`.env.example` lists every name. `.env` at the repository root is git-ignored.

## Command-line tool

| Command | What it does |
|---|---|
| `uv run qgen chunk <file>` | Extract a lesson (.pdf .docx .txt .md .html, or a `data/test` lesson .json) and show its chunks: sizes, headings, offsets. For a PDF it also says how each page was read (text layer, OCR, empty), the OCR time and model, and the Thai repairs |
| `uv run qgen chunk deck.pdf --ocr never` | The text layer only; lists the pages OCR would read. `--ocr always` reads every page from its picture; `--ocr-model gemma` picks another OCR model. `ingest` and `generate` take the same two options |
| `uv run qgen generate <file> -n 10 --out runs/result.json` | One job: plan, generate, check, one repair round. Prints every item with a mark per check (`+` pass, `x` reject, `!` warning), the pass counts and the stage timing table; `--out` saves every prompt, reply, check and the trace as JSON |
| `uv run qgen generate <file> -n 6 --topic "light reactions"` | Topic mode: rank the lesson's chunks against the topic (BM25 + bge-m3, fused by RRF) and ask about the best ones |
| `uv run qgen generate <file> --verifier none --embedder none` | Code checks only (no verifier or embedder) |
| `uv run qgen generate <file> --style short --model qgen-typhoon-sft` | The short prompt the fine-tuned model is trained with |

Other `generate` options: `--model`, `--backend ollama|openai`, `--base-url`, `--seed`,
`--temperature`, `--lang`, `--repair-rounds`, `--no-closed-book`, `--quiet`.

### The lesson library

The library lives in `data/library/` (git-ignored) unless `QGEN_LIBRARY_DIR` or `--library-dir`
says otherwise: `library.sqlite` (lessons, chunks, jobs, items) and `qdrant/` (chunk vectors,
Qdrant local mode). It is created on the first `uv run qgen serve` or `uv run qgen ingest`.

| Command | What it does |
|---|---|
| `uv run qgen ingest data/test/lessons/*.json lesson.docx` | Add lessons (the same text twice is kept once) and embed their chunks with bge-m3; `--embedder none` stores them only (the next search indexes them) |
| `uv run qgen lessons` | List the lessons: id, language, chunks, characters, title, source file |
| `uv run qgen search "light reactions" -k 5` | Hybrid search over every lesson's chunks; each hit shows its fused score, BM25 rank and score, dense rank and cosine |
| `uv run qgen search "<query>" --lesson th-cell --mode bm25` | Search chosen lessons only (repeat `--lesson`), keyword only (`--mode bm25`) or vectors only (`--mode dense`) |
| `uv run qgen generate --library --topic "photosynthesis" -n 10` | Topic job across lessons: retrieve chunks, split the items over their lessons by score, run the pipeline per lesson, check duplicates across lessons; the job is saved in the library |
| `uv run qgen generate --library --lesson th-cell -n 10` | Whole-lesson job on one library lesson, saved in the library |

## Optional: remote access through ngrok

ngrok gives the server a public https address while it keeps running on the host machine, so
nothing else on that machine is exposed. Everyone signs in, each tester has a private space with
limits, and the session cookie turns Secure over https.

1. Start the server and create the owner account with the setup link it prints:
   `uv run qgen serve --port 8000`.
2. Install ngrok (https://ngrok.com/download), create an account and connect the ngrok agent once
   with the authtoken from the ngrok dashboard: `ngrok config add-authtoken <token>`.
3. In a second terminal run `ngrok http 8000` (a new random address each time) or
   `ngrok http --url=<your dev domain> 8000` (the fixed address of the free plan). The ngrok
   inspector at `http://127.0.0.1:4040` keeps copies of requests, sign-in forms included; add
   `--inspect=false` to turn it off. Leave the Host header as ngrok sends it (no
   `--host-header=rewrite`): the server refuses requests whose Origin is not the Host.
4. Open the server through the ngrok address, go to Admin and create an invite link per tester.
   The links start with the address Admin was opened at; set `QGEN_PUBLIC_URL` before starting the
   server to fix it.
5. Testers see ngrok's browser-warning page once, then sign up. The sign-up page says that uploads
   are stored on the host machine and read by local models.

The free plan allows about 20,000 requests and 1 GB of transfer a month, and a tunnel exists only
while the ngrok agent runs. A running set follows its progress over one Server-Sent Events
request. Ctrl+C in the ngrok terminal stops sharing; the server keeps running locally.

## Where to look when something is wrong or slow

Open the set's inspector page in the web app, or run `uv run qgen generate ... --out result.json`
and read the stage table. Every stage reports its seconds and the numbers behind its output
(tokens and tokens/s for generation, verifier calls and model-load seconds for the checks, pass
counts per check). For each failing check the inspector names the stage in
[docs/architecture.md](../docs/architecture.md) and the tuning constants
(`qgen_api.inspector.WHERE_TO_TUNE`); each constant has a docstring in its module.

## Tests

```bash
uv run pytest backend/tests -q                      # every backend test
uv run pytest backend/tests/test_contract.py -q     # the API against docs/api/openapi.yaml
```

The tests run offline with fake model clients and a faked health probe; no Ollama and no GPU.
Shared fakes and request helpers are in `backend/tests/fixtures/`, the pytest fixtures in
`backend/tests/conftest.py`.

- `test_contract.py` runs after every other test. It checks that the app serves exactly the
  documented operations, walks through all 58 of them, and validates every `/api` answer the
  whole session received against the contract: a 2xx must be a documented status whose body
  matches its schema (each event of the stream too), every error must be a Problem with a
  documented code. It also checks that every request schema and model refuses unknown fields.
- `test_spa.py` covers serving the build: cache rules, the `index.html` fallback, the
  Content-Security-Policy, the practice pages' robots header, the not-built notice and paths
  that try to leave the build folder.
