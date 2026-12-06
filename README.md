# Thai-QGen

Thai-QGen turns a Thai or English lesson into a checked multiple-choice question set. You upload a
lesson (PDF, slide deck exported to PDF, DOCX, TXT, Markdown or HTML), or pick lessons from your
library and name a topic. The system retrieves the relevant sections, writes questions with a
local language model and checks each one: the evidence must be in the lesson, a verifier model
must pick the same key, no distractor may also be right, and the set must hold no duplicates.
Every question carries its answer key, rationale, Bloom's level, difficulty and the lesson
sentence it came from. A web app, a JSON API and a command-line tool share the same pipeline.

**Specification (Thai, 114 pages):** [docs/spec/Thai-QGen-spec.pdf](docs/spec/Thai-QGen-spec.pdf).
The Markdown chapters it is built from are in [docs/spec/](docs/spec/).

**NLP report (Thai, NLP pipeline and experiments only):** [docs/nlp-report/Thai-QGen-NLP-report.pdf](docs/nlp-report/Thai-QGen-NLP-report.pdf).

![A finished question set from the English sample lesson: summary, filters and the first question with its key](docs/images/question-set.png)

```
lesson file -> extract (text layer, Thai repairs, OCR of picture pages) -> normalize -> chunk
            -> (topic: hybrid search, BM25 + BGE-M3, RRF) -> plan -> generate (Typhoon 2.5 4B)
            -> check (code checks, verifier model, duplicate check) -> repair round -> question set
```

## Requirements

| Item | Version or size |
|---|---|
| OS | Windows 11 or Linux |
| Python | 3.11 or later (`uv` installs it; the lockfile is tested on 3.12) |
| uv | 0.11 or later |
| Node.js | 20.19 or later (web app build only) |
| Ollama | a current release, serving on `http://127.0.0.1:11434` |
| GPU | 8 GB VRAM for the default setup (reference workstation: NVIDIA RTX 4060 8 GB) |
| Disk | about 15 GB for the Ollama models and 1 GB for the Python environment |

## Quick start

PowerShell (in a POSIX shell the commands are the same except where noted):

1. Clone the repository and install the Python environment.
   ```powershell
   git clone <repository-url> thai-qgen
   cd thai-qgen
   uv sync
   ```
   You should see `Installed ... packages` and a `.venv/` folder.
2. Install Ollama and pull the models listed in [backend/README.md](backend/README.md#models).
   ```powershell
   ollama pull hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M
   ollama pull bge-m3
   ollama pull scb10x/typhoon-ocr1.5-3b
   ```
   `ollama list` should show the three models.
3. Build the web app.
   ```powershell
   cd frontend
   npm ci
   npm run build
   cd ..
   ```
   You should see `frontend/dist/index.html`.
4. Start the server.
   ```powershell
   uv run qgen serve
   ```
   The console prints a one-time setup link (`http://127.0.0.1:8000/setup?code=...`). Open it on
   the same machine to create the owner account.

For development, run `uv run qgen serve` and, in a second terminal, `npm run dev` inside
`frontend/`. The app is then on `http://localhost:5173`, with `/api` proxied to the server.

## Pipeline notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DevSavegg/thai-qgen/blob/main/notebooks/thai_qgen_pipeline.ipynb) <!-- privacy-check: allow -->

[notebooks/thai_qgen_pipeline.ipynb](notebooks/thai_qgen_pipeline.ipynb) runs the NLP pipeline
without the web app, one stage per section: chunking, indexing, hybrid search, generation with
the checks, and export. The notebook sets itself up. It clones the project when it is opened on
its own, creates a `workspace/` folder (`courses/`, `library/`, `outputs/`, `models/`,
`downloads/`, `logs/`), installs the pipeline into `workspace/.venv` with uv, starts Ollama,
pulls the models, and downloads the test lessons from the Hugging Face dataset
[savegg/thai-qgen-lessons](https://huggingface.co/datasets/savegg/thai-qgen-lessons). <!-- privacy-check: allow -->

- **Google Colab:** choose a T4 GPU runtime and run all cells. The first run takes about ten
  minutes, mostly for downloads.
- **Your own computer:** install Ollama, open the notebook in Jupyter or VS Code and run all
  cells. The notebook's own files stay inside `workspace/`, which git ignores; Ollama keeps the
  models in its own store.
- **A rented GPU machine (Linux, root user):** run all cells. The notebook installs Ollama itself.

The questions are written by the fine-tuned generator when the machine has it: Ollama already
holds `qgen-typhoon-sft`, or the environment variables `QGEN_HF_MODEL_REPO` and `HF_TOKEN` give
access to the private model repository. Everywhere else the notebook uses the public Typhoon 2.5
Qwen3 4B. `.github/workflows/notebook.yml` runs the notebook from top to bottom on a clean Linux
machine without a GPU.

## Configuration

The web app needs no configuration. Scripts that call paid APIs or external services read their
keys from a `.env` file at the repository root, next to `pyproject.toml`:

```powershell
Copy-Item .env.example .env   # POSIX shell: cp .env.example .env
```

Fill in only the values you need. `.env` is git-ignored; never commit real keys. Other variables
are read from the process environment.

| Variable | Purpose | Default | Required |
|---|---|---|---|
| `QGEN_OLLAMA_URL` | Ollama address for the pipeline, CLI and scripts | `http://127.0.0.1:11434` | no |
| `QGEN_OLLAMA_TOKEN` | Gateway token when the models run on a GPU pod ([docs/deploy-runpod.md](docs/deploy-runpod.md)) | none | for remote inference |
| `QGEN_OLLAMA_FALLBACK_URL` | Server used while the remote one is down | none | no |
| `QGEN_LIBRARY_DIR` | Lesson library folder (SQLite and Qdrant index) | `data/library/` in the repository | no |
| `QGEN_WEB_DIST` | Built web app served by `qgen serve` | `frontend/dist/` in the repository | no |
| `QGEN_PUBLIC_URL` | Base address of invite and reset links | the address Admin was opened at | no |
| `QGEN_TESTER_*` | Per-tester limits (six variables) | see [backend/README.md](backend/README.md#environment-variables) | no |
| `QGEN_CONTACT` | Contact for the Wikimedia User-Agent (`.env`) | none | for the training-data fetchers |
| `DEEPSEEK_API_KEY` | DeepSeek key for distillation and checker calibration (`.env`) | none | for those scripts |
| `RUNPOD_API_KEY` | RunPod key for the fine-tuning kit (`.env`) | none | for the kit |
| `HF_HOME` | Hugging Face cache directory | the Hugging Face default | no |

The full list, with the variables that only scripts read, is in
[backend/README.md](backend/README.md#environment-variables) and [.env.example](.env.example).

## Usage

1. Sign in, or open the setup link on first start.
2. Add lessons on the Lessons page, or drop files on the composer. PDF pages that are pictures
   are read with OCR in the background.
3. Choose a lesson or a topic, the number of questions, the question types and the model setup.
4. Select **Generate**. The set page shows progress by stage, then the questions with their checks.
5. Edit, regenerate, keep or delete questions; a failed question shows which check failed and why.
6. Open **How it works** on a set to see every stage's time, prompts, replies and where to tune.
7. Export to Word, CSV, JSON, Moodle XML, GIFT or a Kahoot or Wayground spreadsheet, or share a
   practice link.

The command-line tool runs the same pipeline without the web app: `uv run qgen --help`. To let
invited testers reach the app from another network, see
[backend/README.md](backend/README.md#optional-remote-access-through-ngrok).

## Evaluation

Question quality is measured without reference questions, because a lesson passage admits many
valid questions and the 40 test lessons have none. The main metrics are:

| What | Metric | Report |
|---|---|---|
| Generated questions | pass rate per check and overall, first-round pass rate, schema validity, chunk coverage, key-longest and key-shortest rates (about 25% each means no length cue) | [evaluation/reports/scorecard_v2.md](evaluation/reports/scorecard_v2.md) and the other scorecards |
| Checker reliability | agreement, false-reject and false-accept rates and Cohen's kappa of the local verifier against DeepSeek V4 Pro as a judge (560 items) | [checker_calibration.md](evaluation/reports/checker_calibration.md), [checker_comparison.md](evaluation/reports/checker_comparison.md) |
| Retrieval | recall@1/5/10 and MRR@10 for BM25, dense and hybrid search; best MRR@10 0.932 Thai and 0.872 English | [evaluation/reports/retrieval.md](evaluation/reports/retrieval.md) |
| Extraction and OCR | character error rate, word F1 and seconds per page on a private slide-deck corpus | [evaluation/reports/extraction.md](evaluation/reports/extraction.md) |
| Latency | seconds per stage and relative speed per configuration | [evaluation/reports/speed_table.md](evaluation/reports/speed_table.md) |
| Human judgement | blind rubric: share of questions usable unedited | [evaluation/rubric.md](evaluation/rubric.md) (prepared, not yet scored) |

**Reference-overlap metrics.** BLEU and ROUGE are reported as a labelled secondary metric next to
the reference-free checks above. `evaluation/reference_overlap.py` generates one question for each of 100 SciQ test
passages and scores it against the reference question on that passage: corpus BLEU-4
(sacreBLEU), BLEU-3 with clipping and brevity penalty, ROUGE-1, ROUGE-2 and ROUGE-L F1, and
BERTScore F1, with bootstrap confidence intervals. A copy check measures how much of each stem
comes straight from its passage. Details:
[evaluation/reports/reference_overlap.md](evaluation/reports/reference_overlap.md).

| Setup | n | BLEU-4 | BLEU-3 | ROUGE-L F1 | BERTScore F1 | Stems copied from the passage |
|---|---:|---:|---:|---:|---:|---:|
| Typhoon 2.5 4B, full prompt | 99 | 12.3 | 15.4 | 34.0 | 40.8 | 4% |
| Fine-tuned Typhoon, short prompt | 100 | 25.5 | 31.4 | 40.6 | 42.1 | 28% |
| Qwen3 4B, full prompt | 100 | 11.2 | 14.3 | 32.8 | 38.7 | 2% |
| SciQ reference questions | 100 | - | - | - | - | 20% |

These figures are a secondary metric: they are English only, a passage admits many valid
questions, overlap ignores correctness and distractor quality, and the fine-tuned model trained on
SciQ training rows, so it is favoured by construction (its copy share is above the references').

**Course metrics** computed from the stored results, with no new model calls
([evaluation/reports/course_metrics.md](evaluation/reports/course_metrics.md)):

| Metric | Result |
|---|---|
| Retrieval nDCG@10 | best 0.940 Thai (hybrid, bge-m3, 1,903-passage corpus; on the 190-passage corpus 0.974 with qwen3-embedding, 0.971 with bge-m3) and 0.900 English (hybrid, bge-m3); on both Thai corpora nDCG@10 ranks the methods as MRR@10 does |
| Retrieval MAP@10 and P@5 | MAP@10 equals MRR@10 and P@5 cannot pass 0.20, because every query has one relevant passage |
| Fusion depth | the largest MRR@10 gain between neighbouring depths is 0.0033: candidates past the first 10 per list add almost nothing |
| Checker as a classifier ("fail" positive) | item-level F1 0.89 Thai and 0.51 English for the default verifier (Typhoon), 0.34 and 0.41 for the earlier Gemma 3 4B, against DeepSeek V4 Pro labels weighted back to the pool |
| Tokenizer fertility | 2.87 tokens per Thai word (PyThaiNLP) against 1.37 per English word; 1.77 against 4.61 characters per token |
| LoRA parameters | r = 32 on the seven linear layers of 36 blocks: 66,060,288 trainable, 1.62% of 4.09B, the same as the fine-tune card and the training summary |
| Perplexity | e^loss on the held-out rows 1.32 overall (1.38 SciQ, 1.17 Thai); it shows the output format was learned, not question quality |

The checker figures use DeepSeek V4 Pro's verdicts as the reference label, not human labels.

Every script and metric is listed in [evaluation/README.md](evaluation/README.md).

## Project structure

```
backend/      qgen (the NLP pipeline) and qgen_api (the JSON API service), with their tests
frontend/     React web app (TypeScript, Vite)
training/     training-data builders, fine-tuning kit (runpod/), data and run cards
evaluation/   measurement scripts, the review rubric and the reports
deploy/       remote inference: the GPU pod's gateway, start script, model lock and launcher
data/         frozen test lessons (data/test/); git-ignored library and training data
docs/         architecture, API contract, design notes and decisions, Thai specification
notebooks/    the pipeline notebook (Google Colab or a local machine)
tools/        repository checks (privacy and wording)
```

## Tests

```powershell
uv run pytest -q
```

The suite (about 1,700 tests) covers `backend/tests`, `training/tests`, `evaluation/tests` and
`tools`. It runs offline: no network, no GPU and no Ollama; model calls use fakes. The frontend
has its own tests: `npm test` and `npm run e2e` in `frontend/`.

Two repository checks run before a release:

```powershell
uv run python tools/check_privacy.py
uv run python tools/check_wording.py
```

Both print one line per finding and exit with 0 when there is none. Each also reads an optional
git-ignored local list (`tools/privacy_denylist.local.txt`, `tools/wording_denylist.local.txt`);
without it the generic rules still run.

## Documentation

- [docs/architecture.md](docs/architecture.md): the pipeline stages, what measures each one and
  what to tune.
- [docs/design/decisions.md](docs/design/decisions.md): design decisions with their context and
  consequences.
- [docs/design/](docs/design/): module contracts and design notes.
- [docs/api/openapi.yaml](docs/api/openapi.yaml): the JSON API contract.
- [docs/spec/](docs/spec/): the Thai specification (Markdown chapters and PDF).
- [evaluation/README.md](evaluation/README.md) and [evaluation/reports/](evaluation/reports/):
  metrics and results.
- [training/README.md](training/README.md): training data and fine-tuning.
- [docs/deploy-runpod.md](docs/deploy-runpod.md): running the models on a rented GPU pod behind an
  authenticating gateway, with the local server as a fallback.
- [data/README.md](data/README.md): the test lessons and the local data folders.
- [CHANGELOG.md](CHANGELOG.md).

## Team and acknowledgements

A course project by a student team.

Thai-QGen builds on these models and datasets; each keeps its own licence (see the model cards
and [LICENSE](LICENSE)):

- Models: Typhoon 2.5 Qwen3 4B and Typhoon OCR 1.5 3B (typhoon-ai), Qwen3 4B Instruct and
  Qwen3-Embedding (Qwen), BGE-M3 (BAAI), DeepSeek V4 (distillation and calibration only).
- Software: Ollama, Qdrant, PyThaiNLP, FastAPI, React, MUI.
- Data: Wikipedia (CC BY-SA 4.0) for the test lessons and training passages; SciQ (CC BY-NC 3.0)
  for training data and the reference-overlap evaluation; iapp-wiki-qa-squad and SQuAD v1.1 for
  the retrieval benchmark.
- Fonts: IBM Plex Sans Thai, IBM Plex Mono, Source Serif 4 and Noto Serif Thai (SIL Open Font
  License 1.1).

## License

The source code is released under the MIT License ([LICENSE](LICENSE)). Data and fonts keep their
own licences. Weights trained on SciQ data are for non-commercial use only and are not published.
