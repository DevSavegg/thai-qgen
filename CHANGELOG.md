# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `notebooks/thai_qgen_pipeline.ipynb`, a notebook that sets up and runs the pipeline stage by
  stage on Google Colab, a local machine or a rented GPU machine, and the test lessons as a
  public Hugging Face dataset.
- `tools/run_notebook.py` and the `Notebook smoke test` workflow, which run the notebook from top
  to bottom on clean Linux machines without a GPU.
- A privacy-check rule that rejects a notebook with saved cell outputs, and notebooks in the
  wording check.
- One repository layout: `backend/` (the `qgen` pipeline and the `qgen_api` service), `frontend/`,
  `training/`, `evaluation/`, `data/`, `docs/` and `tools/`, installed by a single `uv sync`.
- `docs/api/openapi.yaml`, the JSON API contract.
- `QGEN_LIBRARY_DIR` to move the lesson library; by default it lives in `data/library/` of the
  repository, wherever the command runs from.
- `qgen.loading` (lesson loading) and `qgen.describe` (stage descriptions) as modules of their own;
  `qgen.cli` still re-exports their names.
- `tools/check_privacy.py`, a repository check for secrets, machine paths, large files and
  private names.
- `.env.example` with the names of every variable the code reads.
- `tools/check_wording.py`, a repository check for the documentation wording rules, with an
  allow-list for reviewed exceptions.
- `docs/design/decisions.md`, the design decisions with their context and consequences.
- The JSON API (`qgen_api`), described by `docs/api/openapi.yaml`, in place of the
  server-rendered pages.
- The React web app in `frontend/`: composer, lesson library, question sets, editing, practice,
  inspector and account pages.
- Remote inference on a rented GPU: `backend/qgen/remote.py`, the pod files in `deploy/runpod/`
  and the runbook `docs/deploy-runpod.md`.
- Reference-overlap and course metrics: `evaluation/reference_overlap.py` (BLEU, ROUGE and
  BERTScore against SciQ reference questions) and `evaluation/course_metrics.py`, with their
  reports in `evaluation/reports/`.
- The Thai specification in `docs/spec/`, built into a PDF.

### Changed

- The Thai specification is rewritten in formal wording for a reader who does not know the
  project, and prints in the layout of a formal Thai report: TH Sarabun PSK, 16 pt text, 24 pt
  chapter titles and Thai distributed alignment (`"typography": "sarabun"` in
  `docs/spec/document.json`). The NLP report keeps the IBM Plex layout.
- `docs/spec/build/build_spec.py` keeps a paragraph with the table, list, figure or code block it
  introduces, gives long code break points after its separators, reads a fenced code block under
  a list item, and its `--check` fails when the body text does not print at its size. It also
  segments the Thai text with PyThaiNLP so that a line breaks only between words, keeps a
  reference with its number and a number with its unit on one line, and gives the endpoint
  tables of the API appendix fixed column widths.
- With a remote model server (`QGEN_OLLAMA_URL` names another machine), a new question set starts
  on the fine-tuned preset. With a local server it starts on Typhoon with the full prompt, as
  before.
- The API package is `qgen_api` (it was `app`).
- Scripts that take `--verifier` default to `typhoon`, the verifier the app uses.
- `evaluation/cloud/eval_setup.sh` pulls `gemma3:4b` only with `--with-gemma`.
- `evaluation/eval_extract.py` reads its private deck sample from the git-ignored
  `evaluation/decks.local.json` and names decks `deck-01`, `deck-02`, ... in its report.
- `HF_HOME` and the Ollama binary come from the environment (`HF_HOME`, `OLLAMA_EXE`, or `ollama`
  on `PATH`); no drive is assumed.
- The first generation scorecard is kept as `evaluation/reports/scorecard_v1.md`.
- `docs/architecture.md` and the web app sections of `docs/design/` describe the JSON API and the
  React app.
- Docstrings, reports and design notes state measurements without dates or anecdotes; provenance
  dates use ISO 8601.
- The speed table names the default configuration "baseline".
