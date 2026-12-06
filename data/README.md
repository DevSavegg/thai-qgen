# Data

## Committed: the frozen test lessons

`data/test/` holds the evaluation set: 40 Wikipedia articles, 20 Thai and 20 English, on shared
topics so the two languages can be compared on the same subject.

| File | Contents |
|---|---|
| `topics.yaml` | The list of test lessons (id, language, article title) |
| `lessons/<id>.json` | One lesson per article: text, title, source URL and licence |
| `MANIFEST.tsv` | id, language, characters, SHA-256 of the text, title and URL of every lesson |

The lesson text comes from Wikipedia under CC BY-SA 4.0; each lesson file records its source URL.
`uv run python training/fetch_lessons.py` rebuilds the files from `topics.yaml`. The committed copy
is the reference: the scorecards were measured on it, so refetching changes the evaluation set.

The same 40 lessons are published as a Hugging Face dataset, one lesson per line of `lessons.jsonl`:
[savegg/thai-qgen-lessons](https://huggingface.co/datasets/savegg/thai-qgen-lessons). <!-- privacy-check: allow -->
The pipeline notebook downloads them from there and checks the SHA-256 of each lesson, the same
value as in `MANIFEST.tsv`.

**Never train on these lessons.** `training/fetch_passages.py` skips their titles and redirects,
and `training/build_sft.py` drops any training passage that shares lines or 8-grams with them.
`th-photosynthesis`, `en-photosynthesis`, `th-cell` and `en-cell` were used to tune prompts and
thresholds, so the scorecards also report figures without them.

## Git-ignored: created or read locally

These folders are listed in `.gitignore` and never committed. The code creates them when needed.

| Path | Contents | Created by | How to rebuild |
|---|---|---|---|
| `data/library/` | `library.sqlite` (lessons, chunks, jobs, items), `qdrant/` (chunk vectors), `accounts.sqlite`, tester spaces under `users/` | `uv run qgen serve`, `uv run qgen ingest` | Start the server or ingest lessons again. It holds uploaded lessons and account data, so keep it private. `QGEN_LIBRARY_DIR` moves it |
| `data/sft/` | Training passages, generated items, `train.jsonl`, `val.jsonl`, build statistics | the scripts in `training/` | Follow "Rebuild the data" in [training/README.md](../training/README.md) |
| `data/cache/` | Cached vectors for the retrieval benchmark, the SciQ sample for the reference-overlap metric | `evaluation/bench_retrieval.py`, `evaluation/reference_overlap.py` | Re-run the script; it fetches and caches again |
| `data/raw/` | Not used; the ignore rule stays for local scratch files | - | - |

Two more git-ignored folders sit at the repository root: `runs/` (run outputs of the CLI and the
scripts) and `testsets/` (the private slide decks for `evaluation/eval_extract.py`, see
[evaluation/README.md](../evaluation/README.md#private-slide-deck-corpus)).
