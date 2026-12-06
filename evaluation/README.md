# Evaluation

Scripts that measure each stage of the pipeline, the human review rubric, and the reports they
wrote. Run every script from the repository root with `uv run python evaluation/<script>.py`; each
one answers `--help`. Scripts that call models need Ollama with the models in
[backend/README.md](../backend/README.md#models); the tests in `evaluation/tests/` use fakes and
run offline.

## Metrics

The generated questions are measured without reference questions: the 40 test lessons have none,
so quality comes from the automatic checks, a strong judge model and a blind human rubric.

| What | Metric | Script -> report |
|---|---|---|
| Generated questions | pass rate after the repair round, first-round pass rate, schema valid, labels match slot, chunk coverage, key-longest / key-shortest share (length cue), per-check first-round pass rate, per-type and per-form figures, seconds and tokens/s | `scorecard.py` -> `reports/scorecard*.md` |
| Automatic checker vs a strong judge | agreement, false reject, false accept, Cohen's kappa (weighted back to the pool) against DeepSeek V4 Pro | `calibrate_checker.py`, `compare_checkers.py` -> `reports/checker_*.md` |
| Human judgement | blind rubric: share of questions usable unedited (6 questions per item, repeats for consistency) | `review_sheet.py` + [rubric.md](rubric.md) (results not committed) |
| Retrieval | recall@1/5/10, MRR@10, build seconds, query ms | `bench_retrieval.py` -> `reports/retrieval.md` |
| OCR / extraction | CER vs the text layer, word F1, word recall, seconds per page, invented text on photo pages | `eval_extract.py` -> `reports/extraction.md` |
| Training data labels | Cohen's kappa of heuristic vs LLM Bloom/difficulty labels on SciQ | `training/build_sciq.py` |
| Tokenizer estimate | characters per token per language | `measure_tokens.py` -> `reports/token_ratio.md` |
| Fine-tune | train loss and eval loss on the val file, also per (source, language) stratum `eval_<source>_<lang>_loss` | `training/runpod/train_lora.py` -> `training/cards/finetune_run.md` |

The closest thing to an n-gram overlap score among these is the OCR word F1 (token overlap of
OCR output with the PDF text layer) and the grounding check's rapidfuzz `partial_ratio` of the
evidence quote against the lesson. Neither scores question quality against references; the
secondary metric below does.

## Reference overlap (secondary metric)

BLEU, ROUGE and BERTScore of generated questions against the reference questions of 100 SciQ
test passages (`reference_overlap.py`), one single-answer question per passage through the same
library job the web API runs. Full method, 95% bootstrap intervals and limits:
[reports/reference_overlap.md](reports/reference_overlap.md).

| Setup | n | BLEU-4 | BLEU-3 | ROUGE-L F1 | BERTScore F1 | Stems copied from the passage |
|---|---:|---:|---:|---:|---:|---:|
| Typhoon 2.5 4B, full prompt | 99 | 12.3 | 15.4 | 34.0 | 40.8 | 4% |
| Fine-tuned Typhoon, short prompt | 100 | 25.5 | 31.4 | 40.6 | 42.1 | 28% |
| Qwen3 4B, full prompt | 100 | 11.2 | 14.3 | 32.8 | 38.7 | 2% |
| SciQ reference questions | 100 | - | - | - | - | 20% |

All values are on a 0-100 scale. "Stems copied" is the share of question stems whose ROUGE-L
precision against their own passage is at least 0.9; it is there so that copying the passage
cannot pass for overlap with the references.

Read these numbers as a secondary metric only:

- One passage admits many valid questions, so a low overlap does not mean a bad question, and
  overlap ignores correctness, answerability and distractors, which the checks measure.
- English only; no Thai reference set exists (`--lang th` is there for a future one).
- The fine-tuned model trained on SciQ training rows, so it is favoured by construction: its
  higher overlap comes with a higher copy share than the references themselves.
- Every clean passage has one reference question; 100 passages and one seed.

Reproduce (the steps after `generate` run offline):

```powershell
uv run python evaluation/reference_overlap.py fetch --n 100 --seed 0
uv run python evaluation/reference_overlap.py generate --n 100 --setups typhoon-full,sft-short,qwen-full
uv run python evaluation/reference_overlap.py score            # BLEU, ROUGE and the copy check
uv run --group bertscore python evaluation/reference_overlap.py score --bertscore
uv run python evaluation/reference_overlap.py report
```

The SciQ files and the sample go to `data/cache/reference_overlap/`, the generations, job library
and scores to `runs/reference_overlap/` (both git-ignored; `QGEN_REFERENCE_OVERLAP_CACHE` and
`QGEN_REFERENCE_OVERLAP_RUNS` move them). `generate` needs the models of the three setups on the
model server (`QGEN_OLLAMA_URL`, with `QGEN_OLLAMA_TOKEN` for a remote one). BERTScore is optional:
the `bertscore` dependency group installs `bert-score` and a CPU-only `torch`, and the first run
downloads `roberta-large` (about 1.4 GB) into the Hugging Face cache. Set `HF_HOME` to a cache
that already holds it, and `HF_HUB_OFFLINE=1`, to score without the network.

## Course metrics

Ranking, classification, tokenizer and parameter-count metrics computed from results the project
already stores (`course_metrics.py`); no model is queried and no GPU is used. Full tables:
[reports/course_metrics.md](reports/course_metrics.md).

| Metric | Result |
|---|---|
| Retrieval nDCG@10 | best 0.940 Thai (hybrid, bge-m3, 1,903-passage corpus; 0.974 on the 190-passage corpus) and 0.900 English (hybrid, bge-m3); on both Thai corpora nDCG@10 ranks the methods as MRR@10 does |
| Retrieval MAP@10 and P@5 | MAP@10 equals MRR@10 and P@5 cannot pass 0.20, because every query has one relevant passage |
| Fusion depth | the largest MRR@10 gain between neighbouring depths is 0.0033: candidates past the first 10 per list add almost nothing |
| Checker as a classifier ("fail" positive) | item-level F1 0.89 Thai and 0.51 English for the default verifier (Typhoon), 0.34 and 0.41 for the earlier Gemma 3 4B, against DeepSeek V4 Pro labels weighted back to the pool |
| Tokenizer fertility | 2.87 tokens per Thai word (PyThaiNLP) against 1.37 per English word; 1.77 against 4.61 characters per token |
| LoRA parameters | r = 32 on the seven linear layers of 36 blocks: 66,060,288 trainable, 1.62% of 4.09B, the same as the fine-tune card and the training summary |
| Perplexity | e^loss on the held-out rows 1.32 overall (1.38 SciQ, 1.17 Thai); it shows the output format was learned, not question quality |

Caveats: the checker figures use a strong model's verdicts as the reference label, not human
labels; English has few failing items per check, so its F1 rests on small counts; perplexity is
measured on held-out rows of the training mix, not on the test lessons.

Reproduce:

```powershell
uv run python evaluation/course_metrics.py
uv run python evaluation/course_metrics.py --sections retrieval checker
```

The evaluation scripts, test lessons and fine-tune card come from this repository. The stored
results and the retrieval vectors are read from git-ignored folders; point the flags or environment
variables below at another folder if they are kept elsewhere:

| Input | Flag | Environment variable | Default |
|---|---|---|---|
| `bench_retrieval.json`, `calibration/`, `checker_comparison/` and the scorecard runs | `--runs-dir` | `QGEN_COURSE_METRICS_RUNS` | `runs/` |
| Retrieval vectors written by `bench_retrieval.py` | `--retrieval-cache` | `QGEN_RETRIEVAL_CACHE` | `data/cache/retrieval/` |
| The fine-tune run's `adapter_config.json` and `train_summary.json` (optional) | `--adapter-config`, `--train-summary` | `QGEN_ADAPTER_CONFIG`, `QGEN_TRAIN_SUMMARY` | the card's values |

For example, with an existing vector cache in another folder:

```powershell
$env:QGEN_RETRIEVAL_CACHE = "<results-dir>\data\cache\retrieval"
uv run python evaluation/course_metrics.py --runs-dir "<results-dir>\runs"
```

A missing vector stops the retrieval section with a note in the report; the embedder is never
called. `HF_HOME` chooses the Hugging Face cache for the benchmark parquet files, the tokenizer
and the base model's `config.json`; `HF_HUB_OFFLINE=1` reads only what is cached.

## Scripts

| Script | What it measures |
|---|---|
| `scorecard.py` | Whole-lesson jobs over the 40 test lessons for one or more model setups; writes `reports/scorecard.md` |
| `speed_table.py` | What each speed setting buys, one configuration at a time; writes `reports/speed_table.md` |
| `bench_retrieval.py` | BM25 vs dense vs hybrid (RRF), bge-m3 vs qwen3-embedding, on Thai (iapp-wiki-qa) and English (SQuAD) questions; vectors are cached in `data/cache/retrieval/`, so a re-run needs no GPU |
| `eval_extract.py` | PDF extraction on a private slide-deck corpus (see below) |
| `calibrate_checker.py` | How far the local verifier disagrees with DeepSeek V4 Pro on items it already checked (paid API, `DEEPSEEK_API_KEY`) |
| `compare_checkers.py` | Which local model makes the best verifier, against the calibration verdicts |
| `review_sheet.py` | Builds the blind review page for the rubric, then scores the reviewer's file |
| `form_mix.py` | How often generated stems ask What, Which, Why, How, When, Where, Who, How much |
| `measure_tokens.py` | Calibrates `qgen.text.estimate_tokens()` against the generator's tokenizer |
| `reference_overlap.py` | BLEU, ROUGE and BERTScore against SciQ reference questions, with a copy check (secondary metric) |
| `course_metrics.py` | nDCG, MAP, P@K, the checker's confusion matrix, tokenizer fertility, LoRA parameters and perplexity from stored results |
| `check_embed.py` | Embedder size, speed and similarity sanity through Ollama |
| `smoke_ollama.py` | Ollama returns schema-constrained JSON at all |
| `try_generate.py` | The generation stage on fixed chunks: schema pass, evidence copying, length cue, tokens/s |
| `try_checks.py` | Each check on hand-written good and bad items |

`cloud/eval_setup.sh` and `cloud/run_eval.sh` run the scorecard and the speed table on a rented
GPU pod. `eval_setup.sh` pulls `gemma3:4b` only when you pass `--with-gemma`.

## Verifier default

Scripts that take `--verifier` default to `typhoon`, the verifier the web app and the CLI use.
The v2 reports (`reports/scorecard_v2.md`, `reports/scorecard_v2_features.md`) were made with
`--verifier gemma` (Gemma 3 4B, the earlier verifier); pass `--verifier gemma` to reproduce them.
[reports/checker_comparison.md](reports/checker_comparison.md) explains the change.

## Reports

| Report | Contents |
|---|---|
| [scorecard_v1.md](reports/scorecard_v1.md) | The first generation scorecard (kept as a record; `scorecard.py` now writes `scorecard.md`) |
| [scorecard_v2.md](reports/scorecard_v2.md), [scorecard_v2_features.md](reports/scorecard_v2_features.md) | Generation scorecards for the second round of model setups and features |
| [scorecard_quick.md](reports/scorecard_quick.md) | A short scorecard run |
| [speed_table.md](reports/speed_table.md) | Speed settings |
| [retrieval.md](reports/retrieval.md) | Retrieval benchmark |
| [extraction.md](reports/extraction.md) | PDF extraction and OCR models |
| [checker_calibration.md](reports/checker_calibration.md), [checker_comparison.md](reports/checker_comparison.md) | Checker against DeepSeek V4 Pro; local verifier candidates |
| [token_ratio.md](reports/token_ratio.md) | Characters per token |
| [reference_overlap.md](reports/reference_overlap.md) | Reference overlap against SciQ test questions (secondary metric) |
| [course_metrics.md](reports/course_metrics.md) | Course metrics computed from stored results |
| [review/](reports/review/) | The blind review page and its answer key |

Run outputs go to `runs/` (git-ignored). The scripts read their inputs from there:
`calibrate_checker.py` and `form_mix.py` read scorecard runs, `compare_checkers.py` reads
`runs/calibration/`, and `eval_extract.py` caches OCR replies in `runs/extract-eval/`.

## Private slide-deck corpus

`eval_extract.py` measures extraction on real lecture decks that are not distributed. Put your own
PDFs in `testsets/` (git-ignored) or point `QGEN_DECKS_DIR` at their folder, then copy
[decks.example.json](decks.example.json) to `decks.local.json` (git-ignored) and list the deck
file-name prefixes and sample pages. Without decks the script says so and exits. The report names
decks `deck-01`, `deck-02`, ... only.
