# Data card: Thai-QGen fine-tuning set

Built by `training/build_sft.py` (seed 0, val share 5%, prompt version `r6-93d3d147`). Regenerate it with the same command after any change to `data/sft/items/`; this file is overwritten.

**Ready to train: yes.** The set meets the readiness rules below.

Readiness rules (the fine-tune is a Thai generator): at least 300 Thai train rows, at least 10 Thai val rows, and Thai at least 20% of train rows; and, since the app serves every question type, at least 50 train rows of each type (single, multi, true/false) with Thai at least 30% of them, and at least 20 train rows of every option count the app accepts (single 2-6, multi 3-6). `training/check_sft_data.py` applies the same rules before training starts.

## What it is for

LoRA fine-tuning of the question generator (Typhoon 2.5 Qwen3 4B, `training/runpod/`). Each row asks for N items of one question type and option count on one passage with the short prompt (`qgen.prompts`, style "short", the same function the app serves the fine-tune with) and answers with the items as JSON, so the fine-tuned model learns the item-writing rules that the full prompt spells out. The loss is on the completion only.

## Sources and licences

| Source | What | Licence |
|---|---|---|
| `sciq` | SciQ (`allenai/sciq`, revision `2c94ad3e1aafab77146f384e23536f97a4849815`, train split): crowd-written science questions with a support paragraph, reshaped by `training/build_sciq.py` (evidence: the support sentence that states the key and supports the question; rationale built from it, at most 30 words; Bloom's level and difficulty by rules), then packed into rows of 1-4 items | CC BY-NC 3.0 (non-commercial) |
| `selfgen` | Items written by Typhoon 2.5 4B (`training/distill.py`, full prompt) on Thai and English Wikipedia passages outside the test set (`training/fetch_passages.py`, TextExtracts API), kept only if they pass every reject check with gemma3:4b as the verifier; evidence replaced by the exact passage text it matched | Passages CC BY-SA 4.0; the items derive from them. Generator: Apache-2.0 plus the OpenTyphoon terms; verifier: Gemma terms of use |
| `deepseek` | Items of every question type (single answer with 2-6 options, "select all that apply" with 3-6, true/false) written by `deepseek-v4-pro` (`training/distill_deepseek.py`, the full prompt in its declared field order, JSON-object mode with a shape example) on Thai and English Wikipedia passages outside the test set, every chunk decontaminated before it was sent; about 65% Thai; levels and difficulties from the app's mixes; thinking mode on for about one call in four, all of them on the harder slots (Bloom's apply or above, or difficulty hard) and off for the rest. Kept only if they pass every reject check of the app (code checks, plus `deepseek-flash` as the verifier with the app's verifier prompts, with and without the excerpt, including the standalone check) and the duplicate check (BGE-M3); evidence replaced by the exact passage text it matched | Passages CC BY-SA 4.0; the items derive from them. DeepSeek's Open Platform Terms of Service (effective 2026-04-29, section 4.2) permit using its outputs for "training other models (such as model distillation)" |

**DeepSeek teacher** (`deepseek` rows in this set): generator(s) deepseek-v4-pro; thinking split plain 1,397 rows / 3,268 items, thinking 474 rows / 1,122 items; spend per batch is recorded in the git-ignored run summary (runs/distill/summary-deepseek.json).

Components used to build or check the data, not distributed in it: pythainlp 5.4 (Apache-2.0) with its `words_th.txt` word list and `tnc_freq.txt` Thai National Corpus frequencies (both CC0-1.0 per pythainlp's corpus licence; the PDF glyph repair in `backend/qgen/extract.py` uses them) and the `crfcut` sentence model (CC BY 4.0); BGE-M3 (MIT) for the duplicate check.

**Licence consequences.** SciQ is non-commercial, so the fine-tuned weights and this set are for coursework only. SciQ support paragraphs partly come from OpenStax textbooks, and the project excludes OpenStax because its pages forbid training LLMs on the books (`docs/design/decisions.md`). Decision: `training/build_sciq.py` now drops every passage with OpenStax-style page markers by default (figure, table and example numbers, `(credit:`, "By the end of this section", "Check Your Understanding"): 1,129 SciQ rows were dropped for OpenStax-style markers. The markers cannot find every OpenStax paragraph, so dropping SciQ altogether stays the stricter option where non-commercial terms are a concern.

## Counts

| Source/lang | Read records | Read items | Train rows | Train items | Val rows | Val items |
|---|---|---|---|---|---|---|
| deepseek/en | 428 | 979 | 407 | 935 | 21 | 44 |
| deepseek/th | 1,443 | 3,283 | 1,372 | 3,236 | 71 | 175 |
| sciq/en | 3,000 | 3,000 | 416 | 1,005 | 22 | 73 |
| selfgen/en | 2 | 5 | 2 | 5 | 0 | 0 |
| selfgen/th | 370 | 640 | 282 | 482 | 13 | 26 |

Read counts are source item records per source and language, before any filter. A row is one prompt-completion pair; SciQ rows are packed from several records (sciq: 2,904 records into 1,080 rows), then capped at 1,000 sciq rows (80 dropped). Items per row (rows with 1, 2, 3... items): {1: 708, 2: 847, 3: 670, 4: 344, 5: 31, 6: 4, 7: 2}.

## Decontamination, dedupe and checks

Against the 40 frozen test lessons (`data/test/lessons`). A record is dropped when its title is a test title (or a redirect or other-language counterpart of one, from `data/sft/passages/EXCLUSION_LIST.tsv`), when a passage line of at least 40 characters has the same hash as a test lesson line, or when its passage and items share at least 1 n-gram with the test lessons of its language: English word 8-grams, Thai 60-character shingles (spaces removed; a Thai word 8-gram is often a single name). The Wikipedia passages were already filtered by title (and redirects and counterparts) when they were fetched.

Then every item goes through the app's own code checks: evidence that is not an exact copy of the passage is replaced by the passage text it matches, and an item failing evidence, language, banned_option, length_cue or stem_echo is dropped.

| Source | Invalid items | Dropped: title | Dropped: hash | Dropped: n-gram | Repeated passages (merged) | Repeated items | Evidence made exact | Items failing a check |
|---|---|---|---|---|---|---|---|---|
| deepseek | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sciq | 0 | 0 | 0 | 3 | 9 | 0 | 5 | 84 (banned_option 1, length_cue 11, stem_echo 75) |
| selfgen | 0 | 0 | 0 | 0 | 73 | 1 | 6 | 3 (language 3) |

Examples of shared n-grams in dropped records (to check for stock phrases):

- sciq-train-6408 (2 shared): `fundamental unit of structure and function in all`; `the fundamental unit of structure and function in`
- sciq-train-6689 (1 shared): `unit of structure and function in all organisms`
- sciq-train-11577 (5 shared): `and most have six neutrons as well but`; `atoms have six protons and most have six`; `have six protons and most have six neutrons`

**Split.** By passage: every record of one source document is in the same split, and a Thai Wikipedia passage shares its split with the English passage named as its counterpart. Strata with fewer than 20 records go to train only. Each row carries `document_id` and `split_group`, and `training/check_sft_data.py` checks that no split group is in both files. Rows are shuffled with the seed, so the first rows of a file mix sources and languages.

## Question types and option counts

| Type-options | Train rows | Train items | Train rows th / en | Thinking rows | Val rows |
|---|---|---|---|---|---|
| multi-3 | 130 | 281 | 105 / 25 | 35 | 11 |
| multi-4 | 203 | 493 | 173 / 30 | 50 | 9 |
| multi-5 | 79 | 183 | 57 / 22 | 24 | 3 |
| multi-6 | 44 | 86 | 31 / 13 | 11 | 1 |
| single-2 | 126 | 279 | 111 / 15 | 16 | 6 |
| single-3 | 239 | 541 | 210 / 29 | 68 | 12 |
| single-4 | 1,088 | 2,558 | 581 / 507 | 103 | 57 |
| single-5 | 218 | 437 | 163 / 55 | 57 | 10 |
| single-6 | 84 | 177 | 45 / 39 | 19 | 4 |
| true_false-2 | 268 | 628 | 178 / 90 | 68 | 14 |

## Question forms (single-answer items, train + val)

Every single-answer item is labelled with its stem's question form (`qgen.forms.classify`), so its prompt asks for the form its completion has. SciQ What questions were dropped until What was at most 40% of the English items: 562 rows of nothing but What (1,382 items) dropped, and 231 What items taken out of 118 mixed rows; English What share 70% before, 40% after.

| Lang | n | what | which | why | how | when | where | who | how_much | what_if | other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 1,648 | 40% | 17% | 6% | 6% | 6% | 6% | 2% | 5% | 4% | 7% |
| th | 2,574 | 19% | 25% | 15% | 12% | 7% | 4% | 5% | 5% | 7% | 0% |

## Bloom's levels and difficulty (train + val items)

| Source/lang | remember | understand | apply | analyze | evaluate | create | easy | medium | hard |
|---|---|---|---|---|---|---|---|---|---|
| deepseek/en | 280 | 310 | 193 | 196 | 0 | 0 | 311 | 475 | 193 |
| deepseek/th | 997 | 1086 | 665 | 663 | 0 | 0 | 1023 | 1696 | 692 |
| sciq/en | 1021 | 44 | 12 | 1 | 0 | 0 | 709 | 352 | 17 |
| selfgen/en | 2 | 2 | 0 | 1 | 0 | 0 | 1 | 3 | 1 |
| selfgen/th | 169 | 179 | 78 | 82 | 0 | 0 | 150 | 273 | 85 |

SciQ is almost all recall ("remember"), so the higher levels come from the selfgen items, whose levels follow the planner's default mix (30/30/20/20).

## Token lengths

Counted with the `typhoon-ai/typhoon2.5-qwen3-4b` tokenizer, prompt rendered as ChatML (Typhoon 2.5's template).

| Split | Part | n | min | median | mean | p95 | max | total |
|---|---|---|---|---|---|---|---|---|
| train | prompt | 2,479 | 187 | 750 | 810 | 1,320 | 1,582 | 2,008,056 |
| train | completion | 2,479 | 76 | 444 | 499 | 1,080 | 2,155 | 1,236,387 |
| train | total | 2,479 | 295 | 1,261 | 1,309 | 2,194 | 3,410 | 3,244,443 |
| val | prompt | 127 | 237 | 732 | 804 | 1,277 | 1,398 | 102,104 |
| val | completion | 127 | 115 | 476 | 540 | 1,148 | 1,320 | 68,578 |
| val | total | 127 | 370 | 1,324 | 1,344 | 2,197 | 2,493 | 170,682 |

## Format

`data/sft/train.jsonl` and `val.jsonl`, one TRL conversational prompt-completion row per line: `prompt` (system + user, `qgen.prompts.generation_messages(style="short")` with one slot per target item), `completion` (one assistant message: `{"items": [...]}`, keys in the order Ollama makes the model write them, `qgen.prompts.field_order(type, "sorted")`; for single answer bloom, correct_answer, difficulty, distractors, evidence, form, rationale, stem), plus `source`, `passage_id`, `document_id`, `split_group`, `lang`, `type`, `n_options`, `thinking` and `prompt_version`. `training/check_sft_data.py` validates the files against the chat template and the app's prompt, field order, evidence and language rules.

## Known limitations

- SciQ questions are mostly recall that copies the support paragraph; its rationales are templated from the evidence (at most 30 words), not written explanations.
- SciQ passages have no title, so SciQ prompts have no `Lesson:` line, while the app's prompts always have one.
- Selfgen items are only as good as the checks: gemma3:4b misses some two-correct Thai items (single_answer), and needs_lesson is not used as a filter.
- Repair rounds of the short prompt are plain re-samples (no feedback section), because no row here teaches the model to read feedback.
- The n-gram rule is strict (any shared n-gram); stock phrases can drop clean records.
- Thai items exist only where `training/distill.py` or `training/distill_deepseek.py` has run; see the counts and the readiness verdict above.
- DeepSeek items are checked by `deepseek-flash`, a stronger verifier than the app's gemma3:4b, so they are filtered harder than the app filters at inference; the thinking rows carry no reasoning text (only the answer is trained on).
