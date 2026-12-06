# Design decisions

Each record states the context, the decision and its consequences. Records are numbered in the
order the decisions were taken; a later record that replaces an earlier one says so. Measurements
cite the report that holds them.

## ADR-001: Two generation modes over one lesson library

**Context.** A teacher either wants questions about a named topic that may span several lessons,
or wants a whole lesson covered with no section skipped. Retrieval alone can miss sections;
covering every chunk alone cannot answer a topic request.

**Decision.** Lessons are stored once in a library (SQLite for lessons, chunks, jobs and items;
Qdrant in local mode for chunk vectors). A *topic* job retrieves chunks across the chosen lessons
and plans questions on the hits. A *whole-lesson* job lets the planner spread questions over every
chunk of one lesson.

**Consequences.** Both modes share planning, generation, checks and grounding (`qgen.pipeline`).
Topic jobs add a retrieval stage and a cross-lesson duplicate check (`qgen.rag`). The local
Qdrant mode needs no server, but only one process may open the index at a time.

## ADR-002: Hybrid retrieval with reciprocal rank fusion

**Context.** Thai has no spaces between words, so keyword search depends on segmentation, while
dense retrieval depends on the embedder's Thai coverage. Labelled Thai (iapp-wiki-qa) and English
(SQuAD) question sets allow both to be measured.

**Decision.** BM25 over PyThaiNLP words and dense search with BGE-M3 run side by side; their
rankings are fused with reciprocal rank fusion (`RRF_K = 1`). BGE-M3 was chosen over
Qwen3-Embedding-0.6B.

**Consequences.** Hybrid with BGE-M3 has the best MRR@10: 0.932 on Thai (1,903 passages) and
0.872 on English, and BGE-M3 beats Qwen3-Embedding in 5 of 6 (set, method) pairs
(`evaluation/reports/retrieval.md`). The RRF constant was swept on the same questions, so the
hybrid figures are slightly optimistic; the report says so.

## ADR-003: Local open models served by Ollama

**Context.** Lessons may be private class material, and the system must run on a single
workstation with an 8 GB GPU (reference: RTX 4060 8 GB).

**Decision.** Every model runs locally through Ollama: Typhoon 2.5 4B (Qwen3-based, with Thai
pretraining) as the generator, BGE-M3 as the embedder and Typhoon OCR 1.5 3B for picture pages.
Plain Qwen3-4B is the baseline comparison. Paid APIs are used only offline, for distillation and
checker calibration, never on lesson uploads.

**Consequences.** Nothing a user uploads leaves the host. The models cannot all stay in 8 GB at
once, so a job runs all generation first and then all checks, and Ollama swaps models as rarely as
possible. Latency figures are reported per stage (`evaluation/reports/speed_table.md`).

## ADR-004: Schema-constrained output plus code validators

**Context.** A small model often returns malformed JSON, and the order in which it writes the
fields shapes the answer: a model that writes the distractors before the key cannot match their
form and length to it.

**Decision.** Generation uses Ollama's JSON-schema constrained decoding. Ollama builds its grammar
with the properties sorted alphabetically, so the model writes the key (`correct_answer`) before
the distractors and the stem last; the prompts describe the fields in that order
(`qgen.prompts.FIELD_ORDER`). Code validators then check what a schema cannot express: option
counts, answer indices, labels and language.

**Consequences.** Schema validity is close to 100% in the scorecards; remaining failures are
content failures that the checks report by name. The same schema serves the prompt, the training
completions and the stored items.

## ADR-005: Every question is checked, and failures are repaired, not hidden

**Context.** A generated question can quote evidence that is not in the lesson, have two right
answers, or give the key away by its length. A teacher needs to see why a question failed.

**Decision.** Stage 8 runs code checks (evidence found in the chunk, language, banned options,
length cue, stem echo, duplicates) and verifier checks (answerable, single answer, stand-alone,
needs the lesson). Failed slots get repair rounds. Every verdict is stored with the question and
shown in plain words; "needs the lesson" is a warning, not a reject.

**Consequences.** The same check code filters training data, scores evaluations and gates the app,
so a change to a check moves all three. Pass rates per check are the main quality metric
(`evaluation/reports/scorecard*.md`).

## ADR-006: Typhoon 2.5 4B replaces Gemma 3 4B as the verifier

Replaces the earlier choice of a verifier from a different model family (Gemma 3 4B), which was
meant to avoid sharing the generator's blind spots.

**Context.** Checker calibration against DeepSeek V4 Pro as a judge (560 items) showed that Gemma
3 4B rejected many items the judge accepted, and that a rerun repeated the same rejects
(`evaluation/reports/checker_calibration.md`, `evaluation/reports/checker_comparison.md`).

**Decision.** The default verifier is Typhoon 2.5 4B in the web app, the CLI and the evaluation
scripts. Qwen3 was rejected because it lets more bad Thai items through.

**Consequences.** The false-reject rate drops while the false-accept rate stays low, and one fewer
model is loaded per job. Typhoon is the generator's base model, so the generator could drift
toward what the verifier accepts; the calibration should be re-run on new outputs. The v2
scorecards were made with `--verifier gemma` and say so.

## ADR-007: LoRA fine-tune of the generator on a rented GPU

**Context.** Retrieval supplies the facts; the item-writing skill (plausible distractors, no
length cue, the right Bloom's level) is what the base model lacks, and the full prompt that teaches
it is long. 8 GB of VRAM is not enough for bf16 LoRA training of a 4B model.

**Decision.** Fine-tune Typhoon 2.5 4B with LoRA on SciQ items reshaped to the project format,
Thai items generated locally on Wikipedia passages outside the test set, and DeepSeek-distilled
items, every one passing the app's checks. Train in bf16 on a rented RunPod GPU, export to GGUF
and import into Ollama, with a test that Ollama's chat template matches the training template.

**Consequences.** The first run trained in 24.7 minutes on an RTX 6000 Ada 48 GB, about USD 0.65
for the pod session (`training/cards/finetune_run.md`). The fine-tuned model uses a prompt about
2.5 times shorter and removes most of the key-is-longest cue. SciQ is CC BY-NC 3.0, so the
weights and the training set are for non-commercial use and are not published; the repository
documents how to rebuild them.

## ADR-008: The test lessons never reach training data

**Context.** The 40 frozen Wikipedia test lessons are the evaluation set. Training on them, or on
their other-language counterparts, would inflate every scorecard.

**Decision.** Training passages are dropped by title (and redirects and counterparts), by line
hash, and by shared English word 8-grams or Thai 60-character shingles. The split into train and
validation is by source document group, so one document never sits in both.

**Consequences.** `training/build_sft.py` and `training/check_sft_data.py` enforce the rules and
tests pin them. Four dev lessons were used for prompt tuning, so the scorecards also report
figures without them.

## ADR-009: No OpenStax text in training data

**Context.** SciQ support paragraphs partly come from OpenStax textbooks, whose pages forbid
training language models on the books without written permission.

**Decision.** `training/build_sciq.py` drops every SciQ passage with OpenStax-style page markers
(figure, table and example numbers, credit lines, section openers) by default.

**Consequences.** The markers cannot find every OpenStax paragraph; dropping SciQ altogether
remains the stricter option where non-commercial terms are a concern. The data card counts what
was dropped.

## ADR-010: A JSON API and a React single-page app

Replaces the earlier server-rendered HTML interface.

**Context.** The interface had grown to a composer, a set page with live progress and per-item
actions, an inspector, accounts and practice links. Rendering all of it from Python strings made
the server the only place to change any screen, and the browser logic was untyped.

**Decision.** `backend/qgen_api` serves a JSON API described by an OpenAPI contract
(`docs/api/openapi.yaml`); `frontend/` is a React app built with Vite and served from the same
origin. Errors are problem+json with stable codes; progress is a server-sent event stream with a
polling fallback. The frontend's API types are generated from the contract.

**Consequences.** A contract change shows up in both the backend contract tests and the frontend
type check. Same-origin serving keeps cookie sessions simple and needs no CORS. The built app must
exist in `frontend/dist/` before `qgen serve` can show it.

## ADR-011: Owner and tester accounts on one host

**Context.** The system runs on one workstation but should be usable by a few invited testers over
the internet (through a tunnel such as ngrok), without email and without letting testers see each
other's lessons.

**Decision.** One owner account, created through a one-time setup link printed in the server log,
invites testers with invite links. Each tester has a separate space (library and index) and
per-tester limits on uploads, OCR pages and jobs. Sessions are random tokens in an HttpOnly,
SameSite=Lax cookie; only their SHA-256 is stored.

**Consequences.** Password resets are links the owner passes on by hand. An id from another
space answers 404, never 403. Details: [accounts.md](accounts.md).

## ADR-012: Motion follows the system setting

**Context.** The decorative glyph background reacts to the pointer. WCAG 2.2 SC 2.2.2 requires a
way to stop moving content, and some users ask their system for reduced motion.

**Decision.** Motion is on by default and off when the system reports `prefers-reduced-motion`. A
visible Motion switch turns it off, and the choice persists in `localStorage`.

**Consequences.** Without motion the background is a still texture. The background never takes
focus or the pointer and is hidden from assistive technology.

## ADR-013: Reference-free quality metrics first, reference overlap as a secondary metric

**Context.** A lesson passage admits many valid questions, and the test lessons have no reference
questions, so n-gram overlap with one reference cannot tell a valid question from an invalid one
and rewards copying the lesson.

**Decision.** Question quality is measured without references: pass rate per check, verifier
agreement with a stronger judge (Cohen's kappa, false-reject and false-accept rates), length-cue
rates, and a blind human rubric. BLEU, ROUGE and BERTScore against the reference questions of a
sample of SciQ test passages are reported as a labelled secondary metric, with a copy check that
compares each generated stem with its own passage.

**Consequences.** The overlap figures are English only (no Thai reference set exists) and favour
the fine-tuned model, which trained on SciQ train rows; the report lists these limits
(`evaluation/reports/reference_overlap.md`).
