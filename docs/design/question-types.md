# Question types, forms and the DeepSeek teacher: contract notes

What the `backend/qgen/` core and the scripts promise to the app and to the training pipeline for
question types, question forms, the stand-alone rule and DeepSeek distillation. The form rules
themselves are specified in `docs/design/question-forms.md`; this file records the interfaces.

## 1. Question types and option counts

| Type | `type` value | Options | Keys | Options text |
|---|---|---|---|---|
| Single answer | `single` (default) | 2-6 (default 4) | exactly 1 | written by the model |
| Select all that apply | `multi` | 3-6 | at least 1 right and 1 wrong | written by the model |
| True/false | `true_false` | 2 | 1 | fixed: `True`/`False`, Thai `ถูก`/`ผิด` |

`qgen.schema`: `QuestionType`, `OPTION_LIMITS`, `check_option_count(type, n)` (ValueError outside
the limits), `true_false_options(lang)`, `OPTION_LETTERS = "ABCDEF"`.

Stored item (`MCQItem`), backward compatible:

- `type` defaults to `single`; `options` holds 2-6 strings; `answer_indices` holds the keys.
- An item with one key is written with `answer_index` (as before), so old readers keep working;
  an old item with only `answer_index` loads. When both arrive (the app's edit flow moves the key
  with `answer_index`), `answer_index` wins. A multi item has no `answer_index`.
- Properties: `n_options`, `answer_index` (None for multi), `correct_answer` (ValueError for
  multi), `correct_answers`, `distractors`, `is_true` (true/false).
- `form` (a question form, single answer only) is written only when set; items without it load
  and export exactly as before.

A true/false statement is false only when the excerpt clearly contradicts it (a changed fact);
"not in the excerpt" is never a false statement (the verifier's `not_in_excerpt` verdict rejects it).

## 2. Generation

- One call asks for one question type and one option count (`Slot.group`); `generate()` groups
  slots by (type, option count, chunk). Schemas: `generated_set_schema(n, type, k, with_form=...)`;
  per-item models `generated_item_model(type, k)`; `parse_generated(dict)` finds the type from
  the fields.
- Fields, declared order: single `form?, bloom, difficulty, evidence, stem, correct_answer,
  distractors, rationale`; multi `bloom, difficulty, evidence, stem, correct_answers, distractors,
  rationale`; true/false `bloom, difficulty, evidence, statement, is_true, rationale`. Ollama
  writes them sorted alphabetically (`FIELD_ORDER`, `field_order(type, "sorted")`); DeepSeek in
  declared order (`DeepSeekClient.write_order = "declared"`).
- Prompts: full and short style for every type and option count; the short style is
  `generation_messages(style="short")`, the one function behind both training rows and serving.
  `PROMPT_VERSION` is `r5-<digest>`; single-answer, four-option prompts are revision 4 word for word
  apart from the stand-alone rule and the form line.
- Layouts (`qgen.prompts.LAYOUTS`): `per_type` (default: the system message holds one type's
  rules) and `shared_prefix` (full style only: one system message with every type's rules, written
  with n for the option count, byte-identical for every call; the user message starts with
  `Type "single", n = 4: ...`). `generate_for_chunk` takes the client's `prompt_layout` attribute
  (DeepSeek: `shared_prefix`) unless `layout=` is given; the short style is always `per_type`.

## 3. Requests, plan and summary

`JobRequest` (and `TopicRequest`) add: `n_items` 1-50 (`MAX_ITEMS`), `types` (a list for equal
shares, or a mix `{"single": 0.5, ...}`; None is single only), `n_options` (single and multi; true/
false ignores it), `max_per_chunk` (default 4), `forms` (default **False**, opt-in) and
`closed_book` (default **True**, `CLOSED_BOOK_DEFAULT`). `check_request_shape(n_items, types,
n_options, max_per_chunk)` raises a ValueError with a plain message before any work starts.

Planner (`plan_set`):

- When the lesson cannot fill the request: `Plan.note` is `"This lesson supports about 23
  questions; making 23."` (`LESSON_CAPACITY_NOTE`, topic mode `TOPIC_CAPACITY_NOTE`).
- Key positions: a balanced seeded permutation per (type, option count) over the set
  (`balanced_positions`); true/false: about half the statements true. `Slot.key_position`, and
  `to_mcq_item(..., key_position=)` puts the key there (None keeps the old shuffle exactly).
  A single-only plan is the old plan apart from the key positions.
- `Slot` adds `type`, `n_options`, `key_position`, `form`, `form_cue`.

Summary keys added (all optional for old readers): `note`, `length_cue_expected` (the chance share
for the set's option counts), `key_positions` (per type and option count), `by_type` (planned,
passed, passed first round), and the form figures `form_mix`, `what_share`, `form_follow_rate`
and `by_form` (`qgen.pipeline.form_summary`); the plan trace records types, option counts, key
positions, forms and their cues.

CLI (`qgen.cli generate`): `-n/--n/--n-items`, `--options`, `--types single,multi` or
`--types single=0.5,true_false=0.5`, `--forms`. Scorecard (`evaluation/scorecard.py`): `--types`,
`--options`, `--forms`; the report adds per-type pass rates with key positions, and question forms
(mix of passed stems, What share, form-follow rate, pass rate per requested form).

## 4. Question forms (`qgen.forms`)

- `QuestionForm`: what, which, why, how, when, where, who, how_much, what_if.
- `classify(stem) -> (lang, label)`: label is a form value, `yes_no`, `completion` or `other`;
  the same classifier serves the form check, the scorecard, build_sft labelling and
  `evaluation/form_mix.py` (which now imports it). `stem_form(stem)` gives the form or None.
- `supported_forms(text, lang)`: forms an excerpt supports, each with its cue (what and which
  always). Conservative cue lists per language (`EN_CUES`, `TH_CUES`, Thai matched on newmm words).
- `allocate_forms(slots)`: deterministic; target shares (`TARGET_SHARES`), Bloom's table
  (`BLOOM_FORMS`), what + which at most 45% while a deeper form fits (`SHALLOW_CAP`), fallback to
  what/which, a form not yet used in the same chunk preferred.
- Prompts: a slot's request line carries `form: why (...; write the Thai stem as "… เพราะเหตุใด")`;
  the item echoes `form` first.
- Check `form` (code only, single answer with a planned form): REJECT with feedback ("Ask it as a
  Why question: ...") while a repair round is left, WARN on the last attempt. An item is never
  dropped for its form alone. Skipped for multi, true/false and items without a form.

## 5. Checks

- `CHECK_NAMES` is unchanged (the app's `WHERE_TO_TUNE` covers it); `CHECK_ORDER` is the full
  order and adds `form` (after `stem_echo`) and `standalone` (after `needs_lesson`). **The app
  needs labels for `form` and `standalone`.**
- Per type: `length_cue` for k options (true/false passes); `banned_option` (true/false: the fixed
  pair of the lesson's language and a stated claim, not a question); `stem_echo` (multi: only
  keys repeat the stem; true/false: a statement copied from its evidence,
  `TRUE_FALSE_COPY_MIN_SCORE`); duplicates across types (a statement against a question's stem +
  key, `DUPLICATE_STATEMENT_THRESHOLD`); verifier prompts and schemas per type and option count;
  repair feedback per type.
- `standalone` (REJECT): asked in the existing closed-book call, whose reply now has
  `context_reason`, `self_contained` and `example_trivia`. It fails when the question only makes
  sense with the slide open or asks about an incidental detail of an example. A reply without the
  fields gives no judgement (older fakes and models). Closed-book stays on by default; turning it
  off (`closed_book=False`, `training/distill.py --no-closed-book`) also turns off `standalone`.

## 6. DeepSeek client (`qgen.llm.DeepSeekClient`)

- OpenAI-compatible `https://api.deepseek.com`; models `deepseek-v4-pro`, `deepseek-flash`.
  The key comes from the repo's `.env` (`DEEPSEEK_API_KEY=`), else the environment; it is never
  printed or logged (`repr` shows only model and thinking).
- JSON-object mode plus a shape example of the schema appended to the last user message;
  replies are validated with Pydantic (`schema_model`); a blank or invalid reply is retried up to
  `DEEPSEEK_MAX_RETRIES` (2) times; HTTP 429/5xx retried with backoff.
- Thinking: `thinking=True` (per client or per call) adds `DEEPSEEK_THINKING_TOKENS` (16,384) to
  `max_tokens`. An unusable thinking reply is retried with thinking off
  (`DEEPSEEK_THINKING_FALLBACK`); the pilot's two failed calls were reasoning that used up the
  whole 8K cap (every output token was reasoning, no answer).
- `LLMResult.usage` (per call, all attempts): attempts, prompt/completion/reasoning tokens, cache
  hit/miss tokens, cost, off-peak, `thinking`, `reply_thinking`, `fallback_plain`,
  `finish_reasons`, `reasoning_by_attempt`, failures, valid. `client.usage` totals add
  `thinking_calls`, `thinking_replies`, `plain_fallbacks`, `cut_off_replies`.
- Prices: `DEEPSEEK_PRICES` checked 2026-11-08 (`DEEPSEEK_PRICES_CHECKED`), peak x2
  (`DEEPSEEK_PEAK_HOURS_UTC` 01-04 and 06-10 UTC on weekdays). `Budget` is a hard cap: each
  request reserves its worst-case cost first and raises `BudgetExceeded` instead of being sent.

## 7. Distillation (`training/distill_deepseek.py`)

- Only Wikipedia training passages (`data/sft/passages`), each chunk decontaminated against the
  test set before planning. Never the test lessons, `testsets/` or `.env` contents.
- Plan: 65% Thai, single 50% / multi 25% / true-false 25%, every option count, 1-4 items per call,
  forms from the planner's allocation, keys balanced. Slot bands: harder (apply, analyze or hard)
  and easier; about one call in four thinks (`THINKING_CALL_SHARE`, harder band only). Call ids
  `<chunk>|<type>-<k>|<band>` do not depend on the thinking share.
- Batches (`BATCHES`), hard caps counting failed calls: `batch1` $8.00 (stops at 3,000 kept),
  `batch2` $4.00 (not run), `calibration` $2.00 (run by `evaluation/calibrate_checker.py`), `forms_pilot` $0.10, `thinking_pairs`
  $0.85. Spend ledger `data/sft/distill/deepseek.ledger.jsonl`: a start line before each call and
  a finish line with its cost; a start without a finish counts `ORPHAN_CALL_USD`.
- Off-peak only: no call starts in peak hours or within `PEAK_MARGIN_S` of them; the runner sleeps
  and resumes; a restart skips calls in the progress file.
- Calls are sent grouped by (language, type, option count) for the prompt cache.
- Records (`data/sft/items/deepseek.jsonl`): the source item record plus `type`, `n_options`,
  `thinking` (the kept reply's mode), `slot_band`, `generator`, `verifier`, prompt versions,
  `call_id`, `cost_usd`. Progress lines add `batch`, `thinking`, `slot_band`, `reply_thinking`,
  `fallback_plain`, `finish_reasons`, `reasoning_by_attempt`, `forms` (asked, produced, kept).
- Paired comparison (`--thinking-pairs`): `data/sft/distill/thinking_pairs.jsonl`, one line per
  pair: passage, slots, and per side (`thinking`, `plain`) cost, seconds, tokens, reply mode,
  every slot's item (as shown to a student) with its checks, and the kept items. Not training data.

## 8. Training data v2 (`training/build_sft.py`, `training/check_sft_data.py`)

- Every row carries `type`, `n_options` and `thinking`; prompts are the short style as served,
  with the slot's type, option count, truth (true/false) and form.
- Every single-answer item is labelled with its stem's form (`stem_form`), so its prompt asks for
  the form its completion has.
- SciQ rows of nothing but What questions are dropped (seeded) until What is at most 40% of the
  English single-answer items (`MAX_EN_WHAT_SHARE`).
- Readiness adds per-type rules: `MIN_TYPE_TRAIN_ROWS` (50) per type, `MIN_THAI_TYPE_SHARE` (0.3)
  per type, `MIN_OPTION_TRAIN_ROWS` (20) per option count the app accepts.
- The data card names the DeepSeek source, models, thinking split and cost, and the licence
  (Wikipedia CC BY-SA 4.0; DeepSeek Open Platform Terms section 4.2 allows using outputs for
  training other models, model distillation included).

## 9. Question language (`JobRequest.question_lang`, prompt revision 7)

- **Request:** `question_lang` is None (the default: the lesson's language), `"th"` or `"en"`.
  The CLI takes `--question-lang th|en`; library jobs and topic requests carry it like the other
  generation settings, and a regeneration reuses it (`qgen.regenerate.SETTING_FIELDS`). Requests
  and results made before it existed load unchanged (None). `JobResult.question_lang` and the
  result JSON's `"question_lang"` say which language the set is in.
- **Prompts:** a call whose question language is the lesson's gets the revision-6 text byte for
  byte, so the fine-tune's training prompts stay valid. A cross-language call (full style) swaps
  the system message's language rule for `CROSS_LANGUAGE_RULE` and opens the closing reminder
  with a sentence naming both languages: the stem, options and rationale (and a scenario's title,
  concepts and text) in the question language, the evidence still a word-for-word quote in the
  lesson's. Form instructions use the question language's question words. The short style only
  names the question language on its request line ("Write 6 questions in English:").
- **Checks:** the wording checks (`language`, `banned_option`, `length_cue`, `stem_echo`, `form`)
  expect the question language; the evidence is still matched in the lesson's language, and the
  `language` check also fails a cross-language item whose evidence is not in the lesson's
  language (a translated quote). A true/false statement in another language than its evidence is
  never a copy of it (`stem_echo` passes). True/false options use the question language's pair.
  The verifier prompts already say the question may be in Thai or English and label the excerpt
  with the lesson's language; they are unchanged.
- **Scenario sets:** new scenarios are written in the question language (length limits of that
  language). A copied scenario ("Use the lesson's examples") stays in the lesson's language, so a
  cross-language scenario set writes new scenarios; the plan trace keeps the requested source.
- **Measured (local Ollama; 6 questions per lesson, forms on, gemma verifier, one
  repair round):**

  | Setup | Direction | Lessons | Passed | Language failures, round 0 / final |
  |---|---|---|---|---|
  | Typhoon, full prompt | Thai to English | th-photosynthesis, th-dna | 5 of 12 | 3 / 0 |
  | Typhoon, full prompt | English to Thai | en-cell, en-earthquake | 8 of 12 | 1 / 0 |
  | Fine-tune v2, short prompt | Thai to English | th-photosynthesis, th-dna | 2 of 12 | 11 / 9 |
  | Fine-tune v2, short prompt | English to Thai | en-cell | 3 of 6 | 2 / 1 |

  Typhoon's remaining failures are the usual answerable and single_answer verdicts; the verifier
  quotes the Thai excerpt while judging English questions, so it works across languages. v2
  never saw a cross-language row and mostly writes Thai for a Thai lesson whatever the request
  line says, so the app refuses a chosen question language with the short-prompt model and asks
  for Typhoon or the Qwen baseline (`qgen_api.presets.parse_job_spec`).
