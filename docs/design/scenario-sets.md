# Scenario sets: spec

A second question style next to standalone questions: a short scenario followed by 2–6 questions
that must be answered with it. Exam writers call this a **context-dependent item set** (or testlet);
in Thai exams it is the familiar "ใช้สถานการณ์ต่อไปนี้ตอบคำถามข้อ 1–4". It reaches the apply and
analyze levels that standalone recall questions rarely do. It is also the right home for questions
about a worked example: the example is shown above them instead of being assumed (the problem the
`standalone` check guards against for ordinary questions).

Builds on the question types in [question-types.md](question-types.md) (single 2–6 options,
multi, true_false), the question forms in [question-forms.md](question-forms.md) (why, how and
what_if suit scenario questions best) and the `standalone` check. Every rule below applies to
every type.

## What the teacher chooses

| Setting | Values | Default |
|---|---|---|
| Question style | Standalone questions · **Scenario sets** | Standalone |
| Scenario source | **Write a new scenario** (the model invents a case that applies the lesson's concepts) · **Use an example from the lesson** (a worked example or case already in the lesson, shown as written) | New |
| Scenarios | 1–10 | 2 |
| Questions per scenario | 2–6 | 3 |
| Question types, options | as for standalone sets | single, 4 |
| Topic | optional; chooses where the scenarios come from (retrieval, as for topic jobs) | whole lesson |

The total number of questions is capped at 50, like standalone sets. If the lesson cannot support
the request (too few concepts or no usable example), make fewer scenarios and say so in plain words.

## Pipeline

1. **Plan:** pick 1–2 chunks per scenario. Use different chunks for different scenarios where
   possible. With "Use an example", prefer chunks the generator marks as containing a worked
   example, case, scenario or sample. If the lesson has none, fall back to "new" and say so.
2. **Write the scenario (one call):**
   - **Fields, in generation order:** `concepts` (the lesson ideas it exercises),
     `lesson_evidence` (verbatim lesson sentences it relies on), `title` and `scenario`.
   - **Length:** 80–220 words, or the equivalent in Thai characters, in the lesson's language
     (or in the question language, `JobRequest.question_lang`; a set in another language than
     the lesson always writes new scenarios, since a copied one stays in the lesson's language).
   - **"New" scenarios:** made-up names and situations, consistent with the lesson's facts, with
     no copied paragraphs.
   - **"Lesson" scenarios:** `scenario` is a verbatim span of the lesson, lightly trimmed. The
     evidence check runs on it like any other quote.
3. **Check the scenario** (it is rejected or repaired before any question is written on it):
   - **Grounded:** the verifier reads the lesson chunk(s) and the scenario and judges that nothing
     in the scenario contradicts the lesson; the lesson evidence must be found verbatim.
   - **Language and length** within the limits.
   - **Distinct from the other scenarios in the set:** an embedding-similarity check.
4. **Write the questions (one call per scenario):** each question is one of the existing types, and
   its JSON adds:
   - `evidence_scenario`: verbatim from the scenario, may be empty.
   - `evidence_lesson`: verbatim from the lesson chunk, may be empty.

   At least one of the two is required. Apply/analyze questions should use both: the situation
   comes from the scenario and the rule from the lesson.
5. **Check the questions:** all existing checks, adapted.
   - **evidence:** each quote must be found in its own source.
   - **answerable / single_answer (or the per-type judgement):** the verifier reads the scenario
     and the lesson excerpt.
   - **standalone:** judged as a student would see it, with the scenario but without the lesson.
     A question may refer to "the scenario" or its people and places, because they are shown.
   - **New check `uses_scenario` (reject):** the question must need the scenario. A question
     answerable from the lesson alone belongs in a standalone set.
   - **New check `scenario_leak` (reject):** the scenario must not state an answer outright.
     Judged once all of its questions exist.
   - **duplicate** within a scenario and across the set.
6. **Repair:**
   - A failed question is regenerated with feedback.
   - If the scenario itself fails, or fewer than half of its questions pass after repair, the
     whole scenario and its questions are regenerated once. After that, the scenario is kept with
     a "Needs review" status.

## Data model

- **New library table `scenarios`:** id, job_id, lesson_id, position, title, text, source
  (new/lesson), concepts, lesson-evidence spans, checks JSON, edited/original, deleted.
- **Items get a nullable `scenario_id`:** standalone items have none, so nothing existing changes.
- **Job results gain `scenarios`,** and the trace gains a `scenario` stage (calls, tokens, checks,
  seconds), so the inspector shows it like every other stage.

## App

- **Composer:** a "Question style" segmented control. Scenario options appear only when it is
  chosen.
- **Set page:** a scenario card (title, text, a "drawn from" note for lesson examples) with its
  questions grouped under it.
  - **Edit the scenario:** its questions are checked again.
  - **Regenerate the scenario:** its questions are written again.
  - **Questions keep their own actions.**
- **Practice mode:** shows the scenario above its questions.

## Exports

| Format | Scenario handling |
|---|---|
| Word (DOCX) | scenario block, then its questions numbered in sequence ("Questions 1–4 refer to the following scenario"); answer key at the end |
| CSV / JSON | scenario id, title and text on every row of its questions |
| Moodle XML | a `description` question with the scenario, then its questions, in one category per set |
| GIFT | a description item, then its questions |
| Kahoot | scenario sets are left out with a note (Kahoot questions are limited to 120 characters) |
| Wayground (Quizizz) | each scenario question carries its scenario's title and text before its stem |

## Training data

No scenario-set training data was produced: the distillation batch for scenario sets
(`batch2` in `training/distill_deepseek.py`) was not run, and scenario sets always use the full
prompt style. A future batch would pair a lesson excerpt and request (prompt) with the concepts,
evidence, scenario and questions in generation order (completion), counted separately in the data
card.

## Metrics (scorecard)

- Share of scenarios that pass the grounded check.
- Questions passing per scenario.
- `uses_scenario` and `scenario_leak` pass rates.
- Bloom's mix: expected to shift toward apply and analyze compared with standalone sets.
- Seconds per passed question.
- Both scenario sources, Thai and English, reported separately.

## Interface provided by backend/qgen/

Scenario sets run on the local models with the full prompt style; the short style is not
implemented for them (`qgen.pipeline` refuses the combination).

- **Request:** `JobRequest(question_style="scenario", n_scenarios=2, per_scenario=3,
  scenario_source="new"|"lesson")`, validated by `qgen.pipeline.check_style_shape` (plain
  messages). `n_items` is not used for scenario sets.
- **Result:** `JobResult.scenarios` holds one `qgen.scenarios.ScenarioReport` per planned
  scenario: `.scenario` (`qgen.schema.Scenario`: id "s1", position, source, title, text,
  concepts, lesson_evidence, chunk_indexes, status `ok`/`needs_review`), `.kept.checks`,
  `.slot.example_cue`. Each kept question's `MCQItem` has `scenario_id` and
  `evidence_scenario`; its `evidence` is the lesson quote (may be empty). `to_dict()` adds
  `question_style` and `scenarios`; the summary adds `scenario` (grounded share, questions passing
  per scenario, uses_scenario and scenario_leak pass rates, Bloom's mix, seconds per passed
  question). Trace stages: plan, scenario, generate, check, repair-N, scenario-retry.
- **Library:** `add_scenarios(job_id, [NewScenario(scenario, checks, lesson_id, evidence_spans)])`
  returns row ids for `NewItem(scenario_id=...)`; `scenarios(job_id)`, `get_scenario`,
  `edit_scenario` (keeps the original), `delete_scenario` (its questions too). Older files and
  tester spaces are migrated on open.
- **Checks:** `qgen.scenario_checks` (scenario checks, `run_question_checks`, `check_leaks`); the
  app needs labels for `scenario_*`, `uses_scenario` and `scenario_leak`.
- **Stored by library jobs:** `qgen.rag.run_library_job` stores the kept scenarios
  (`add_result_scenarios`) before their questions, so each question row carries its scenario's id.
- **Edits after the job:** `qgen.scenario_edits`: `recheck_scenario` (an edited scenario and its
  questions, or only the named questions), `regenerate_scenario` (the scenario, then its questions
  on the new text, stored with `Library.replace_scenario`) and `regenerate_scenario_item`.
  `qgen.regenerate.regenerate_item` and `recheck_item` hand scenario questions to it.

## App support

- **Composer:** "Question style" (Standalone questions · Scenario sets); the scenario fields
  (scenarios 1–10, questions per scenario 2–6, "Write new scenarios" · "Use the lesson's
  examples") show only for scenario sets. Types, options and forms are as for standalone sets; the
  total stays at 50 or fewer. Scenario sets take a whole lesson and a full-prompt model; topic
  scenario sets are not built (`qgen.rag.TopicRequest` has no scenario fields).
- **Set page:** a scenario card per scenario (status, title, text, "Drawn from the lesson" for
  lesson examples, which questions refer to it, its checks), its questions grouped under it with
  their own actions. Edit scenario (`PATCH /api/scenarios/{id}`) queues a `scenario-recheck` task; Regenerate
  scenario (`POST /api/scenarios/{id}/regenerations`) a `scenario-regenerate` task.
- **Exports:** as in the table above; Kahoot leaves scenario questions out and says why on both
  sheets. Standalone sets export exactly as before (the scenario columns and fields appear only in
  scenario sets).

## Tests

Offline, with fake clients:
- scenario schema round trip;
- planner fallback when the lesson has no example;
- the grounded, uses_scenario and scenario_leak checks on synthetic cases;
- whole-scenario repair;
- library storage and backward compatibility (old items without scenarios);
- every export format;
- the scenario API routes (backend tests) and the composer and set page (frontend tests).
