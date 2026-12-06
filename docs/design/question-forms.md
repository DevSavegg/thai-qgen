# Question forms (5W1H): spec

Generated sets ask almost only "What …?" questions. Thai lessons do a little better, but "why"
questions are rare in both languages. This spec adds a **question form** to every planned
question, so a set mixes What, Which, Why, How, When, Where, Who, How much and What-if, as far as
the lesson supports each one.

## Measured problem

Stems were classified by their question word with the same rules as the `form` check below.
The script is `evaluation/form_mix.py`.

| Source | Lang | n | What | Which | Why | How | Other forms |
|---|---|---|---|---|---|---|---|
| Sets made in the app | en | 30 | 83% | 13% | 0% | 0% | 3% |
| Scorecard, fine-tuned (sft) | en | 120 | 86% | 8% | 0% | 1% | 5% |
| Scorecard, fine-tuned (sft) | th | 119 | 35% | 30% | 4% | 17% | 14% |
| Scorecard, app (Typhoon full prompt) | en | 120 | 63% | 13% | 7% | 11% | 6% |
| Scorecard, app (Typhoon full prompt) | th | 120 | 36% | 29% | 6% | 19% | 10% |
| Training set (train.jsonl) | en | 2,559 | 80% | 7% | 0% | 1% | 12% |
| Training set (train.jsonl) | th | 605 | 34% | 27% | 8% | 17% | 14% |

**Cause:** nothing in the plan or the prompt asks for a form, so models fall back on "What is …?".
The fine-tune makes this worse. Its English data is SciQ, which is 80% "What" and has no "Why"
questions at all, and the fine-tuned model copies that habit (86% "What").

## Forms

| Form | Asks about | English stem | Thai stem | Needs in the excerpt |
|---|---|---|---|---|
| `what` | a definition, name or concept | What is …? | … คืออะไร / หมายถึงอะไร | always available |
| `which` | a choice, a classification, the best example | Which … best …? | ข้อใด … / … ใดต่อไปนี้ | always available |
| `why` | a cause, reason or purpose | Why does …? | … เพราะเหตุใด / ทำไม … | a cause or purpose cue |
| `how` | a process, method or mechanism | How does …? | … อย่างไร | a process or method cue |
| `when` | a condition or a time | When should …? Under what condition …? | … เมื่อใด / ในกรณีใด … | a condition or time cue |
| `where` | a place, part or stage | Where in … does …? | … ที่ใด / ส่วนใด … | a place, part or stage cue |
| `who` | a person, role or group | Who is responsible for …? | ใคร … / ผู้ใด … | a person or role cue |
| `how_much` | a quantity or value | How many …? How much …? | … เท่าใด / กี่ … | a number or measure |
| `what_if` | a consequence or prediction | What happens if …? | ถ้า … จะเกิดอะไรขึ้น | a cause-and-effect cue |

**Bloom's levels:** each level allows some forms. The deep forms (why, how, what_if) go to the
understand, apply and analyze slots.

| Bloom's | Allowed forms |
|---|---|
| remember | what, which, who, when, where, how_much |
| understand | why, how, which, what |
| apply | what_if, how, which, when |
| analyze | why, which, what_if, how |

**Types:** forms apply to single-answer questions. Multi-select questions are always "which", and
true/false statements have no form, so both record `form: null` and skip the check.

## Planner

1. **Cue detection** (code, one function per language, conservative) gives each chunk the forms
   it supports. Example cues:
   - **why:** because, therefore, so that, in order to, due to, leads to; เพราะ, เนื่องจาก, ทำให้,
     จึง, เพื่อ, สาเหตุ.
   - **how:** step, process, method, by …ing, first … then; ขั้นตอน, วิธี, กระบวนการ, โดยการ, หลักการ.
   - **when:** if, when, before, after, during, unless, years; ถ้า, หาก, เมื่อ, กรณี, ก่อน, หลัง,
     พ.ศ., ค.ศ.
   - **where:** located, region, layer, part of, component; บริเวณ, พื้นที่, ชั้น, ส่วน, ตำแหน่ง.
   - **who:** developed by, proposed by, a role noun (user, developer, scientist); ผู้, นัก, บุคคล.
   - **how_much:** a digit, a Thai numeral, a percent, a unit.
   - **what_if:** a cause-and-effect cue (why cues plus results in, affects; ส่งผล, ผลกระทบ).
   - **what and which:** always available.
2. **Allocation:** for each slot, the candidate forms are those the chunk supports that its
   Bloom's level and type allow. If there are none, fall back to what or which.
   - Pick the candidate furthest below its target share, with ties broken in a fixed order. The
     result is deterministic and testable, like balanced key positions.
   - **Target shares** when every form is available: what 20%, which 15%, why 15%, how 15%,
     when 8%, what_if 8%, how_much 7%, where 6%, who 6%.
   - **Cap:** what plus which stay at or below 45% of a set whenever other forms are available.
3. **Storage:** `Slot` gains `form: QuestionForm | None`, and the trace records the form and the
   cue that allowed it.

## Prompt

- Each requested question gets its form and a one-line instruction in the lesson's language. For
  example, "form: why. Ask for a cause, reason or purpose that the excerpt states. Thai: end the
  stem with … เพราะเหตุใด".
- With a question language other than the lesson's (`JobRequest.question_lang`), the
  instruction names the question language's words, not the lesson's: an English set from a Thai
  lesson asks "Why", a Thai set from an English lesson "เพราะเหตุใด". The classifier reads the
  stem's own script, so the form check needs no change.
- Items echo `form` in the JSON, first in generation order.
- The rule against asking about details of worked examples still applies to every form.
- Bump PROMPT_VERSION.

## Check `form` (code, no model call)

- Classify the stem with the shared rules in `backend/qgen/forms.py`. The planner's cue detection, this
  check and the scorecard metric all use this one module.
- **Mismatch on a first attempt:** a reject, with feedback such as "Ask it as a Why question …".
- **Mismatch on the last attempt:** a warning only. The item is kept, because a good question is
  never dropped for its form alone.
- **Skipped** for multi and true/false, and when `form` is null.

## Training data (DeepSeek batch 1, fine-tune v2)

- **DeepSeek requests** carry forms from the same planner. The batch should reach the target mix,
  and the data card reports the mix.
- **SciQ and the self-generated rows:** label every item's form with the classifier, so each
  prompt asks for the form its completion actually has.
- **Down-sample SciQ "What" rows** so that "What" is at most 40% of the English v2 mix. The deep
  forms come mainly from DeepSeek.
- **Result:** the v2 fine-tune learns to follow the requested form instead of copying SciQ's
  habit.

## Metrics (scorecard)

- Form mix per setup and language, and the "What" share.
- Form-follow rate: the produced form equals the requested form.
- Pass rate per form, to show whether why and how questions are harder to get right.
- **Goal for v2, in both languages:**
  - "What" share at or below 35%;
  - why, how and what_if together at or above 30% when the lessons support them;
  - the overall pass rate no lower than v1.

## App

- **Question cards:** a small form tag next to Bloom's and difficulty ("Why · understand · medium").
- **Composer:** an optional "Question forms" choice in the advanced options, Mixed by default.
- **Exports:** `form` in CSV and JSON.
- **Scenario sets** ([scenario-sets.md](scenario-sets.md)) use the same forms; why, how and
  what_if fit them best.

## Tests

Offline:
- the classifier on English and Thai stems for every form, including Thai question words at the
  end of the sentence;
- cue detection per language;
- allocation (target shares, the cap, the fallback, determinism);
- the check's attempt-dependent severity;
- labelling the training rows;
- backward compatibility: items without `form` load and export as before.
