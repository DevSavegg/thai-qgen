# Rubric review: how to judge the generated questions

The automatic checks catch format problems and some wrong answers, but only a person can say
whether a question is good enough for a real exam. This review gives the scorecard its headline
number, **the share of questions usable unedited**, and tells us how far to trust the automatic
checker.

## What you get

`evaluation/reports/review/review.html` (made by `evaluation/review_sheet.py`): about 60 questions that passed
every automatic check, drawn evenly from the setups being compared (for example the base model and
the fine-tuned model) and from Thai and English lessons. The page **hides which model wrote each
question and shuffles them**, so you can't favour one. Open it in a browser; your answers are saved
in that browser as you go, so you can stop and come back.

Budget about **one minute per question, one hour in total**. If a question takes more than two
minutes, give your best judgement, write a note, and move on.

## For each question, answer six things in order

Read the **context** first (the lesson passage the question was written from, with the cited
sentence highlighted), then the question and the four options. The marked answer is the one the
model says is correct.

1. **Key correct?** Is the marked answer right, according to the context?
   - Yes / No. If the context doesn't settle it, judge with what you know and say so in the note.
2. **Only one correct answer?** Could a well-prepared student defend any other option as correct?
   - Yes (only the key is right) / No (another option is also right, or arguably right).
3. **Evidence supports the key?** Does the highlighted sentence state the answer or directly lead to it?
   - Yes / No. "No" when the sentence is only about the same topic.
4. **Question clear?**
   - 3: clear and natural Thai or English.
   - 2: understandable but awkward: grammar, odd word order, stray hyphens inside Thai words
     (for example คลอ-โรฟิลล์), or mixed languages.
   - 1: confusing or ambiguous: you aren't sure what is being asked.
5. **Plausible wrong options:** how many of the three wrong options might a student who didn't
   study pick? 0–3.
   - An option is implausible when nobody would choose it. For example, for "which generation do
     genes pass to?" the options "the elder-sibling generation" or "the grandparents' generation"
     are implausible; "the parents' generation" is plausible.
   - Also count an option as implausible when it stands out because it is much longer, much more
     detailed, or written in a different style from the others.
6. **Usable as is?**
   - **Yes:** you would put it in an exam unchanged.
   - **Minor edit:** you would fix wording or one option in under a minute.
   - **No:** wrong key, two right answers, or it needs rewriting.

**Rule:** if 1 or 2 is "No", then 6 must be "No". The page enforces this.

A short note is welcome whenever your answer isn't obvious, especially for any "No".

## Keeping it consistent

- Do the first 5 questions slowly and read this page again afterwards; the first few set your scale.
- The last 5 questions on the page repeat 5 earlier ones (you won't be told which). We use them to
  check how consistent the scores are, so don't look back for them.
- Don't search for which model wrote a question, and don't compare questions with each other.
  Judge each one on its own.

## When you finish

Click **Download scores**; the browser saves the file (normally in your Downloads folder). Then
`evaluation/review_sheet.py --score <file>` unblinds the scores and writes `evaluation/reports/rubric_results.md`.
Per setup and language it reports:

- usable unedited (headline), usable with a minor edit, key correct, only one correct answer,
  evidence supports the key, mean clarity, and mean plausible wrong options;
- how often the automatic checker agreed with you on "key correct" and "only one correct answer",
  which tells us how much the automatic pass rate can be trusted;
- your consistency on the repeated questions.
