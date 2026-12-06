# Checker calibration: gemma3:4b against DeepSeek V4 Pro

`evaluation/calibrate_checker.py`: 560 scorecard items (of 1296 comparable), re-checked by `deepseek-v4-pro` with gemma's own verifier prompts (`verify-v3`), schema, temperature and parser, thinking off; where it disagreed with gemma, the call was asked once more with thinking on.

Reading the table: *false reject* is the share of gemma's fails the judge passes; *false accept* the share of gemma's passes the judge fails. Rates and kappa are weighted back to the scorecard pool (rejects were over-sampled); n is items compared. *Thinking sided with gemma* counts tie-breaks on disagreements. needs_lesson is a warning; "pass" means not flagged.

| check | lang | type | n | gemma fails | agreement | false reject | false accept | kappa | thinking sided with gemma |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| answerable | th | single | 276 | 79 | 86% | 82% | 4% | 0.18 | 6 of 74 |
| answerable | th | multi | 15 | 3 | 87% | 33% | 8% | 0.58 | 0 of 2 |
| answerable | th | true_false | 15 | 6 | 67% | 67% | 11% | 0.24 | 2 of 5 |
| answerable | en | single | 202 | 40 | 92% | 90% | 2% | 0.12 | 4 of 42 |
| answerable | en | multi | 15 | 1 | 100% | 0% | 0% | 1.00 | - |
| answerable | en | true_false | 14 | 2 | 79% | 100% | 8% | -0.11 | 0 of 3 |
| single_answer | th | single | 276 | 146 | 77% | 68% | 9% | 0.27 | 14 of 111 |
| single_answer | th | multi | 15 | 4 | 73% | 50% | 18% | 0.32 | 1 of 4 |
| single_answer | th | true_false | 15 | 0 | 93% | - | 7% | 0.00 | 0 of 1 |
| single_answer | en | single | 202 | 70 | 88% | 69% | 4% | 0.32 | 4 of 55 |
| single_answer | en | multi | 15 | 9 | 60% | 67% | 0% | 0.29 | 0 of 6 |
| single_answer | en | true_false | 14 | 1 | 86% | 100% | 8% | -0.08 | 0 of 2 |
| standalone | th | single | 109 | 0 | 98% | - | 2% | 0.00 | 1 of 2 |
| standalone | th | multi | 15 | 4 | 73% | 100% | 0% | 0.00 | 0 of 4 |
| standalone | th | true_false | 15 | 9 | 67% | 56% | 0% | 0.39 | 0 of 5 |
| standalone | en | single | 95 | 0 | 99% | - | 1% | 0.00 | 0 of 1 |
| standalone | en | multi | 15 | 0 | 93% | - | 7% | 0.00 | 1 of 1 |
| standalone | en | true_false | 14 | 0 | 100% | - | 0% | - | - |
| needs_lesson | th | single | 109 | 69 | 67% | 23% | 55% | 0.23 | 4 of 40 |
| needs_lesson | th | multi | 15 | 5 | 87% | 20% | 10% | 0.70 | 0 of 2 |
| needs_lesson | th | true_false | 15 | 4 | 60% | 50% | 36% | 0.12 | 3 of 6 |
| needs_lesson | en | single | 95 | 72 | 76% | 15% | 57% | 0.28 | 9 of 23 |
| needs_lesson | en | multi | 15 | 4 | 73% | 25% | 27% | 0.41 | 0 of 4 |
| needs_lesson | en | true_false | 14 | 6 | 43% | 17% | 88% | -0.04 | 0 of 8 |

Items of the v2 runs passing answerable, single_answer and standalone, by gemma and by the judge (the thinking verdict where a tie-break was asked; weighted):

| lang | type | n | gemma | judge |
|---|---|---:|---:|---:|
| th | single | 104 | 75% | 90% |
| th | multi | 15 | 47% | 60% |
| th | true_false | 15 | 20% | 47% |
| en | single | 91 | 88% | 91% |
| en | multi | 15 | 40% | 67% |
| en | true_false | 14 | 86% | 93% |

## Worst cells: examples

**single_answer / en / multi** (agreement 60%)

| stem | key | gemma | judge (plain) | thinking |
|---|---|---|---|---|
| According to the lesson, which of the following are sources of the wo… | Ancient Greek philosophy, Gre… | fail: A checker judged the wrong option(s) D "Dalton's experimental data" right as well; its re… | pass: No wrong option was judged right | pass |
| What does the excerpt mean by saying Dalton applied the word atom to … | Dalton used the term to refer… | fail: A checker judged the wrong option(s) B "Dalton used the term to mean uncuttable" right as… | pass: No wrong option was judged right | pass |
| Which of the following are listed as causes of earthquakes? (Select a… | fracking, volcanic activity | fail: A checker judged the wrong option(s) A "glaciers" right as well; its reasoning: "A: right… | pass: No wrong option was judged right | pass |

**answerable / th / true_false** (agreement 67%)

| stem | key | gemma | judge (plain) | thinking |
|---|---|---|---|---|
| แม่น้ำเจ้าพระยาเป็นเส้นทางการขนส่งสินค้าทางเรือเพราะเป็นเส้นทางจราจรห… | ผิด | fail: A checker reading the excerpt judged the statement true, but the key is "ผิด"; its reason… | pass: The verifier judged the statement false, as the key "ผิด" says; its reasoning: "The excer… | fail |
| เบสที่พบในดีเอ็นเอประกอบด้วยอะดีนีน (A), ไซโตซีน (C), กวานีน (G) และย… | ผิด | fail: A checker reading the excerpt judged the statement true, but the key is "ผิด"; its reason… | pass: The verifier judged the statement false, as the key "ผิด" says; its reasoning: "The excer… | pass |
| เบสที่มีวงแหวนห้าเหลี่ยมสองชนิดคืออะดีนีนและกวานีน ซึ่งจัดเป็นกลุ่มเพ… | ผิด | fail: A checker reading the excerpt judged the statement true, but the key is "ผิด"; its reason… | pass: The verifier judged the statement false, as the key "ผิด" says; its reasoning: "The excer… | fail |

**standalone / th / true_false** (agreement 67%)

| stem | key | gemma | judge (plain) | thinking |
|---|---|---|---|---|
| ทุกลักษณะของสิ่งมีชีวิตที่แสดงออก (ฟีโนไทป์) ถ่ายทอดไปยังลูกหลานได้ | ผิด | fail: Without the lesson, a checker found that the statement only makes sense with the lesson's… | pass: The statement stands alone and asks about what the lesson teaches | pass |
| ถ้าต้องการให้แกลแวนอมิเตอร์หมุนได้คล่องขึ้นควรใช้แกนหมุนที่ทำจากวัสดุ… | ผิด | fail: Without the lesson, a checker found that the statement only makes sense with the lesson's… | pass: The statement stands alone and asks about what the lesson teaches | pass |
| เมื่อแรงเคลื่อนไฟฟ้าต้านกลับมาก กระแสไฟฟ้าในขดลวดจะมีค่าน้อย | ผิด | fail: Without the lesson, a checker found that the statement only makes sense with the lesson's… | pass: The statement stands alone and asks about what the lesson teaches | pass |

**needs_lesson / en / true_false** (agreement 43%)

| stem | key | gemma | judge (plain) | thinking |
|---|---|---|---|---|
| If an atom were Thomson's plum pudding model with a diffuse positive … | False | pass: Without the lesson the checker judged the statement true (high confidence) | fail: Answerable without the lesson: the checker judged the statement false, the key, with high… | fail |
| Thomson believed that the positive charge of the atom was concentrate… | False | pass: Without the lesson the checker judged the statement true (high confidence) | fail: Answerable without the lesson: the checker judged the statement false, the key, with high… | fail |
| Most of an earthquake's total energy is radiated as seismic waves. | False | pass: Without the lesson the checker judged the statement true (high confidence) | fail: Answerable without the lesson: the checker judged the statement false, the key, with high… | fail |

## Cost and calls

- plain: 823 calls answered (0 not finished, 23 unusable replies), $0.560
- thinking: 303 calls answered (0 not finished, 0 unusable replies, 3 fell back to a plain reply), $0.991
- ledger batch `calibration`: $1.552 in all

## Sample

| lang | type | run | gemma | pool | sampled |
|---|---|---|---|---:|---:|
| th | single | v1 | passed | 357 | 60 |
| th | single | v1 | rejected | 122 | 119 |
| th | single | v2 | passed | 91 | 60 |
| th | single | v2 | rejected | 29 | 29 |
| th | single | v2-features | passed | 16 | 16 |
| th | single | v2-features | rejected | 4 | 4 |
| th | multi | v2-features | passed | 7 | 7 |
| th | multi | v2-features | rejected | 8 | 8 |
| th | true_false | v2-features | passed | 3 | 3 |
| th | true_false | v2-features | rejected | 12 | 12 |
| en | single | v1 | passed | 422 | 60 |
| en | single | v1 | rejected | 58 | 58 |
| en | single | v2 | passed | 103 | 60 |
| en | single | v2 | rejected | 17 | 17 |
| en | single | v2-features | passed | 18 | 18 |
| en | multi | v2-features | passed | 6 | 6 |
| en | multi | v2-features | rejected | 9 | 9 |
| en | true_false | v2-features | passed | 12 | 12 |
| en | true_false | v2-features | rejected | 2 | 2 |

## Recommendations

The judge is not ground truth: it is a stronger model reading the same prompt. Where the
two disagree, the thinking tie-break mostly sides with the judge, which makes the judge
the more credible of the two. Cells of 15 items move 7 points per item.

1. **answerable and single_answer on single-answer items: stop rejecting on gemma's fail alone.**
   The judge passes 82% (th) and 90% (en) of gemma's answerable rejects. For single_answer
   it passes 68% (th) and 69% (en). The thinking tie-break sided with gemma in only 6 of 74
   and 4 of 42 cases on answerable, and 14 of 111 and 4 of 55 on single_answer. gemma's
   passes, on the other hand, hold up: false accept is 4% / 2% for answerable and 9% / 4%
   for single_answer. Suggested: keep gemma as the first pass, and send only its fails to
   a stronger checker for a second opinion before rejecting or repairing. A plain V4 Pro
   call cost about $0.0007 here (823 calls, $0.56), so a second opinion on the fails costs
   well under a cent per item. This goes for both languages; for Thai the gain is larger.
   On the v2 runs, Thai single-answer items passing all reject checks would rise from 75%
   to 90%.
2. **Thai true/false and Thai multi standalone: make it a warning, or give it the same second
   opinion.** On Thai true/false, the judge passes 5 of gemma's 9 standalone rejects, and
   thinking sided with gemma in 0 of 5. The other 4 the judge also rejects (for example
   ridership figures for a pier, an incidental detail). On Thai multi, the judge passes 4
   of 4, and thinking sided with gemma in 0 of 4. On single-answer items and English, gemma
   rejected nothing on standalone (0 of 109 th, 0 of 95 en), and the judge would reject 1–2%.
   Keep standalone a reject there. With the judge's verdicts, Thai true/false items passing
   every reject check would go from 20% to 47% (v2-features, n=15).
3. **answerable on Thai true/false: second opinion, not a prompt change.** The judge passes
   4 of gemma's 6 rejects (the DNA bases "A, C, G and U" statement is one of them). Thinking
   is split here, siding with gemma in 2 of 5 disagreements, so a single stronger call is
   not decisive on this cell. Re-check it once the sample is larger.
4. **Multi single_answer (en): gemma over-marks distractors.** The judge passes 6 of 9 of
   gemma's rejects, and thinking sided with gemma in 0 of 6. The same second opinion applies.
5. **needs_lesson: keep it a warning and do not read it as calibrated.** Kappa is 0.23 (th)
   and 0.28 (en) on single answer. The judge flags 55–57% of the items gemma lets through:
   a stronger model knows more without the lesson, so this warning measures the checker's
   own knowledge. On English true/false, gemma confidently judged false statements true
   (agreement 43%, thinking sided with gemma in 0 of 8).
6. **Prompt fix or stronger checker for Thai:** the judge's passes come from the very same
   prompts and parser, and gemma's passes rarely need overturning. The weak spot is gemma
   on its own fails, not the wording. A stronger checker on fails is worth more than a
   prompt edit. One parser detail if DeepSeek is used for this: 23 of 823 plain with-lesson
   replies left `best_option` blank when no option was right. The current parser counts them
   as unusable (here they were excluded from the comparison); they should count as a fail.

This report changes no check, prompt or default; evaluation/reports/checker_comparison.md evaluates the follow-up.
