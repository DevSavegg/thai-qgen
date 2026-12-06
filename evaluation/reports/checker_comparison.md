# Checker comparison: local models against DeepSeek V4 Pro

`evaluation/compare_checkers.py`: 300 items of the calibration's 560-item sample (260 gemma-passed items dropped, every gemma reject kept), each local model asked with the app's verifier prompts, schema, temperature 0, seed, token cap, parser and num_ctx 4096 through Ollama. Labels: DeepSeek V4 Pro's plain verdicts from the calibration (unusable judge replies left out). Rates are weighted back to the scorecard pool. *False reject*: of the checker's fails, the share the judge passes; *false accept*: of its passes, the share the judge fails. *Item* folds answerable, single_answer and standalone into one pass/fail. *both reject*: fail only when gemma and X both fail (the second model is asked only on the first one's fails; the verdicts are the same whichever goes first). *either rejects*: fail when either fails.

## Headline: Thai

| checker | answerable FR / FA / κ | single_answer FR / FA / κ | standalone FR / FA / κ | item FR / FA | item pass (judge) |
|---|---|---|---|---|---|
| gemma-stored | 80% / 18% / 0.02 | 67% / 25% / 0.07 | 69% / 1% / 0.42 | 64% / 25% | 74% (72%) |
| gemma-rerun | 79% / 18% / 0.03 | 62% / 24% / 0.13 | 64% / 1% / 0.48 | 60% / 24% | 74% (72%) |
| qwen3 | 4% / 1% / 0.94 | 2% / 9% / 0.79 | 80% / 2% / 0.18 | 4% / 10% | 79% (72%) |
| typhoon | 17% / 1% / 0.86 | 7% / 6% / 0.85 | 33% / 1% / 0.72 | 7% / 6% | 75% (72%) |
| gemma + qwen3 (both reject) | 19% / 16% / 0.16 | 8% / 24% / 0.19 | 67% / 2% / 0.23 | 12% / 25% | 95% (72%) |
| gemma + qwen3 (either rejects) | 39% / 0% / 0.68 | 41% / 5% / 0.57 | 73% / 1% / 0.37 | 40% / 5% | 58% (72%) |
| gemma + typhoon (both reject) | 33% / 16% / 0.16 | 21% / 24% / 0.22 | 33% / 1% / 0.72 | 22% / 24% | 92% (72%) |
| gemma + typhoon (either rejects) | 43% / 0% / 0.63 | 39% / 2% / 0.61 | 69% / 1% / 0.42 | 39% / 2% | 56% (72%) |

## Headline: English

| checker | answerable FR / FA / κ | single_answer FR / FA / κ | standalone FR / FA / κ | item FR / FA | item pass (judge) |
|---|---|---|---|---|---|
| gemma-stored | 88% / 3% / 0.12 | 69% / 3% / 0.35 | - / 1% / 0.00 | 68% / 3% | 87% (93%) |
| gemma-rerun | 96% / 3% / 0.02 | 81% / 4% / 0.20 | 100% / 1% / -0.01 | 81% / 4% | 80% (93%) |
| qwen3 | 33% / 2% / 0.40 | 0% / 4% / 0.56 | 100% / 1% / -0.01 | 44% / 4% | 95% (93%) |
| typhoon | 40% / 2% / 0.39 | 0% / 4% / 0.61 | 100% / 1% / -0.01 | 39% / 4% | 95% (93%) |
| gemma + qwen3 (both reject) | 29% / 2% / 0.36 | 0% / 5% / 0.41 | - / 1% / 0.00 | 0% / 5% | 98% (93%) |
| gemma + qwen3 (either rejects) | 87% / 2% / 0.15 | 64% / 2% / 0.42 | 100% / 1% / -0.01 | 68% / 2% | 84% (93%) |
| gemma + typhoon (both reject) | 38% / 2% / 0.35 | 0% / 5% / 0.47 | - / 1% / 0.00 | 0% / 5% | 98% (93%) |
| gemma + typhoon (either rejects) | 87% / 2% / 0.15 | 64% / 2% / 0.42 | 100% / 1% / -0.01 | 68% / 2% | 84% (93%) |

## Cost

| checker | VRAM | load s | s / with-lesson call | s / closed-book call | unusable replies | calls |
|---|---:|---:|---:|---:|---:|---:|
| gemma-rerun (`gemma3:4b`) | 2.7 GB | 0.4 | 1.81 | 2.24 | 0% | 413 |
| qwen3 (`qwen3:4b-instruct-2507-q4_K_M`) | 3.0 GB | 11.9 | 2.26 | 2.38 | 0% | 394 |
| typhoon (`hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M`) | 3.0 GB | 7.7 | 2.06 | 1.56 | 0% | 800 |

- gemma + qwen3, both reject: the second model is asked on 16% of calls with gemma first, 11% with qwen3 first.
- gemma + typhoon, both reject: the second model is asked on 16% of calls with gemma first, 12% with typhoon first.

## Determinism

gemma3:4b rerun against its stored scorecard verdicts, verdicts that flipped: answerable 18 of 287; single_answer 15 of 287; standalone 3 of 107; needs_lesson 2 of 107.

Runtime: gemma-rerun 13.4 min; qwen3 15.1 min; typhoon 25.4 min.

## Every cell (each checker alone)

| checker | check | lang | type | n | fails | agreement | κ | FR | FA | pass | judge pass |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma-stored | answerable | th | single | 163 | 79 | 73% | -0.01 | 82% | 18% | 87% | 82% |
| gemma-stored | answerable | th | multi | 9 | 3 | 93% | 0.76 | 33% | 0% | 80% | 87% |
| gemma-stored | answerable | th | true_false | 13 | 6 | 67% | 0.24 | 67% | 11% | 60% | 80% |
| gemma-stored | answerable | en | single | 88 | 40 | 92% | 0.10 | 90% | 3% | 93% | 97% |
| gemma-stored | answerable | en | multi | 10 | 1 | 100% | 1.00 | 0% | 0% | 93% | 93% |
| gemma-stored | answerable | en | true_false | 4 | 2 | 86% | 0.00 | 100% | 0% | 86% | 100% |
| gemma-stored | single_answer | th | single | 163 | 146 | 63% | 0.05 | 68% | 27% | 75% | 72% |
| gemma-stored | single_answer | th | multi | 9 | 4 | 80% | 0.44 | 50% | 9% | 73% | 80% |
| gemma-stored | single_answer | th | true_false | 13 | 0 | 93% | 0.00 | - | 7% | 100% | 93% |
| gemma-stored | single_answer | en | single | 88 | 70 | 89% | 0.34 | 69% | 4% | 88% | 93% |
| gemma-stored | single_answer | en | multi | 10 | 9 | 60% | 0.29 | 67% | 0% | 40% | 80% |
| gemma-stored | single_answer | en | true_false | 4 | 1 | 93% | 0.00 | 100% | 0% | 93% | 100% |
| gemma-stored | standalone | th | single | 43 | 0 | 99% | 0.00 | - | 1% | 100% | 99% |
| gemma-stored | standalone | th | multi | 9 | 4 | 73% | 0.00 | 100% | 0% | 73% | 100% |
| gemma-stored | standalone | th | true_false | 13 | 9 | 67% | 0.39 | 56% | 0% | 40% | 73% |
| gemma-stored | standalone | en | single | 28 | 0 | 100% | - | - | 0% | 100% | 100% |
| gemma-stored | standalone | en | multi | 10 | 0 | 93% | 0.00 | - | 7% | 100% | 93% |
| gemma-stored | standalone | en | true_false | 4 | 0 | 100% | - | - | 0% | 100% | 100% |
| gemma-stored | needs_lesson | th | single | 43 | 17 | 71% | 0.14 | 13% | 75% | 26% | 16% |
| gemma-stored | needs_lesson | th | multi | 9 | 3 | 87% | 0.58 | 33% | 8% | 80% | 80% |
| gemma-stored | needs_lesson | th | true_false | 13 | 2 | 67% | 0.31 | 25% | 36% | 73% | 53% |
| gemma-stored | needs_lesson | en | single | 28 | 17 | 55% | -0.05 | 35% | 70% | 29% | 34% |
| gemma-stored | needs_lesson | en | multi | 10 | 3 | 53% | 0.10 | 33% | 50% | 80% | 47% |
| gemma-stored | needs_lesson | en | true_false | 4 | 2 | 86% | -0.00 | 0% | 100% | 14% | 0% |
| gemma-rerun | answerable | th | single | 163 | 79 | 73% | -0.00 | 82% | 18% | 87% | 82% |
| gemma-rerun | answerable | th | multi | 9 | 2 | 100% | 1.00 | 0% | 0% | 87% | 87% |
| gemma-rerun | answerable | th | true_false | 13 | 6 | 67% | 0.24 | 67% | 11% | 60% | 80% |
| gemma-rerun | answerable | en | single | 88 | 39 | 83% | 0.00 | 97% | 3% | 85% | 97% |
| gemma-rerun | answerable | en | multi | 10 | 1 | 100% | 1.00 | 0% | 0% | 93% | 93% |
| gemma-rerun | answerable | en | true_false | 4 | 2 | 86% | 0.00 | 100% | 0% | 86% | 100% |
| gemma-rerun | single_answer | th | single | 163 | 138 | 66% | 0.12 | 63% | 25% | 75% | 72% |
| gemma-rerun | single_answer | th | multi | 9 | 4 | 80% | 0.44 | 50% | 9% | 73% | 80% |
| gemma-rerun | single_answer | th | true_false | 13 | 0 | 93% | 0.00 | - | 7% | 100% | 93% |
| gemma-rerun | single_answer | en | single | 88 | 67 | 81% | 0.18 | 82% | 4% | 80% | 93% |
| gemma-rerun | single_answer | en | multi | 10 | 9 | 60% | 0.29 | 67% | 0% | 40% | 80% |
| gemma-rerun | single_answer | en | true_false | 4 | 1 | 93% | 0.00 | 100% | 0% | 93% | 100% |
| gemma-rerun | standalone | th | single | 43 | 0 | 99% | 0.00 | - | 1% | 100% | 99% |
| gemma-rerun | standalone | th | multi | 9 | 2 | 87% | 0.00 | 100% | 0% | 87% | 100% |
| gemma-rerun | standalone | th | true_false | 13 | 9 | 67% | 0.39 | 56% | 0% | 40% | 73% |
| gemma-rerun | standalone | en | single | 28 | 0 | 100% | - | - | 0% | 100% | 100% |
| gemma-rerun | standalone | en | multi | 10 | 1 | 87% | -0.07 | 100% | 7% | 93% | 93% |
| gemma-rerun | standalone | en | true_false | 4 | 0 | 100% | - | - | 0% | 100% | 100% |
| gemma-rerun | needs_lesson | th | single | 43 | 18 | 72% | 0.15 | 12% | 75% | 25% | 16% |
| gemma-rerun | needs_lesson | th | multi | 9 | 3 | 87% | 0.58 | 33% | 8% | 80% | 80% |
| gemma-rerun | needs_lesson | th | true_false | 13 | 2 | 67% | 0.31 | 25% | 36% | 73% | 53% |
| gemma-rerun | needs_lesson | en | single | 28 | 18 | 54% | -0.07 | 36% | 72% | 28% | 34% |
| gemma-rerun | needs_lesson | en | multi | 10 | 3 | 53% | 0.10 | 33% | 50% | 80% | 47% |
| gemma-rerun | needs_lesson | en | true_false | 4 | 2 | 86% | -0.00 | 0% | 100% | 14% | 0% |
| qwen3 | answerable | th | single | 163 | 20 | 98% | 0.94 | 4% | 1% | 82% | 82% |
| qwen3 | answerable | th | multi | 9 | 2 | 100% | 1.00 | 0% | 0% | 87% | 87% |
| qwen3 | answerable | th | true_false | 13 | 4 | 93% | 0.81 | 25% | 0% | 73% | 80% |
| qwen3 | answerable | en | single | 88 | 8 | 97% | 0.36 | 38% | 2% | 99% | 97% |
| qwen3 | answerable | en | multi | 10 | 1 | 100% | 1.00 | 0% | 0% | 93% | 93% |
| qwen3 | answerable | en | true_false | 4 | 0 | 100% | - | - | 0% | 100% | 100% |
| qwen3 | single_answer | th | single | 163 | 28 | 92% | 0.79 | 2% | 9% | 79% | 72% |
| qwen3 | single_answer | th | multi | 9 | 1 | 87% | 0.44 | 0% | 14% | 93% | 80% |
| qwen3 | single_answer | th | true_false | 13 | 2 | 93% | 0.63 | 50% | 0% | 87% | 93% |
| qwen3 | single_answer | en | single | 88 | 10 | 96% | 0.52 | 0% | 4% | 98% | 93% |
| qwen3 | single_answer | en | multi | 10 | 3 | 100% | 1.00 | 0% | 0% | 80% | 80% |
| qwen3 | single_answer | en | true_false | 4 | 0 | 100% | - | - | 0% | 100% | 100% |
| qwen3 | standalone | th | single | 43 | 1 | 99% | -0.01 | 100% | 1% | 99% | 99% |
| qwen3 | standalone | th | multi | 9 | 0 | 100% | - | - | 0% | 100% | 100% |
| qwen3 | standalone | th | true_false | 13 | 4 | 60% | -0.02 | 75% | 27% | 73% | 73% |
| qwen3 | standalone | en | single | 28 | 2 | 90% | 0.00 | 100% | 0% | 90% | 100% |
| qwen3 | standalone | en | multi | 10 | 0 | 93% | 0.00 | - | 7% | 100% | 93% |
| qwen3 | standalone | en | true_false | 4 | 0 | 100% | - | - | 0% | 100% | 100% |
| qwen3 | needs_lesson | th | single | 43 | 29 | 77% | 0.16 | 13% | 71% | 17% | 16% |
| qwen3 | needs_lesson | th | multi | 9 | 2 | 80% | 0.29 | 50% | 15% | 87% | 80% |
| qwen3 | needs_lesson | th | true_false | 13 | 5 | 73% | 0.46 | 29% | 25% | 53% | 53% |
| qwen3 | needs_lesson | en | single | 28 | 20 | 84% | 0.60 | 19% | 0% | 18% | 34% |
| qwen3 | needs_lesson | en | multi | 10 | 3 | 40% | -0.15 | 67% | 58% | 80% | 47% |
| qwen3 | needs_lesson | en | true_false | 4 | 3 | 93% | 0.00 | 0% | 100% | 7% | 0% |
| typhoon | answerable | th | single | 163 | 25 | 96% | 0.86 | 16% | 1% | 80% | 82% |
| typhoon | answerable | th | multi | 9 | 3 | 93% | 0.76 | 33% | 0% | 80% | 87% |
| typhoon | answerable | th | true_false | 13 | 5 | 87% | 0.67 | 40% | 0% | 67% | 80% |
| typhoon | answerable | en | single | 88 | 9 | 97% | 0.35 | 44% | 2% | 99% | 97% |
| typhoon | answerable | en | multi | 10 | 1 | 100% | 1.00 | 0% | 0% | 93% | 93% |
| typhoon | answerable | en | true_false | 4 | 0 | 100% | - | - | 0% | 100% | 100% |
| typhoon | single_answer | th | single | 163 | 40 | 94% | 0.86 | 5% | 6% | 75% | 72% |
| typhoon | single_answer | th | multi | 9 | 3 | 87% | 0.58 | 33% | 8% | 80% | 80% |
| typhoon | single_answer | th | true_false | 13 | 3 | 87% | 0.44 | 67% | 0% | 80% | 93% |
| typhoon | single_answer | en | single | 88 | 12 | 96% | 0.57 | 0% | 4% | 97% | 93% |
| typhoon | single_answer | en | multi | 10 | 3 | 100% | 1.00 | 0% | 0% | 80% | 80% |
| typhoon | single_answer | en | true_false | 4 | 0 | 100% | - | - | 0% | 100% | 100% |
| typhoon | standalone | th | single | 43 | 0 | 99% | 0.00 | - | 1% | 100% | 99% |
| typhoon | standalone | th | multi | 9 | 0 | 100% | - | - | 0% | 100% | 100% |
| typhoon | standalone | th | true_false | 13 | 6 | 87% | 0.71 | 33% | 0% | 60% | 73% |
| typhoon | standalone | en | single | 28 | 1 | 91% | 0.00 | 100% | 0% | 91% | 100% |
| typhoon | standalone | en | multi | 10 | 0 | 93% | 0.00 | - | 7% | 100% | 93% |
| typhoon | standalone | en | true_false | 4 | 0 | 100% | - | - | 0% | 100% | 100% |
| typhoon | needs_lesson | th | single | 43 | 26 | 70% | 0.13 | 13% | 76% | 27% | 16% |
| typhoon | needs_lesson | th | multi | 9 | 1 | 87% | 0.44 | 0% | 14% | 93% | 80% |
| typhoon | needs_lesson | th | true_false | 13 | 3 | 73% | 0.45 | 20% | 30% | 67% | 53% |
| typhoon | needs_lesson | en | single | 28 | 20 | 65% | 0.13 | 31% | 52% | 18% | 34% |
| typhoon | needs_lesson | en | multi | 10 | 2 | 47% | -0.02 | 50% | 54% | 87% | 47% |
| typhoon | needs_lesson | en | true_false | 4 | 2 | 86% | -0.00 | 0% | 100% | 14% | 0% |

Dropped from the sample (all gemma-passed): en/multi/v2-features 5, en/single/v1 52, en/single/v2 52, en/single/v2-features 15, en/true_false/v2-features 10, th/multi/v2-features 6, th/single/v1 52, th/single/v2 52, th/single/v2-features 14, th/true_false/v2-features 2.

## Recommendation

**Replace gemma3:4b with Typhoon 2.5 (`hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M`) as the
checker for both calls. Don't use a second-opinion pair.** The judge is not ground truth: it is a
stronger model reading the same prompt (see evaluation/reports/checker_calibration.md).

**Full sample check.** The subset keeps only 42 gemma-passed items, and a handful of them carry
weights of 45–53, so its false-accept rates are noisy (gemma's Thai FA there is 18–25%, against
4–9% in the calibration). Typhoon was therefore also run on the other 260 items of the 560-item
sample. Weighted, against gemma's stored verdicts on the same 560:

| lang | checker | answerable FR / FA / κ | single_answer FR / FA / κ | standalone FR / FA / κ | item FR / FA | item pass (judge) |
|---|---|---|---|---|---|---|
| th | gemma-stored | 80% / 4% / 0.21 | 67% / 9% / 0.28 | 69% / 2% / 0.38 | 64% / 9% | 73% (84%) |
| th | typhoon | 32% / 1% / 0.71 | 25% / 7% / 0.58 | 33% / 2% / 0.63 | 24% / 8% | 88% (84%) |
| en | gemma-stored | 88% / 2% / 0.14 | 69% / 4% / 0.33 | - / 2% / 0.00 | 68% / 4% | 87% (92%) |
| en | typhoon | 69% / 1% / 0.38 | 47% / 5% / 0.40 | 100% / 2% / -0.02 | 52% / 5% | 94% (92%) |

Unweighted, of the Thai items Typhoon rejects, the judge passes 14 of 61; for gemma it is 107 of
166. English: 6 of 23 against 55 of 81. False accepts stay where gemma's are: 27 of 250 Thai
passes (gemma 15 of 145) and 17 of 212 English (gemma 8 of 154). needs_lesson stays a warning;
its κ rises from 0.32 to 0.42 (th) and from 0.31 to 0.47 (en).

1. **Typhoon over qwen3.** On the subset, qwen3 has the lowest false-reject rate (Thai item FR
   4% against Typhoon's 7%). But it lets more bad items through: Thai item FA is 10% against 6%
   (unweighted, 31 against 20 passes the judge fails), and single_answer FA is 9% against 6%. It
   also fails Thai true/false standalone (κ -0.02, FR 75%, FA 27%; Typhoon κ 0.71) and is the
   slowest (4.6 s per question, both calls, against Typhoon's 3.6 and gemma's 4.1).
2. **No second opinion.**
   - "Both reject" never re-asks gemma's passes, so it keeps gemma's false accepts and adds the
     second model's leniency: Thai item FA 24% against Typhoon alone at 6% on the subset, with a
     pass rate of 92% against the judge's 72%.
   - "Either rejects" keeps gemma's false rejects (Thai item FR 39–40%).
   - It also costs more. Two checkers take 5.7 GB, and with the generator (3.8 GB loaded) and
     bge-m3 (0.7 GB) that exceeds the 8 GB GPU. Each job would reload a model (8–12 s cold
     load measured), on top of a second call on 16% of calls.
   - Typhoon alone is one model with 0.3 GB more than gemma, and slightly faster per question.
3. **Gemma's rejects are systematic, not noise.** At temperature 0 and seed 0, a rerun flipped
   18 of 287 answerable verdicts and 15 of 287 single_answer verdicts. That is small next to its
   false-reject rate, so asking gemma twice does not fix it.
4. **Caveats.**
   - English rejects are few (23 items for Typhoon), so its 52% English item FR rests on 6 items.
   - Typhoon is the generator's base. Its numbers here are measured on the generator's own
     output, but after a switch the generator could drift toward what Typhoon accepts. Re-run
     evaluation/calibrate_checker.py on new runs now and then.
   - Adopted: the default verifier is now Typhoon 2.5 4B (the verifier defaults in
     backend/qgen/pipeline.py, backend/qgen/rag.py and backend/qgen/cli.py). Prompts and
     VERIFIER_NUM_CTX stay as they were.

GPU time: 53.9 min in all: gemma 13.4 (including a 1.2 min speed probe), qwen3 15.1, Typhoon 25.4
(13.0 on the subset plus 12.4 on the rest of the sample). Gemma's load time (0.4 s) is warm,
since it was already resident; the candidates' are cold. Ollama was local only, with no external
calls.
