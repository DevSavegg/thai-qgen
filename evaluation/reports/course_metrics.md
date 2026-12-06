# Course metrics computed from stored results

Made by `evaluation/course_metrics.py`. Numbers and aggregates only; every value is recomputed from files the project already stores, and no model was queried.

## 1. Retrieval: nDCG, MAP and P@K

Sources: `evaluation/bench_retrieval.py` (set loading, BM25, fusion and rank functions), the cached vectors in `data/cache/retrieval/` and the stored results in `runs/bench_retrieval.json`. No embedding was requested.

Every query has exactly one relevant passage (R = 1). Then recall@K is the hit rate, AP@10 = 1 / rank, so MAP@10 equals MRR@10, P@5 = hit@5 / 5 cannot pass 1/5 = 0.20, and nDCG@10 is the mean of 1 / log2(rank + 1).

### Thai (742 questions, 190 passages)

| method | embedder | R@1 | R@5 | R@10 | MRR@10 | MAP@10 | nDCG@10 | P@5 (ceiling 0.20) | nDCG - MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | - | 0.945 | 0.981 | 0.987 | 0.961 | 0.961 | 0.967 | 0.196 | +0.006 |
| dense | bge-m3 | 0.930 | 0.968 | 0.978 | 0.945 | 0.945 | 0.953 | 0.194 | +0.008 |
| hybrid | bge-m3 | 0.949 | 0.987 | 0.991 | 0.965 | 0.965 | 0.971 | 0.197 | +0.006 |
| dense | qwen3-embedding:0.6b | 0.916 | 0.958 | 0.968 | 0.934 | 0.934 | 0.942 | 0.192 | +0.008 |
| hybrid | qwen3-embedding:0.6b | 0.950 | 0.988 | 0.995 | 0.967 | 0.967 | 0.974 | 0.198 | +0.007 |

Order by MRR@10: hybrid/qwen3-embedding:0.6b, hybrid/bge-m3, bm25/-, dense/bge-m3, dense/qwen3-embedding:0.6b. Order by nDCG@10: hybrid/qwen3-embedding:0.6b, hybrid/bge-m3, bm25/-, dense/bge-m3, dense/qwen3-embedding:0.6b (same order).

### Thai, all-splits corpus (742 questions, 1,903 passages)

| method | embedder | R@1 | R@5 | R@10 | MRR@10 | MAP@10 | nDCG@10 | P@5 (ceiling 0.20) | nDCG - MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | - | 0.903 | 0.954 | 0.966 | 0.926 | 0.926 | 0.935 | 0.191 | +0.010 |
| dense | bge-m3 | 0.894 | 0.926 | 0.941 | 0.909 | 0.909 | 0.916 | 0.185 | +0.008 |
| hybrid | bge-m3 | 0.911 | 0.953 | 0.965 | 0.932 | 0.932 | 0.940 | 0.191 | +0.008 |
| dense | qwen3-embedding:0.6b | 0.865 | 0.916 | 0.929 | 0.889 | 0.889 | 0.898 | 0.183 | +0.010 |
| hybrid | qwen3-embedding:0.6b | 0.895 | 0.953 | 0.969 | 0.924 | 0.924 | 0.935 | 0.191 | +0.011 |

Order by MRR@10: hybrid/bge-m3, bm25/-, hybrid/qwen3-embedding:0.6b, dense/bge-m3, dense/qwen3-embedding:0.6b. Order by nDCG@10: hybrid/bge-m3, bm25/-, hybrid/qwen3-embedding:0.6b, dense/bge-m3, dense/qwen3-embedding:0.6b (same order).

### English (1,000 questions, 2,067 passages)

| method | embedder | R@1 | R@5 | R@10 | MRR@10 | MAP@10 | nDCG@10 | P@5 (ceiling 0.20) | nDCG - MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | - | 0.739 | 0.898 | 0.924 | 0.807 | 0.807 | 0.836 | 0.180 | +0.029 |
| dense | bge-m3 | 0.741 | 0.941 | 0.969 | 0.827 | 0.827 | 0.862 | 0.188 | +0.035 |
| hybrid | bge-m3 | 0.801 | 0.968 | 0.982 | 0.872 | 0.872 | 0.900 | 0.194 | +0.027 |
| dense | qwen3-embedding:0.6b | 0.713 | 0.925 | 0.961 | 0.804 | 0.804 | 0.842 | 0.185 | +0.039 |
| hybrid | qwen3-embedding:0.6b | 0.779 | 0.965 | 0.980 | 0.859 | 0.859 | 0.889 | 0.193 | +0.030 |

Order by MRR@10: hybrid/bge-m3, hybrid/qwen3-embedding:0.6b, dense/bge-m3, bm25/-, dense/qwen3-embedding:0.6b. Order by nDCG@10: hybrid/bge-m3, hybrid/qwen3-embedding:0.6b, dense/bge-m3, dense/qwen3-embedding:0.6b, bm25/-.

Checks: MAP@10 - MRR@10 is at most 0.0e+00 over every row (equal up to floating point). The recomputed recall@1/5/10 and MRR@10 differ from the stored benchmark results by at most 0.0e+00.

### Gain per added candidate over the fusion depth

Hybrid takes the top d of each retriever's list before fusion. Between two depths a < b, the gain per added candidate is (M(b) - M(a)) / (b - a), in units of 10^-4 per candidate per list.

| set | embedder | a -> b | delta MRR@10 | per candidate | delta nDCG@10 | per candidate | delta R@10 | per candidate |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Thai | bge-m3 | 10 -> 20 | +0.0005 | +0.48 | +0.0010 | +0.98 | +0.0027 | +2.70 |
| Thai | bge-m3 | 20 -> 50 | +0.0000 | +0.00 | +0.0000 | +0.00 | +0.0000 | +0.00 |
| Thai | bge-m3 | 50 -> 100 | -0.0000 | -0.01 | -0.0000 | -0.01 | +0.0000 | +0.00 |
| Thai | qwen3-embedding:0.6b | 10 -> 20 | -0.0001 | -0.12 | +0.0002 | +0.24 | +0.0013 | +1.35 |
| Thai | qwen3-embedding:0.6b | 20 -> 50 | +0.0000 | +0.01 | +0.0000 | +0.01 | +0.0000 | +0.00 |
| Thai | qwen3-embedding:0.6b | 50 -> 100 | -0.0013 | -0.27 | -0.0010 | -0.20 | +0.0000 | +0.00 |
| Thai, all-splits corpus | bge-m3 | 10 -> 20 | +0.0008 | +0.82 | +0.0012 | +1.17 | +0.0027 | +2.70 |
| Thai, all-splits corpus | bge-m3 | 20 -> 50 | +0.0005 | +0.18 | +0.0001 | +0.03 | -0.0013 | -0.45 |
| Thai, all-splits corpus | bge-m3 | 50 -> 100 | -0.0007 | -0.13 | -0.0005 | -0.10 | +0.0000 | +0.00 |
| Thai, all-splits corpus | qwen3-embedding:0.6b | 10 -> 20 | -0.0013 | -1.30 | -0.0010 | -1.02 | +0.0000 | +0.00 |
| Thai, all-splits corpus | qwen3-embedding:0.6b | 20 -> 50 | -0.0015 | -0.51 | -0.0011 | -0.38 | +0.0000 | +0.00 |
| Thai, all-splits corpus | qwen3-embedding:0.6b | 50 -> 100 | +0.0000 | +0.00 | +0.0000 | +0.00 | +0.0000 | +0.00 |
| English | bge-m3 | 10 -> 20 | +0.0022 | +2.22 | +0.0019 | +1.92 | +0.0010 | +1.00 |
| English | bge-m3 | 20 -> 50 | +0.0019 | +0.64 | +0.0014 | +0.47 | +0.0000 | +0.00 |
| English | bge-m3 | 50 -> 100 | +0.0005 | +0.10 | +0.0004 | +0.07 | +0.0000 | +0.00 |
| English | qwen3-embedding:0.6b | 10 -> 20 | +0.0033 | +3.25 | +0.0034 | +3.39 | +0.0040 | +4.00 |
| English | qwen3-embedding:0.6b | 20 -> 50 | +0.0005 | +0.17 | +0.0006 | +0.20 | +0.0010 | +0.33 |
| English | qwen3-embedding:0.6b | 50 -> 100 | +0.0006 | +0.13 | +0.0005 | +0.10 | +0.0000 | +0.00 |

The recomputed sweep differs from the stored sweep by at most 0.0e+00 (24 points compared).

The largest MRR@10 change between neighbouring depths is 0.0033. Candidates past the first 10 per list add almost nothing.

## 2. Checker as a classifier: confusion matrix, precision, recall, F1

Sources: the judge labels and gemma's stored verdicts through `evaluation/calibrate_checker.py` (`runs/calibration/progress.jsonl`), the local checkers' verdicts through `evaluation/compare_checkers.py` (`runs/checker_comparison/<checker>.jsonl`). Reference label: DeepSeek V4 Pro's plain verdict; unusable judge replies are left out, as in those scripts.

Positive class = fail. TP: checker and judge fail; FP: checker fails, judge passes; FN: checker passes, judge fails; TN: both pass. Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R). The calibration report's false reject is FP / (FP + TP) = 1 - precision; its false accept is FN / (FN + TN).

Weighting: the calibration sample over-sampled items the checker rejected. Each verdict counts its sampling stratum's pool size over its sample size (the scripts' own weights; the comparison subset scales them again), so the matrix cells are pool-equivalent counts and every rate stands for the scorecard pool. Kappa, false reject and false accept in the `existing` columns come from the scripts' own functions on the same rows.[^w]

[^w]: Calibration: 560 items sampled from a pool of 1,296. Comparison: 300 of those items (260 checker-passed items dropped, every reject kept).

### Calibration: gemma3:4b against the judge, full sample

| check | lang | n | TP | FP | FN | TN | precision | recall | F1 | kappa (existing) | FR (existing) | FA (existing) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| answerable | th | 306 | 18 | 71 | 22 | 519 | 0.20 | 0.46 | 0.28 | 0.21 | 80% | 4% |
| answerable | en | 231 | 5 | 38 | 10 | 564 | 0.12 | 0.34 | 0.17 | 0.14 | 88% | 2% |
| single_answer | th | 306 | 50 | 103 | 42 | 435 | 0.33 | 0.54 | 0.41 | 0.28 | 67% | 9% |
| single_answer | en | 231 | 25 | 55 | 23 | 514 | 0.31 | 0.52 | 0.39 | 0.33 | 69% | 4% |
| standalone | th | 139 | 4 | 9 | 3 | 154 | 0.31 | 0.61 | 0.41 | 0.38 | 69% | 2% |
| standalone | en | 124 | 0 | 0 | 3 | 164 | - | 0.00 | - | 0.00 | - | 2% |
| needs_lesson | th | 139 | 78 | 24 | 31 | 37 | 0.76 | 0.72 | 0.74 | 0.32 | 24% | 45% |
| needs_lesson | en | 124 | 99 | 18 | 28 | 22 | 0.85 | 0.78 | 0.81 | 0.31 | 15% | 56% |

### Comparison subset: each checker against the judge

`item` folds answerable, single_answer and standalone into one verdict per item. needs_lesson is a warning, not a reject check.

| checker | check | lang | n | TP | FP | FN | TN | precision | recall | F1 | kappa (existing) | FR (existing) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma-stored | answerable | th | 185 | 18 | 71 | 96 | 446 | 0.20 | 0.16 | 0.18 | 0.02 | 80% |
| gemma-stored | answerable | en | 102 | 5 | 38 | 15 | 578 | 0.12 | 0.25 | 0.16 | 0.12 | 88% |
| gemma-stored | single_answer | th | 185 | 50 | 103 | 122 | 357 | 0.33 | 0.29 | 0.31 | 0.07 | 67% |
| gemma-stored | single_answer | en | 102 | 25 | 55 | 19 | 537 | 0.31 | 0.57 | 0.40 | 0.35 | 69% |
| gemma-stored | standalone | th | 65 | 4 | 9 | 1 | 156 | 0.31 | 0.80 | 0.44 | 0.42 | 69% |
| gemma-stored | standalone | en | 42 | 0 | 0 | 1 | 166 | - | 0.00 | - | 0.00 | - |
| gemma-stored | needs_lesson | th | 65 | 96 | 15 | 32 | 27 | 0.86 | 0.75 | 0.80 | 0.34 | 14% |
| gemma-stored | needs_lesson | en | 42 | 78 | 36 | 36 | 18 | 0.68 | 0.68 | 0.68 | 0.02 | 32% |
| gemma-stored | item | th | 186 | 60 | 109 | 120 | 354 | 0.36 | 0.33 | 0.34 | 0.10 | 64% |
| gemma-stored | item | en | 104 | 26 | 55 | 19 | 543 | 0.32 | 0.58 | 0.41 | 0.36 | 68% |
| gemma-rerun | answerable | th | 185 | 18 | 70 | 96 | 447 | 0.21 | 0.16 | 0.18 | 0.03 | 79% |
| gemma-rerun | answerable | en | 102 | 4 | 90 | 16 | 526 | 0.04 | 0.20 | 0.07 | 0.02 | 96% |
| gemma-rerun | single_answer | th | 185 | 58 | 97 | 114 | 363 | 0.38 | 0.34 | 0.36 | 0.13 | 62% |
| gemma-rerun | single_answer | en | 102 | 24 | 105 | 20 | 487 | 0.19 | 0.55 | 0.28 | 0.20 | 81% |
| gemma-rerun | standalone | th | 65 | 4 | 7 | 1 | 158 | 0.36 | 0.80 | 0.50 | 0.48 | 64% |
| gemma-rerun | standalone | en | 42 | 0 | 1 | 1 | 165 | 0.00 | 0.00 | - | -0.01 | 100% |
| gemma-rerun | needs_lesson | th | 65 | 97 | 15 | 31 | 27 | 0.87 | 0.75 | 0.81 | 0.35 | 13% |
| gemma-rerun | needs_lesson | en | 42 | 78 | 37 | 36 | 17 | 0.68 | 0.68 | 0.68 | 0.00 | 32% |
| gemma-rerun | item | th | 186 | 67 | 102 | 113 | 361 | 0.40 | 0.37 | 0.39 | 0.16 | 60% |
| gemma-rerun | item | en | 104 | 25 | 105 | 20 | 493 | 0.19 | 0.56 | 0.29 | 0.20 | 81% |
| qwen3 | answerable | th | 185 | 109 | 5 | 6 | 512 | 0.96 | 0.95 | 0.95 | 0.94 | 4% |
| qwen3 | answerable | en | 102 | 6 | 3 | 14 | 613 | 0.67 | 0.30 | 0.42 | 0.40 | 33% |
| qwen3 | single_answer | th | 185 | 126 | 3 | 46 | 456 | 0.98 | 0.73 | 0.84 | 0.79 | 2% |
| qwen3 | single_answer | en | 102 | 18 | 0 | 26 | 592 | 1.00 | 0.41 | 0.58 | 0.56 | 0% |
| qwen3 | standalone | th | 65 | 1 | 4 | 4 | 161 | 0.20 | 0.20 | 0.20 | 0.18 | 80% |
| qwen3 | standalone | en | 42 | 0 | 14 | 1 | 152 | 0.00 | 0.00 | - | -0.01 | 100% |
| qwen3 | needs_lesson | th | 65 | 107 | 18 | 21 | 24 | 0.86 | 0.83 | 0.84 | 0.39 | 14% |
| qwen3 | needs_lesson | en | 42 | 105 | 24 | 8 | 30 | 0.82 | 0.93 | 0.87 | 0.53 | 18% |
| qwen3 | item | th | 186 | 131 | 6 | 49 | 457 | 0.96 | 0.73 | 0.83 | 0.77 | 4% |
| qwen3 | item | en | 104 | 18 | 14 | 27 | 584 | 0.56 | 0.40 | 0.47 | 0.44 | 44% |
| typhoon | answerable | th | 185 | 109 | 23 | 6 | 494 | 0.83 | 0.95 | 0.88 | 0.86 | 17% |
| typhoon | answerable | en | 102 | 6 | 4 | 14 | 612 | 0.60 | 0.30 | 0.40 | 0.39 | 40% |
| typhoon | single_answer | th | 185 | 145 | 10 | 27 | 449 | 0.93 | 0.84 | 0.89 | 0.85 | 7% |
| typhoon | single_answer | en | 102 | 20 | 0 | 24 | 592 | 1.00 | 0.46 | 0.63 | 0.61 | 0% |
| typhoon | standalone | th | 65 | 4 | 2 | 1 | 163 | 0.67 | 0.80 | 0.73 | 0.72 | 33% |
| typhoon | standalone | en | 42 | 0 | 13 | 1 | 153 | 0.00 | 0.00 | - | -0.01 | 100% |
| typhoon | needs_lesson | th | 65 | 94 | 14 | 34 | 28 | 0.87 | 0.74 | 0.80 | 0.35 | 13% |
| typhoon | needs_lesson | en | 42 | 91 | 36 | 22 | 18 | 0.72 | 0.81 | 0.76 | 0.15 | 28% |
| typhoon | item | th | 186 | 153 | 11 | 27 | 452 | 0.93 | 0.85 | 0.89 | 0.85 | 7% |
| typhoon | item | en | 104 | 20 | 13 | 25 | 585 | 0.61 | 0.45 | 0.51 | 0.48 | 39% |

Highest item-level F1 for fail: Thai typhoon (0.89); English typhoon (0.51).
Check: kappa from the confusion table, 1 - precision and the false-accept rate match the scripts' own values to within 1.4e-15 in every row.

## 3. Tokenizer: fertility and compression

Sources: the 40 frozen lessons in `data/test/lessons/`, normalized and tokenized with `evaluation/measure_tokens.py` (`load_lessons`: `qgen.text.normalize`, then `encode(text, add_special_tokens=False)`). Tokenizer: `typhoon-ai/typhoon2.5-qwen3-4b` at revision `ce0a7416` (Qwen2Tokenizer, 151,669 entries, byte-level BPE).

Compression = characters / token. Fertility = BPE tokens / word. Thai words: `qgen.text.words` (PyThaiNLP newmm on Thai script, the BM25 tokenizer; punctuation dropped). English words: whitespace-separated (`str.split`). Both columns are given for both languages; the headline unit is in bold.

| lang | lessons | characters | BPE tokens | chars / token | PyThaiNLP words | tokens / PyThaiNLP word | whitespace words | tokens / whitespace word | per-lesson fertility min / mean / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| th | 20 | 138,435 | 78,018 | 1.774 | 27,185 | **2.87** | 5,556 | 14.04 | 2.56 / 2.89 / 3.26 |
| en | 20 | 179,289 | 38,899 | 4.609 | 28,229 | 1.38 | 28,292 | **1.37** | 1.19 / 1.37 / 1.68 |

A Thai word costs 2.87 tokens against 1.37 for an English word (2.09 times), while a Thai character costs 2.60 times as many tokens as an English one. Thai words are shorter (5.09 characters per PyThaiNLP word against 6.34 per English word), so per word the gap is smaller than per character. Whitespace splitting does not find Thai words (5,556 whitespace units for 27,185 PyThaiNLP words).

## 4. LoRA parameter count and perplexity

Sources: the run's `adapter_config.json` (kept outside git with the adapter); the base model's `config.json` from `typhoon-ai/typhoon2.5-qwen3-4b` at revision `ce0a7416`; claims and losses from `training/cards/finetune_run.md`.

LoRA adds A (r x d_in) and B (d_out x r) to each adapted matrix: r (d_in + d_out) parameters. r = 32, targets: down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj. Base: hidden 2560, 32 query heads and 8 KV heads of dim 128, FFN 9728, 36 layers.

| module | d_in | d_out | r (d_in + d_out) |
|---|---:|---:|---:|
| q_proj | 2,560 | 4,096 | 212,992 |
| k_proj | 2,560 | 1,024 | 114,688 |
| v_proj | 2,560 | 1,024 | 114,688 |
| o_proj | 4,096 | 2,560 | 212,992 |
| gate_proj | 2,560 | 9,728 | 393,216 |
| up_proj | 2,560 | 9,728 | 393,216 |
| down_proj | 9,728 | 2,560 | 393,216 |
| per layer | | | 1,835,008 |
| x 36 layers | | | **66,060,288** |

Base model parameters from the same config (tied embeddings 151,936 x 2,560, seven linear layers, RMSNorms and q/k norms per layer, final norm): 4,022,468,096. Base plus adapter: 4,088,528,384. Trainable share: 1.62% of the total.

Card: "66.1M trainable of 4.09B". Computed: 66.1M of 4.09B (matches).
The run's training summary reports trainable 66,060,288 and total 4,088,528,384: identical to the computed values.

Perplexity = e^loss, with the loss the mean token cross-entropy (nats) over the completion tokens only.

| loss | value | e^loss | card |
|---|---:|---:|---:|
| held-out, All | 0.278 | 1.320 | 1.32 |
| held-out, SciQ (en) | 0.319 | 1.376 | 1.38 |
| held-out, Thai (selfgen) | 0.156 | 1.169 | 1.17 |
| training (mean over the run) | 0.265 | 1.303 | - |

The card's losses are rounded to three decimals, so e^loss here can differ from the card's perplexity in the third decimal. A low loss on the held-out rows shows the format was learned; the scorecard, not the loss, measures question quality.
