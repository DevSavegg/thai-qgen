# Fine-tune run 1: LoRA on Typhoon 2.5 4B (2026-11-08)

The first training run, done with the kit in [training/runpod/](../runpod/README.md) on the data set
described in [data_card.md](data_card.md). The base-vs-fine-tuned comparison is in
[scorecard_quick.md](../../evaluation/reports/scorecard_quick.md) (4 unseen lessons) and, later, the full scorecard.

## What ran

| | |
|---|---|
| Pod | RunPod Community Cloud, NVIDIA RTX 6000 Ada Generation 48 GB, $0.74/h, 48 vCPU, 251 GB RAM, driver 580 |
| Why that GPU | The A100 80GB PCIe ($1.19/h) had no capacity at launch time. The RTX 6000 Ada has enough memory for bf16 LoRA at batch 4 and costs less per run, because most billed time does not depend on GPU speed |
| Pod time | 52 min: about **$0.65** at the listed price including 120 GB of disk |
| Base | `typhoon-ai/typhoon2.5-qwen3-4b`, revision `ce0a7416fe82d4404b2b4a253ce3ac095ab1252c`, bf16 |
| Method | LoRA r=32, alpha 64, dropout 0.05, all linear layers (66.1M trainable of 4.09B), loss on the completion only, bf16, gradient checkpointing |
| Schedule | 2 epochs, lr 2e-4 cosine with 3% warm-up, batch 4 × gradient accumulation 4 = 16 rows per step, 164 steps, length-grouped batches, seed 0 |
| Data | 1,302 train rows (1,084,424 tokens; 350 Thai), 68 val rows; longest row 2,373 tokens, none over the 4,096 limit |
| Stack | torch 2.14.1+cu126, transformers 5.22.2, peft 0.21.2, trl 1.17.1 (the exact versions of the CPU smoke run) |

| Stage | Time |
|---|---|
| `setup.sh` (venv, libraries, 7.6 GB base download) | 54 s |
| On-pod smoke run (5 steps, rows cut to 512 tokens) | 54 s: 1,722 tokens/s, 9.6 GB peak |
| Training (2.17M tokens) | 1,481 s = 24.7 min: **1,465 tokens/s**, 12.9 GB peak GPU memory |
| Evaluation (8 times during training) | 22 s at the end |
| Merge (fp32, saved float16) | 11 s |
| GGUF export, fine-tuned (f16 → Q4_K_M, Q8_0) | about 3 min, including the llama.cpp build |
| GGUF export, base (bf16 → Q4_K_M) | 63 s |
| Download of 9.5 GB at 7–13 MB/s (two or three parallel streams) | about 10 min |

Training was slower per token than the smoke run (1,465 vs 1,722 tokens/s), because full-length
rows cost more attention and the length-grouped sampler puts the longest batches first: the first
steps took 16–21 s, the later ones 6–12 s.

## Losses

Held-out loss (68 val rows: 50 SciQ, 18 Thai self-generated) during training:

| Epoch | All | SciQ (en) | Thai (selfgen) |
|---|---|---|---|
| 0.26 | 0.327 | 0.353 | 0.245 |
| 0.52 | 0.297 | 0.335 | 0.183 |
| 0.77 | 0.287 | 0.328 | 0.165 |
| 1.02 | 0.283 | 0.321 | 0.167 |
| 1.28 | 0.279 | 0.320 | 0.156 |
| 1.54 | 0.279 | 0.319 | 0.158 |
| 1.80 | 0.278 | 0.320 | 0.156 |
| 2.00 | **0.278** | **0.319** | **0.156** |

Final perplexity: all 1.32, SciQ 1.38, Thai 1.17; token accuracy 95%. Training loss ended at
0.265 (mean over the run). The held-out loss flattens after about 1.3 epochs and never rises, so
there is no sign of overfitting; a third epoch would gain little. The Thai loss is low because
those items were written by this same base model, so their style is easy to learn: the scorecard,
not this loss, says whether the items got better.

## Export and import

| File | Size | sha256 (first 12) |
|---|---|---|
| `qgen-typhoon-sft-Q4_K_M.gguf` | 2.50 GB | `7bcd4c11a7ec` |
| `qgen-typhoon-sft-Q8_0.gguf` | 4.28 GB | `4ea1e2e90aa5` |
| `typhoon-base-Q4_K_M.gguf` (same base revision, same pipeline) | 2.50 GB | `9f7711be8f51` |

The converter wrote `tokenizer.chat_template` into the fine-tuned GGUF (2,630 characters, no
think handling). The downloads match the checksums made on the pod. They are stored outside the repository (model
artefact storage), with the adapter (264 MB), the full `train_summary.json` and the logs.

Ollama models made from them, each with our explicit ChatML template (`training/runpod/chatml.gotmpl`):

| Ollama model | GGUF | Use |
|---|---|---|
| `qgen-typhoon-sft` | fine-tuned Q4_K_M | the fine-tuned generator, served the short prompt |
| `qgen-typhoon-sft:q8` | fine-tuned Q8_0 | the Q4 vs Q8 row of the speed table |
| `typhoon-base-ce0a` | base Q4_K_M | the fair "before": same weights the fine-tune started from |

The `typhoon` alias the app has used so far is a community GGUF whose metadata says
`scb10x/typhoon2.5-qwen3-4b-preview`, so it may not hold the same weights as revision `ce0a7416`;
`typhoon-base-ce0a` removes that doubt from the comparison.

## Checks after import

- **Chat template, live:** `training/check_sft_data.py --template-only --ollama-model qgen-typhoon-sft
  --live-ollama --require-template-match` gives `match`: 219 prompt tokens for the Hugging Face
  render, Ollama's chat call and the raw call, with the same greedy output. Ollama serves the
  fine-tuned model exactly the prompt format it was trained on.
- **The adapter took effect:** on two held-out rows at temperature 0 with the short prompt, the
  base and the fine-tuned model answer differently, and the fine-tuned one writes the trained
  style. On a Thai row, its answer key is word for word the reference key, while the base writes
  a longer key and options. On a SciQ row, it gives the short answer "ponds" with short
  distractors, as in the training data, while the base turns every option into a full sentence.

## What the first real run found in the kit

| Problem | Fix |
|---|---|
| The runbook wrote `launch.py create --dry-run`; the flag only works before the command | Runbook and usage line now say `launch.py --dry-run create` |
| `export_gguf.sh` failed to install the converter: llama.cpp's requirements add PyTorch's CPU index, and uv's default index strategy then looked for `cmake==3.31.6` there only | `uv pip install --index-strategy unsafe-best-match` (both indexes are official), and the "already installed" test now looks for the converter's cmake instead of an empty venv. The second attempt converted both models |
| The A100 80GB PCIe had no Community capacity | `launch.py create` falls back through `--gpu` options; the RTX 6000 Ada is now the first choice (see above) |
