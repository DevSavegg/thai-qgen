# RunPod training kit

Everything needed to LoRA-fine-tune the question generator (Typhoon 2.5, Qwen3 4B) on a rented
RunPod GPU and bring the result back into Ollama. First production run: one 52-minute pod
session, about USD 0.65, with everything below exercised end to end. Its measurements, and
the two kit fixes it needed, are in [training/cards/finetune_run.md](../cards/finetune_run.md).

| File | What it does |
|---|---|
| `launch.py` | Create / list / get / terminate the pod through the RunPod REST API v2; `--dry-run` prints the request |
| `setup.sh` | On the pod: uv, a Python 3.12 venv, torch 2.14.1 (CUDA 12.6), pinned libraries, base model download |
| `requirements.txt`, `constraints.txt` | Pinned training stack (the exact versions of our CPU smoke run) |
| `train_lora.py` | TRL `SFTTrainer` + PEFT LoRA, completion-only loss, eval on val, merge, `train_summary.json` |
| `export_gguf.sh` | merged model → llama.cpp `convert_hf_to_gguf.py` → `llama-quantize` Q4_K_M and Q8_0 → Modelfile |
| `chatml.gotmpl` | The Ollama (Go) template written into every Modelfile; same text as the Hugging Face template renders |
| `make_smoke_data.py` | Tiny synthetic dataset in the training format, for smoke tests |
| `../check_sft_data.py` | Validates train/val before a GPU is rented; compares the HF and Ollama chat templates |

## Prerequisites

1. **RunPod credit.** One full run costs about **$1–2 on an A100 80GB** (estimate below); credit for
   a first run plus a retry is enough.
2. **A RunPod API key** in the repo's `.env` (git-ignored), on its own line:
   ```
   RUNPOD_API_KEY=...
   ```
   Create it in the RunPod console under Settings → API Keys, with read/write access (it must create
   and delete pods). `launch.py` reads it from the environment or `.env` and never prints it.
3. **An SSH public key.** `launch.py` sends `~/.ssh/id_ed25519.pub` (falling back to
   `~/.ssh/id_rsa.pub`) to the pod; set `PUBLIC_KEY` or `--public-key-file` to use another one.

No Hugging Face token is needed: every model and dataset we use is public.

## The models (model cards read 2026-11-07)

| | `typhoon-ai/typhoon2.5-qwen3-4b` (we train this) | `typhoon-ai/typhoon2.5-qwen3-30b-a3b` (optional teacher) |
|---|---|---|
| Revision | `ce0a7416fe82d4404b2b4a253ce3ac095ab1252c` | `8f3c10ed144b49c24341b7dda2cfb76c1ced8514` |
| Architecture | `Qwen3ForCausalLM`, 4.02B params, 36 layers, hidden 2560, 32 query / 8 KV heads, tied embeddings | `Qwen3MoeForCausalLM`, 48 layers, 128 experts, 8 active (3B active params) |
| Weights | bf16 safetensors, 2 shards, 8.05 GB | bf16 safetensors, 13 shards, ~61 GB |
| Context | 256K (`max_position_embeddings` 262144) | 256K |
| Licence | Apache-2.0 (card links Qwen3-4B-Instruct-2507's licence), and "By using this model, you agree to the OpenTyphoon Terms and Conditions" (opentyphoon.ai/tac) | Same: Apache-2.0 (Qwen3-30B-A3B-Instruct-2507 licence) + OpenTyphoon terms |
| Card notes | transformers ≥ 4.51; example code still uses the old repo name `scb10x/typhoon2.5-qwen3-4b`; "low temperature" and `repetition_penalty` 1.05 recommended; no `generation_config.json` | Same card text; `generation_config.json` sets only BOS/EOS |

**Chat template** (`chat_template.jinja`, identical in both repos): ChatML,
`<|im_start|>{role}\n{content}<|im_end|>\n`, then `<|im_start|>assistant\n` as the generation prompt.
A system message is rendered only if we send one (there is no default system prompt). Tools are
rendered Hermes-style only when tools are passed. EOS is `<|im_end|>` (151645), padding
`<|endoftext|>` (151643), no BOS.

**Thinking:** Typhoon 2.5 is a non-thinking instruct model, like Qwen3-4B-Instruct-2507. Its template
has no `<think>` handling at all: it never adds an empty think block to the generation prompt and
never strips one from an answer, and `enable_thinking` does nothing. So the completion we train on
is the bare JSON, and Ollama needs no `think` setting. Hybrid-thinking bases are different: with
`Qwen/Qwen3-0.6B` (our smoke-test base) the template inserts `<think>\n\n</think>\n\n` before the
final answer, so the model learns to write that block; `check_sft_data.py` and `train_lora.py`
both report it.

**The GGUF the app runs** (`hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M`, Apache-2.0, made
with GGUF-my-repo) has **no `tokenizer.chat_template`** in its metadata (we read the GGUF header),
and `ollama show --template` reports Ollama's bare default `{{ .Prompt }}`. Taken literally that
would drop the system prompt and the ChatML markers. Our live check says Ollama 0.40.15 does not
do that for this model: `/api/chat` feeds it as many prompt tokens as the Hugging Face render (85),
not the 54 of the bare user message, and its greedy output equals that of the raw HF render
([training/cards/chat_template.md](../cards/chat_template.md)). So the prompted baseline is fine on this
Ollama version, but only by Ollama's own handling of a template-less qwen3 GGUF, which we found no
documentation for. Our Modelfiles therefore set the template explicitly
([chatml.gotmpl](chatml.gotmpl)). We checked that template live on the same weights: a temporary
model `typhoon-chatml` (`bash training/runpod/export_gguf.sh --modelfile-only
hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M > Modelfile`, then `ollama create typhoon-chatml -f
Modelfile`) also got 85 tokens and the same output; we removed it afterwards.

The same GGUF's `general.name` is `scb10x/typhoon2.5-qwen3-4b-preview`, so it cannot be assumed to hold
the same weights as the safetensors revision above. For a fair base-vs-fine-tuned scorecard we export
the base with the same pipeline (step 6) and compare GGUFs made the same way.

**The 30B teacher** (if we distill from it): 61 GB in bf16 fits an 80 GB A100/H100 under vLLM
(`vllm serve typhoon-ai/typhoon2.5-qwen3-30b-a3b --max-model-len 8192`, as on the card) and talks to
`qgen.llm.OpenAICompatClient`. Locally it is out of reach: even at 4 bits its 30B weights need about
17–18 GB, against an 8 GB reference GPU. The 30B model is not fine-tuned (TRL warns that peft 0.21.2 skips the MoE's
dense layers).

## Runbook

All local commands run from the repo root in Git Bash. `$POD` and `$PORT` come from `launch.py get`.

### 0. Before renting: check the data (local, free)

```bash
uv run python training/check_sft_data.py --train data/sft/train.jsonl --val data/sft/val.jsonl
```

It must print `OK`. Besides the format and the chat template, it checks that the rows are what
the app serves (prompt text, field order, exact evidence, language) and that the set is ready:
`training/build_sft.py`'s readiness rules ask for at least 300 Thai train rows, 10 Thai val rows
and a Thai share of at least 20%, and `training/cards/data_card.md` says "Ready to train" at the top.
Until the Thai distillation has run, it prints `NOT READY` and `FAILED`: do not rent a GPU then.
Note the "tokens per epoch" line: it sets the GPU time (see the estimate). (jinja2 is in the `training`
dependency group, part of the default dev install; `uv run --group training ...` names it
explicitly. Set `HF_HOME` to choose where the tokenizer download goes.)

### 1. Launch the pod

```bash
uv run python training/runpod/launch.py --dry-run create          # check the request first (the flag goes before the command)
uv run python training/runpod/launch.py create --wait             # RTX 6000 Ada, else A100 PCIe, else A100 SXM (Community)
# none free? name more fallbacks (not Blackwell cards: our torch cu126 build has no kernels for them):
uv run python training/runpod/launch.py create --gpu rtx6000ada --gpu a100 --gpu "NVIDIA H100 NVL" --wait
```

`--wait` prints the SSH and SCP commands once the pod runs, e.g.
`ssh root@1.2.3.4 -p 40022`. Billing starts at creation.

`launch.py` uses the RunPod REST API v2 (`https://api.runpod.io/v2`): docs at
https://docs.runpod.io/api-reference-v2/overview and
https://docs.runpod.io/api-reference-v2/pods/create-a-pod, schema at
https://api.runpod.io/v2/openapi.json (version 2.0.0, read 2026-11-07). The pod body: Community
Cloud, `NVIDIA A100 80GB PCIe` × 1 on a host with CUDA ≥ 12.8, image
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 40 GB container disk, 80 GB persistent volume at
`/workspace`, ports `22/tcp` and `8888/http`, our public key as `PUBLIC_KEY`. RunPod's v1 API
(`https://rest.runpod.io/v1/pods`) is still documented as a fallback if v2 changes.

### 2. Upload the code and data

```bash
POD=root@<host>; PORT=<port>
ssh -p $PORT $POD "mkdir -p /workspace/Thai-QGen/data/sft"
scp -P $PORT -r runpod $POD:/workspace/Thai-QGen/
scp -P $PORT data/sft/train.jsonl data/sft/val.jsonl $POD:/workspace/Thai-QGen/data/sft/
```

### 3. Set up (on the pod, ~5 min)

```bash
ssh -p $PORT $POD
cd /workspace/Thai-QGen && bash training/runpod/setup.sh && source /workspace/venv/bin/activate
```

### 4. Measure first (on the pod, ~2 min)

```bash
python training/runpod/train_lora.py --train data/sft/train.jsonl --val data/sft/val.jsonl --out runs/smoke --smoke \
    --revision ce0a7416fe82d4404b2b4a253ce3ac095ab1252c
python -c "import json; s=json.load(open('runs/smoke/train_summary.json')); print(s['train'])"
```

`tokens_per_s` and `peak_gpu_mem_gb` give the real speed and the headroom for a larger batch size.
The smoke run trains on rows spread over every source, language and item count, so the speed
includes the long Thai multi-item rows. (`--revision` is also the default for the Typhoon base.)

### 5. Train (on the pod)

```bash
nohup python training/runpod/train_lora.py --train data/sft/train.jsonl --val data/sft/val.jsonl \
    --out runs/lora-typhoon --revision ce0a7416fe82d4404b2b4a253ce3ac095ab1252c --merge \
    > runs/lora-typhoon.log 2>&1 &
tail -f runs/lora-typhoon.log          # Ctrl+C stops tail, not training
```

`nohup` keeps training alive if SSH drops. Output: `runs/lora-typhoon/adapter/`, `merged/`,
`train_summary.json` (losses, eval loss and perplexity for all of val and per source and language,
tokens/s, seconds per stage, versions), `rendered_example.txt` (one row per stratum). If the merge fails after training, rerun only it with `--merge-only`.

### 6. Export to GGUF (on the pod, ~10–15 min, CPU)

```bash
bash training/runpod/export_gguf.sh runs/lora-typhoon/merged runs/lora-typhoon/gguf qgen-typhoon-sft
# optional, for the scorecard: the untouched base through the same pipeline
hf download typhoon-ai/typhoon2.5-qwen3-4b --revision ce0a7416fe82d4404b2b4a253ce3ac095ab1252c \
    --local-dir /workspace/typhoon-base
OUTTYPE=bf16 bash training/runpod/export_gguf.sh /workspace/typhoon-base runs/base-gguf typhoon-base   # base is bf16
```

The script checks that `tokenizer.chat_template` made it into the GGUF and writes `Modelfile`
(Q4_K_M), `Modelfile.Q8_0` and `SHA256SUMS`.

### 7. Download (local Git Bash)

```bash
mkdir -p runs/lora-typhoon
REMOTE=/workspace/Thai-QGen/runs/lora-typhoon
for f in qgen-typhoon-sft-Q4_K_M.gguf qgen-typhoon-sft-Q8_0.gguf Modelfile Modelfile.Q4_K_M Modelfile.Q8_0 SHA256SUMS; do
    scp -P $PORT "$POD:$REMOTE/gguf/$f" runs/lora-typhoon/
done
scp -P $PORT -r "$POD:$REMOTE/adapter" "$POD:$REMOTE/train_summary.json" runs/lora-typhoon/
(cd runs/lora-typhoon && sha256sum -c SHA256SUMS --ignore-missing)
```

This skips `qgen-typhoon-sft-f16.gguf` (8 GB); fetch it only to quantize again locally.

### 8. Import into Ollama and check the template (local)

```bash
cd runs/lora-typhoon
ollama create qgen-typhoon-sft -f Modelfile
ollama create qgen-typhoon-sft:q8 -f Modelfile.Q8_0
cd ../..
uv run python training/check_sft_data.py --train data/sft/train.jsonl \
    --template-only --ollama-model qgen-typhoon-sft --live-ollama --require-template-match
```

The last command must end in `OK`: Ollama then feeds the model exactly the prompt it was trained on.
Its live sample is the first train row's prompt (excerpt and slot lines included), and only a live
`match` counts: a `length-match` (same prompt length, different greedy output) is retried once.

### 9. Terminate (do not skip)

```bash
uv run python training/runpod/launch.py terminate <pod-id>        # asks you to type the id
uv run python training/runpod/launch.py list                      # should list nothing
```

Terminating deletes the pod's `/workspace` volume too (Community Cloud has no network volumes), so
download first. A stopped pod still bills its volume; a running one bills the GPU.

## Time and cost estimate

Prices from runpod.io/pricing dated 2026-10-28 (unchanged on the page updated 2026-11-04),
Community Cloud, per GPU-hour: **A100 80GB PCIe $1.19**, **H100 SXM $2.69**, **RTX 4090 $0.34**.
(The A100 SXM lists at $1.39/h.) Disk adds $0.10/GB/month while running: for a 120 GB volume
that is $0.0164/h, about $0.02-0.03 per run over the 1.3-1.6 billed hours.

Throughput is an estimate, not a measurement: LoRA training costs about 6 × 4.0B = 24 GFLOP per
token (forward, recomputed forward under gradient checkpointing, activation gradients; the frozen
base has no weight gradients), at 30–45% of bf16 peak on A100 (312 TFLOPS) and RTX 4090 (165), and
25–40% on H100 SXM (989). The 4090 also loses speed to its 24 GB (batch 1–2). Step 4 measures the
real number in two minutes; scale the table by it.

| GPU (Community) | Tokens/s (est.) | 3M tokens | 6M tokens | 12M (6M × 2 epochs) | Billed for 3M / 6M / 12M | Cost 3M / 6M / 12M |
|---|---|---|---|---|---|---|
| A100 80GB PCIe, $1.19/h | 3,500–5,500 | 9–14 min | 18–29 min | 36–57 min | 0.8–0.9 h / 1.0–1.2 h / 1.3–1.6 h | **$1.0–1.1 / $1.2–1.4 / $1.5–1.9** |
| H100 SXM, $2.69/h | 8,000–14,000 | 4–6 min | 7–13 min | 14–25 min | 0.7–0.8 h / 0.8–0.9 h / 0.9–1.1 h | $2.0–2.1 / $2.1–2.4 / $2.4–2.9 |
| RTX 4090, $0.34/h | 1,500–2,500 | 20–33 min | 40–67 min | 80–133 min | 1.0–1.2 h / 1.3–1.8 h / 2.0–2.9 h | $0.3–0.4 / $0.5–0.6 / $0.7–1.0 |

"Tokens" are tokens processed (dataset tokens per epoch × epochs; `check_sft_data.py` prints the
first). "Billed" adds about 40 minutes that do not depend on the GPU: pod start and image pull
(3–5 min), `setup.sh` (5), the on-pod smoke step (2), evaluation (about 5% of training), merge (2),
`export_gguf.sh` (10–15) and the download while the pod waits (~10).

**Measured on the first run: RTX 6000 Ada 48 GB, $0.74/h.** 1,465 tokens/s, so the
2.17M tokens (1.08M × 2 epochs) took 24.7 min with 12.9 GB peak GPU memory; the fixed part was much
shorter than estimated (setup 54 s, smoke 54 s, merge 11 s, both exports about 4 min, download about
10 min), and the whole pod session was 52 minutes, about $0.65. The A100 PCIe had no capacity at
launch time; at the table's 3,500–5,500 tokens/s it would have finished training in 7–10 min but cost about
$0.80–0.90 for the session, so the RTX 6000 Ada is now `launch.py`'s first choice.

**Recommendation: RTX 6000 Ada (48 GB) on Community Cloud, A100 80GB as the fallback.** bf16 LoRA at
4096 tokens fits with batch 4, no 4-bit needed, under $1 per run. The H100 trains 2–3× faster, but
the fixed minutes dominate a job this small, so it costs more. The 4090 is the cheapest per hour but
needs batch 1–2 (and maybe `--load-in-4bit`) in its 24 GB.

## Where to tune

Every knob is a named constant with a docstring at the top of `train_lora.py`.

| Symptom | Where to look | Knob |
|---|---|---|
| Eval loss rises while train loss falls (overfitting) | `train_summary.json` → `log_history`; watch `eval_selfgen_th_loss` (Thai), not only `eval_all_loss` | fewer `--epochs`, lower `--lr`, higher `--dropout`, more data |
| Both losses stay high | same | higher `--rank`/`--alpha` (keep alpha = 2r), more epochs |
| Fine-tuned model writes broken JSON or chats | `training/cards/chat_template.md`, `rendered_example.txt` | the Ollama template (step 8 must pass); the loss boundary check |
| Out of memory | `peak_gpu_mem_gb` | lower `--batch-size` and raise `--grad-accum` (same effective batch), `--load-in-4bit`, `--max-length` |
| Training slow | `tokens_per_s`, `stage_seconds` | raise `--batch-size`, `--no-gradient-checkpointing` on 80 GB, `TRAIN_SAMPLING_STRATEGY` (length grouping cuts padding) |
| Inference slow | the speed table | Q4_K_M vs Q8_0, the shorter `style="short"` prompt the model is trained with |
| Fine-tuned GGUF behaves less tuned than the adapter | merge precision | `SAVE_DTYPE` / `--save-dtype` and `OUTTYPE`: we merge in fp32 and save float16, because bf16 rounds part of the LoRA update away. Measured on the smoke model, merged vs base + adapter logits differ by at most 0.034 (float16, 99.5% same top token) vs 1.18 (bf16, 96.7%) |

## CPU smoke test

`train_lora.py --smoke --merge` ran end to end on a CPU-only workstation, in a separate venv
(`<venv-dir>`, Python 3.12.13), outside the project environment:

```bash
uv venv <venv-dir> --python 3.12
uv pip install --python <venv-dir>/Scripts/python.exe torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python <venv-dir>/Scripts/python.exe transformers peft trl datasets accelerate
# (resolved to the versions now pinned in requirements.txt / constraints.txt; to reproduce exactly:
#  -r training/runpod/requirements.txt -c training/runpod/constraints.txt, without bitsandbytes on CPU)
uv run python training/runpod/make_smoke_data.py --out runs/smoke                    # 24 train + 8 val records, TH + EN
<venv-dir>/Scripts/python.exe training/runpod/train_lora.py --base Qwen/Qwen3-0.6B \
    --train runs/smoke/train.jsonl --val runs/smoke/val.jsonl --out runs/smoke/out --smoke --merge \
    --batch-size 2 --grad-accum 2
```

| | |
|---|---|
| Base | `Qwen/Qwen3-0.6B` (0.6B; 20.2M trainable LoRA params of 616M, r=32, all linear layers) |
| Steps | 5 optimizer steps × 4 records, sequences ≤ 512 tokens, fp32 on CPU |
| Train loss | 1.374 → 0.508 over the 5 steps (mean 0.898) |
| Val loss | 0.499 (perplexity 1.65), token accuracy 0.88 |
| Speed | 36 tokens/s (6,250 non-padding tokens in 175 s) |
| Wall time | 228 s for the whole process (216 s inside the script): load model 24 s, train 175 s, eval 12 s, save adapter 0.2 s, merge 3.8 s |
| Output | `adapter/` (81 MB, PEFT safetensors), `merged/` (1.19 GB float16 safetensors + the base's config and tokenizer files), `train_summary.json`, `rendered_example.txt` |
| Merge check | merged model vs base + adapter on a 214-token val record: max logit difference 0.034, same top token at 99.5% of positions (the adapter itself moves logits by up to 23.8) |
| Template check | prefix rule held on 24/24 records; the Qwen3-0.6B template inserted `<think>\n\n</think>\n\n` before every completion (expected for a hybrid-thinking base; Typhoon inserts nothing) |

Exact versions: torch 2.14.1+cpu, transformers 5.22.2, peft 0.21.2, trl 1.17.1, datasets 5.1.0,
accelerate 1.15.0, tokenizers 0.23.3, safetensors 0.8.0, huggingface-hub 2.4.0 (all transitive
versions in `constraints.txt`). Three runs with the same seed gave identical losses; their wall
times were 241, 234 and 216 s inside the script (the CPU was shared with other processes).

Not covered by the smoke test: CUDA, bf16, `--load-in-4bit` (bitsandbytes needs a GPU),
`export_gguf.sh` (llama.cpp conversion and quantization were not run on the CPU-only workstation), and
`launch.py` beyond `--dry-run`. The production run in training/cards/finetune_run.md exercised them.
