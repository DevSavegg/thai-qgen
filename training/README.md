# Training

Scripts that build the fine-tuning set for the question generator, the LoRA kit that trains it on
a rented GPU, and the cards that record each data build and run. Run every script from the
repository root with `uv run python training/<script>.py`; each one answers `--help`.

The training dependencies (`huggingface-hub`, `pyarrow`, `transformers`, `pyyaml`, `jinja2`) are
in the `training` group, which the default `uv sync` installs. A lean server install
(`uv sync --no-dev`) leaves them out.

## Data flow

```
data/test/lessons (frozen, never trained on)
        | titles, redirects, counterparts                   | titles, line hashes, 8-grams
        v                                                    v
fetch_passages.py -> data/sft/passages -> distill.py / distill_deepseek.py -> data/sft/items/*.jsonl -+
build_sciq.py ---------------------------------------------------------> data/sft/items/sciq.jsonl ---+
                                                                                                      v
                 build_sft.py: decontaminate -> dedupe -> split by passage -> short prompt + JSON completion
                                                                                                      |
                                           data/sft/train.jsonl, val.jsonl, training/cards/data_card.md
                                                                                                      |
                     check_sft_data.py -> runpod/ (LoRA on Typhoon 2.5 4B, merge, GGUF, Ollama)
```

Each training row asks for N items of one question type on one passage with the short prompt and
answers with the items as JSON. The 40 test lessons in `data/test/` are never trained on:
`fetch_passages.py` skips their titles and redirects, and `build_sft.py` drops any passage that
shares lines or 8-grams with them.

## Rebuild the data

Everything below writes to `data/sft/`, which is git-ignored. Run the steps in this order:

1. `uv run python training/fetch_passages.py` fetches Thai and English Wikipedia passages outside
   the test set (`data/sft/passages/`). Set `QGEN_CONTACT` first (see `.env.example`).
2. `uv run python training/build_sciq.py` reshapes SciQ into the item format
   (`data/sft/items/sciq.jsonl`) and drops OpenStax-marked passages by default.
3. Optional: `uv run python training/distill.py --lang th` lets Typhoon write items on the
   passages and keeps only items that pass every reject check
   (`data/sft/items/selfgen-<lang>.jsonl`). It is resumable; `--backend openai --base-url ...`
   runs the generator on a vLLM server.
4. `uv run python training/distill_deepseek.py --batch batch1` has `deepseek-v4-pro` write items of
   every question type and keeps those that pass the code checks and the verifier. This step calls
   a paid API (`DEEPSEEK_API_KEY`); per-batch caps are constants in the script, `--budget-usd` can
   only lower them, and `--dry-run` prints the plan without calling. Spend per batch is recorded
   in the git-ignored run summary (`runs/distill/summary-deepseek.json`).
5. `uv run python training/build_sft.py` decontaminates, deduplicates, checks, packs, splits by
   passage and writes `data/sft/train.jsonl`, `data/sft/val.jsonl` and
   [cards/data_card.md](cards/data_card.md) with a "Ready to train" verdict (exit code 2 while the
   set is not ready).
6. `uv run python training/check_sft_data.py --train data/sft/train.jsonl --val data/sft/val.jsonl --ollama-model none`
   validates the files against the chat template and the app's prompt before a GPU is rented.

`fetch_lessons.py` rebuilds the frozen test lessons in `data/test/lessons/` from
`data/test/topics.yaml`; the committed lessons are the reference copy.

## Licences

- Wikipedia passages: CC BY-SA 4.0. Each passage records its source URL and licence.
- SciQ (allenai/sciq): CC BY-NC 3.0. The training set and any weights trained on it are for
  non-commercial use only. Apart from short attributed excerpts in `tests/test_build_sciq.py`
  and the n-gram examples in [cards/data_card.md](cards/data_card.md), no SciQ text is committed.
- Items written by DeepSeek and Typhoon follow the terms of those models; see
  [cards/data_card.md](cards/data_card.md).

## Fine-tuning

The LoRA kit in [runpod/](runpod/) trains Typhoon 2.5 Qwen3 4B on a rented RunPod GPU, merges the
adapter, exports a Q4_K_M GGUF and writes an Ollama Modelfile. The runbook, with costs, settings
and the CPU smoke test, is [runpod/README.md](runpod/README.md).

Cards:

- [cards/data_card.md](cards/data_card.md): what the current set holds, its sources and licences,
  and the readiness rules. `build_sft.py` overwrites it.
- [cards/finetune_run.md](cards/finetune_run.md): the first production run, its measurements and
  the two kit fixes it needed.
- [cards/chat_template.md](cards/chat_template.md): the Hugging Face and Ollama chat templates
  compared for the base model. Re-run `check_sft_data.py` after every `ollama create`.

## Model artefacts

Model files are not stored in git. Keep them in a folder of your choice (below, `<artefact-dir>`):

| Folder | Holds | Ollama name |
|---|---|---|
| `<artefact-dir>/base-gguf/` | `Modelfile`, `SHA256SUMS` for the base model | `typhoon-base-ce0a` |
| `<artefact-dir>/lora-typhoon/` | first fine-tune: `adapter/`, `gguf/`, logs, `train_summary.json`, `rendered_example.txt` | `qgen-typhoon-sft` |
| `<artefact-dir>/lora-typhoon-v2/` | second fine-tune: `adapter/`, `qgen-typhoon-sft-Q4_K_M.gguf`, `Modelfile`, `SHA256SUMS`, `train_summary.json`, `rendered_example.txt` | `qgen-typhoon-sft:v2` |

To serve a fine-tune, run `ollama create qgen-typhoon-sft:v2 -f Modelfile` inside its folder. The
web app's "Fine-tuned Typhoon" setup uses `qgen-typhoon-sft`.

## Tests

```bash
uv run pytest training/tests -q
```

The tests use fakes for every model and network call.
