"""
LoRA fine-tune of the question generator with TRL's SFTTrainer, on a RunPod GPU (or a CPU smoke run).

    python training/runpod/train_lora.py --train data/sft/train.jsonl --val data/sft/val.jsonl --out runs/lora-typhoon --merge
    python training/runpod/train_lora.py --base Qwen/Qwen3-0.6B --train runs/smoke/train.jsonl \
        --val runs/smoke/val.jsonl --out runs/smoke/out --smoke --merge          # CPU, about a minute

Data: the TRL conversational prompt-completion files from docs/design/design.md ("Training data"). Each
line has `prompt` (system + user messages), `completion` (one assistant message whose content is
the GeneratedSet JSON), `source` and `passage_id`. The loss is on the completion only: TRL renders
the prompt with the generation prompt and the prompt + completion without it, and masks the
common prefix. Run training/check_sft_data.py on the files first.

Chat template: we train with the base model's own Hugging Face template (TRL's default when
assistant_only_loss is off). Typhoon 2.5 is a non-thinking instruct model whose template never
adds or strips `<think>` blocks, so the prompt we train on is exactly `<|im_start|>system ...
<|im_end|><|im_start|>user ...<|im_end|><|im_start|>assistant\n`. export_gguf.sh gives Ollama the
same format (training/cards/chat_template.md compares them). Before training, this script checks on a
sample spread over every (source, language) stratum and item count (spread_sample) that the
prompt render is a prefix of the full render, and records whatever the template inserts before
the completion (an empty think block for hybrid-thinking bases such as Qwen/Qwen3-0.6B). --smoke
trains on such a spread sample too, so its tokens/s covers Thai and multi-item rows.

Eval loss is reported for the whole val file and for each (source, language) stratum in it
(eval_<source>_<lang>_loss), so the Thai number is visible on its own, not averaged into SciQ.

Output, under --out:
    adapter/              LoRA adapter + tokenizer (PEFT format)
    merged/               with --merge: base + adapter merged (float16 safetensors, SAVE_DTYPE) plus
                          the base's config and tokenizer files, for export_gguf.sh
    train_summary.json    arguments, data stats, losses (per stratum too), tokens/s, wall time per
                          stage, versions
    rendered_example.txt  one training record per stratum exactly as the model sees it

This file runs outside the qgen project environment (training/runpod/requirements.txt), so it imports
nothing from qgen.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_BASE = "typhoon-ai/typhoon2.5-qwen3-4b"
"""Base model: Typhoon 2.5 (Qwen3 4B, Apache-2.0), safetensors bf16, ~8 GB."""

DEFAULT_REVISION = "ce0a7416fe82d4404b2b4a253ce3ac095ab1252c"
"""Pinned commit of DEFAULT_BASE (setup.sh downloads the same one), so the smoke run, training and
the merge all use the weights we checked; another --base gets its default branch unless --revision."""

DEFAULT_EPOCHS = 2
"""Passes over the train file. More epochs lower train loss; watch eval loss for overfitting."""

DEFAULT_LEARNING_RATE = 2e-4
"""Peak AdamW learning rate. Typical LoRA range 1e-4..3e-4; lower it if eval loss rises early."""

DEFAULT_LORA_RANK = 32
"""LoRA rank r: adapter capacity. 16 is often enough for a format skill; 64 for more content."""

DEFAULT_LORA_ALPHA = 64
"""LoRA alpha; the update is scaled by alpha / r (here 2.0). Keep alpha = 2r when changing r."""

DEFAULT_LORA_DROPOUT = 0.05
"""Dropout on the LoRA input; regularizes small datasets. 0 is fine for large ones."""

LORA_TARGET_MODULES = "all-linear"
"""Which layers get adapters: every linear layer except the output head (q/k/v/o and MLP)."""

DEFAULT_MAX_LENGTH = 4096
"""Longest record in tokens. Longer records are truncated at the end, cutting the answer, so the
script refuses them outside --smoke; check_sft_data.py reports the distribution."""

DEFAULT_BATCH_SIZE = 4
"""Records per device per step. Raise it until GPU memory is ~80% used; it drives speed."""

DEFAULT_GRAD_ACCUM = 4
"""Steps whose gradients are summed per optimizer update; effective batch = batch * grad_accum."""

WARMUP_FRACTION = 0.03
"""Share of the optimizer steps spent warming the learning rate up from 0."""

LR_SCHEDULER = "cosine"
"""Learning-rate decay after warmup."""

EVALS_PER_RUN = 8
"""How many times val loss is measured during training (plus once at the end)."""

LOGGING_STEPS = 10
"""Optimizer steps between train-loss log lines."""

TRAIN_SAMPLING_STRATEGY = "group_by_length"
"""Batches records of similar length together, so less compute goes to padding (speed knob)."""

GRADIENT_CHECKPOINTING = True
"""Recompute activations in the backward pass: ~30% slower, much less memory. Turn off on 80 GB
GPUs with short records for speed."""

SEED = 0
"""Seed for data order, LoRA init and dropout."""

SMOKE_MAX_STEPS = 5
"""--smoke: optimizer steps."""

SMOKE_MAX_LENGTH = 512
"""--smoke: sequence cap, so a CPU run takes about a minute."""

SMOKE_MAX_ROWS = 32
"""--smoke: train/val records used."""

TEMPLATE_CHECK_ROWS = 64
"""Records whose prompt/full renders are compared before training, spread over the strata."""

KEEP_COLUMNS = ("prompt", "completion")
"""Columns handed to TRL; source, lang and passage_id stay in our files only."""

MERGE_DTYPE = "float32"
"""Precision of the merge arithmetic (W + B·A·alpha/r). fp32 keeps the small LoRA update from being
rounded away before the single cast to SAVE_DTYPE; it needs ~16 GB of memory for the 4B model."""

SAVE_DTYPE = "float16"
"""dtype of the merged safetensors (--save-dtype). bf16 keeps 8 mantissa bits and rounds away part
of the small LoRA update; float16 keeps 10. Measured on the smoke model: logits of merged vs base +
adapter differ by at most 0.034 with float16 (99.5% same argmax) and 1.18 with bfloat16 (96.7%).
export_gguf.sh converts with OUTTYPE=f16 to match; the weights fit fp16's range."""

BASE_FILES_FOR_EXPORT = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
    "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
)
"""Files copied unchanged from the base repo into merged/. LoRA changes no config or tokenizer,
and transformers 5 rewrites them in a newer layout (rope_parameters, extra_special_tokens as a
list) that llama.cpp's converter, which pins transformers 4.57, may misread."""


@dataclass
class StageTimer:
    """
    Wall-clock seconds per stage, for the summary's latency breakdown.

    @param seconds stage name -> seconds, in the order the stages ran
    """

    seconds: dict[str, float] = field(default_factory=dict)

    def run(self, name: str, fn, *args, **kwargs):
        """
        Runs one stage and records how long it took.

        @param name stage name in the summary
        @param fn the stage
        @param args positional arguments passed to fn
        @param kwargs keyword arguments passed to fn
        @return whatever fn returns
        """
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.seconds[name] = round(time.perf_counter() - start, 2)


def read_records(path: Path, limit: int | None = None) -> list[dict]:
    """
    Reads prompt-completion records from a JSONL file.

    @param path the JSONL file
    @param limit keep only a spread_sample of this many records, or None for all
    @return records with the KEEP_COLUMNS fields plus "stratum" ("<source>/<lang>", "unknown"
            when the row doesn't say) and "n_items" (items in the completion, 0 if unreadable)
    @throws ValueError if a line lacks prompt or completion
    @throws OSError if the file can't be read
    """
    records = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in KEEP_COLUMNS if k not in row]
            if missing:
                raise ValueError(f"{path}:{line_no} has no {missing}; run training/check_sft_data.py")
            record = {k: row[k] for k in KEEP_COLUMNS}
            known = row.get("source") and row.get("lang")
            record["stratum"] = f"{row['source']}/{row['lang']}" if known else "unknown"
            record["n_items"] = _count_items(row["completion"])
            records.append(record)
    return records if limit is None else spread_sample(records, limit)


def _count_items(completion: list[dict]) -> int:
    """
    @param completion the completion messages
    @return how many items the assistant's JSON holds, or 0 if it can't be read
    """
    try:
        return len(json.loads(completion[0]["content"])["items"])
    except (ValueError, KeyError, IndexError, TypeError):
        return 0


def spread_sample(records: list[dict], n: int) -> list[dict]:
    """
    Picks records spread over every (stratum, item count) group, round robin, in file order.

    build_sft.py writes rows shuffled, but a file in source order would otherwise give a template
    check or smoke run of English one-item rows only.

    @param records records from read_records
    @param n how many to pick
    @return at most n records, deterministically chosen
    """
    groups: dict[tuple[str, int], list[dict]] = {}
    for record in records:
        groups.setdefault((record["stratum"], record["n_items"]), []).append(record)
    queues = [groups[key] for key in sorted(groups)]
    picked: list[dict] = []
    depth = 0
    while len(picked) < n and any(depth < len(queue) for queue in queues):
        picked += [queue[depth] for queue in queues if depth < len(queue)][: n - len(picked)]
        depth += 1
    return picked


def render_pair(tokenizer, record: dict) -> tuple[str, str]:
    """
    Renders a record the way TRL does: the prompt with the generation prompt, then the whole thing.

    @param tokenizer the base model's tokenizer (its chat template is used)
    @param record one prompt-completion record
    @return (prompt render, full render)
    """
    prompt_text = tokenizer.apply_chat_template(record["prompt"], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(record["prompt"] + record["completion"], tokenize=False)
    return prompt_text, full_text


def check_template(tokenizer, records: list[dict]) -> dict[str, Any]:
    """
    Checks that the completion-only loss boundary is where we expect it.

    @param tokenizer the base model's tokenizer
    @param records records to check (a spread_sample of TEMPLATE_CHECK_ROWS is used)
    @return how many records were checked and from which strata, how many renders broke the prefix
            rule, and what the template inserts between the prompt and the completion text
    """
    inserted: dict[str, int] = {}
    broken = 0
    sample = spread_sample(records, TEMPLATE_CHECK_ROWS)
    for record in sample:
        prompt_text, full_text = render_pair(tokenizer, record)
        if not full_text.startswith(prompt_text):
            broken += 1
            continue
        after = full_text[len(prompt_text):]
        at = after.find(record["completion"][0]["content"])
        key = after[:at] if at >= 0 else "<completion rewritten>"
        inserted[key] = inserted.get(key, 0) + 1
    strata: dict[str, int] = {}
    for record in sample:
        strata[record["stratum"]] = strata.get(record["stratum"], 0) + 1
    return {"checked": len(sample), "strata": strata, "prefix_broken": broken,
            "inserted_before_completion": inserted}


def eval_datasets(val_records: list[dict]) -> dict[str, list[dict]]:
    """
    Splits val into the sets eval loss is reported for.

    @param val_records val records from read_records
    @return {"all": every record} plus one entry per stratum ("sciq_en", "selfgen_th", ...) when
            there is more than one; Trainer names the losses eval_<name>_loss
    """
    sets = {"all": val_records}
    strata = sorted({r["stratum"] for r in val_records})
    if len(strata) > 1:
        for stratum in strata:
            sets[stratum.replace("/", "_")] = [r for r in val_records if r["stratum"] == stratum]
    return sets


def token_lengths(tokenizer, records: list[dict]) -> list[tuple[int, int]]:
    """
    Counts tokens per record as TRL will: the prompt with the generation prompt, and the full render.

    @param tokenizer the base model's tokenizer
    @param records the records
    @return (prompt tokens, full tokens) per record
    """
    lengths = []
    for record in records:
        prompt = tokenizer.apply_chat_template(
            record["prompt"], tokenize=True, return_dict=True, add_generation_prompt=True
        )["input_ids"]
        full = tokenizer.apply_chat_template(
            record["prompt"] + record["completion"], tokenize=True, return_dict=True
        )["input_ids"]
        lengths.append((len(prompt), len(full)))
    return lengths


def length_summary(lengths: list[tuple[int, int]], max_length: int) -> dict[str, Any]:
    """
    Summarizes token lengths for the training summary.

    @param lengths (prompt tokens, full tokens) per record
    @param max_length the truncation length
    @return totals, the longest record, a p95, and how many records exceed max_length
    """
    if not lengths:
        return {"records": 0}
    full = sorted(f for _, f in lengths)
    completion = sum(f - p for p, f in lengths)
    return {
        "records": len(lengths),
        "tokens": sum(full),
        "completion_tokens": completion,
        "mean": round(sum(full) / len(full), 1),
        "p95": full[min(len(full) - 1, math.ceil(0.95 * len(full)) - 1)],
        "max": full[-1],
        "over_max_length": sum(f > max_length for f in full),
    }


def library_versions() -> dict[str, str]:
    """
    @return versions of Python and the training libraries, plus the GPU and CUDA if present
    """
    import importlib.metadata as md

    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "transformers", "peft", "trl", "datasets", "accelerate", "bitsandbytes",
                    "tokenizers", "safetensors", "huggingface-hub"):
        try:
            versions[package] = md.version(package)
        except md.PackageNotFoundError:
            versions[package] = "not installed"
    import torch

    if torch.cuda.is_available():
        versions["cuda"] = torch.version.cuda or "?"
        versions["gpu"] = torch.cuda.get_device_name(0)
    else:
        versions["gpu"] = "none (CPU)"
    return versions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    @param argv command-line arguments, or None for sys.argv
    @return the parsed arguments
    """
    p = argparse.ArgumentParser(description="LoRA SFT of the question generator (TRL + PEFT).")
    p.add_argument("--base", default=DEFAULT_BASE, help="HF repo id or local directory of the base model")
    p.add_argument("--revision", default=None,
                   help=f"HF revision (commit) of --base; default: {DEFAULT_REVISION} for {DEFAULT_BASE}")
    p.add_argument("--train", type=Path, help="train JSONL (prompt-completion)")
    p.add_argument("--val", type=Path, help="val JSONL (prompt-completion)")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--epochs", type=float, default=DEFAULT_EPOCHS)
    p.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    p.add_argument("--rank", type=int, default=DEFAULT_LORA_RANK)
    p.add_argument("--alpha", type=int, default=DEFAULT_LORA_ALPHA)
    p.add_argument("--dropout", type=float, default=DEFAULT_LORA_DROPOUT)
    p.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None,
                   help="bf16 training (default: on if the GPU supports it, off on CPU)")
    p.add_argument("--load-in-4bit", action="store_true", help="QLoRA: 4-bit NF4 base (small GPUs; needs bitsandbytes)")
    p.add_argument("--merge", action="store_true", help="also save base+adapter merged as safetensors (--save-dtype)")
    p.add_argument("--merge-only", action="store_true", help="skip training; merge OUT/adapter into OUT/merged")
    p.add_argument("--save-dtype", choices=["bfloat16", "float16", "float32"], default=SAVE_DTYPE,
                   help="dtype of the merged weights (see SAVE_DTYPE)")
    p.add_argument("--smoke", action="store_true",
                   help=f"{SMOKE_MAX_STEPS} steps, {SMOKE_MAX_LENGTH}-token sequences, {SMOKE_MAX_ROWS} records")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=GRADIENT_CHECKPOINTING)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)
    if not args.merge_only and not (args.train and args.val):
        p.error("--train and --val are required unless --merge-only")
    if args.revision is None and args.base == DEFAULT_BASE:
        args.revision = DEFAULT_REVISION
    return args


def merge_only(args: argparse.Namespace) -> int:
    """
    Merges an adapter trained earlier and records the merge in train_summary.json.

    @param args parsed arguments (--base, --revision, --out)
    @return 0 on success, 2 if OUT/adapter is missing
    """
    adapter_dir = args.out / "adapter"
    if not (adapter_dir / "adapter_config.json").is_file():
        print(f"no adapter in {adapter_dir}", file=sys.stderr)
        return 2
    started = time.perf_counter()
    merged = merge_adapter(args.base, args.revision, adapter_dir, args.out / "merged", args.save_dtype)
    merged["seconds"] = round(time.perf_counter() - started, 2)
    summary_path = args.out / "train_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    summary["merged"] = merged
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(merged, indent=2))
    return 0


def build_trainer(args: argparse.Namespace, tokenizer, train_records: list[dict], val_records: list[dict],
                  max_length: int, use_bf16: bool):
    """
    Builds the SFTTrainer with a LoRA adapter on every linear layer.

    @param args parsed arguments
    @param tokenizer the base model's tokenizer
    @param train_records train records (prompt, completion)
    @param val_records val records; eval loss is reported for all of them and per stratum
    @param max_length truncation length in tokens
    @param use_bf16 whether to train in bf16
    @return the trainer, ready to train
    @throws ImportError if --load-in-4bit is set and bitsandbytes is missing
    """
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model_init_kwargs: dict[str, Any] = {"dtype": dtype, "attn_implementation": "sdpa"}
    if args.revision:
        model_init_kwargs["revision"] = args.revision
    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        )

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    smoke = args.smoke
    config = SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        model_init_kwargs=model_init_kwargs,
        num_train_epochs=args.epochs,
        max_steps=SMOKE_MAX_STEPS if smoke else -1,
        learning_rate=args.lr,
        lr_scheduler_type=LR_SCHEDULER,
        warmup_steps=WARMUP_FRACTION,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.gradient_checkpointing,
        bf16=use_bf16,
        fp16=False,
        max_length=max_length,
        completion_only_loss=True,
        packing=False,
        train_sampling_strategy=TRAIN_SAMPLING_STRATEGY,
        eval_strategy="no" if smoke else "steps",
        eval_steps=None if smoke else 1 / EVALS_PER_RUN,
        save_strategy="no" if smoke else "epoch",
        save_total_limit=2,
        logging_steps=1 if smoke else LOGGING_STEPS,
        logging_first_step=True,
        include_num_input_tokens_seen="non_padding",
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0 if smoke else 2,
    )
    columns = {k: [r[k] for r in train_records] for k in KEEP_COLUMNS}
    eval_sets = {
        name: Dataset.from_dict({k: [r[k] for r in records] for k in KEEP_COLUMNS})
        for name, records in eval_datasets(val_records).items()
    }
    return SFTTrainer(
        model=args.base,
        args=config,
        train_dataset=Dataset.from_dict(columns),
        eval_dataset=eval_sets,
        processing_class=tokenizer,
        peft_config=lora,
        quantization_config=quantization_config,
    )


def base_model_dir(base: str, revision: str | None) -> Path:
    """
    Finds the base model's files on disk, downloading the small ones if needed.

    @param base base model repo id or local directory
    @param revision base revision, or None
    @return the local directory holding the base repo's config and tokenizer files
    """
    if Path(base).is_dir():
        return Path(base)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(base, revision=revision, allow_patterns=list(BASE_FILES_FOR_EXPORT)))


def _set_config_dtype(config_path: Path, dtype: str) -> None:
    """
    Records the saved dtype in the copied base config, so loaders and converters see the truth.

    @param config_path merged/config.json
    @param dtype torch dtype name of the saved weights
    """
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ("torch_dtype", "dtype"):
        if key in config:
            config[key] = dtype
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def merge_adapter(base: str, revision: str | None, adapter_dir: Path, merged_dir: Path,
                  save_dtype: str = SAVE_DTYPE) -> dict[str, Any]:
    """
    Reloads the base in MERGE_DTYPE, applies the adapter, merges it into the weights and saves
    safetensors in save_dtype.

    Merging into a 4-bit base would bake quantization error into the weights, so the base is
    always reloaded at full precision here, whatever the training precision was. The config and
    tokenizer files are then copied unchanged from the base (BASE_FILES_FOR_EXPORT), so merged/
    looks like the base repo with new weights, chat_template.jinja included.

    @param base base model repo or directory
    @param revision base revision, or None
    @param adapter_dir the saved adapter
    @param merged_dir where to write the merged model
    @param save_dtype torch dtype name of the saved weights ("bfloat16", "float16" or "float32")
    @return the saved files, which of them came from the base, the dtype, and the total size in bytes
    """
    import shutil

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    device_map = "auto" if torch.cuda.is_available() else None
    merge_dtype = getattr(torch, MERGE_DTYPE)
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype=merge_dtype, device_map=device_map)
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()
    model = model.to(getattr(torch, save_dtype))
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir))
    del model
    gc.collect()

    source = base_model_dir(base, revision)
    copied = []
    for name in BASE_FILES_FOR_EXPORT:
        if (source / name).is_file():
            shutil.copyfile(source / name, merged_dir / name)
            copied.append(name)
    if "chat_template.jinja" not in copied:
        # older repos keep the template inside tokenizer_config.json, which was copied above
        print("note: base has no chat_template.jinja; the converter reads tokenizer_config.json", file=sys.stderr)
    files = sorted(p.name for p in merged_dir.iterdir())
    size = sum(p.stat().st_size for p in merged_dir.iterdir() if p.is_file())
    if save_dtype != "bfloat16":
        _set_config_dtype(merged_dir / "config.json", save_dtype)
    return {"dir": str(merged_dir), "files": files, "copied_from_base": copied, "dtype": save_dtype, "bytes": size}


def main(argv: list[str] | None = None) -> int:
    """
    Trains the adapter, evaluates it on val, optionally merges, and writes train_summary.json.

    @param argv command-line arguments, or None for sys.argv
    @return 0 on success, 2 if the data would be truncated or the template check fails
    """
    args = parse_args(argv)
    if args.merge_only:
        return merge_only(args)
    import torch
    from transformers import AutoTokenizer

    timer = StageTimer()
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    use_bf16 = args.bf16 if args.bf16 is not None else bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    max_length = SMOKE_MAX_LENGTH if args.smoke else args.max_length
    limit = SMOKE_MAX_ROWS if args.smoke else None

    tokenizer = timer.run("load_tokenizer", AutoTokenizer.from_pretrained, args.base, revision=args.revision)
    train_records = read_records(args.train, limit)
    val_records = read_records(args.val, limit)
    template_check = timer.run("check_template", check_template, tokenizer, train_records)
    train_lengths = timer.run("count_tokens", token_lengths, tokenizer, train_records)
    val_lengths = token_lengths(tokenizer, val_records)
    data = {
        "train": length_summary(train_lengths, max_length),
        "val": length_summary(val_lengths, max_length),
        "template": template_check,
    }
    examples = []
    for stratum in sorted({r["stratum"] for r in train_records}):
        record = next(r for r in spread_sample(train_records, len(train_records))
                      if r["stratum"] == stratum)
        prompt_text, full_text = render_pair(tokenizer, record)
        examples.append(f"##### {stratum}, {record['n_items']} item(s)\n"
                        f"=== prompt (generation prompt included; no loss) ===\n{prompt_text}"
                        f"=== completion (loss) ===\n{full_text[len(prompt_text):]}\n")
    (args.out / "rendered_example.txt").write_text("\n".join(examples), encoding="utf-8")
    print(json.dumps(data, indent=2, ensure_ascii=False))
    if template_check["prefix_broken"]:
        print("prompt render is not a prefix of the full render; the loss mask would be wrong", file=sys.stderr)
        return 2
    over = data["train"]["over_max_length"] + data["val"]["over_max_length"]
    if over and not args.smoke:
        print(f"{over} records exceed --max-length {max_length}; raise it or drop them", file=sys.stderr)
        return 2

    trainer = timer.run("load_model", build_trainer, args, tokenizer, train_records, val_records, max_length, use_bf16)
    trainable, total = trainer.model.get_nb_trainable_parameters()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_output = timer.run("train", trainer.train)
    eval_metrics = timer.run("evaluate", trainer.evaluate)
    adapter_dir = args.out / "adapter"
    timer.run("save_adapter", trainer.save_model, str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    train_seconds = timer.seconds["train"]
    tokens_seen = int(trainer.state.num_input_tokens_seen or 0)
    summary: dict[str, Any] = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "effective": {
            "max_length": max_length,
            "bf16": use_bf16,
            "effective_batch": args.batch_size * args.grad_accum,
            "lora_target_modules": LORA_TARGET_MODULES,
            "train_sampling_strategy": TRAIN_SAMPLING_STRATEGY,
            "trainable_params": trainable,
            "total_params": total,
        },
        "data": data,
        "chat_template_sha256": hashlib.sha256((tokenizer.chat_template or "").encode()).hexdigest(),
        "train": {
            "global_steps": trainer.state.global_step,
            "train_loss": train_output.training_loss,
            "tokens_seen_non_padding": tokens_seen,
            "tokens_per_s": round(tokens_seen / train_seconds, 1) if train_seconds else None,
            "train_runtime_s": train_seconds,
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
        },
        "eval": eval_metrics,
        "eval_perplexity": {
            key.removeprefix("eval_").removesuffix("_loss"): round(math.exp(value), 3)
            for key, value in eval_metrics.items() if key.endswith("_loss")
        },
        "log_history": trainer.state.log_history,
        "versions": library_versions(),
        "adapter_dir": str(adapter_dir),
    }

    if args.merge:
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        summary["merged"] = timer.run("merge", merge_adapter, args.base, args.revision, adapter_dir,
                                      args.out / "merged", args.save_dtype)

    summary["stage_seconds"] = timer.seconds
    summary["wall_s"] = round(time.perf_counter() - started, 2)
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("train", "eval", "stage_seconds", "wall_s")}, indent=2))
    print(f"wrote {args.out / 'train_summary.json'}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
