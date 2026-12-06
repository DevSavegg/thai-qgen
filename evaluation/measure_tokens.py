"""
Calibrates qgen.text.estimate_tokens() against the generator's real tokenizer.

    uv run python evaluation/measure_tokens.py                      # writes evaluation/reports/token_ratio.md
    uv run python evaluation/measure_tokens.py --tokenizer Qwen/Qwen3-4B-Instruct-2507
    uv run python evaluation/measure_tokens.py --gguf <the model blob that Ollama serves>

Steps:

1. Load the tokenizer of the generator (Typhoon 2.5 Qwen3 4B, the base of the GGUF that Ollama
   serves) with transformers.AutoTokenizer. Only tokenizer files are downloaded (set HF_HOME to
   choose the cache); no model weights and no PyTorch are needed.
2. Normalize each of the 40 test lessons with qgen.text.normalize and measure characters per
   token, per lesson and per language.
3. Suggest CHARS_PER_TOKEN values: the pooled ratio minus SAFETY_MARGIN, so the estimate errs
   towards too many tokens.
4. Check the values currently in backend/qgen/text.py on real chunks: chunk every lesson with
   chunk_lesson(max_tokens=1200), tokenize each chunk, and count how often the estimate is low.
5. Time chunk_lesson on the longest lesson of each language.
6. With --gguf, read the vocabulary and merges stored in the GGUF file that Ollama runs and
   compare them with the Hugging Face tokenizer, so we know the counts match what Ollama sees.

The test lessons are only measured here, never trained on.
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from qgen import text as qtext  # noqa: E402

LESSON_DIR = ROOT / "data" / "test" / "lessons"
REPORT = ROOT / "evaluation" / "reports" / "token_ratio.md"

GENERATOR_TOKENIZER = "typhoon-ai/typhoon2.5-qwen3-4b"
"""Hugging Face repo of the generator; the GGUF that Ollama serves
(typhoon-ai/typhoon2.5-qwen3-4b-gguf) is converted from it. Check with --gguf."""

FALLBACK_TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
"""Used if the generator repo can't be loaded; it has the same 151,669-token vocabulary as
Typhoon 2.5 Qwen3 4B (checked 2026-11-07)."""

SAFETY_MARGIN = 0.05
"""Fraction taken off the pooled ratio, so a chunk's estimate is rarely below its real size."""

CHECK_MAX_TOKENS = 1200
"""Chunk size used for the chunk-level check: the default of chunk_lesson()."""


@dataclass
class LessonCount:
    """
    Character and token counts for one normalized lesson.

    @param lesson_id the lesson's id
    @param lang "th" or "en"
    @param chars characters (code points) in the normalized text
    @param visible_chars qgen.text.visible_length of the text
    @param tokens tokenizer tokens, without special tokens
    @param text the normalized text
    """

    lesson_id: str
    lang: str
    chars: int
    visible_chars: int
    tokens: int
    text: str

    @property
    def ratio(self) -> float:
        """
        @return characters per token
        """
        return self.chars / self.tokens


def load_tokenizer(repo: str):
    """
    Loads a tokenizer, falling back to FALLBACK_TOKENIZER if the repo can't be loaded.

    @param repo Hugging Face repo id to try first
    @return (tokenizer, repo id actually used, note about the fallback or "")
    """
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(repo), repo, ""
    except Exception as error:  # any download or parse failure means: use the fallback
        note = f"{repo} could not be loaded ({type(error).__name__}); used {FALLBACK_TOKENIZER}."
        return AutoTokenizer.from_pretrained(FALLBACK_TOKENIZER), FALLBACK_TOKENIZER, note


_GGUF_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
    12: "<d",
}


def read_gguf_metadata(path: Path) -> dict:
    """
    Reads the key-value metadata at the start of a GGUF file (format version 2 or 3).

    Only the header is read, not the tensors, so this takes seconds even for a 2.5 GB file.

    @param path a .gguf file, e.g. a blob in Ollama's model store
    @return metadata key -> value; arrays become lists
    @throws ValueError if the file doesn't start with the GGUF magic
    """

    def read_string(handle) -> str:
        (length,) = struct.unpack("<Q", handle.read(8))
        return handle.read(length).decode("utf-8", errors="surrogateescape")

    def read_value(handle, value_type: int):
        if value_type == 8:
            return read_string(handle)
        if value_type == 9:
            (item_type,) = struct.unpack("<I", handle.read(4))
            (count,) = struct.unpack("<Q", handle.read(8))
            return [read_value(handle, item_type) for _ in range(count)]
        fmt = _GGUF_SCALARS[value_type]
        return struct.unpack(fmt, handle.read(struct.calcsize(fmt)))[0]

    metadata = {}
    with open(path, "rb") as handle:
        if handle.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        handle.read(4 + 8)  # format version, tensor count
        (pairs,) = struct.unpack("<Q", handle.read(8))
        for _ in range(pairs):
            key = read_string(handle)
            (value_type,) = struct.unpack("<I", handle.read(4))
            metadata[key] = read_value(handle, value_type)
    return metadata


def compare_gguf_tokenizer(path: Path, tokenizer) -> dict:
    """
    Compares the tokenizer stored in a GGUF file with a Hugging Face tokenizer.

    @param path the GGUF file
    @param tokenizer a transformers tokenizer
    @return pre-tokenizer name, token counts, mismatching ids, extra GGUF tokens, and whether the
            BPE merges are identical
    """
    metadata = read_gguf_metadata(path)
    gguf_tokens = metadata["tokenizer.ggml.tokens"]
    hf_tokens: dict[int, str] = {i: token for token, i in tokenizer.get_vocab().items()}
    shared = range(min(len(gguf_tokens), len(hf_tokens)))
    hf_merges = json.loads(tokenizer.backend_tokenizer.to_str())["model"]["merges"]
    hf_merges = [" ".join(m) if isinstance(m, list) else m for m in hf_merges]
    return {
        "pre": metadata.get("tokenizer.ggml.pre"),
        "gguf_tokens": len(gguf_tokens),
        "hf_tokens": len(hf_tokens),
        "mismatched_ids": sum(gguf_tokens[i] != hf_tokens.get(i) for i in shared),
        "extra_gguf_tokens": gguf_tokens[len(hf_tokens) :][:3],
        "merges": len(metadata["tokenizer.ggml.merges"]),
        "merges_identical": metadata["tokenizer.ggml.merges"] == hf_merges,
    }


def count_tokens(tokenizer, text: str) -> int:
    """
    @param tokenizer a transformers tokenizer
    @param text any text
    @return the number of tokens, without BOS/EOS or chat-template tokens
    """
    return len(tokenizer.encode(text, add_special_tokens=False))


def load_lessons(tokenizer) -> list[LessonCount]:
    """
    Reads, normalizes and tokenizes every test lesson.

    @param tokenizer a transformers tokenizer
    @return one LessonCount per lesson, sorted by id
    """
    counts = []
    for path in sorted(LESSON_DIR.glob("*.json")):
        lesson = json.loads(path.read_text(encoding="utf-8"))
        normalized = qtext.normalize(lesson["text"])
        counts.append(
            LessonCount(
                lesson_id=lesson["id"],
                lang=lesson["lang"],
                chars=len(normalized),
                visible_chars=qtext.visible_length(normalized),
                tokens=count_tokens(tokenizer, normalized),
                text=normalized,
            )
        )
    return counts


def summarize(values: list[float]) -> tuple[float, float, float]:
    """
    @param values a non-empty list of numbers
    @return (min, mean, max)
    """
    return min(values), statistics.fmean(values), max(values)


def suggested_ratio(lessons: list[LessonCount]) -> float:
    """
    @param lessons the lessons of one language
    @return the pooled ratio minus SAFETY_MARGIN, rounded down to 0.05
    """
    pooled = sum(c.chars for c in lessons) / sum(c.tokens for c in lessons)
    return int(pooled * (1 - SAFETY_MARGIN) * 20) / 20


def check_chunks(tokenizer, lessons: list[LessonCount]) -> dict:
    """
    Chunks every lesson with the ratios now in backend/qgen/text.py and compares estimates to real counts.

    @param tokenizer a transformers tokenizer
    @param lessons the lessons of one language
    @return chunk counts, estimated and real sizes, and how often the estimate is too low
    """
    estimated, real, under, worst = [], [], 0, 0.0
    over_limit = 0
    for lesson in lessons:
        for chunk in qtext.chunk_lesson(
            lesson.text, lesson.lesson_id, lesson.lang, max_tokens=CHECK_MAX_TOKENS
        ):
            true_tokens = count_tokens(tokenizer, chunk.text)
            estimated.append(chunk.n_tokens)
            real.append(true_tokens)
            under += true_tokens > chunk.n_tokens
            over_limit += true_tokens > CHECK_MAX_TOKENS
            worst = max(worst, true_tokens / chunk.n_tokens)
    return {
        "chunks": len(real),
        "estimated": summarize(estimated),
        "real": summarize(real),
        "under": under,
        "over_limit": over_limit,
        "worst": worst,
    }


def time_chunking(lesson: LessonCount, repeats: int = 5) -> tuple[float, float]:
    """
    @param lesson the lesson to chunk
    @param repeats warm runs to average
    @return (first-call seconds, mean seconds of the warm runs)
    """
    started = time.perf_counter()
    qtext.chunk_lesson(lesson.text, lesson.lesson_id, lesson.lang)
    first = time.perf_counter() - started
    warm = []
    for _ in range(repeats):
        started = time.perf_counter()
        qtext.chunk_lesson(lesson.text, lesson.lesson_id, lesson.lang)
        warm.append(time.perf_counter() - started)
    return first, statistics.fmean(warm)


def render_report(lessons, repo, note, tokenizer, checks, timings, gguf) -> str:
    """
    @param lessons every LessonCount
    @param repo the tokenizer repo used
    @param note fallback note, or ""
    @param tokenizer the loaded tokenizer
    @param checks language -> check_chunks() result
    @param timings language -> (lesson, first seconds, warm seconds)
    @param gguf compare_gguf_tokenizer() result, or None if --gguf wasn't given
    @return the Markdown report
    """
    import transformers

    lines = [
        "# Characters per token: calibrating estimate_tokens()",
        "",
        f"Measured {date.today().isoformat()} by `evaluation/measure_tokens.py`.",
        "",
        "## Method",
        "",
        f"- Tokenizer: `{repo}` (`{type(tokenizer).__name__}`, {len(tokenizer)} tokens, "
        f"transformers {transformers.__version__}). The GGUF that Ollama serves as `typhoon` "
        "is converted from this repo.",
    ]
    if gguf:
        same = gguf["mismatched_ids"] == 0 and gguf["merges_identical"]
        extra = gguf["gguf_tokens"] - gguf["hf_tokens"]
        lines.append(
            f"- GGUF check: the file Ollama runs stores {gguf['gguf_tokens']:,} tokens ({extra} "
            f"more than Hugging Face: unused padding entries such as "
            f"`{(gguf['extra_gguf_tokens'] or ['none'])[0]}`), {gguf['mismatched_ids']} "
            f"mismatched ids, {gguf['merges']:,} BPE merges "
            f"({'identical' if gguf['merges_identical'] else 'DIFFERENT'}), pre-tokenizer "
            f"`{gguf['pre']}`. "
            + ("So Ollama counts the same tokens." if same else "Counts may differ from Ollama's.")
        )
    else:
        lines.append("- GGUF check: not run (pass --gguf).")
    if note:
        lines.append(f"- Fallback: {note}")
    lines += [
        "- Text: the 40 frozen test lessons (20 Thai, 20 English, same subjects), each passed "
        "through `qgen.text.normalize` first, because chunks are cut from normalized text.",
        "- Characters are Python code points (`len(text)`), including spaces, newlines, Thai "
        "vowel signs and tone marks. Tokens are "
        "`tokenizer.encode(text, add_special_tokens=False)`, so no chat-template tokens.",
        "- Per-lesson ratio = characters / tokens. Pooled ratio = all characters / all tokens.",
        f"- Suggested value = pooled ratio x (1 - {SAFETY_MARGIN}), rounded down to 0.05, so "
        "the estimate errs towards too many tokens.",
        "",
        "## Per-language ratios",
        "",
        "| Language | Lessons | Characters | Tokens | Pooled chars/token "
        "| Per-lesson min / mean / max | Visible chars/token | Suggested | In `text.py` |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for lang in qtext.LANGUAGES:
        group = [c for c in lessons if c.lang == lang]
        chars = sum(c.chars for c in group)
        tokens = sum(c.tokens for c in group)
        low, mean, high = summarize([c.ratio for c in group])
        visible = sum(c.visible_chars for c in group) / tokens
        lines.append(
            f"| {lang} | {len(group)} | {chars:,} | {tokens:,} | {chars / tokens:.3f} | "
            f"{low:.3f} / {mean:.3f} / {high:.3f} | {visible:.3f} | {suggested_ratio(group):.2f} | "
            f"{qtext.CHARS_PER_TOKEN[lang]:.2f} |"
        )
    pooled = {
        lang: sum(c.chars for c in lessons if c.lang == lang)
        / sum(c.tokens for c in lessons if c.lang == lang)
        for lang in qtext.LANGUAGES
    }
    lowest_english = sorted((c for c in lessons if c.lang == "en"), key=lambda c: c.ratio)[:3]
    ascii_words = " ".join(w for w in lowest_english[0].text.split(" ") if w.isascii())
    ascii_only_ratio = len(ascii_words) / count_tokens(tokenizer, ascii_words)
    lines += [
        "",
        f"A Thai character costs {pooled['en'] / pooled['th']:.1f} times as many tokens as an "
        "English one: the Qwen3 vocabulary has few long Thai pieces, so most Thai tokens are one "
        f"or two characters. With the values in `text.py`, a {CHECK_MAX_TOKENS}-token chunk "
        f"holds at most {int(CHECK_MAX_TOKENS * qtext.CHARS_PER_TOKEN['th']):,} Thai characters "
        f"or {int(CHECK_MAX_TOKENS * qtext.CHARS_PER_TOKEN['en']):,} English ones.",
        "",
        f"English varies more from lesson to lesson than Thai. The three lowest English ratios "
        f"are {', '.join(c.lesson_id for c in lowest_english)}, whose text is full of Thai names "
        "spelled in Latin letters. Dropping every word with a non-ASCII character (Thai script, "
        f"diacritics) only moves {lowest_english[0].lesson_id} from "
        f"{lowest_english[0].ratio:.2f} to {ascii_only_ratio:.2f}, so the cost is in the plain "
        "Latin-letter words: unusual names split into many short tokens.",
        "",
        "## Per lesson",
        "",
        "| Lesson | Characters | Tokens | Chars/token |",
        "|---|---|---|---|",
    ]
    for c in sorted(lessons, key=lambda c: (c.lang, c.ratio)):
        lines.append(f"| {c.lesson_id} | {c.chars:,} | {c.tokens:,} | {c.ratio:.3f} |")
    lines += [
        "",
        f"## Check on real chunks (max_tokens={CHECK_MAX_TOKENS}, min_tokens=300)",
        "",
        "Every lesson chunked with the ratios now in `backend/qgen/text.py`; each chunk then tokenized "
        "for real.",
        "",
        "| Language | Chunks | Estimated tokens min / mean / max | Real tokens min / mean / max "
        "| Estimate too low | Real tokens over the limit | Worst real / estimate |",
        "|---|---|---|---|---|---|---|",
    ]
    for lang in qtext.LANGUAGES:
        check = checks[lang]
        est, real = check["estimated"], check["real"]
        lines.append(
            f"| {lang} | {check['chunks']} | {est[0]:.0f} / {est[1]:.0f} / {est[2]:.0f} | "
            f"{real[0]:.0f} / {real[1]:.0f} / {real[2]:.0f} | {check['under']} of "
            f"{check['chunks']} | {check['over_limit']} | {check['worst']:.3f} |"
        )
    lines += [
        "",
        "## chunk_lesson speed",
        "",
        "| Language | Longest lesson | Characters | First call (s) | Warm call, mean of 5 (s) |",
        "|---|---|---|---|---|",
    ]
    for lang in qtext.LANGUAGES:
        lesson, first, warm = timings[lang]
        lines.append(
            f"| {lang} | {lesson.lesson_id} | {lesson.chars:,} | {first:.3f} | {warm:.3f} |"
        )
    lines += [
        "",
        "The first Thai call includes loading pythainlp's CRF sentence model and newmm dictionary. "
        "Almost all of the warm Thai time is `sentence_spans` (pythainlp `sent_tokenize` with "
        "`crfcut`); English sentence splitting uses regular expressions only.",
        "",
        "The estimate is a ratio, so it is wrong in both directions on single chunks. \"Estimate "
        "too low\" counts chunks whose real token count is above `n_tokens`; the worst case is the "
        "largest real/estimate ratio. The limit only has to keep a chunk well inside the "
        "generator's context window (8,192 tokens in `OllamaClient`), so even the worst English "
        "chunk, a quarter over its estimate, fits with room to spare.",
        "",
        "## When to re-run",
        "",
        "After changing the generator model or its tokenizer, or `normalize()`. Update "
        "`CHARS_PER_TOKEN` in `backend/qgen/text.py` with the suggested values.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    """
    Measures, prints a summary and writes the report.

    @return the process exit code
    """
    parser = argparse.ArgumentParser(description="Calibrate characters per token.")
    parser.add_argument("--tokenizer", default=GENERATOR_TOKENIZER, help="Hugging Face repo id")
    parser.add_argument("--out", type=Path, default=REPORT, help="report path")
    parser.add_argument("--gguf", type=Path, help="GGUF file that Ollama serves, to compare")
    args = parser.parse_args()

    tokenizer, repo, note = load_tokenizer(args.tokenizer)
    if note:
        print(note)
    gguf = compare_gguf_tokenizer(args.gguf, tokenizer) if args.gguf else None
    if gguf:
        print(f"gguf: {gguf}")
    lessons = load_lessons(tokenizer)
    checks, timings = {}, {}
    for lang in qtext.LANGUAGES:
        group = [c for c in lessons if c.lang == lang]
        pooled = sum(c.chars for c in group) / sum(c.tokens for c in group)
        low, mean, high = summarize([c.ratio for c in group])
        print(
            f"{lang}: pooled {pooled:.3f} chars/token, per lesson {low:.3f}/{mean:.3f}/{high:.3f}, "
            f"suggested {suggested_ratio(group):.2f}, in text.py {qtext.CHARS_PER_TOKEN[lang]:.2f}"
        )
        # Timed before any other chunking, so the first Thai call loads pythainlp's models.
        longest = max(group, key=lambda c: c.chars)
        timings[lang] = (longest, *time_chunking(longest))
        checks[lang] = check_chunks(tokenizer, group)
        print(f"  chunks: {checks[lang]}  timing: {timings[lang][1:]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        render_report(lessons, repo, note, tokenizer, checks, timings, gguf), encoding="utf-8"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
