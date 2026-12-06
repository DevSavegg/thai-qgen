"""
Measures PDF extraction on a private slide-deck corpus and writes evaluation/reports/extraction.md.

The corpus is 22 lecture slide decks (Thai and English, 1,082 pages) that are not distributed: the
script reads them from QGEN_DECKS_DIR (default testsets/ at the repository root, git-ignored) and
the sample pages from evaluation/decks.local.json (git-ignored; format in decks.example.json).
Everything runs on the host: the text layer with pypdf, rendering with pypdfium2 and OCR through
the local Ollama server (qgen.pipeline.DEFAULT_OLLAMA_URL). Nothing is sent anywhere else, and the
report names decks by anonymised ids (deck-01, deck-02, ...) and quotes no deck text, only numbers.

Parts (all by default; --parts picks some):

- decks: every deck read the way the CLI reads it (ocr "auto", the default OCR model): pages,
  text / OCR / empty pages, OCR candidates, Thai repairs, characters, text-layer and OCR seconds.
- compare: the OCR candidates (qgen.ocr.OCR_MODELS) on a fixed sample (SAMPLE_TH, SAMPLE_EN,
  SAMPLE_PHOTO): character error rate (CER) against the page's text layer after the Thai repairs,
  compared without whitespace and bullet marks, Thai and English apart; word F1, which ignores
  reading order; seconds per page; and on photo-only pages how often a model returns any text
  (after qgen.ocr.clean_ocr_text, and in its raw reply).
- dpi: the default model at DPI_CHOICES on the text pages of the sample.
- raster: image-only copies of RASTER_DECKS (every page a picture, as a scan or a deck saved as
  images) in runs/extract-eval/raster/, read with "auto": how much of each deck's text OCR
  recovers (CER and word F1 against the original's text layer) and how long it takes.

Results go to runs/extract-eval/results.json (each part replaces its own entry) and the report is
written from that file, so a partial run keeps the other parts. Model replies are cached in
runs/extract-eval/cache/ by model and image hash: re-running only re-scores, and changes to
qgen.ocr.clean_ocr_text apply to cached replies.

    uv run python evaluation/eval_extract.py                      # everything (about an hour)
    uv run python evaluation/eval_extract.py --parts decks,raster
    uv run python evaluation/eval_extract.py --parts report       # rewrite the report only
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]

from qgen.extract import (  # noqa: E402
    PDF_OCR_DPI,
    PDF_OCR_MAX_TEXT_CHARS,
    PDF_OCR_MIN_IMAGE_SHARE,
    _PdfPages,
    extract_file,
    pdf_text_layer,
)
from qgen.ocr import (  # noqa: E402
    DEFAULT_OCR_MODEL,
    NO_TEXT_TOKEN,
    OCR_MODELS,
    OCR_NO_TEXT_ANSWERS,
    OcrResult,
    OllamaOcr,
    clean_ocr_text,
)
from qgen.text import normalize, words  # noqa: E402

DECKS_DIR_ENV = "QGEN_DECKS_DIR"
"""Environment variable naming the folder of private slide decks."""

TESTSETS = Path(os.environ.get(DECKS_DIR_ENV) or ROOT / "testsets")
"""
The private slide decks: QGEN_DECKS_DIR, else testsets/ at the repository root (git-ignored).
They are not distributed; the script refuses to run without them.
"""

WORK = ROOT / "runs" / "extract-eval"
"""Cache, results and rasterized decks (git-ignored)."""

REPORT = ROOT / "evaluation" / "reports" / "extraction.md"
"""The report this script writes."""

DECKS_FILE = ROOT / "evaluation" / "decks.local.json"
"""
The sample definition (git-ignored, next to the private corpus): which decks to skip, which pages
the OCR comparison reads and which decks get image-only copies, by deck file-name prefix.
evaluation/decks.example.json shows the format.
"""


def load_sample(path: Path = DECKS_FILE) -> dict[str, list]:
    """
    Reads the sample definition.

    @param path the JSON file (DECKS_FILE)
    @return "skipped_decks" and "raster_decks" (lists of file names or name prefixes) and
            "sample_th", "sample_en", "sample_photo" (lists of (prefix, page) pairs); every list
            is empty when the file does not exist
    @throws ValueError if the file is not JSON of that shape
    """
    keys = ("skipped_decks", "raster_decks", "sample_th", "sample_en", "sample_photo")
    if not path.exists():
        return {key: [] for key in keys}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a JSON object")
    sample = {key: list(data.get(key) or []) for key in keys}
    for key in ("sample_th", "sample_en", "sample_photo"):
        if not all(isinstance(pair, list) and len(pair) == 2 for pair in sample[key]):
            raise ValueError(f"{path}: {key} must list [deck prefix, page] pairs")
        sample[key] = [(str(prefix), int(page)) for prefix, page in sample[key]]
    return sample


_SAMPLE = load_sample()

SKIPPED_DECKS = tuple(_SAMPLE["skipped_decks"])
"""Byte-for-byte copies of another deck in the corpus, left out of every table."""

SAMPLE_TH = _SAMPLE["sample_th"]
"""
Thai text pages for the CER (deck name prefix, page): at least 150 characters of text layer, no
picture over 5% of the page, chosen at random (3 per deck) and checked by eye on a contact sheet
for text a slide hides behind a shape (its text layer still has it).
"""

SAMPLE_EN = _SAMPLE["sample_en"]
"""English text pages for the CER, chosen the same way."""

SAMPLE_PHOTO = _SAMPLE["sample_photo"]
"""
Photo-only pages (no text layer, a picture over most of the page, and no text in the picture,
checked by eye on a contact sheet): text a model returns here is invented, or a logo, watermark or
mark too small for the sheet. Pages where models read a watermark were taken out; the lines kept
on the rest were classified by eye (a logo in the photo, a mark too small to read, one invented
line). No OCR output is quoted.
"""

DPI_CHOICES = (100, 150, 200)
"""Rendering resolutions compared for the default model."""

RASTER_DECKS = tuple(_SAMPLE["raster_decks"])
"""Decks copied as image-only PDFs: two Thai, one English."""

RASTER_DPI = 150
"""Resolution of the rasterized copies (a projector-quality scan)."""

EVAL_TIMEOUT_S = 1800.0
"""
Seconds one OCR call may take here, twice qgen.ocr.OCR_TIMEOUT_S: with the GPU shared with
another process, a dense Thai page took 12 minutes, and a measurement should wait rather than lose
the page.
"""

_SQUASH = re.compile(r"[\s\-•*#|>`_]+")


def deck(prefix: str) -> Path:
    """
    @param prefix the start of a deck's file name
    @return the deck in TESTSETS
    @throws FileNotFoundError if none matches
    """
    for path in sorted(TESTSETS.glob("*.pdf")):
        if path.name.startswith(prefix) and path.name not in SKIPPED_DECKS:
            return path
    raise FileNotFoundError(f"no deck starting with {prefix!r} in {TESTSETS}")


def decks() -> list[Path]:
    """
    @return every deck in TESTSETS except SKIPPED_DECKS, sorted by name
    """
    return [p for p in sorted(TESTSETS.glob("*.pdf")) if p.name not in SKIPPED_DECKS]


class CachingOcr:
    """
    An OCR client that answers from runs/extract-eval/cache when it has read the same image with
    the same model before (the cached reply keeps its original seconds).

    @param model the Ollama model
    @param cache the cache folder, or None to always ask the model
    """

    def __init__(self, model: str, cache: Path | None):
        self.inner = OllamaOcr(model, timeout=EVAL_TIMEOUT_S)
        self.model = self.inner.model
        self.cache = None if cache is None else cache / re.sub(r"[^\w.-]+", "_", self.model)
        if self.cache is not None:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.spent = 0.0

    def read(self, image_png: bytes) -> OcrResult:
        """
        @param image_png a rendered page
        @return its OCR result, cleaned again from the raw reply
        """
        path = None if self.cache is None else self.cache / (
            hashlib.sha1(image_png).hexdigest() + ".json")
        if path is not None and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            started = time.perf_counter()
            result = self.inner.read(image_png)
            self.spent += time.perf_counter() - started
            self.calls += 1
            data = {k: v for k, v in asdict(result).items() if k != "text"}
            # A cut-off reply is not kept: a model stuck in that state cuts off every page.
            if path is not None and not result.aborted:
                path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return OcrResult(text=clean_ocr_text(data["raw"]), **data)

    def reset(self) -> None:
        """Reloads the model (qgen.ocr.OllamaOcr.reset)."""
        self.inner.reset()

    def close(self) -> None:
        """Closes the HTTP client."""
        self.inner.close()


def squash(text: str) -> str:
    """
    @param text page text
    @return it normalized, without whitespace, bullets or Markdown marks (what CER compares)
    """
    return _SQUASH.sub("", normalize(text))


def cer(reference: str, hypothesis: str) -> float:
    """
    @param reference the text layer
    @param hypothesis the OCR text
    @return Levenshtein distance over the squashed reference length
    """
    ref, hyp = squash(reference), squash(hypothesis)
    return Levenshtein.distance(ref, hyp) / max(1, len(ref))


def word_f1(reference: str, hypothesis: str, lang: str) -> float:
    """
    @param reference the text layer
    @param hypothesis the OCR text
    @param lang "th" or "en"
    @return F1 of the two word multisets (qgen.text.words): reading order does not count
    """
    ref, hyp = Counter(words(normalize(reference), lang)), Counter(words(normalize(hypothesis), lang))
    overlap = sum((ref & hyp).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / sum(hyp.values()), overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def word_recall(reference: str, hypothesis: str, lang: str) -> float:
    """
    @param reference the text layer
    @param hypothesis the OCR text
    @param lang "th" or "en"
    @return the share of the reference's words (multiset, qgen.text.words) that the OCR text
            has: how much of the text layer OCR recovered, whatever else it read from pictures
    """
    ref, hyp = Counter(words(normalize(reference), lang)), Counter(words(normalize(hypothesis), lang))
    total = sum(ref.values())
    return sum((ref & hyp).values()) / total if total else 0.0


def thai_share(text: str) -> float:
    """
    @param text any text
    @return Thai letters over all letters
    """
    thai = sum(1 for ch in text if "ก" <= ch <= "๛")
    letters = sum(1 for ch in text if ch.isalpha())
    return thai / letters if letters else 0.0


def loaded_models() -> dict[str, dict[str, Any]]:
    """
    @return Ollama's loaded models (name -> size and size in VRAM, GB), or {} if it can't say
    """
    from qgen.pipeline import DEFAULT_OLLAMA_URL

    try:
        data = httpx.get(f"{DEFAULT_OLLAMA_URL}/api/ps", timeout=10).json()
    except (httpx.HTTPError, ValueError):
        return {}
    loaded = {}
    for m in data.get("models", []):
        sizes = {"size_gb": round(m.get("size", 0) / 1e9, 2),
                 "vram_gb": round(m.get("size_vram", 0) / 1e9, 2)}
        loaded[m["name"]] = sizes
        loaded[m["name"].removesuffix(":latest")] = sizes  # "scb10x/typhoon-ocr1.5-3b"
    return loaded


def raw_text_chars(raw: str) -> int:
    """
    @param raw a model's raw OCR reply
    @return its characters (squashed) unless it is only a "no text" answer (NO_TEXT and the
            like, which a model was asked to give): a raw reply with text on a photo page is a
            description or invented text before clean_ocr_text
    """
    stripped = raw.replace(NO_TEXT_TOKEN, " ")
    answer = re.sub(r"[\s.,:;!\"'`*_()\[\]{}<>-]+", " ", stripped.casefold()).strip()
    if not answer or answer in OCR_NO_TEXT_ANSWERS:
        return 0
    return len(squash(stripped))


# --- parts ----------------------------------------------------------------------------------------


def part_decks(cache: Path | None, ocr: str = "auto") -> dict[str, Any]:
    """
    @param cache the OCR cache folder, or None
    @param ocr "auto" (read the OCR candidates with the default model) or "never" (count them only)
    @return per-deck extraction numbers
    """
    client = CachingOcr(DEFAULT_OCR_MODEL, cache)
    rows = []
    try:
        for path in decks():
            started, spent_before = time.perf_counter(), client.spent
            document = extract_file(path, ocr=ocr, ocr_client=client,
                                    on_progress=lambda done, total, message: print(
                                        f"  {path.name[:30]}: {message}", file=sys.stderr))
            # Reading the text layer: the wall time minus the OCR calls that really ran.
            seconds = time.perf_counter() - started - (client.spent - spent_before)
            summary = document.summary()
            ocr_wall = sum(p.ocr_seconds or 0 for p in document.page_info)
            rows.append({
                "deck": path.name, "lang": document.lang, "slides": document.slides,
                "pages": document.pages, "text_pages": summary["text_pages"],
                "ocr_pages": summary["ocr_pages"], "empty_pages": summary["empty_pages"],
                "candidates": len(summary["ocr_candidates"]),
                "ocr_found_nothing": sum(1 for p in document.page_info
                                         if p.ocr_seconds is not None and not p.ocr_chars),
                "cut_off": summary["ocr_cut_off"],
                "low_text_pages": sum(1 for p in document.page_info
                                      if p.text_chars < PDF_OCR_MAX_TEXT_CHARS),
                "repairs": summary["repairs"], "chars": summary["chars"],
                "ocr_chars": sum(p.ocr_chars or 0 for p in document.page_info),
                "ocr_seconds": round(ocr_wall, 1), "text_seconds": round(max(0.0, seconds), 1),
                "warnings": summary["warnings"],
            })
            print(f"{path.name[:40]}: {rows[-1]['ocr_pages']} OCR pages", file=sys.stderr)
    finally:
        client.close()
    return {"model": DEFAULT_OCR_MODEL, "dpi": PDF_OCR_DPI, "ocr": ocr, "rows": rows}


def sample_pages() -> list[tuple[str, Path, int, str]]:
    """
    @return the comparison sample as (set name, deck, page, reference text): "th", "en", "photo"
    """
    out = []
    layers: dict[Path, list[str]] = {}
    for name, items in (("th", SAMPLE_TH), ("en", SAMPLE_EN), ("photo", SAMPLE_PHOTO)):
        for prefix, page in items:
            path = deck(prefix)
            if path not in layers:
                layers[path] = pdf_text_layer(path.read_bytes())[0]
            out.append((name, path, page, normalize(layers[path][page - 1])))
    return out


def render(path: Path, page: int, dpi: int) -> bytes:
    """
    @param path a deck
    @param page a 1-based page number
    @param dpi the resolution
    @return the page as PNG
    """
    pages = _PdfPages(path.read_bytes(), 0, [])  # 0: render only, no picture measuring
    try:
        return pages.render_png(page, dpi)
    finally:
        pages.close()


def ocr_rows(model: str, items: list[tuple[str, Path, int, str]], dpi: int,
             cache: Path | None) -> list[dict[str, Any]]:
    """
    @param model an Ollama model
    @param items sample pages (set name, deck, page, reference)
    @param dpi the rendering resolution
    @param cache the OCR cache folder, or None
    @return one row per page: set, deck, page, lang, seconds, tokens, chars of the raw and the
            cleaned reply, CER and word F1 (text pages)
    """
    client = CachingOcr(model, cache)
    rows = []
    try:
        for set_name, path, page, reference in items:
            lang = "th" if thai_share(reference) >= 0.3 else "en"
            try:
                image = render(path, page, dpi)
                result = client.read(image)
                if result.aborted:  # as qgen.extract does: reload the model, read once more
                    client.reset()
                    result = client.read(image)
            except Exception as error:  # a timeout or a server error: the page is not scored
                rows.append({"set": set_name, "deck": path.name, "page": page, "lang": lang,
                             "error": f"{type(error).__name__}: {error}"})
                print(f"  {model} {path.name[:20]} p{page}: {rows[-1]['error']}", file=sys.stderr)
                continue
            row = {"set": set_name, "deck": path.name, "page": page, "lang": lang,
                   "seconds": round(result.seconds, 2), "load_s": round(result.load_s, 2),
                   "prompt_tokens": result.prompt_tokens,
                   "completion_tokens": result.completion_tokens, "aborted": result.aborted,
                   "raw_chars": raw_text_chars(result.raw), "chars": len(squash(result.text))}
            if set_name != "photo":
                row["cer"] = round(cer(reference, result.text), 4)
                row["word_f1"] = round(word_f1(reference, result.text, lang), 4)
                row["ref_chars"] = len(squash(reference))
            rows.append(row)
            print(f"  {model} {path.name[:20]} p{page}: {row.get('cer', row['chars'])}",
                  file=sys.stderr)
    finally:
        client.close()
    return rows


def part_compare(models: list[str], cache: Path | None, previous: dict[str, Any] | None,
                 limit: int | None = None) -> dict[str, Any]:
    """
    @param models the models to run now
    @param cache the OCR cache folder, or None
    @param previous the compare results of an earlier run (other models are kept), or None
    @param limit at most this many pages of each sample set for these models, or None for all
    @return per-model rows on the sample at PDF_OCR_DPI, with the VRAM each model took
    """
    items = sample_pages()
    if limit is not None:
        kept: Counter[str] = Counter()
        chosen = []
        for item in items:
            if kept[item[0]] < limit:
                kept[item[0]] += 1
                chosen.append(item)
        items = chosen
    out: dict[str, Any] = {"dpi": PDF_OCR_DPI,
                           "models": dict((previous or {}).get("models") or {})}
    for model in models:
        rows = ocr_rows(model, items, PDF_OCR_DPI, cache)
        out["models"][model] = {"rows": rows, "loaded": loaded_models().get(model)}
    return out


def part_dpi(cache: Path | None, limit: int | None = None) -> dict[str, Any]:
    """
    @param cache the OCR cache folder, or None
    @param limit at most this many Thai and this many English pages, or None for all
    @return the default model's rows on the sample's text pages at each of DPI_CHOICES
    """
    items = [item for item in sample_pages() if item[0] != "photo"]
    if limit is not None:
        items = ([item for item in items if item[0] == "th"][:limit]
                 + [item for item in items if item[0] == "en"][:limit])
    return {"model": DEFAULT_OCR_MODEL,
            "runs": {str(dpi): ocr_rows(DEFAULT_OCR_MODEL, items, dpi, cache)
                     for dpi in DPI_CHOICES}}


def rasterize(path: Path, out: Path, dpi: int = RASTER_DPI) -> Path:
    """
    Writes an image-only copy of a deck: every page rendered and saved as a picture.

    @param path the deck
    @param out the folder for the copy
    @param dpi the rendering resolution
    @return the copy's path
    """
    import pypdfium2 as pdfium

    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{path.stem} (image-only).pdf"
    document = pdfium.PdfDocument(str(path))
    images = [document[i].render(scale=dpi / 72).to_pil().convert("RGB")
              for i in range(len(document))]
    document.close()
    images[0].save(target, "PDF", save_all=True, append_images=images[1:], resolution=dpi,
                   quality=85)
    return target


def part_raster(cache: Path | None) -> dict[str, Any]:
    """
    @param cache the OCR cache folder, or None
    @return per rasterized deck: pages, OCR and empty pages, OCR seconds, and CER / word F1 of the
            OCR text against the original's text layer, page by page
    """
    client = CachingOcr(DEFAULT_OCR_MODEL, cache)
    rows = []
    try:
        for prefix in RASTER_DECKS:
            original = deck(prefix)
            copy = rasterize(original, WORK / "raster")
            started = time.perf_counter()
            document = extract_file(copy, ocr="auto", ocr_client=client)
            seconds = time.perf_counter() - started
            reference = pdf_text_layer(original.read_bytes())[0]
            per_page = []
            for page in document.page_info:
                ref = normalize(reference[page.number - 1])
                if len(squash(ref)) < 20:
                    continue
                png = render(copy, page.number, PDF_OCR_DPI)
                text = client.read(png).text
                lang = "th" if thai_share(ref) >= 0.3 else "en"
                per_page.append((cer(ref, text), word_f1(ref, text, lang),
                                 word_recall(ref, text, lang)))
            rows.append({
                "deck": original.name, "copy": copy.name, "lang": document.lang,
                "pages": document.pages, "ocr_pages": len(document.ocr_pages),
                "empty_pages": sum(1 for p in document.page_info if p.method == "empty"),
                "chars": len(document.text), "original_chars": len(extract_file(
                    original, ocr="never").text),
                "ocr_seconds": round(document.ocr_seconds, 1), "seconds": round(seconds, 1),
                "pages_scored": len(per_page),
                "cer_median": round(statistics.median(c for c, _, _ in per_page), 4)
                if per_page else None,
                "word_f1_mean": round(statistics.fmean(f for _, f, _ in per_page), 4)
                if per_page else None,
                "word_recall_mean": round(statistics.fmean(r for _, _, r in per_page), 4)
                if per_page else None,
                "slides": document.slides,
            })
    finally:
        client.close()
    return {"model": DEFAULT_OCR_MODEL, "dpi": RASTER_DPI, "rows": rows}


# --- report ---------------------------------------------------------------------------------------


def _median(values: list[float]) -> float | None:
    """
    @param values numbers
    @return their median, or None for none
    """
    return statistics.median(values) if values else None


def _fmt(value: float | None, digits: int = 3) -> str:
    """
    @param value a number or None
    @param digits decimals
    @return it formatted, or "-"
    """
    return "-" if value is None else f"{value:.{digits}f}"


def model_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    @param rows one model's sample rows
    @return CER median and mean per language, word F1 mean per language, median seconds per text
            page, photo pages with text (cleaned and raw)
    """
    out: dict[str, Any] = {"errors": sum(1 for r in rows if "error" in r)}
    rows = [r for r in rows if "error" not in r]
    for lang in ("th", "en"):
        text_rows = [r for r in rows if r["set"] == lang]
        out[f"cer_{lang}"] = _median([r["cer"] for r in text_rows])
        out[f"cer_mean_{lang}"] = statistics.fmean(r["cer"] for r in text_rows) if text_rows else None
        out[f"f1_{lang}"] = statistics.fmean(r["word_f1"] for r in text_rows) if text_rows else None
        out[f"n_{lang}"] = len(text_rows)
    text_rows = [r for r in rows if r["set"] != "photo"]
    out["seconds"] = _median([r["seconds"] - r.get("load_s", 0) for r in text_rows])
    photos = [r for r in rows if r["set"] == "photo"]
    out["photo_seconds"] = _median([r["seconds"] - r.get("load_s", 0) for r in photos])
    out["photos"] = len(photos)
    out["photos_with_text"] = sum(1 for r in photos if r["chars"] > 0)
    out["photos_raw_text"] = sum(1 for r in photos if r["raw_chars"] > 0)
    out["photo_chars"] = sum(r["chars"] for r in photos)
    out["loops"] = sum(1 for r in rows if r.get("aborted"))
    out["photo_loops"] = sum(1 for r in photos if r.get("aborted"))
    return out


def deck_labels(results: dict[str, Any]) -> dict[str, str]:
    """
    Anonymised ids for the decks in the results, so the report names no private file.

    @param results the parts' results
    @return each deck file name seen in any part, mapped to "deck-01", "deck-02", ... in file
            name order, case ignored (the order the decks part reads them in on Windows)
    """
    names = {row["deck"] for part in ("decks", "raster")
             for row in (results.get(part) or {}).get("rows", []) if row.get("deck")}
    for data in ((results.get("compare") or {}).get("models") or {}).values():
        names.update(row["deck"] for row in data.get("rows", []) if row.get("deck"))
    ordered = sorted(names, key=lambda name: (name.casefold(), name))
    return {name: f"deck-{number:02d}" for number, name in enumerate(ordered, 1)}


def default_notes(results: dict[str, Any]) -> list[str]:
    """
    Writes what the numbers mean for our defaults, from the numbers themselves.

    @param results the parts' results
    @return Markdown bullet lines (each part that ran adds its own)
    """
    notes: list[str] = []
    labels = deck_labels(results)
    compare = results.get("compare") or {}
    summaries = {model: model_summary(data["rows"])
                 for model, data in (compare.get("models") or {}).items()}
    if DEFAULT_OCR_MODEL in summaries:
        default = summaries[DEFAULT_OCR_MODEL]
        others = {m: s for m, s in summaries.items() if m != DEFAULT_OCR_MODEL}

        def rank(key: str) -> str:
            """
            @param key a summary key where lower is better
            @return the default's place among the models with a value
            """
            values = sorted(s[key] for s in summaries.values() if s.get(key) is not None)
            return f"{values.index(default[key]) + 1} of {len(values)}" if default.get(key) \
                is not None else "-"

        notes.append(
            f"- **OCR model: `{DEFAULT_OCR_MODEL}` is the default** (`qgen.ocr.DEFAULT_OCR_MODEL`)."
            f" Median CER {_fmt(default['cer_th'])} on Thai pages (rank {rank('cer_th')}) and "
            f"{_fmt(default['cer_en'])} on English pages (rank {rank('cer_en')}), word F1 "
            f"{_fmt(default['f1_th'])} / {_fmt(default['f1_en'])}; it kept text on "
            f"{default['photos_with_text']} of {default['photos']} photo-only pages: "
            f"{default['photos_raw_text']} raw replies only described the photo inside "
            f"`<figure>` (removed by `clean_ocr_text`) and Ollama cut off "
            f"{default['photo_loops']} looping description(s). Read by eye, the kept lines are "
            "a logo present in the photo, a mark too small to read, and one invented line: web "
            "photos carry logos and watermarks that OCR reads as text, and Typhoon OCR now and "
            "then adds a short line of its own. Thai is where the models differ; on English every "
            "candidate that answers is close.")
        texts_by_model = {model: [r for r in data["rows"] if r["set"] != "photo" and "error" not in r]
                          for model, data in (compare.get("models") or {}).items()}
        for model, s in others.items():
            if texts_by_model.get(model) and not any(r["chars"] for r in texts_by_model[model]):
                notes.append(
                    f"- `{model}` answered no text on any of its {s['n_th'] + s['n_en']} text "
                    f"pages ({_fmt(s['seconds'], 1)} s per page): Ollama's `qwen3-vl:2b` is the "
                    "thinking build, ignores `\"think\": false`, and thought through its whole "
                    "token budget. Not usable for OCR; the instruct build would need another pull.")
                continue
            notes.append(
                f"- `{model}`: median CER {_fmt(s['cer_th'])} Thai / {_fmt(s['cer_en'])} English "
                f"on {s['n_th']} + {s['n_en']} pages, {_fmt(s['seconds'], 1)} s per page, text "
                f"on {s['photos_with_text']} of {s['photos']} photo pages. Usable with "
                f"`--ocr-model {model}`.")
    dpi = results.get("dpi")
    if dpi:
        parts = []
        for value, rows in dpi["runs"].items():
            s = model_summary(rows)
            parts.append(f"{value} dpi: CER {_fmt(s['cer_th'])} th / {_fmt(s['cer_en'])} en, "
                         f"{_fmt(s['seconds'], 1)} s")
        notes.append(f"- **Rendering at `PDF_OCR_DPI` = {PDF_OCR_DPI}**: " + "; ".join(parts) +
                     ". 100 dpi loses Thai detail; 200 dpi's gain is within the noise of so few "
                     "pages and costs 40% more image tokens, and 150 dpi is closest to the "
                     "1,800-pixel pages Typhoon OCR is trained on. (The 150 dpi seconds include "
                     "pages read while another process held most of the GPU; the prompt tokens "
                     "are the fair cost.)")
    totals = results.get("_deck_totals")
    if totals:
        candidates = totals["candidates"]
        share = f"{candidates} of {totals['pages']} pages ({candidates / max(1, totals['pages']):.0%})"
        if results["decks"].get("ocr", "auto") == "auto":
            notes.append(
                f"- **Which pages get OCR (`auto`)**: {share} on {totals['decks']} decks; OCR "
                f"added text on {totals['ocr_pages']} of them and found nothing on "
                f"{totals['ocr_found_nothing']} (photos, which stay empty). The OCR calls took "
                f"{totals['ocr_seconds']:.0f} s against {totals['text_seconds']:.0f} s for every "
                "text layer: OCR is where the time goes, which is why only pictures with almost "
                "no text layer go to it.")
        else:
            notes.append(
                f"- **Which pages get OCR (`auto`)**: {share} on {totals['decks']} decks, against "
                f"{totals['text_seconds']:.0f} s to read every text layer. At the median seconds "
                "per page above, OCR is where an upload's time goes, which is why only pictures "
                "with almost no text layer go to it.")
        repairs = totals["repairs"]
        notes.append(
            f"- **Thai repairs** on the text layer: {repairs.get('sara_am', 0)} SARA AM put back, "
            f"{repairs.get('sara_aa', 0)} SARA AA from fonts that map it to SARA AM, "
            f"{repairs.get('aa_space', 0) + repairs.get('mark_space', 0)} gaps closed inside "
            "syllables. Without them every SARA AM in these PowerPoint exports reads as a space "
            "plus SARA AA, and two decks read SARA AM for every SARA AA on whole slides.")
    raster = results.get("raster")
    if raster and raster["rows"]:
        rows = raster["rows"]
        notes.append(
            "- **Image-only PDFs** (the worst case): " + "; ".join(
                f"{labels.get(r['deck'], r['deck'])}: OCR recovered "
                f"{_fmt(r.get('word_recall_mean'))} of the text "
                f"layer's words (median CER {_fmt(r['cer_median'])}) at "
                f"{r['ocr_seconds'] / max(1, r['pages']):.1f} s per page" for r in rows) + ".")
    notes.append(
        "- Seconds depend on what else uses the GPU: it was shared with other processes during "
        "these runs (per-page times from a few seconds to several minutes for the same model). "
        "Compare models by their medians, not single pages.")
    return notes


def write_report(results: dict[str, Any], path: Path = REPORT) -> None:
    """
    @param results the parts' results
    @param path the report file
    """
    labels = deck_labels(results)
    lines = ["# PDF extraction on a private slide-deck corpus", "",
             "Written by `evaluation/eval_extract.py` from `runs/extract-eval/results.json`. The "
             "decks are lecture slide decks (Thai and English; private, not distributed), named "
             "here by anonymised ids; all models ran locally (pypdf, pypdfium2, Ollama on an "
             "RTX 4060 8 GB shared with other processes). No deck text is quoted here.", ""]
    compare = results.get("compare")
    if compare:
        lines += ["## OCR models", "",
                  f"Sample: {len(SAMPLE_TH)} Thai and {len(SAMPLE_EN)} English text pages (at "
                  "least 150 characters of text layer, no large picture, checked by eye) and "
                  f"{len(SAMPLE_PHOTO)} photo-only pages, rendered at {compare['dpi']} dpi. CER is "
                  "the edit distance to the page's text layer (after the Thai repairs) over its "
                  "length, both without whitespace and bullet marks; reading order counts, so a "
                  "table or a two-column slide read in another order costs CER without losing "
                  "text. Word F1 compares the two bags of words (newmm for Thai) and ignores order. "
                  "Seconds are the median per text page without model loading. Photo pages: how "
                  "many of the photo-only pages got any text after `clean_ocr_text` (and in the "
                  "raw reply). Cut off: replies Ollama stopped for repeating themselves (text "
                  "pages + photo pages); they count as pages without text.", "",
                  "| model | pages th / en / photo | CER th (median / mean) | CER en (median / mean) "
                  "| word F1 th | word F1 en | s/page (median) | photo pages with text (raw) | "
                  "cut off | VRAM loaded |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        summaries = {}
        for model, data in compare["models"].items():
            s = model_summary(data["rows"])
            summaries[model] = s
            loaded = data.get("loaded") or {}
            vram = (f"{loaded.get('vram_gb')} of {loaded.get('size_gb')} GB" if loaded else "-")
            lines.append(
                f"| {model}{' (default)' if model == DEFAULT_OCR_MODEL else ''} | "
                f"{s['n_th']} / {s['n_en']} / {s['photos']} | "
                f"{_fmt(s['cer_th'])} / {_fmt(s['cer_mean_th'])} | "
                f"{_fmt(s['cer_en'])} / {_fmt(s['cer_mean_en'])} | {_fmt(s['f1_th'])} | "
                f"{_fmt(s['f1_en'])} | {_fmt(s['seconds'], 1)} | "
                f"{s['photos_with_text']} of {s['photos']} ({s['photos_raw_text']}) | "
                f"{s['loops'] - s['photo_loops']} + {s['photo_loops']} | {vram} |")
        lines.append("")
        results["_summaries"] = summaries
    dpi = results.get("dpi")
    if dpi:
        lines += [f"## Rendering resolution ({dpi['model']})", "",
                  "| dpi | CER th (median) | CER en (median) | word F1 th | word F1 en | s/page | "
                  "prompt tokens (median) |", "|---|---|---|---|---|---|---|"]
        for value, rows in dpi["runs"].items():
            s = model_summary(rows)
            tokens = _median([r.get("prompt_tokens") or 0 for r in rows if "error" not in r])
            lines.append(f"| {value} | {_fmt(s['cer_th'])} | {_fmt(s['cer_en'])} | "
                         f"{_fmt(s['f1_th'])} | {_fmt(s['f1_en'])} | {_fmt(s['seconds'], 1)} | "
                         f"{_fmt(tokens, 0)} |")
        lines.append("")
    deck_part = results.get("decks")
    if deck_part:
        rows = deck_part["rows"]
        mode = deck_part.get("ocr", "auto")
        how = (f"Read as `qgen chunk/ingest/generate` read them: `--ocr auto`, OCR model "
               f"`{deck_part['model']}` at {deck_part['dpi']} dpi." if mode == "auto" else
               "Read with `--ocr never`: the OCR candidates are counted, not read (OCR columns "
               "are 0; see the image-only decks for OCR on whole decks).")
        lines += ["## Every deck", "",
                  f"{how} A page goes to OCR when its "
                  f"text layer has fewer than {PDF_OCR_MAX_TEXT_CHARS} characters "
                  f"(`PDF_OCR_MAX_TEXT_CHARS`) and a picture covers at least "
                  f"{PDF_OCR_MIN_IMAGE_SHARE:.0%} of it (`PDF_OCR_MIN_IMAGE_SHARE`). OCR pages: "
                  "pages whose text came (partly) from OCR; empty: no text after OCR (photos, "
                  "blank slides); OCR found nothing: OCR pages without text, of which cut off: "
                  "replies Ollama stopped for repeating themselves (after one reload and second "
                  "read). Thai repairs: split SARA AM put back / SARA AA from a font that "
                  "maps it to SARA AM / spaces closed inside a syllable / unmapped glyphs "
                  "restored. Text s: reading the text layer (pypdf, repairs, layout); OCR s: the "
                  "OCR calls.", "",
                  "| deck | lang | pages | text | to OCR | OCR | empty | under 40 chars | "
                  "OCR found nothing | Thai repairs (AM / AA / spaces / glyphs) | characters | "
                  "text s | OCR s |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            rep = r["repairs"]
            spaces = rep.get("aa_space", 0) + rep.get("mark_space", 0)
            cut = f" ({r['cut_off']} cut off)" if r.get("cut_off") else ""
            lines.append(
                f"| {labels.get(r['deck'], r['deck'])} | {r['lang']} | {r['pages']} | "
                f"{r['text_pages']} | "
                f"{r['candidates']} | {r['ocr_pages']} | {r['empty_pages']} | "
                f"{r['low_text_pages']} | {r['ocr_found_nothing']}{cut} | {rep.get('sara_am', 0)} / "
                f"{rep.get('sara_aa', 0)} / {spaces} / {rep.get('glyphs', 0)} | {r['chars']:,} | "
                f"{r['text_seconds']} | {r['ocr_seconds']} |")
        total = {key: sum(r[key] for r in rows) for key in
                 ("pages", "text_pages", "candidates", "ocr_pages", "empty_pages",
                  "low_text_pages", "ocr_found_nothing", "chars", "ocr_seconds", "text_seconds")}
        repairs = Counter()
        for r in rows:
            repairs.update(r["repairs"])
        lines.append(
            f"| **all {len(rows)} decks** | | {total['pages']} | {total['text_pages']} | "
            f"{total['candidates']} | {total['ocr_pages']} | {total['empty_pages']} | "
            f"{total['low_text_pages']} | {total['ocr_found_nothing']} | {repairs['sara_am']} / "
            f"{repairs['sara_aa']} / {repairs['aa_space'] + repairs['mark_space']} / "
            f"{repairs['glyphs']} | {total['chars']:,} | {total['text_seconds']:.1f} | "
            f"{total['ocr_seconds']:.1f} |")
        lines.append("")
        results["_deck_totals"] = {**total, "repairs": dict(repairs), "decks": len(rows)}
    raster = results.get("raster")
    if raster:
        lines += ["## Image-only decks", "",
                  f"Copies of {len(raster['rows'])} decks with every page saved as a picture at "
                  f"{raster['dpi']} dpi (`runs/extract-eval/raster/`, not in git), read with "
                  f"`--ocr auto` and `{raster['model']}`. CER, word F1 and word recall compare each "
                  "page's OCR text with the original deck's text layer (pages with at least 20 "
                  "characters). Recall is the share of the text layer's words OCR found; OCR also "
                  "reads text inside pictures that the text layer never had, which costs CER and "
                  "F1 but not recall. Characters: the lesson text from the image-only copy, and "
                  "from the original deck.", "",
                  "| deck | lang | pages | OCR pages | empty | characters (original) | CER (median) "
                  "| word F1 (mean) | word recall (mean) | OCR s | s/page |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in raster["rows"]:
            per_page = r["ocr_seconds"] / max(1, r["pages"])
            original = f" ({r['original_chars']:,})" if r.get("original_chars") else ""
            lines.append(f"| {labels.get(r['deck'], r['deck'])} | {r['lang']} | {r['pages']} | "
                         f"{r['ocr_pages']} | "
                         f"{r['empty_pages']} | {r['chars']:,}{original} | "
                         f"{_fmt(r['cer_median'])} | {_fmt(r['word_f1_mean'])} | "
                         f"{_fmt(r.get('word_recall_mean'))} | {r['ocr_seconds']} | "
                         f"{per_page:.1f} |")
        lines.append("")
    notes = results.get("notes") or default_notes(results)
    if notes:
        lines += ["## What the numbers mean for our defaults", "", *notes, ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """
    @param argv command-line arguments
    @return the exit status
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--parts", default="decks,compare,dpi,raster",
                        help="comma list of decks, compare, dpi, raster (report always runs)")
    parser.add_argument("--models", default=",".join(OCR_MODELS),
                        help="models for the compare part (others already measured are kept)")
    parser.add_argument("--limit", type=int, default=None,
                        help="compare and dpi parts: at most this many pages of each sample set")
    parser.add_argument("--deck-ocr", default="auto", choices=("auto", "never"),
                        help="decks part: read the OCR candidates (auto) or only count them")
    parser.add_argument("--no-cache", action="store_true", help="ask the models again")
    args = parser.parse_args(argv)
    if not TESTSETS.is_dir() or not any(TESTSETS.glob("*.pdf")):
        print(f"no decks in {TESTSETS}: this measurement needs the private slide-deck corpus "
              f"(not distributed; set {DECKS_DIR_ENV})", file=sys.stderr)
        return 1
    WORK.mkdir(parents=True, exist_ok=True)
    cache = None if args.no_cache else WORK / "cache"
    results_path = WORK / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    parts = {part.strip() for part in args.parts.split(",") if part.strip()}
    if "compare" in parts:
        results["compare"] = part_compare([m.strip() for m in args.models.split(",")], cache,
                                          results.get("compare"), args.limit)
    if "dpi" in parts:
        results["dpi"] = part_dpi(cache, args.limit)
    if "decks" in parts:
        results["decks"] = part_decks(cache, args.deck_ocr)
    if "raster" in parts:
        results["raster"] = part_raster(cache)
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(results)
    print(f"wrote {REPORT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
