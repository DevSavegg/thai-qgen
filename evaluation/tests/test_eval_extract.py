"""
Tests for evaluation/eval_extract.py on synthetic data: the scores (CER, word F1), the per-model
summary, the report and the refusal to run without the private decks. No Ollama, no network, and
no private PDFs (testsets/ is not in git).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from pdf_fixtures import FakeOcr, image_pdf

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    """
    @param name a script's file name without .py
    @return the script loaded as a module
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / "evaluation" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ev = _load("eval_extract")


def test_cer_ignores_whitespace_and_bullet_marks():
    assert ev.cer("- Round Robin\nscheduling", "• RoundRobin scheduling") == 0.0
    assert ev.cer("abcd", "abxd") == pytest.approx(0.25)
    assert ev.cer("น้ำตาล", "") == 1.0


def test_word_f1_ignores_order():
    assert ev.word_f1("ready running waiting", "waiting ready running", "en") == 1.0
    assert ev.word_f1("น้ำตาลทราย", "น้ำตาลทราย", "th") == 1.0
    assert ev.word_f1("a b c d", "a b", "en") == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert ev.word_f1("ready", "", "en") == 0.0


def test_thai_share():
    assert ev.thai_share("ภูมิปัญญา local") > 0.5 and ev.thai_share("Threads") == 0.0


def rows(cer_th, cer_en, photo_chars, seconds=2.0):
    """
    @return synthetic sample rows for one model
    """
    out = [{"set": "th", "lang": "th", "cer": c, "word_f1": 1 - c, "seconds": seconds,
            "load_s": 0.0, "raw_chars": 10, "chars": 10} for c in cer_th]
    out += [{"set": "en", "lang": "en", "cer": c, "word_f1": 1 - c, "seconds": seconds,
             "load_s": 0.0, "raw_chars": 10, "chars": 10} for c in cer_en]
    out += [{"set": "photo", "lang": "en", "seconds": 1.0, "load_s": 0.0, "raw_chars": 40,
             "chars": n} for n in photo_chars]
    out.append({"set": "th", "lang": "th", "error": "ReadTimeout: timed out"})
    return out


def test_model_summary_skips_failed_pages():
    summary = ev.model_summary(rows([0.1, 0.3, 0.2], [0.05, 0.15], [0, 0, 12]))
    assert summary["errors"] == 1 and summary["n_th"] == 3 and summary["n_en"] == 2
    assert summary["cer_th"] == pytest.approx(0.2) and summary["cer_en"] == pytest.approx(0.1)
    assert summary["photos"] == 3 and summary["photos_with_text"] == 1
    assert summary["photos_raw_text"] == 3 and summary["seconds"] == 2.0


def test_the_report_has_every_part_that_ran(tmp_path):
    results = {
        "compare": {"dpi": 150, "models": {
            ev.DEFAULT_OCR_MODEL: {"rows": rows([0.1], [0.05], [0]),
                                   "loaded": {"size_gb": 2.9, "vram_gb": 2.9}},
            "gemma3:4b": {"rows": rows([0.4], [0.2], [5]), "loaded": None}}},
        "decks": {"model": ev.DEFAULT_OCR_MODEL, "dpi": 150, "rows": [{
            "deck": "deck.pdf", "lang": "th", "slides": True, "pages": 10, "text_pages": 6,
            "ocr_pages": 3, "empty_pages": 1, "candidates": 4, "ocr_found_nothing": 1,
            "low_text_pages": 4, "repairs": {"sara_am": 7, "mark_space": 2}, "chars": 5000,
            "ocr_chars": 900, "ocr_seconds": 12.5, "text_seconds": 0.4, "warnings": []}]},
        "raster": {"model": ev.DEFAULT_OCR_MODEL, "dpi": 150, "rows": [{
            "deck": "deck.pdf", "copy": "deck (image-only).pdf", "lang": "th", "pages": 10,
            "ocr_pages": 9, "empty_pages": 1, "chars": 4000, "ocr_seconds": 30.0,
            "seconds": 31.0, "pages_scored": 8, "cer_median": 0.08, "word_f1_mean": 0.9,
            "slides": True}]},
        "notes": ["- A note."],
    }
    path = tmp_path / "extraction.md"
    ev.write_report(results, path)
    report = path.read_text(encoding="utf-8")
    assert "## OCR models" in report and f"{ev.DEFAULT_OCR_MODEL} (default)" in report
    assert "| 1 / 1 / 1 |" in report and "0 of 1 (1)" in report and "2.9 of 2.9 GB" in report
    assert "## Every deck" in report and "| 7 / 0 / 2 / 0 |" in report
    assert "**all 1 decks**" in report
    assert "## Image-only decks" in report and "0.080" in report and "3.0 |" in report
    assert "## What the numbers mean for our defaults" in report and "- A note." in report


def test_caching_ocr_reads_each_image_once(tmp_path, monkeypatch):
    fake = FakeOcr(["Hello\n<figure>a dog</figure>"], model="some/model:1b")
    monkeypatch.setattr(ev, "OllamaOcr", lambda model, timeout: fake)
    client = ev.CachingOcr("some/model:1b", tmp_path)
    first = client.read(b"png-bytes")
    second = client.read(b"png-bytes")
    assert first.text == second.text == "Hello" and client.calls == 1
    assert len(fake.images) == 1 and second.raw == "Hello\n<figure>a dog</figure>"
    assert (tmp_path / "some_model_1b").is_dir()


def test_rasterize_writes_an_image_only_copy(tmp_path):
    from qgen.extract import extract_bytes

    source = tmp_path / "deck.pdf"
    source.write_bytes(image_pdf(2))
    copy = ev.rasterize(source, tmp_path / "raster", dpi=36)
    assert copy.name == "deck (image-only).pdf"
    document = extract_bytes(copy.read_bytes(), copy.name,
                             ocr_client=FakeOcr(["Slide text one", "Slide text two"]))
    assert document.pages == 2 and document.ocr_pages == [1, 2]


def test_without_the_private_decks_the_script_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ev, "TESTSETS", tmp_path / "missing")
    assert ev.main(["--parts", "decks"]) == 1
    assert "needs the private slide-deck corpus" in capsys.readouterr().err


def test_without_written_notes_the_report_derives_them_from_the_numbers(tmp_path):
    results = {"compare": {"dpi": 150, "models": {
        ev.DEFAULT_OCR_MODEL: {"rows": rows([0.1], [0.05], [0, 0]), "loaded": None},
        "gemma3:4b": {"rows": rows([0.4], [0.2], [5, 0]), "loaded": None}}},
        "dpi": {"model": ev.DEFAULT_OCR_MODEL, "runs": {"100": rows([0.2], [0.1], []),
                                                         "150": rows([0.1], [0.05], [])}}}
    path = tmp_path / "extraction.md"
    ev.write_report(results, path)
    report = path.read_text(encoding="utf-8")
    assert f"**OCR model: `{ev.DEFAULT_OCR_MODEL}` is the default**" in report
    assert "(rank 1 of 2)" in report and "kept text on 0 of 2 photo-only pages" in report
    assert "`gemma3:4b`: median CER 0.400 Thai" in report and "100 dpi: CER 0.200 th" in report


def test_raw_text_on_a_photo_does_not_count_a_requested_no_text_answer():
    assert ev.raw_text_chars("NO_TEXT") == 0 and ev.raw_text_chars("No text.") == 0
    assert ev.raw_text_chars("<figure>ภาพป่าไม้</figure>") > 0
    assert ev.raw_text_chars("The image shows a forest") > 0


def test_the_report_names_decks_by_anonymised_ids_only(tmp_path):
    results = {"decks": {"model": ev.DEFAULT_OCR_MODEL, "dpi": 150, "rows": [{
        "deck": name, "lang": "th", "slides": True, "pages": 2, "text_pages": 2, "ocr_pages": 0,
        "empty_pages": 0, "candidates": 0, "ocr_found_nothing": 0, "low_text_pages": 0,
        "repairs": {}, "chars": 100, "ocr_chars": 0, "ocr_seconds": 0.0, "text_seconds": 0.1,
        "warnings": []} for name in ("zeta private.pdf", "alpha private.pdf")]},
        "notes": ["- A note."]}
    path = tmp_path / "extraction.md"
    ev.write_report(results, path)
    report = path.read_text(encoding="utf-8")
    assert "| deck-01 | th |" in report and "| deck-02 | th |" in report
    assert "private.pdf" not in report


def test_the_sample_comes_from_a_local_manifest(tmp_path):
    assert ev.load_sample(tmp_path / "missing.json")["sample_th"] == []
    manifest = tmp_path / "decks.json"
    manifest.write_text('{"sample_th": [["deck-a", 3]], "raster_decks": ["deck-b"]}', encoding="utf-8")
    sample = ev.load_sample(manifest)
    assert sample["sample_th"] == [("deck-a", 3)] and sample["raster_decks"] == ["deck-b"]
    manifest.write_text('{"sample_en": ["deck-a"]}', encoding="utf-8")
    with pytest.raises(ValueError):
        ev.load_sample(manifest)


def test_the_example_manifest_has_the_expected_shape():
    sample = ev.load_sample(ROOT / "evaluation" / "decks.example.json")
    assert sample["sample_th"] and sample["sample_en"] and sample["sample_photo"]
    assert sample["raster_decks"]
