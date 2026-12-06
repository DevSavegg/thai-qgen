"""
Tests for the document manifest of build_spec.py and the source checks that read it. Printing
needs Microsoft Edge and is not tested here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import build_spec as bs

DOCS = Path(__file__).resolve().parents[2]


def write_manifest(folder: Path, **overrides) -> Path:
    """
    Writes a small valid manifest into a folder, with some keys replaced or removed.

    @param folder the document folder
    @param overrides keys to replace; a value of None removes the key
    @return the folder
    """
    data = {"title": "เอกสารทดสอบ", "version": "0.1", "pdf": "Test-doc.pdf",
            "cover": "cover.local.yaml", "chapters": ["01-one.md"], "no_config_names": ["01-"]}
    for key, value in overrides.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    folder.mkdir(parents=True, exist_ok=True)
    (folder / bs.MANIFEST_NAME).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return folder


@pytest.mark.parametrize("folder, pdf, first, last", [
    ("spec", "Thai-QGen-spec.pdf", "00-front.md", "appendix-e-licences.md"),
    ("nlp-report", "Thai-QGen-NLP-report.pdf", "00-front.md", "08-limitations.md"),
])
def test_the_committed_manifests_load(folder, pdf, first, last):
    manifest = bs.load_manifest(DOCS / folder)
    assert manifest.final_pdf == (DOCS / folder / pdf).resolve()
    assert manifest.draft_pdf == bs.OUT_DIR / (Path(pdf).stem + "-draft.pdf")
    assert manifest.chapters[0] == first and manifest.chapters[-1] == last
    assert manifest.cover_file == (DOCS / "spec" / "cover.local.yaml").resolve()
    assert manifest.figures_dir == (DOCS / folder / "figures").resolve()


def test_every_specification_chapter_exists():
    manifest = bs.load_manifest(DOCS / "spec")
    assert len(manifest.chapters) == 17
    assert all(path.exists() for path in manifest.chapter_paths())


def test_a_missing_manifest_is_reported(tmp_path):
    with pytest.raises(bs.BuildError, match="document.json not found"):
        bs.load_manifest(tmp_path)


@pytest.mark.parametrize("overrides, message", [
    ({"chapters": None}, "missing keys: chapters"),
    ({"title": ""}, "title must be a non-empty string"),
    ({"chapters": []}, "chapters is empty"),
    ({"chapters": ["01-one.md", "01-one.md"]}, "listed twice"),
    ({"chapters": ["../spec/01-introduction.md"]}, "plain file name"),
    ({"pdf": "out/Test.pdf"}, "plain file name"),
    ({"pdf": "Test.html"}, "must end in .pdf"),
    ({"no_config_names": "01-"}, "list of non-empty strings"),
])
def test_a_bad_manifest_is_rejected(tmp_path, overrides, message):
    write_manifest(tmp_path, **overrides)
    with pytest.raises(bs.BuildError, match=message):
        bs.load_manifest(tmp_path)


def test_a_manifest_that_is_not_json_is_rejected(tmp_path):
    (tmp_path / bs.MANIFEST_NAME).write_text("title: x\n", encoding="utf-8")
    with pytest.raises(bs.BuildError, match="not valid JSON"):
        bs.load_manifest(tmp_path)


def test_a_relative_doc_folder_is_found_from_the_repository_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert bs.resolve_doc_dir(Path("docs/nlp-report")) == bs.REPO_ROOT / "docs" / "nlp-report"
    write_manifest(tmp_path / "docs" / "nlp-report")
    assert bs.resolve_doc_dir(Path("docs/nlp-report")) == tmp_path / "docs" / "nlp-report"


def test_the_cover_prints_the_manifest_title_and_version(tmp_path):
    manifest = bs.load_manifest(write_manifest(tmp_path))
    cover = bs.cover_html({}, False, manifest)
    assert "เอกสารทดสอบ" in cover and "ฉบับที่ 0.1" in cover
    assert "ฉบับที่ 2.0" in bs.cover_html({"version": "2.0"}, False, manifest)


def test_source_checks_read_the_chapters_and_figures_of_the_manifest(tmp_path):
    folder = write_manifest(tmp_path, chapters=["01-one.md", "02-two.md"])
    (folder / "figures").mkdir()
    (folder / "figures" / "fig-01-01-flow.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><title>t</title><desc>d</desc></svg>',
        encoding="utf-8")
    (folder / "01-one.md").write_text(
        "# บทที่ 1 หนึ่ง\n\nรูปที่ 1.1 แสดงลำดับ ค่า QGEN_MODEL อยู่ในข้อความ\n\n"
        "![รูปที่ 1.1 ลำดับ](figures/fig-01-01-flow.svg)\n\n*รูปที่ 1.1 ลำดับ*\n\n"
        "*ตารางที่ 1.1 ตารางที่ไม่มีใครอ้างถึง*\n\n| a |\n|---|\n| 1 |\n", encoding="utf-8")
    errors, warnings = bs.lint_sources(bs.load_manifest(folder))
    assert errors == ["01-one.md: ตารางที่ 1.1 is not mentioned in the text before it appears",
                      "missing chapter 02-two.md"]
    assert warnings == ["01-one.md: configuration name in prose ('QGEN_MODEL')"]
