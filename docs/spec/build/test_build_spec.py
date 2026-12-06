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


def test_the_specification_prints_in_th_sarabun_and_the_report_keeps_the_default():
    spec = bs.load_manifest(DOCS / "spec")
    assert spec.typography == "sarabun" and spec.style.required_font == "THSarabunPSK"
    report = bs.load_manifest(DOCS / "nlp-report")
    assert report.typography == bs.DEFAULT_TYPOGRAPHY and report.style.css == "print.css"
    assert all((bs.BUILD_DIR / style.css).exists() for style in bs.TYPOGRAPHIES.values())


def test_an_unknown_typography_is_rejected(tmp_path):
    write_manifest(tmp_path, typography="comic")
    with pytest.raises(bs.BuildError, match="typography must be one of plex, sarabun"):
        bs.load_manifest(tmp_path)


def test_a_typography_that_needs_installed_fonts_reports_the_missing_ones(tmp_path, monkeypatch):
    monkeypatch.setenv(bs.SYSTEM_FONTS_ENV, str(tmp_path))
    style = bs.Typography(name="t", css="print.css", embedded=(), system_fonts=("A.ttf", "B.ttf"))
    (tmp_path / "A.ttf").write_bytes(b"")
    with pytest.raises(bs.BuildError, match=r"fonts not installed: B\.ttf"):
        bs.font_face_css(tmp_path, style)
    (tmp_path / "B.ttf").write_bytes(b"")
    assert bs.font_face_css(tmp_path, style) == ""


def test_figure_text_takes_the_document_font_and_code_labels_keep_theirs():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" font-family="IBM Plex Sans Thai" '
           'font-size="10"><text x="1" font-size="12">หัวข้อ</text>'
           '<text font-family="IBM Plex Mono, monospace" font-size="8">/jobs</text>'
           '<rect width="10" height="10"/></svg>')
    restyled = bs.restyle_svg_text(svg, '"TH SarabunPSK", sans-serif', 1.5)
    assert "font-family='\"TH SarabunPSK\", sans-serif' font-size=\"15\"" in restyled
    assert '<text x="1" font-size="18">หัวข้อ</text>' in restyled
    assert '<text font-family="IBM Plex Mono, monospace" font-size="8">/jobs</text>' in restyled
    assert '<rect width="10" height="10"/>' in restyled


def test_a_paragraph_stays_with_the_table_figure_or_list_it_introduces(tmp_path):
    (tmp_path / "f.png").write_bytes(b"")
    source = ("# บทที่ 1 หนึ่ง\n\nข้อความทั่วไป\n\nตารางที่ 1.1 แสดงค่า\n\n*ตารางที่ 1.1 ค่า*\n\n"
              "| a |\n|---|\n| 1 |\n\nรูปที่ 1.1 แสดงลำดับ\n\n![รูปที่ 1.1 ลำดับ](f.png)\n\n"
              "*รูปที่ 1.1 ลำดับ*\n\nรายการมีดังนี้\n\n- หนึ่ง\n- สอง\n\nข้อความปิดท้าย\n")
    body = bs.postprocess(bs.markdown_to_html(source), bs.Document(body=""), tmp_path)
    assert body.count('<p class="keep-next">') == 3
    for kept in ("ตารางที่ 1.1 แสดงค่า", "รูปที่ 1.1 แสดงลำดับ", "รายการมีดังนี้"):
        assert f'<p class="keep-next">{kept}</p>' in body
    assert "<p>ข้อความทั่วไป</p>" in body and "<p>ข้อความปิดท้าย</p>" in body


def test_a_long_paragraph_in_front_of_a_figure_is_body_text(tmp_path):
    (tmp_path / "f.png").write_bytes(b"")
    long_text = "คำอธิบายของรูปที่ 1.1 " + "ข้อความ " * 40
    assert len(long_text.strip()) > bs.FIGURE_INTRO_CHARS
    source = (f"# บทที่ 1 หนึ่ง\n\n{long_text.strip()}\n\n![รูปที่ 1.1 ลำดับ](f.png)\n\n"
              "*รูปที่ 1.1 ลำดับ*\n")
    body = bs.postprocess(bs.markdown_to_html(source), bs.Document(body=""), tmp_path)
    assert "keep-next" not in body and '<figure class="fig"' in body


@pytest.mark.parametrize("sizes, fails", [
    ({16.0: 600, 14.0: 900, 24.0: 20}, False),
    ({12.3: 600, 10.8: 900, 18.5: 20}, True),
    ({}, True),
])
def test_a_document_that_edge_scaled_down_fails_the_size_check(monkeypatch, sizes, fails):
    monkeypatch.setattr(bs, "printed_text_sizes", lambda path: sizes)
    assert bs.check_body_size(Path("spec.pdf"), bs.TYPOGRAPHIES["sarabun"]) is fails
    assert bs.check_body_size(Path("report.pdf"), bs.TYPOGRAPHIES["plex"]) is False


def test_short_code_in_a_table_cell_stays_on_one_line(tmp_path):
    source = ("# บทที่ 1 หนึ่ง\n\nตารางที่ 1.1 แสดงไฟล์ และ `-kahoot.xlsx` ในข้อความ\n\n*ตารางที่ 1.1 ไฟล์*\n\n"
              "| ไฟล์ | คำสั่ง |\n|---|---|\n| `-kahoot.xlsx` | `uv run qgen serve --port 8000` |\n")
    body = bs.postprocess(bs.markdown_to_html(source), bs.Document(body=""), tmp_path)
    assert '<td><code class="nw">-kahoot.xlsx</code></td>' in body
    assert "<td><code>uv run qgen serve --port 8000</code></td>" in body
    assert "และ <code>-kahoot.xlsx</code> ในข้อความ" in body


def test_a_fenced_block_under_a_list_item_stays_in_the_numbered_list():
    source = ("ขั้นตอนมีดังนี้\n\n1. ติดตั้ง\n\n   ```\n   git clone x\n   cd x\n   ```\n\n"
              "2. เริ่ม server\n\n   ```\n   uv run qgen serve\n   ```\n\nข้อความปิดท้าย\n\n"
              "```\nroot block\n```\n")
    body = bs.markdown_to_html(source)
    assert body.count("<ol>") == 1 and body.count("<li>") == 2
    assert "<pre><code>git clone x\ncd x\n</code></pre>" in body
    assert "<pre><code>uv run qgen serve\n</code></pre>" in body
    assert "<pre><code>root block\n</code></pre>" in body and "```" not in body


def test_long_code_in_a_table_cell_breaks_after_its_separators(tmp_path):
    source = ("# บทที่ 1 หนึ่ง\n\nตารางที่ 1.1 แสดงตัวแปร\n\n*ตารางที่ 1.1 ตัวแปร*\n\n"
              "| ตัวแปร | `.env` | ค่า |\n|---|---|---:|\n"
              "| `QGEN_OLLAMA_FALLBACK_URL` | `deploy/runpod/models.lock.json` | `http://127.0.0.1:11434` |\n")
    html = bs.markdown_to_html(source)
    sarabun = bs.postprocess(html, bs.Document(body=""), tmp_path, typography=bs.TYPOGRAPHIES["sarabun"])
    assert '<th><code class="nw">.env</code></th>' in sarabun
    assert "<code>QGEN_<wbr>OLLAMA_<wbr>FALLBACK_<wbr>URL</code>" in sarabun
    assert "<code>deploy/<wbr>runpod/<wbr>models.<wbr>lock.<wbr>json</code>" in sarabun
    assert "<code>http://<wbr>127.0.0.1:<wbr>11434</code></td>" in sarabun
    plex = bs.postprocess(html, bs.Document(body=""), tmp_path, typography=bs.TYPOGRAPHIES["plex"])
    assert "<wbr>" not in plex and "<code>QGEN_OLLAMA_FALLBACK_URL</code>" in plex


def test_long_code_in_a_paragraph_breaks_after_its_separators_and_a_code_block_does_not(tmp_path):
    source = ("# บทที่ 1 หนึ่ง\n\nเปิดลิงก์ `http://127.0.0.1:8000/setup?code=...` แล้วตั้งค่า `.env`\n\n"
              "```\nhttp://127.0.0.1:8000/setup?code=...\n```\n")
    body = bs.postprocess(bs.markdown_to_html(source), bs.Document(body=""), tmp_path,
                          typography=bs.TYPOGRAPHIES["sarabun"])
    assert "<code>http://<wbr>127.0.0.1:<wbr>8000/<wbr>setup?code=...</code> แล้วตั้งค่า <code>.env</code>" in body
    assert "<code>QGEN_<wbr>OLLAMA_<wbr>URL</code>" in bs.postprocess(
        bs.markdown_to_html("ตัวแปร `QGEN_OLLAMA_URL` ในข้อความ"), bs.Document(body=""), tmp_path,
        typography=bs.TYPOGRAPHIES["sarabun"])
    assert "<pre><code>http://127.0.0.1:8000/setup?code=...\n</code></pre>" in body


def test_an_english_list_item_is_justified_between_words(tmp_path):
    source = ("# บทที่ 1 หนึ่ง\n\n1. IEEE Std 1016-2009, IEEE Standard for Information Technology\n"
              "2. คณะผู้จัดทำใช้ model ขนาด 4B สำหรับการสร้างคำถามภาษาไทยทั้งหมด\n")
    body = bs.postprocess(bs.markdown_to_html(source), bs.Document(body=""), tmp_path)
    assert '<li class="latin">IEEE Std 1016-2009' in body
    assert "<li>คณะผู้จัดทำใช้ model" in body


def test_a_short_plain_table_cell_stays_on_one_line(tmp_path):
    source = ("# บทที่ 1 หนึ่ง\n\nตารางที่ 1.1 แสดงคอลัมน์\n\n*ตารางที่ 1.1 คอลัมน์*\n\n"
              "| คอลัมน์ | ค่าว่าง | ความหมาย |\n|---|---|---|\n"
              "| FR-ACC-01 | ไม่ได้ | ข้อความที่ยาวกว่าสิบหกตัวอักษรและขึ้นบรรทัดใหม่ได้ |\n")
    body = bs.postprocess(bs.markdown_to_html(source), bs.Document(body=""), tmp_path)
    assert '<th class="nw">ค่าว่าง</th>' in body and '<td class="nw">ไม่ได้</td>' in body
    assert '<td class="req-id">FR-ACC-01</td>' in body
    assert "<td>ข้อความที่ยาวกว่าสิบหกตัวอักษรและขึ้นบรรทัดใหม่ได้</td>" in body


def test_a_label_stays_with_the_code_block_it_names(tmp_path):
    source = "# บทที่ 1 หนึ่ง\n\n`qgen.checks.PROMPT`\n\n```\nAnswer the question.\n```\n"
    body = bs.postprocess(bs.markdown_to_html(source), bs.Document(body=""), tmp_path)
    assert '<p class="keep-next"><code>qgen.checks.PROMPT</code></p>' in body
