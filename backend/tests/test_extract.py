"""
Tests for qgen.extract: PDF, DOCX, HTML, TXT and Markdown files to normalized lesson text.

Every fixture is built in the test: PDFs are written by hand (Helvetica for English; a Type0 font
with a /ToUnicode map for Thai, which is all pypdf needs to extract text), DOCX files with
python-docx. No network, no GPU.
"""

from __future__ import annotations

import functools
import io
import json
import re
from pathlib import Path

import docx
import pypdf
import pytest
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches

from qgen import extract as qextract
from qgen.extract import (
    SUPPORTED_EXTENSIONS,
    ExtractedDocument,
    PageInfo,
    UnsupportedFileError,
    extract_bytes,
    extract_file,
)
from qgen.text import normalize

LESSON_DIR = Path(__file__).resolve().parents[2] / "data" / "test" / "lessons"
LESSON_PATHS = sorted(LESSON_DIR.glob("*.json"))

MAI_EK, MAI_THO, NIKHAHIT, SARA_AA, SARA_AM = "\u0e48", "\u0e49", "\u0e4d", "\u0e32", "\u0e33"
UPPER_VOWELS = set("\u0e31\u0e34\u0e35\u0e36\u0e37\u0e47")
TONE_MARKS = set("\u0e48\u0e49\u0e4a\u0e4b")


@functools.cache
def lesson(path: Path) -> dict:
    """
    @param path a test lesson file
    @return the lesson record, with "text" normalized
    """
    record = json.loads(path.read_text(encoding="utf-8"))
    return {**record, "text": normalize(record["text"])}


# ---------------------------------------------------------------- hand-written PDFs


def pdf_file(page_contents: list[bytes], font_objects: list[bytes]) -> bytes:
    """
    Writes a PDF: catalog, page tree, the font objects (the first one is /F1 on every page), then
    one page object and one content stream per page.

    @param page_contents each page's content stream
    @param font_objects font and font-support objects, numbered from 3
    @return the PDF bytes, with a correct cross-reference table
    """
    first_page = 3 + len(font_objects)
    kids = " ".join(f"{first_page + 2 * i} 0 R" for i in range(len(page_contents)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_contents)} >>".encode(),
        *font_objects,
    ]
    for i, content in enumerate(page_contents):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {first_page + 2 * i + 1} 0 R >>".encode()
        )
        objects.append(pdf_stream(content))
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\n" % (len(objects) + 1)
    out += b"startxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)


def pdf_stream(data: bytes) -> bytes:
    """
    @param data stream content
    @return a PDF stream object body
    """
    return b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"


def english_pdf(pages: list[list[str]]) -> bytes:
    """
    @param pages each page's lines, drawn top to bottom in Helvetica (WinAnsi encoding)
    @return the PDF bytes
    """
    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    contents = []
    for lines in pages:
        operators = ["BT", "/F1 11 Tf", "14 TL", "72 760 Td"]
        for line in lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            operators.append(f"({escaped}) Tj T*")
        operators.append("ET")
        contents.append("\n".join(operators).encode("cp1252"))
    return pdf_file(contents, [font])


def chrome_glyphs(line: str) -> list[str]:
    """
    Turns Thai text into the glyph sequence Chrome writes to a PDF: SARA AM as NIKHAHIT + SARA AA,
    and a tone mark above an upper vowel or SARA AM as a separate "high" glyph.

    @param line Thai text
    @return glyph keys: a character, or "high" + a tone mark
    """
    glyphs: list[str] = []
    i = 0
    while i < len(line):
        char = line[i]
        following = line[i + 1] if i + 1 < len(line) else ""
        if char in TONE_MARKS and following == SARA_AM:
            glyphs += [NIKHAHIT, "high" + char, SARA_AA]
            i += 2
            continue
        if char == SARA_AM:
            glyphs += [NIKHAHIT, SARA_AA]
        elif char in TONE_MARKS and glyphs and glyphs[-1] in UPPER_VOWELS:
            glyphs.append("high" + char)
        else:
            glyphs.append(char)
        i += 1
    return glyphs


def thai_pdf(pages: list[list[str]], *, unmapped_high_tones: bool = False,
             glyph_text: dict[str, str] | None = None, first_cid: int = 1) -> bytes:
    """
    Writes a PDF with a Type0 font whose /ToUnicode map gives each glyph its text.

    @param pages each page's lines of text
    @param unmapped_high_tones draw tone marks the way Chrome does (chrome_glyphs) and map the
           "high" tone glyphs to U+0000, as Chrome's /ToUnicode maps do
    @param glyph_text overrides the text of single-character glyphs, e.g. a private-use code point
           that an old Thai font uses
    @param first_cid the CID of the first glyph; 0 tests that CID 0 is read correctly
    @return the PDF bytes
    """
    glyph_text = glyph_text or {}
    glyph_lines = [
        [chrome_glyphs(line) if unmapped_high_tones else list(line) for line in lines]
        for lines in pages
    ]
    keys = sorted({glyph for lines in glyph_lines for line in lines for glyph in line})
    cid = {key: first_cid + i for i, key in enumerate(keys)}
    entries = []
    for key in keys:
        text = "\x00" if key.startswith("high") else glyph_text.get(key, key)
        entries.append(f"<{cid[key]:04X}> <{text.encode('utf-16-be').hex().upper()}>")
    cmap = "\n".join(
        [
            "/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
            "/CMapName /Adobe-Identity-UCS def", "/CMapType 2 def",
            "1 begincodespacerange", "<0000> <FFFF>", "endcodespacerange",
            f"{len(entries)} beginbfchar", *entries, "endbfchar",
            "endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end",
        ]
    ).encode()
    fonts = [
        b"<< /Type /Font /Subtype /Type0 /BaseFont /ThaiTest /Encoding /Identity-H "
        b"/DescendantFonts [4 0 R] /ToUnicode 6 0 R >>",
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ThaiTest /CIDSystemInfo "
        b"<< /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor 5 0 R "
        b"/DW 500 /CIDToGIDMap /Identity >>",
        b"<< /Type /FontDescriptor /FontName /ThaiTest /Flags 4 /FontBBox [0 -200 1000 900] "
        b"/ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>",
        pdf_stream(cmap),
    ]
    contents = []
    for lines in glyph_lines:
        operators = ["BT", "/F1 12 Tf", "16 TL", "72 760 Td"]
        for line in lines:
            operators.append("<" + "".join(f"{cid[glyph]:04X}" for glyph in line) + "> Tj T*")
        operators.append("ET")
        contents.append("\n".join(operators).encode())
    return pdf_file(contents, fonts)


def wrap_thai(paragraph: str, width: int = 60) -> list[str]:
    """
    Breaks a Thai paragraph into lines the way a browser wraps it: before a Thai consonant that
    follows Thai text or a space (never inside a cluster, never after an opening bracket), keeping
    a space at the end of the line it breaks after.

    @param paragraph Thai text
    @param width target characters per line
    @return the lines; "".join(lines) == paragraph
    """
    lines = []
    start = 0
    while len(paragraph) - start > width:
        cut = start + width
        while cut < len(paragraph) and not (
            "\u0e01" <= paragraph[cut] <= "\u0e2e"
            and ("\u0e01" <= paragraph[cut - 1] <= "\u0e4f" or paragraph[cut - 1] == " ")
        ):
            cut += 1
        lines.append(paragraph[start:cut])
        start = cut
    lines.append(paragraph[start:])
    return lines


# Lines that run to the right margin, all different: a line repeated at the top or bottom of
# several pages would be dropped as a running header.
FULL = "The quick brown fox jumps over the lazy dog near the old river bank"
FULL_B = "A slow green turtle walks under the tall tree beside the quiet pond"
FULL_C = "Seven small birds sing above the busy market in the early morning"
FULL_D = "Bright yellow flowers grow along the narrow road toward the hills"
SUBJECTS = ["Mitochondria", "Ribosomes", "Chloroplasts", "Vacuoles"]


def test_english_pdf_joins_wrapped_lines_and_separates_pages(tmp_path):
    path = tmp_path / "cells.pdf"
    path.write_bytes(
        english_pdf(
            [
                [FULL, FULL_B, "and stops (here).", FULL_C, "This is the second paragraph."],
                [FULL_D, "Page two ends with C:\\path."],
            ]
        )
    )
    doc = extract_file(path)
    assert doc == ExtractedDocument(
        title="cells",
        text=(
            f"{FULL} {FULL_B} and stops (here).\n{FULL_C} This is the second paragraph.\n\n"
            f"{FULL_D} Page two ends with C:\\path."
        ),
        lang="en",
        source="cells.pdf",
        pages=2,
        warnings=[],
        pages_without_text=[],
        page_info=[PageInfo(number=1, method="text", chars=203, text_chars=203),
                   PageInfo(number=2, method="text", chars=78, text_chars=78)],
        slides=False,
        repairs={},
        ocr_mode="auto",
    )
    assert doc.text_page_share == 1.0
    assert doc.ocr_pages == [] and doc.ocr_seconds == 0.0 and doc.ocr_model is None


def test_pdf_list_items_and_hyphenated_words():
    data = english_pdf(
        [
            [
                FULL + " well-",
                "known " + FULL_B,
                "- a list item that is long enough for the page to wrap it onto",
                "a second line",
                "2. a numbered item",
            ]
        ]
    )
    text = extract_bytes(data, "list.pdf").text
    assert text.split("\n") == [
        f"{FULL} well-known {FULL_B}",
        "- a list item that is long enough for the page to wrap it onto a second line",
        "2. a numbered item",
    ]


def test_pdf_drops_running_headers_and_page_numbers():
    pages = [
        [
            "Biology 101: Cells",
            f"{subject} are described on this page.",
            "Repeated mid-page sentence.",
            f"More about {subject.lower()} follows.",
            f"{subject} end the page.",
            f"Page {n} of 4",
        ]
        for n, subject in enumerate(SUBJECTS, start=1)
    ]
    doc = extract_bytes(english_pdf(pages), "notes.pdf")
    assert "Biology 101" not in doc.text and "Page" not in doc.text
    # The same sentence in the middle of every page is content, not a header.
    assert doc.text.count("Repeated mid-page sentence.") == 4
    assert all(f"{subject} end the page." in doc.text for subject in SUBJECTS)
    assert doc.warnings == ["dropped 8 header/footer lines that repeat across pages"]


def test_pdf_keeps_edge_lines_of_two_different_pages():
    doc = extract_bytes(english_pdf([["Alpha intro", FULL], ["Beta intro", FULL_B]]), "two.pdf")
    assert "Alpha intro" in doc.text and "Beta intro" in doc.text


def test_pdf_page_without_text_is_reported():
    doc = extract_bytes(english_pdf([[FULL], [], ["Short."], [FULL_B]]), "scan.pdf")
    assert doc.pages == 4
    assert doc.pages_without_text == [2, 3]
    assert doc.warnings == ["pages 2-3 have no text layer (scanned?)"]
    assert doc.text_page_share == 0.5
    assert doc.text == f"{FULL}\n\nShort.\n\n{FULL_B}"


def test_short_one_page_pdf_is_read_with_a_warning():
    doc = extract_bytes(english_pdf([["Cells."]]), "tiny.pdf")
    assert doc.text == "Cells."
    assert doc.warnings == ["page 1 has no text layer (scanned?)"]


def test_scanned_page_warning_lists_ranges():
    warning = qextract._scanned_pages_warning
    assert warning([3]) == "page 3 has no text layer (scanned?)"
    assert warning([2, 3, 4, 9, 11, 12]) == "pages 2-4, 9, 11-12 have no text layer (scanned?)"


def test_pdf_without_any_text_layer_is_unsupported():
    with pytest.raises(UnsupportedFileError, match="no text layer on any of its 2 pages"):
        extract_bytes(english_pdf([[], []]), "scan.pdf")


def test_damaged_pdf_is_unsupported():
    with pytest.raises(UnsupportedFileError, match="cannot read the PDF"):
        extract_bytes(b"%PDF-1.4\nthis is not a pdf", "broken.pdf")


def encrypted(data: bytes, user_password: str) -> bytes:
    """
    @param data a PDF
    @param user_password the password needed to open it ("" opens without one)
    @return the PDF encrypted with RC4, which pypdf handles without extra packages
    """
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(io.BytesIO(data)))
    writer.encrypt(user_password=user_password, owner_password="owner", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_password_protected_pdf_is_unsupported_but_owner_only_lock_is_read():
    data = english_pdf([[FULL]])
    with pytest.raises(UnsupportedFileError, match="password-protected"):
        extract_bytes(encrypted(data, "secret"), "locked.pdf")
    assert extract_bytes(encrypted(data, ""), "printable.pdf").text == FULL


def test_thai_pdf_lines_join_without_spaces_and_pua_marks_are_fixed():
    paragraph = lesson(LESSON_DIR / "th-dna.json")["text"].split("\n")[2]
    lines = wrap_thai(paragraph)
    assert len(lines) > 4
    # Old Thai fonts map shifted tone marks to private-use code points (U+F70A is MAI EK, low).
    data = thai_pdf([lines], glyph_text={MAI_EK: "\uf70a"})
    doc = extract_bytes(data, "dna.pdf")
    assert doc.text == paragraph
    assert doc.lang == "th"


def test_thai_pdf_split_sara_am_is_rejoined():
    sugar_force = "\u0e19\u0e49\u0e33\u0e15\u0e32\u0e25 \u0e01\u0e33\u0e25\u0e31\u0e07"
    data = thai_pdf([[sugar_force]], glyph_text={SARA_AM: NIKHAHIT + SARA_AA})
    assert extract_bytes(data, "am.pdf").text == sugar_force


@pytest.mark.parametrize("lesson_id", ["th-dna", "th-cell", "th-moon"])
def test_thai_pdf_restores_tone_marks_that_map_to_nothing(lesson_id):
    paragraphs = lesson(LESSON_DIR / f"{lesson_id}.json")["text"].split("\n")
    body = [p for p in paragraphs if p and not p.startswith("#")][:3]
    pages = [wrap_thai(p) for p in body]

    unrestored = pypdf.PdfReader(io.BytesIO(thai_pdf(pages, unmapped_high_tones=True)))
    assert "\x00" in unrestored.pages[0].extract_text()

    doc = extract_bytes(thai_pdf(pages, unmapped_high_tones=True), f"{lesson_id}.pdf")
    assert doc.text == "\n\n".join(body)
    assert any(w.startswith("restored ") and "MAI EK" in w for w in doc.warnings)


def test_restoration_drops_marks_that_do_not_follow_thai_text():
    high = chr(0xF0000)
    pages = [f"\u0e17\u0e35{high}\u0e21\u0e35 \u0e17\u0e35{high}\u0e19\u0e35\u0e49 {high}\n{high}x"]
    restored, counts = qextract._restore_unmapped_glyphs(pages)
    assert restored == ["\u0e17\u0e35\u0e48\u0e21\u0e35 \u0e17\u0e35\u0e48\u0e19\u0e35\u0e49 \nx"]
    assert counts == {MAI_EK: 2}


def test_cmap_entry_with_source_code_zero_keeps_its_pairing():
    text = "\u0e01\u0e32\u0e23\u0e40\u0e23\u0e35\u0e22\u0e19"
    data = thai_pdf([[text]], first_cid=0)
    assert extract_bytes(data, "zero.pdf").text == text


# ---------------------------------------------------------------- DOCX


def add_tracked_runs(paragraph, inserted: str, deleted: str) -> None:
    """
    Appends a tracked insertion, a tracked deletion and a hyperlink run to a paragraph.

    @param paragraph a python-docx Paragraph
    @param inserted text of the inserted run
    @param deleted text of the deleted run
    """
    insertion = OxmlElement("w:ins")
    insertion.set(qn("w:id"), "1")
    insertion.set(qn("w:author"), "teacher")
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = inserted
    run.append(text)
    insertion.append(run)
    paragraph._p.append(insertion)

    deletion = OxmlElement("w:del")
    deletion.set(qn("w:id"), "2")
    deletion.set(qn("w:author"), "teacher")
    run = OxmlElement("w:r")
    deleted_text = OxmlElement("w:delText")
    deleted_text.text = deleted
    run.append(deleted_text)
    deletion.append(run)
    paragraph._p.append(deletion)

    hyperlink = OxmlElement("w:hyperlink")
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = " (link)"
    run.append(text)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def thai_paragraph() -> str:
    """
    @return the first paragraph of the Thai cell lesson, which names some terms in English
    """
    return lesson(LESSON_DIR / "th-cell.json")["text"].split("\n")[2]


def write_lesson_docx(path: Path) -> None:
    """
    Writes a Thai/English DOCX with every structure extract reads.

    @param path where to save it
    """
    document = docx.Document()
    document.add_heading("\u0e40\u0e0b\u0e25\u0e25\u0e4c (Cell)", level=0)
    document.add_heading("\u0e42\u0e04\u0e23\u0e07\u0e2a\u0e23\u0e49\u0e32\u0e07", level=1)
    document.add_paragraph(
        "\u0e40\u0e0b\u0e25\u0e25\u0e4c\u0e40\u0e1b\u0e47\u0e19\u0e2b\u0e19\u0e48\u0e27\u0e22"
        "\u0e1e\u0e37\u0e49\u0e19\u0e10\u0e32\u0e19 The cell is the unit of life."
    )
    document.add_paragraph(thai_paragraph())
    document.add_paragraph("")
    document.add_heading("Organelles", level=2)
    document.add_paragraph("Mitochondria", style="List Bullet")
    document.add_paragraph("Nucleus", style="List Number")
    table = document.add_table(rows=3, cols=2)
    for row, (part, job) in zip(table.rows, [("Part", "Job"), ("Ribosome", "makes protein")]):
        row.cells[0].text = part
        row.cells[1].text = job
    merged = table.rows[2].cells[0].merge(table.rows[2].cells[1])
    merged.text = "Both columns"
    document.add_heading("Summary", level=3)
    with_break = document.add_paragraph("line one")
    with_break.runs[0].add_break()
    with_break.add_run("line two")
    tabbed = document.add_paragraph("A\tB")
    tabbed.paragraph_format.tab_stops.add_tab_stop(Inches(1))
    add_tracked_runs(document.add_paragraph("Kept "), "inserted", "deleted")
    toc = document.styles.add_style("TOC 1", WD_STYLE_TYPE.PARAGRAPH)
    document.add_paragraph("Organelles ........ 2", style=toc)
    custom = document.styles.add_style("Lesson Section", WD_STYLE_TYPE.PARAGRAPH)
    custom.base_style = document.styles["Heading 2"]
    document.add_paragraph("Custom section", style=custom)
    outlined = document.add_paragraph("Outline level heading")
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "2")
    outlined._p.get_or_add_pPr().append(outline)
    document.save(path)


def test_docx_headings_lists_tables_and_runs(tmp_path):
    path = tmp_path / "cell lesson.docx"
    write_lesson_docx(path)
    doc = extract_file(path)
    assert doc.text == "\n".join(
        [
            "# \u0e40\u0e0b\u0e25\u0e25\u0e4c (Cell)",
            "",
            "# \u0e42\u0e04\u0e23\u0e07\u0e2a\u0e23\u0e49\u0e32\u0e07",
            "",
            "\u0e40\u0e0b\u0e25\u0e25\u0e4c\u0e40\u0e1b\u0e47\u0e19\u0e2b\u0e19\u0e48\u0e27\u0e22"
            "\u0e1e\u0e37\u0e49\u0e19\u0e10\u0e32\u0e19 The cell is the unit of life.",
            thai_paragraph(),
            "",
            "## Organelles",
            "",
            "- Mitochondria",
            "- Nucleus",
            "Part | Job",
            "Ribosome | makes protein",
            "Both columns",
            "",
            "### Summary",
            "",
            "line one",
            "line two",
            "A B",
            "Kept inserted (link)",
            "",
            "## Custom section",
            "",
            "### Outline level heading",
        ]
    )
    assert doc.title == "\u0e40\u0e0b\u0e25\u0e25\u0e4c (Cell)"
    assert doc.lang == "th"
    assert doc.source == "cell lesson.docx"
    assert doc.pages is None and doc.warnings == [] and doc.text_page_share is None


def block_layout(text: str) -> str:
    """
    @param text lesson text
    @return its non-blank lines, one per line, with a blank line around each heading: the layout
            extract gives a document with one paragraph per line (Word has no blank lines)
    """
    lines = [line for line in text.split("\n") if line]
    parts = []
    for i, line in enumerate(lines):
        if i:
            parts.append("\n\n" if line.startswith("#") or lines[i - 1].startswith("#") else "\n")
        parts.append(line)
    return "".join(parts)


@pytest.mark.parametrize("path", LESSON_PATHS, ids=lambda p: p.stem)
def test_lessons_round_trip_through_docx(path):
    record = lesson(path)
    document = docx.Document()
    for line in record["text"].split("\n"):
        heading = re.fullmatch(r"(#{1,6}) (.+)", line)
        if heading:
            document.add_heading(heading.group(2), level=len(heading.group(1)))
        else:
            document.add_paragraph(line)
    out = io.BytesIO()
    document.save(out)
    doc = extract_bytes(out.getvalue(), f"{record['id']}.docx")
    assert doc.text == block_layout(record["text"])
    assert doc.title == record["title"]
    assert doc.lang == record["lang"]


def test_damaged_docx_is_unsupported():
    with pytest.raises(UnsupportedFileError, match="cannot read the DOCX"):
        extract_bytes(b"PK\x03\x04 not really a zip", "broken.docx")


# ---------------------------------------------------------------- HTML

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Site | Cells</title>
<style>p { color: red }</style><script>var menu = "Menu";</script></head>
<body>
<header><a href="/">Home</a> Site name</header>
<nav><ul><li>Menu one</li></ul></nav>
<main>
 <article>
  <header><h1>The   Cell</h1></header>
  <p>The <b>cell</b> is the basic<br>unit of life.</p>
  <!-- an editor's comment -->
  <div style="display: none">hidden text</div>
  <div role="navigation">Breadcrumbs</div>
  <h2>Parts</h2>
  <ul><li>Nucleus<ul><li>Nucleolus</li></ul></li><li><img src="x.png"></li><li>Ribosome</li></ul>
  <table><caption>Organelles</caption>
   <tr><th>Part</th><th>Job</th></tr>
   <tr><td>Ribosome</td><td>makes <i>protein</i></td></tr>
  </table>
  <h3>Thai</h3><p>\u0e40\u0e0b\u0e25\u0e25\u0e4c&nbsp;\u0e40\u0e1b\u0e47\u0e19</p>
  <aside>Related links</aside>
  <pre>line 1
line 2</pre>
  <button>Print</button>
 </article>
</main>
<footer>Copyright</footer>
</body></html>"""


def test_html_keeps_content_and_drops_boilerplate(tmp_path):
    path = tmp_path / "cells.html"
    path.write_text(PAGE, encoding="utf-8")
    doc = extract_file(path)
    assert doc.text == "\n".join(
        [
            "# The Cell",
            "",
            "The cell is the basic",
            "unit of life.",
            "",
            "## Parts",
            "",
            "- Nucleus",
            "- Nucleolus",
            "- Ribosome",
            "Organelles",
            "Part | Job",
            "Ribosome | makes protein",
            "",
            "### Thai",
            "",
            "\u0e40\u0e0b\u0e25\u0e25\u0e4c \u0e40\u0e1b\u0e47\u0e19",
            "line 1",
            "line 2",
        ]
    )
    assert doc.title == "The Cell"
    assert doc.lang == "en"
    assert doc.warnings == []


def test_html_drops_blocks_of_links_but_keeps_linked_paragraphs():
    page = (
        "<main><h1>Cells</h1>"
        '<p>A <a href="/cell">cell</a> has a <a href="/membrane">membrane</a> around it.</p>'
        '<div class="languages"><ul><li><a href="/th">Thai</a></li><li><a href="/fr">French</a>'
        "</li><li><a href='/de'>German</a></li></ul></div>"
        # 11 of 20 characters are link text: under HTML_MAX_LINK_DENSITY, so it stays.
        "<div>See also: <a href='/a'>Tissue</a>, <a href='/b'>Organ</a></div>"
        "<p>The end.</p></main>"
    )
    assert extract_bytes(page.encode(), "links.html").text == (
        "# Cells\n\nA cell has a membrane around it.\nSee also: Tissue, Organ\nThe end."
    )


def test_html_without_headings_takes_the_title_tag():
    page = b"<html><head><title>Plant cells</title></head><body><p>Text.</p></body></html>"
    doc = extract_bytes(page, "page.htm")
    assert doc.title == "Plant cells"
    assert doc.text == "Text."


def test_html_layout_table_is_read_as_blocks():
    page = (
        "<body><table><tr><td><h1>Lesson</h1><p>First paragraph.</p></td>"
        "<td><p>Side note.</p></td></tr></table></body>"
    )
    assert extract_bytes(page.encode(), "old.html").text == (
        "# Lesson\n\nFirst paragraph.\nSide note."
    )


THAI_SENTENCE = (
    "\u0e40\u0e0b\u0e25\u0e25\u0e4c\u0e40\u0e1b\u0e47\u0e19\u0e2b\u0e19\u0e48\u0e27\u0e22"
    "\u0e1e\u0e37\u0e49\u0e19\u0e10\u0e32\u0e19\u0e02\u0e2d\u0e07\u0e2a\u0e34\u0e48\u0e07"
    "\u0e21\u0e35\u0e0a\u0e35\u0e27\u0e34\u0e15"
)


@pytest.mark.parametrize("charset", ["tis-620", "windows-874", "TIS-620"])
def test_html_declared_thai_charset_is_used(charset):
    page = f'<html><head><meta charset="{charset}"></head><body><p>{THAI_SENTENCE}</p></body>'
    doc = extract_bytes(page.encode("cp874"), "thai.html")
    assert doc.text == THAI_SENTENCE
    assert doc.warnings == []


def test_html_in_cp874_without_charset_falls_back_with_a_warning():
    page = f"<html><body><p>{THAI_SENTENCE}</p></body></html>"
    doc = extract_bytes(page.encode("cp874"), "thai.html")
    assert doc.text == THAI_SENTENCE
    assert doc.warnings == ["not UTF-8; decoded as cp874 (Thai Windows/TIS-620)"]


# ---------------------------------------------------------------- TXT and Markdown


def test_txt_in_cp874_is_decoded_with_a_warning(tmp_path):
    text = f"\u0e1a\u0e17\u0e17\u0e35\u0e48 1\n{THAI_SENTENCE}\r\n"
    path = tmp_path / "lesson-01.txt"
    path.write_bytes(text.encode("cp874"))
    doc = extract_file(path)
    assert doc.text == f"\u0e1a\u0e17\u0e17\u0e35\u0e48 1\n{THAI_SENTENCE}"
    assert doc.warnings == ["not UTF-8; decoded as cp874 (Thai Windows/TIS-620)"]
    assert doc.lang == "th"
    assert doc.title == "lesson-01"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_txt_unicode_encodings_decode_without_warnings(encoding):
    doc = extract_bytes(f"# {THAI_SENTENCE}\nEnglish line".encode(encoding), "a.txt")
    assert doc.text == f"# {THAI_SENTENCE}\nEnglish line"
    assert doc.title == THAI_SENTENCE
    assert doc.warnings == []


def test_txt_with_bytes_invalid_in_both_encodings_is_replaced_with_a_warning():
    doc = extract_bytes(b"Cells\x81\xff are small.", "bad.txt")
    assert doc.text == "Cells\ufffd\ufffd are small."
    assert doc.warnings == ["2 bytes are not valid UTF-8 or cp874 and were replaced with \ufffd"]


def test_binary_file_named_txt_is_unsupported():
    with pytest.raises(UnsupportedFileError, match="binary"):
        extract_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "image.txt")


def test_markdown_front_matter_and_underlined_headings():
    source = (
        "---\ntitle: ignored\ntags: [a]\n---\n"
        "Cell Biology\n============\n\nIntro text.\n\nParts\n-----\nMore text.\n\n"
        "A paragraph line\n\n---\n\n- item\n---\n"
    )
    doc = extract_bytes(source.encode(), "notes.md")
    assert doc.text == (
        "# Cell Biology\n\nIntro text.\n\n## Parts\nMore text.\n\n"
        "A paragraph line\n\n---\n\n- item\n---"
    )
    assert doc.title == "Cell Biology"


def test_markdown_atx_headings_and_closing_hashes():
    doc = extract_bytes(b"Preface\n\n## Atoms ##\n\nText", "atoms.md")
    assert doc.title == "Atoms"


# ---------------------------------------------------------------- shared behaviour


@pytest.mark.parametrize("name", ["lesson.doc", "sheet.xlsx", "README", "slides.pptx"])
def test_unsupported_extensions(name, tmp_path):
    with pytest.raises(UnsupportedFileError, match="unsupported file type") as error:
        extract_file(tmp_path / name)  # never read: the extension is checked first
    assert ("save it as .docx" in str(error.value)) == name.endswith(".doc")


def test_supported_extensions_are_case_insensitive():
    assert set(SUPPORTED_EXTENSIONS) == {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}
    assert extract_bytes(b"Hello there.", "NOTES.TXT").text == "Hello there."


@pytest.mark.parametrize("data", [b"", b"  \n\t\n", b"---\n***\n"])
def test_file_without_text_is_unsupported(data):
    with pytest.raises(UnsupportedFileError, match="contains no text"):
        extract_bytes(data, "empty.txt")


@pytest.mark.parametrize(
    "filename, source, title",
    [
        ("D:\\lessons\\unit 3\\bio_unit 3.txt", "bio_unit 3.txt", "bio_unit 3"),
        ("uploads/2026/plants.md", "plants.md", "plants"),
    ],
)
def test_source_drops_directories(filename, source, title):
    doc = extract_bytes(b"Plants make sugar.", filename)
    assert (doc.source, doc.title) == (source, title)


def test_every_format_returns_normalized_text(tmp_path):
    write_lesson_docx(tmp_path / "a.docx")
    docs = [
        extract_file(tmp_path / "a.docx"),
        extract_bytes(PAGE.encode(), "a.html"),
        extract_bytes(english_pdf([[FULL, "x  y\tz"]]), "a.pdf"),
        extract_bytes(
            " Messy\u00a0\u00a0text \u200b\r\n\r\n\r\n\u0e40\u0e40\u0e21\u0e27 ".encode(), "a.txt"
        ),
    ]
    for doc in docs:
        assert normalize(doc.text) == doc.text
    assert docs[-1].text == "Messy text\n\n\u0e41\u0e21\u0e27"
