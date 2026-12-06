"""
Builds a Thai PDF document from the Markdown chapters in one folder: the specification in
docs/spec/ by default, or another document such as docs/nlp-report/ with `--doc`.

Each document folder holds a manifest, `document.json`, with the document title, the version
printed on the cover, the file name of the final PDF, the chapter files in print order, the cover
file (relative to the folder) and the chapter-name prefixes whose prose must not name
configuration settings. Figures are read from the folder's `figures/` subfolder. Every document
shares this script, print.css and the draft output folder docs/spec/build/out/.

The chapters are concatenated in the manifest's order, converted with Python-Markdown, given a
cover, a table of contents and lists of figures and tables, and printed to PDF by Microsoft Edge in
headless mode. Edge runs twice: the first pass writes a PDF with a document outline, whose page
numbers fill the contents in the second pass. The outline titles of the final PDF are then
replaced with the heading texts as written, because Chromium builds them from painted glyphs. SVG figures are embedded as data URIs and the
IBM Plex fonts as base64 @font-face rules, because Chromium does not load fonts from file://
URLs when it prints a local page.

A manifest may name a typography (TYPOGRAPHIES). "plex", the default, prints with IBM Plex Sans
Thai and print.css. "sarabun" prints with TH Sarabun PSK (16 pt text, 24 pt chapter titles, Thai
distributed alignment) and print-sarabun.css; the font is read from the fonts installed on the
build machine, and code stays in IBM Plex Mono.

Usage (from the repository root):

    uv run --group docs python docs/spec/build/build_spec.py --draft
    uv run --group docs python docs/spec/build/build_spec.py
    uv run --group docs python docs/spec/build/build_spec.py --check
    uv run --group docs python docs/spec/build/build_spec.py --doc docs/nlp-report --draft

`--draft` writes docs/spec/build/out/<pdf name>-draft.pdf (for the specification,
Thai-QGen-spec-draft.pdf) and shows unfilled {{metric:<report>#<key>}} placeholders as marked
boxes. Without `--draft` the build refuses to run while any placeholder is unfilled and writes
the final PDF into the document folder (docs/spec/Thai-QGen-spec.pdf). `--check` opens
the PDF with pypdf for fonts and page count and with PDFium for the Thai text layer and search
counts. It prints the page count and the embedded fonts with their pages, fails on any
font outside the document's typography (for "plex": IBM Plex Sans Thai, IBM Plex Mono and Segoe
UI Symbol, the fallback for Greek letters and a few symbols), compares the contents titles and page numbers with the PDF outline, and fails
on any unfilled placeholder (with `--draft`, placeholders are reported but do not fail the check).
It then reads the text layer with PDFium: it fails on U+FFFD, on Thai tone-mark and sara am counts
below 95% of the Markdown sources, and on PDFium search hits for common Thai words below 95% of
their source occurrences. Chromium writes Thai clusters as ActualText spans, which PDFium reads
and pypdf does not, so the pypdf counts are printed for information only.

The fonts are also injected into each SVG figure, because an SVG embedded as an image cannot use
the page's @font-face rules.

The cover reads the team details from the cover file named in the manifest; both documents use
docs/spec/cover.local.yaml (git-ignored; see cover.example.yaml). Without it, the cover shows the
system name and the document title only.
"""

from __future__ import annotations

import argparse
import ast
import base64
import html
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

try:  # the word segmenter of the project; without it only the listed compounds stay whole
    from pythainlp.tokenize import word_tokenize as thai_word_tokenize
except ImportError:
    thai_word_tokenize = None

BUILD_DIR = Path(__file__).resolve().parent
SPEC_DIR = BUILD_DIR.parent
REPO_ROOT = SPEC_DIR.parents[1]
OUT_DIR = BUILD_DIR / "out"
PRINT_CSS = BUILD_DIR / "print.css"
OPENAPI_FILE = REPO_ROOT / "docs" / "api" / "openapi.yaml"
BACKEND_DIR = REPO_ROOT / "backend"
DEFAULT_FONTS_DIR = REPO_ROOT / "frontend" / "public" / "fonts"
TOC_FILE_NAME = "toc.json"
# The manifest every document folder holds (see load_manifest()).
MANIFEST_NAME = "document.json"
MANIFEST_KEYS = ("title", "version", "pdf", "cover", "chapters", "no_config_names")
# Optional manifest key that names the fonts and style sheet (TYPOGRAPHIES); "plex" when absent.
TYPOGRAPHY_KEY = "typography"
DEFAULT_TYPOGRAPHY = "plex"
# Folder of installed fonts, for typographies that print with fonts installed on the machine.
SYSTEM_FONTS_ENV = "QGEN_SYSTEM_FONTS"

EDGE_ENV = "QGEN_EDGE"
DEFAULT_EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
EDGE_TIMEOUT_S = 240.0

SYSTEM_NAME = "Thai-QGen"
# Titles of the generated front sections, in print order (contents, figures, tables).
FRONT_TITLES = ("สารบัญ", "สารบัญรูป", "สารบัญตาราง")

FONT_FACES = (
    # (family, weight, file, unicode-range)
    ("IBM Plex Sans Thai", 400, "plex-sans-thai-400-thai.woff2", "thai"),
    ("IBM Plex Sans Thai", 400, "plex-sans-thai-400-latin.woff2", "latin"),
    ("IBM Plex Sans Thai", 600, "plex-sans-thai-600-thai.woff2", "thai"),
    ("IBM Plex Sans Thai", 600, "plex-sans-thai-600-latin.woff2", "latin"),
    ("IBM Plex Mono", 400, "plex-mono-400-latin.woff2", "latin"),
)
UNICODE_RANGES = {
    "thai": "U+02D7, U+0303, U+0331, U+0E01-0E5B, U+200C-200D, U+25CC",
    "latin": ("U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, "
              "U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, "
              "U+FEFF, U+FFFD"),
}
REQUIRED_FONT = "IBMPlexSansThai"
# Fonts the PDF may embed. Segoe UI Symbol draws the characters IBM Plex does not have: Greek
# letters, math signs and subscripts in the formulas, and the check boxes of the quoted OCR
# prompt (appendix D).
ALLOWED_FONTS = ("IBMPlexSansThai", "IBMPlexMono", "SegoeUISymbol")


@dataclass(frozen=True)
class Typography:
    """
    The fonts and style sheet a document is printed with.

    @param name the manifest value that selects it
    @param css the style sheet, a file next to this script
    @param embedded the FONT_FACES rows embedded in the page as data URIs
    @param system_fonts font files that must be installed on the build machine; the style sheet
           names their family, and Edge reads them from the system
    @param required_font the PDF font-name prefix that must be embedded
    @param allowed_fonts the PDF font-name prefixes that may be embedded
    @param figure_family the font-family forced on the proportional text of SVG figures, or ""
           to leave the figures as drawn
    @param figure_scale the factor applied to the font sizes of that text, so that it keeps its
           apparent size and width in the other family
    @param break_long_code whether long code outside code blocks gets break points after its
           separators; the style sheet must then keep short code in table cells on one line
           (class nw)
    @param body_pt the size the body text must print at, in points, or 0 to skip that check
    """

    name: str
    css: str
    embedded: tuple[tuple[str, int, str, str], ...]
    system_fonts: tuple[str, ...] = ()
    required_font: str = REQUIRED_FONT
    allowed_fonts: tuple[str, ...] = ALLOWED_FONTS
    figure_family: str = ""
    figure_scale: float = 1.0
    body_pt: float = 0.0
    break_long_code: bool = False


TYPOGRAPHIES = {
    # IBM Plex Sans Thai, 11 pt, left-aligned: the screen fonts of the web app.
    "plex": Typography(name="plex", css="print.css", embedded=FONT_FACES),
    # TH Sarabun PSK, 16 pt body and 24 pt chapter titles, Thai distributed alignment: the
    # layout of formal Thai reports. Code stays in IBM Plex Mono, which TH Sarabun PSK lacks.
    "sarabun": Typography(
        name="sarabun", css="print-sarabun.css",
        embedded=tuple(face for face in FONT_FACES if face[0] == "IBM Plex Mono"),
        system_fonts=("THSarabun.ttf", "THSarabun Bold.ttf", "THSarabun Italic.ttf",
                      "THSarabun BoldItalic.ttf"),
        required_font="THSarabunPSK",
        allowed_fonts=("THSarabunPSK", "IBMPlexMono", "SegoeUISymbol"),
        figure_family='"TH SarabunPSK", "Segoe UI Symbol", sans-serif',
        figure_scale=1.35, body_pt=16.0, break_long_code=True),
}
# Characters and words the text-layer check counts in the PDF and in the sources.
THAI_MARKS = (("่", "mai ek"), ("้", "mai tho"), ("็", "mai taikhu"),
              ("ำ", "sara am"))
SEARCH_WORDS = ("คำถาม", "ที่", "เป็น")

METRIC_RE = re.compile(r"\{\{metric:([A-Za-z0-9_.\-]+)#([A-Za-z0-9_.:\-]+)\}\}")
COVER_FIELD_RE = re.compile(r"\{\{cover:([a-z_]+)\}\}")
PROMPT_RE = re.compile(r"<!--\s*prompt:\s*([A-Za-z0-9_.]+)\s*-->")
ENDPOINTS_RE = re.compile(r"<!--\s*endpoints\s*-->")
FIG_CAPTION_RE = re.compile(r"^รูปที่ ([0-9]+|[ก-ฮ])\.([0-9]+) ")
TABLE_CAPTION_RE = re.compile(r"^ตารางที่ ([0-9]+|[ก-ฮ])\.([0-9]+) ")
FIG_FILE_RE = re.compile(r"fig-(\d{2})-(\d{2})-[a-z0-9-]+\.svg$")
# A table cell that holds only a requirement ID (FR-ACC-01, NFR-02, IR-05).
# A paragraph in front of a figure counts as its introduction, and stays on the figure's page, up
# to this many characters of text (about two printed lines). A longer paragraph is body text.
FIGURE_INTRO_CHARS = 220
KEEP_NEXT_RE = re.compile(
    r'<p>((?:(?!</p>).)*)</p>(\s*)(?=(<h6 class="cap tcap"|<figure class="fig"|<ul>|<ol>|<pre>))', re.DOTALL)
# Code without spaces. In a table cell a short span (a file suffix, an error code, a setting) is
# kept on one line; Chromium would otherwise break it at a hyphen or a slash in a narrow column.
# A longer span anywhere outside a code block (a path, a URL, a long setting name) may break
# after a separator, so that a narrow column breaks it between its parts and a paragraph line in
# front of it is not stretched across the page.
# A table cell that holds only a few characters of plain text (a yes or no, a type, a short
# header) also stays on one line, so the table does not squeeze its column and split the word.
TABLE_CELL_RE = re.compile(r"<(t[dh])((?: [^>]*)?)>(.*?)</\1>", re.DOTALL)
CELL_CODE_RE = re.compile(r"<code>([^<\s]+)</code>")
LONG_CODE_RE = re.compile(r"(?<!<pre>)<code>([^<]+)</code>")
SHORT_CODE_CHARS = 20
SHORT_CELL_CHARS = 16
# Outside tables, code longer than this gets break points: a line in front of a code span that
# cannot break is spread across the page by the distributed alignment.
INLINE_CODE_CHARS = 7
# The endpoint tables of the API appendix have five columns of very different content. Their
# columns get fixed widths (class endpoints in the style sheet), wide enough for every
# operationId, and their code breaks after separators and, when it must, between the words of
# a camel-case name.
ENDPOINT_HEADER = "operationId"
ENDPOINT_COLUMNS = (27, 25, 13, 11, 24)
ANY_CODE_RE = re.compile(r"<code>([^<]+)</code>")
# In code, a network address stays on one line with its port, and so does a command-line
# option with its dashes (Chromium would break right after the dashes).
HOST_PORT_RE = re.compile(r"(?<![\w.])(?:(?:\d{1,3}\.){3}\d{1,3}|localhost):\d{2,5}")
OPTION_RE = re.compile(r"--?[A-Za-z][\w-]*(?:=\S+)?")
OPTION_CHARS = 24
# The line breaker of Chromium splits many Thai words in the middle. The build keeps each word
# found by the PyThaiNLP segmenter on one line when it has 5 to 12 letters (a shorter word is a
# single syllable, a longer one would stretch the line in front of it), and each compound
# listed here, which the segmenter splits into two words. A reference such as "บทที่ 7" or
# "ตารางที่ 6.7", a requirement ID and a duration with its unit stay on one line as well.
THAI_RUN_RE = re.compile(r"[\u0e00-\u0e7f]+")
THAI_WORD_CHARS = (5, 12)
# A number stays on one line with the unit or the counted noun that follows it ("8 GB",
# "30 วัน", "2 บทเรียน"), when that word has at most UNIT_CHARS letters.
NUMBER_UNIT_RE = re.compile(r"(?<![\w.,])(\d[\d,.]* )(?:((?:GB|MB|KB|ms|px|pt|mm)\b)|([\u0e00-\u0e7f]+))")
UNIT_CHARS = 8
THAI_COMPOUNDS = (
    "บทเรียน ผู้ใช้ ไม่ได้ คำตอบ ภาษาไทย ภาษาอังกฤษ ติดตั้ง ตัวเลือก รูปแบบ ค้นคืน ตัวอักษร เริ่มต้น "
    "ใช้งาน หน้าจอ ขั้นตอน รหัสผ่าน ภาคผนวก อัปโหลด ความหมาย ข้อกำหนด ส่งออก เวกเตอร์ รายละเอียด "
    "ผู้เรียน คำอธิบาย คำสั่ง เผยแพร่ ผู้จัดทำ ข้อจำกัด ผู้ดูแล ตรวจพินิจ ค่าว่าง เรียกใช้ เครื่องมือ "
    "อภิธานศัพท์ ทับซ้อน องค์ประกอบ นำเข้า เชื่อมั่น ความเสี่ยง ความยาก ตรวจสอบ ตัวพิมพ์ "
    "หน่วยความจำ ความต้องการ มิลลิวินาที ส่วนต่อประสาน เครื่องเดียว เชิงหน้าที่ ทีละข้อ "
    "สัญญาอนุญาต ชุดคำถาม ค่าเริ่มต้น ตัวห้อย ความกว้าง ลิงก์เชิญ เข้าสู่ระบบ ชุดข้อมูล").split()
KEEP_TOGETHER_RE = re.compile(
    r"(?:บทที่|ตารางที่|รูปที่|หัวข้อ|ภาคผนวก|รุ่นที่|รุ่น|อันดับที่|ร้อยละ|เท่ากับ) "
    r"(?:\d+(?:\.\d+)*|[ก-ฮ](?:\.\d+)?)(?![\dก-๙])|"
    r"\d[\d,.]* (?:มิลลิวินาที|วินาที|นาที|ชั่วโมง)|"
    r"N?FR-[A-Z]{2,5}-\d{2}|"
    r"(?:(?<![\w.,])\d[\d,.]* )?(?:" + "|".join(sorted(THAI_COMPOUNDS, key=len, reverse=True)) + ")")
HTML_TAG_RE = re.compile(r"(<[^>]+>)")
# A list item whose letters are mostly Latin (an English reference) is justified between words;
# spreading its letters apart, as the Thai distributed alignment does, makes it hard to read.
LIST_ITEM_RE = re.compile(r"<li>((?:(?!<li>|</li>).)*)</li>", re.DOTALL)
LATIN_SHARE = 0.6
# A table with more columns than this has no room to keep its short cells on one line.
SHORT_CELL_MAX_COLUMNS = 6
TABLE_RE = re.compile(r"<table>.*?</table>", re.DOTALL)
CODE_BREAK_RE = re.compile(r"(?<=[\w})\]][_/.,-])(?=[A-Za-z&{\[])|(?<=[\w/]/)(?=\d)")
CAMEL_BREAK_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
REQ_ID_CELL_RE = re.compile(r"<td>((?:FR-[A-Z]+|NFR|IR)-\d+)</td>")

# Thai writing rules that a script can check (listed in docs/spec/README.md, "Source rules the build checks").
LINT_PATTERNS = (
    ("—", "em dash"),
    ("ผู้เขียน", "singular author"),
    ("ไม่ใช่แค่", "'not only X but Y' framing"),
    ("ไม่ได้แค่", "'not only X but Y' framing"),
    ("ฯลฯ", "ฯลฯ instead of a real list"),
    ("ครับ", "spoken particle"),
    ("ค่ะ", "spoken particle"),
    ("โมเดล", "Thai transliteration of model"),
    ("แบบจำลอง", "Thai translation of model"),
    ("ไปป์ไลน์", "Thai transliteration of pipeline"),
    ("C:\\Users", "machine path"),
    ("G:/", "machine path"),
    ("ชนิดของคำถาม", "use the term ประเภทคำถาม"),
    ("รูปแบบคำถาม", "use the term รูปแบบตัวคำถาม"),
    ("การค้นแบบ hybrid", "use the term การค้นคืนแบบ hybrid"),
    ("แอป", "use ระบบ or web app"),
)

# Configuration names that chapters listed under the manifest's no_config_names keep out of
# their prose (in the specification, chapter 10 and the appendices carry them).
CONFIG_NAME_RE = re.compile(r"\b(?:QGEN_[A-Z_]+|HF_TOKEN|RUNPOD_API_KEY)\b|\.env\b")


@dataclass
class Heading:
    """
    One heading of the assembled document.
    """

    level: int
    text: str
    anchor: str
    in_contents: bool = True
    page: int | None = None


@dataclass
class Caption:
    """
    One figure or table caption.
    """

    kind: str  # "figure" or "table"
    number: str
    text: str
    anchor: str
    page: int | None = None


@dataclass
class Document:
    """
    The assembled body HTML and the outline items found while assembling it.
    """

    body: str
    headings: list[Heading] = field(default_factory=list)
    captions: list[Caption] = field(default_factory=list)
    placeholders: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def ordered_items(self) -> list[Heading | Caption]:
        """
        Lists the headings and captions together in body order.

        @return headings and captions in the order they appear in the body, which is the order
                of the PDF outline
        """
        items: list[Heading | Caption] = [*self.headings, *self.captions]
        return sorted(items, key=lambda item: self.body.find(f'id="{item.anchor}"'))


class BuildError(Exception):
    """
    Raised when a document cannot be built (missing tool, missing file, bad manifest, unfilled
    placeholder in a final build).
    """


@dataclass(frozen=True)
class Manifest:
    """
    One document the script can build: its folder and the settings read from the folder's
    document.json.
    """

    root: Path
    title: str
    version: str
    pdf_name: str
    cover_file: Path
    chapters: tuple[str, ...]
    no_config_names: tuple[str, ...] = ()
    typography: str = DEFAULT_TYPOGRAPHY

    @property
    def style(self) -> Typography:
        """
        Names the fonts and style sheet of the document.

        @return the typography the manifest selects
        """
        return TYPOGRAPHIES[self.typography]

    @property
    def figures_dir(self) -> Path:
        """
        Names the figures folder of the document.

        @return the folder that holds the document's SVG and PNG figures
        """
        return self.root / "figures"

    @property
    def final_pdf(self) -> Path:
        """
        Names the PDF that a final build writes.

        @return the final PDF path, inside the document folder
        """
        return self.root / self.pdf_name

    @property
    def draft_pdf(self) -> Path:
        """
        Names the PDF that a draft build writes.

        @return the draft PDF path, in the git-ignored output folder docs/spec/build/out/
        """
        return OUT_DIR / f"{Path(self.pdf_name).stem}-draft.pdf"

    def chapter_paths(self) -> list[Path]:
        """
        Lists the chapter files of the document.

        @return the chapter paths in print order, whether the files exist or not
        """
        return [self.root / name for name in self.chapters]

    def source_text(self) -> str:
        """
        Joins the chapters that exist, for the text-layer and placeholder checks.

        @return the Markdown sources of the document, one chapter after another
        """
        return "\n".join(path.read_text(encoding="utf-8") for path in self.chapter_paths()
                         if path.exists())


# --------------------------------------------------------------------------- small inputs


def load_manifest(doc_dir: Path) -> Manifest:
    """
    Reads the manifest (document.json) of a document folder. Every key is required: `title`
    (string, printed on the cover and as the PDF title), `version` (string, printed on the cover
    unless the cover file overrides it), `pdf` (file name of the final PDF, written into the
    folder), `cover` (path of the cover file, relative to the folder; it need not exist),
    `chapters` (Markdown file names in print order) and `no_config_names` (chapter-name
    prefixes whose prose must not name configuration settings; may be empty). The optional key
    `typography` names one of TYPOGRAPHIES ("plex" when absent).

    @param doc_dir the document folder, such as docs/spec or docs/nlp-report
    @return the manifest with paths resolved against the folder
    @throws BuildError when the manifest is missing, is not valid JSON, lacks a key, has a key
            of the wrong type, or names a chapter or PDF outside the folder
    """
    path = doc_dir / MANIFEST_NAME
    if not path.exists():
        raise BuildError(f"{MANIFEST_NAME} not found in {doc_dir}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BuildError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise BuildError(f"{path}: the manifest must be a JSON object")
    missing = [key for key in MANIFEST_KEYS if key not in data]
    if missing:
        raise BuildError(f"{path}: missing keys: {', '.join(missing)}")
    for key in ("title", "version", "pdf", "cover"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise BuildError(f"{path}: {key} must be a non-empty string")
    for key in ("chapters", "no_config_names"):
        if not isinstance(data[key], list) or not all(isinstance(v, str) and v for v in data[key]):
            raise BuildError(f"{path}: {key} must be a list of non-empty strings")
    if not data["chapters"]:
        raise BuildError(f"{path}: chapters is empty")
    for name in [*data["chapters"], data["pdf"]]:
        if "/" in name or "\\" in name or name.startswith("."):
            raise BuildError(f"{path}: {name!r} must be a plain file name inside the folder")
    if not data["pdf"].endswith(".pdf"):
        raise BuildError(f"{path}: pdf must end in .pdf")
    if len(set(data["chapters"])) != len(data["chapters"]):
        raise BuildError(f"{path}: a chapter is listed twice")
    typography = data.get(TYPOGRAPHY_KEY, DEFAULT_TYPOGRAPHY)
    if typography not in TYPOGRAPHIES:
        raise BuildError(f"{path}: {TYPOGRAPHY_KEY} must be one of "
                         f"{', '.join(sorted(TYPOGRAPHIES))}")
    root = doc_dir.resolve()
    return Manifest(root=root, title=data["title"].strip(), version=data["version"].strip(),
                    pdf_name=data["pdf"], cover_file=(root / data["cover"]).resolve(),
                    chapters=tuple(data["chapters"]),
                    no_config_names=tuple(data["no_config_names"]), typography=typography)


def resolve_doc_dir(value: Path) -> Path:
    """
    Finds the document folder named on the command line. A relative path is read against the
    current folder first and then against the repository root, so the command works from both.

    @param value the --doc argument
    @return the folder that holds the manifest, or the path as given when neither place has one
            (load_manifest() then reports it)
    """
    if value.is_absolute():
        return value
    for base in (Path.cwd(), REPO_ROOT):
        if (base / value / MANIFEST_NAME).exists():
            return base / value
    return value


def load_cover(path: Path) -> dict:
    """
    Reads the cover details from a small YAML file. Only `key: value` lines and lists of
    `- item` lines under a key are understood, which is all the cover needs.

    @param path the cover file (usually docs/spec/cover.local.yaml)
    @return a dict of strings and lists of strings; empty when the file does not exist
    """
    if not path.exists():
        return {}
    data: dict = {}
    current: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split(" #", 1)[0].rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = re.match(r"^\s+-\s+(.*)$", line)
        if item and current:
            if not isinstance(data.get(current), list):
                data[current] = []
            data[current].append(_unquote(item.group(1)))
            continue
        pair = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", line)
        if pair:
            current = pair.group(1)
            value = pair.group(2).strip()
            data[current] = _unquote(value) if value else []
    return data


def _unquote(value: str) -> str:
    """
    Removes one pair of matching quotes around a cover value.

    @param value a scalar from the cover file, possibly quoted
    @return the value without surrounding quotes
    """
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def system_fonts_dirs() -> list[Path]:
    """
    Lists the folders where the machine keeps installed fonts.

    @return the folder named by QGEN_SYSTEM_FONTS when it is set, otherwise the Windows font
            folders of the machine and of the user
    """
    if os.environ.get(SYSTEM_FONTS_ENV):
        return [Path(os.environ[SYSTEM_FONTS_ENV])]
    folders = []
    if os.environ.get("WINDIR"):
        folders.append(Path(os.environ["WINDIR"]) / "Fonts")
    if os.environ.get("LOCALAPPDATA"):
        folders.append(Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "Windows" / "Fonts")
    return folders


def font_face_css(fonts_dir: Path, typography: Typography | None = None) -> str:
    """
    Builds @font-face rules with the font files embedded as base64 data URIs, and checks that
    the fonts the typography reads from the system are installed.

    @param fonts_dir the folder that holds the IBM Plex woff2 files
    @param typography the fonts of the document (the IBM Plex typography when None)
    @return CSS text
    @throws BuildError when a font file is missing or a system font is not installed
    """
    typography = typography or TYPOGRAPHIES[DEFAULT_TYPOGRAPHY]
    folders = system_fonts_dirs()
    absent = [name for name in typography.system_fonts
              if not any((folder / name).exists() for folder in folders)]
    if absent:
        raise BuildError(f"fonts not installed: {', '.join(absent)} (looked in "
                         f"{', '.join(str(f) for f in folders)}). Install TH Sarabun PSK, or set "
                         f"{SYSTEM_FONTS_ENV} to the folder that holds the files.")
    rules = []
    for family, weight, name, subset in typography.embedded:
        path = fonts_dir / name
        if not path.exists():
            raise BuildError(f"font file not found: {path}. Pass --fonts-dir with the folder that "
                             "holds the IBM Plex woff2 files.")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        rules.append(
            "@font-face {\n"
            f'  font-family: "{family}"; font-style: normal; font-weight: {weight};\n'
            f'  src: url("data:font/woff2;base64,{data}") format("woff2");\n'
            f"  unicode-range: {UNICODE_RANGES[subset]};\n"
            "}\n")
    return "".join(rules)


# --------------------------------------------------------------------------- directives


def prompt_text(qualified: str) -> str | None:
    """
    Finds the text of a prompt constant in the backend package. The module is imported when
    its dependencies are installed (a build inside the uv project); otherwise the constant is
    read from the module source, which works for plain strings and concatenations of them.

    @param qualified a dotted name such as qgen.prompts.SHORT_SYSTEM_PROMPT
    @return the prompt text, or None when it cannot be found
    """
    module_name, _, attr = qualified.rpartition(".")
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    try:
        module = importlib.import_module(module_name)
    except Exception:  # noqa: BLE001 - any import failure falls back to reading the source
        module = None
    value = getattr(module, attr, None) if module is not None else None
    if isinstance(value, str):
        return value
    source = BACKEND_DIR / Path(*module_name.split(".")).with_suffix(".py")
    if not source.exists():
        return None
    return _constant_from_source(source.read_text(encoding="utf-8"), attr)


def _constant_from_source(source: str, name: str) -> str | None:
    """
    Evaluates a module-level string constant from source code without importing the module.

    @param source the module source
    @param name the constant name
    @return the string value, or None if the constant is not a string expression this
            function can evaluate (string literals, names of other such constants, and +)
    """
    tree = ast.parse(source)
    values: dict[str, str] = {}

    def evaluate(node: ast.AST) -> str | None:
        """
        Folds a string expression from a module body into its constant value.

        @param node an expression node from the module body
        @return the string the expression builds, or None when it is not a supported string
                expression
        """
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return values.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = evaluate(node.left), evaluate(node.right)
            return None if left is None or right is None else left + right
        return None

    for node in tree.body:
        target = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        if isinstance(target, ast.Name) and node.value is not None:
            value = evaluate(node.value)
            if value is not None:
                values[target.id] = value
    return values.get(name)


def read_operations(yaml_text: str) -> list[dict]:
    """
    Lists the operations of the OpenAPI contract with a line-based reader. The contract file
    keeps a fixed layout (paths at two spaces, methods at four, fields at six, response codes
    at eight), so no YAML library is needed.

    @param yaml_text the text of docs/api/openapi.yaml
    @return one dict per operation: path, method, tag, operation_id, summary, public, codes
    """
    operations: list[dict] = []
    in_paths = False
    in_responses = False
    path = None
    current: dict | None = None
    for line in yaml_text.splitlines():
        if line.startswith("paths:"):
            in_paths = True
            continue
        if in_paths and line and not line.startswith((" ", "#")):
            in_paths = False
        if not in_paths:
            continue
        m = re.match(r"^  (/\S+):\s*$", line)
        if m:
            path, current, in_responses = m.group(1), None, False
            continue
        m = re.match(r"^    (get|post|put|patch|delete|head|options):\s*$", line)
        if m and path:
            current = {"path": path, "method": m.group(1).upper(), "tag": "", "operation_id": "",
                       "summary": "", "public": False, "codes": []}
            operations.append(current)
            in_responses = False
            continue
        if current is None:
            continue
        m = re.match(r"^      (tags|operationId|summary|security|responses):\s*(.*)$", line)
        if m:
            key, value = m.group(1), m.group(2).strip()
            in_responses = key == "responses"
            if key == "tags":
                current["tag"] = value.strip("[]").split(",")[0].strip()
            elif key == "operationId":
                current["operation_id"] = value
            elif key == "summary":
                current["summary"] = _unquote(value)
            elif key == "security":
                current["public"] = value == "[]"
            continue
        if re.match(r"^      \S", line):
            in_responses = False
        m = re.match(r'^        "?(\d{3})"?:', line)
        if m and in_responses:
            current["codes"].append(m.group(1))
    return operations


TAG_TITLES = {
    "system": "ระบบ (system)",
    "auth": "การยืนยันตัวตน (auth)",
    "account": "บัญชีของผู้ใช้ (account)",
    "admin": "การดูแลระบบ (admin)",
    "meta": "ข้อมูลประกอบหน้าจอ (meta)",
    "lessons": "บทเรียน (lessons)",
    "jobs": "ชุดคำถามและ job (jobs)",
    "items": "คำถามแต่ละข้อ (items)",
    "scenarios": "สถานการณ์ (scenarios)",
    "tasks": "task ของ worker (tasks)",
    "practice": "ลิงก์ฝึกทำ (practice)",
}


def endpoints_markdown(yaml_text: str, appendix_letter: str = "ค") -> str:
    """
    Writes the endpoint tables of appendix C from the OpenAPI contract, one table per tag.

    @param yaml_text the text of docs/api/openapi.yaml
    @param appendix_letter the Thai letter used to number the tables
    @return Markdown text with one captioned table per tag
    """
    operations = read_operations(yaml_text)
    by_tag: dict[str, list[dict]] = {}
    for op in operations:
        by_tag.setdefault(op["tag"] or "other", []).append(op)
    parts = [(f"ข้อกำหนด OpenAPI ฉบับนี้มี path ทั้งหมด {len({op['path'] for op in operations})} รายการ "
              f"และ operation ทั้งหมด {len(operations)} รายการ ตารางด้านล่างสร้างจากไฟล์ "
              "`docs/api/openapi.yaml` ทุกครั้งที่สร้างเอกสาร\n")]
    for number, (tag, ops) in enumerate(by_tag.items(), start=1):
        title = TAG_TITLES.get(tag, tag)
        gap = " " if title[:1].isascii() else ""
        parts.append(f"*ตารางที่ {appendix_letter}.{number} endpoint กลุ่ม{gap}{title}*\n")
        parts.append("| Endpoint | operationId | สิทธิ์ | Status | คำอธิบาย (จากข้อกำหนด) |")
        parts.append("|---|---|---|---|---|")
        for op in ops:
            access = "สาธารณะ" if op["public"] else ("owner" if tag == "admin" else "ผู้ใช้ที่เข้าระบบ")
            codes = ", ".join(op["codes"])
            summary = op["summary"].replace("|", "\\|")
            parts.append(f"| `{op['method']} {op['path']}` | `{op['operation_id']}` | {access} "
                         f"| {codes} | {summary} |")
        parts.append("")
    return "\n".join(parts)


def expand_directives(text: str, cover: dict, draft: bool, doc: Document) -> str:
    """
    Replaces the build directives in one chapter: prompt texts, the endpoint tables, cover
    fields and metric placeholders.

    @param text Markdown source of one chapter
    @param cover cover details from cover.local.yaml
    @param draft True for a draft build (placeholders stay visible)
    @param doc collects placeholders and warnings
    @return Markdown with every directive resolved
    @throws BuildError when the endpoint table is requested but the contract file is missing
    """
    def prompt(match: re.Match) -> str:
        """
        Replaces a prompt directive with the text of the named prompt constant.

        @param match a prompt directive naming a module-level constant in backend/
        @return a fenced code block with the prompt text, or a note when it is not found
        """
        name = match.group(1)
        value = prompt_text(name)
        if value is None:
            doc.warnings.append(f"prompt {name} not found in backend/")
            return f"\n*(ไม่พบข้อความของ `{name}` ใน backend ขณะสร้างเอกสาร)*\n"
        fence = "````" if "```" in value else "```"
        return f"\n{fence}text\n{value.rstrip()}\n{fence}\n"

    text = PROMPT_RE.sub(prompt, text)
    if ENDPOINTS_RE.search(text):
        if not OPENAPI_FILE.exists():
            raise BuildError(f"contract file not found: {OPENAPI_FILE}")
        tables = endpoints_markdown(OPENAPI_FILE.read_text(encoding="utf-8"))
        text = ENDPOINTS_RE.sub(lambda _m: tables, text)
    text = COVER_FIELD_RE.sub(lambda m: str(cover.get(m.group(1)) or "-"), text)

    def metric(match: re.Match) -> str:
        """
        Replaces a metric placeholder with a visible marker and records it as unfilled.

        @param match a {{metric:<report>#<key>}} placeholder
        @return a marked HTML box showing the report and key (draft builds)
        """
        doc.placeholders.append(match.group(0))
        label = html.escape(f"{match.group(1)}#{match.group(2)}")
        return f'<span class="ph">{label}</span>'

    if draft:
        text = METRIC_RE.sub(metric, text)
    else:
        found = METRIC_RE.findall(text)
        doc.placeholders.extend(f"{{{{metric:{r}#{k}}}}}" for r, k in found)
    return text


# --------------------------------------------------------------------------- HTML assembly


# A fenced code block indented under a list item. Python-Markdown reads a fence only at the left
# margin, so an indented one would print as inline code and end the list.
LIST_FENCE_RE = re.compile(r"^( {2,4})(`{3,})[^\n]*\n(.*?)\n\1\2[ \t]*$", re.DOTALL | re.MULTILINE)


def indent_list_code(text: str) -> str:
    """
    Rewrites each fenced code block that is indented under a list item as an indented code block
    of that item (8 spaces), which Python-Markdown keeps inside the item.

    @param text Markdown source
    @return the source with those blocks rewritten
    """
    def block(match: re.Match) -> str:
        indent = match.group(1)
        lines = [line[len(indent):] if line.startswith(indent) else line.lstrip()
                 for line in match.group(3).split("\n")]
        return "\n".join((" " * 8 + line) if line else "" for line in lines)

    return LIST_FENCE_RE.sub(block, text)


def markdown_to_html(text: str) -> str:
    """
    Converts Markdown to HTML with the extensions the chapters use.

    @param text Markdown source
    @return HTML fragment
    @throws BuildError when Python-Markdown is not installed
    """
    try:
        import markdown
    except ImportError as exc:
        raise BuildError("Python-Markdown is missing; run with `uv run --group docs`") from exc
    text = indent_list_code(text)
    return markdown.markdown(text, extensions=["tables", "attr_list", "fenced_code"],
                             output_format="html")


def restyle_svg_text(text: str, family: str, scale: float) -> str:
    """
    Sets the proportional text of an SVG figure in another font family. The opening tags of the
    svg, text and tspan elements are rewritten: a font-family that is not monospaced becomes
    `family`, and the font-size of an element that is not monospaced is multiplied by `scale`.
    Monospaced labels (code) keep their font and size.

    @param text the SVG source
    @param family the font-family value to write
    @param scale the factor for font sizes
    @return the SVG source with the fonts replaced
    """
    def tag(match: re.Match) -> str:
        """
        Rewrites one opening tag.

        @param match an svg, text or tspan opening tag
        @return the tag with its family and size replaced, or unchanged when it is monospaced
        """
        opening = match.group(0)
        current = re.search(r"""font-family=(['"])(.*?)\1""", opening)
        if current and "mono" in current.group(2).lower():
            return opening
        if current:
            quote = "'" if '"' in family else '"'
            opening = opening.replace(current.group(0), f"font-family={quote}{family}{quote}")
        return re.sub(r'font-size="([0-9.]+)"',
                      lambda m: f'font-size="{round(float(m.group(1)) * scale, 2):g}"', opening)

    return re.sub(r"<(?:svg|text|tspan)\b[^>]*>", tag, text)


def svg_data_uri(path: Path, fonts_css: str = "", typography: Typography | None = None) -> str:
    """
    Encodes an SVG file for embedding in the HTML. A figure printed as an image cannot use the
    page's @font-face rules, so the rules are copied into a <style> element at the start of the
    SVG; the figure then draws with the embedded fonts like the text around it. A typography
    with a figure family also replaces the proportional font of the figure (restyle_svg_text),
    which Edge reads from the fonts installed on the machine.

    @param path an SVG file
    @param fonts_css @font-face rules to place inside the SVG (empty to embed the file as is)
    @param typography the fonts of the document (None leaves the figure's own fonts)
    @return the file as a base64 data URI
    """
    raw_svg = path.read_bytes()
    if typography and typography.figure_family:
        raw_svg = restyle_svg_text(raw_svg.decode("utf-8"), typography.figure_family,
                                   typography.figure_scale).encode("utf-8")
    if fonts_css:
        text = raw_svg.decode("utf-8")
        opening = re.search(r"<svg [^>]*>", text)
        if opening:
            text = (text[:opening.end()] + f"\n<style>\n{fonts_css}"
                    "svg { font-synthesis-weight: none; }\n</style>" +
                    text[opening.end():])
        raw_svg = text.encode("utf-8")
    data = base64.b64encode(raw_svg).decode("ascii")
    return f"data:image/svg+xml;base64,{data}"


def strip_tags(fragment: str) -> str:
    """
    Returns the plain text of an HTML fragment.

    @param fragment an HTML fragment
    @return its text content with collapsed whitespace
    """
    text = re.sub(r"<[^>]+>", "", fragment)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def postprocess(body: str, doc: Document, root: Path, fonts_css: str = "",
                typography: Typography | None = None) -> str:
    """
    Turns the converted Markdown into the printed layout: numbered chapter titles, heading
    anchors, figures with h6 captions and embedded SVGs, and table captions. A paragraph that
    introduces a table, a list or (when it is at most FIGURE_INTRO_CHARS long) a figure gets the
    class `keep-next`, which a style sheet may use to keep it on the page of what it introduces.

    @param body HTML converted from all chapters
    @param doc receives the headings and captions in document order
    @param root folder that relative image paths are resolved against (docs/spec)
    @param fonts_css @font-face rules copied into each SVG figure
    @param typography the fonts of the document, for the text of SVG figures
    @return the HTML body
    """
    counter = {"h": 0}

    def figure(match: re.Match) -> str:
        """
        Turns an image paragraph and its caption into a numbered figure element.

        @param match an image paragraph followed by its italic "รูปที่" caption paragraph
        @return a figure element with the embedded image and an h6 caption
        """
        attrs, caption = match.group(1), match.group(2)
        src = re.search(r'src="([^"]+)"', attrs).group(1)
        alt = re.search(r'alt="([^"]*)"', attrs)
        caption_text = strip_tags(caption)
        number = FIG_CAPTION_RE.match(caption_text)
        anchor = f"fig-{len([c for c in doc.captions if c.kind == 'figure']) + 1}"
        path = (root / src).resolve()
        if path.suffix.lower() == ".svg" and path.exists():
            uri = svg_data_uri(path, fonts_css, typography)
        elif path.exists():
            mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            uri = f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"
        else:
            doc.warnings.append(f"image not found: {src}")
            uri = ""
        label = f"{number.group(1)}.{number.group(2)}" if number else "?"
        if not number:
            doc.warnings.append(f"figure caption without a number: {caption_text[:60]}")
        doc.captions.append(Caption("figure", label, caption_text, anchor))
        no, rest = _split_caption(caption_text)
        alt_text = html.escape(alt.group(1)) if alt else html.escape(caption_text)
        return (f'<figure class="fig"><img src="{uri}" alt="{alt_text}">'
                f'<h6 class="cap" id="{anchor}"><span class="cap-no">{html.escape(no)}</span> '
                f"{html.escape(rest)}</h6></figure>")

    body = re.sub(r"<p>\s*<img([^>]*)/?>\s*</p>\s*<p>\s*<em>(รูปที่ .*?)</em>\s*</p>", figure,
                  body, flags=re.DOTALL)

    def table_caption(match: re.Match) -> str:
        """
        Turns a table caption paragraph into an anchored heading for the outline.

        @param match an italic "ตารางที่" caption paragraph
        @return the caption as an anchored h6 element
        """
        caption_text = strip_tags(match.group(1))
        number = TABLE_CAPTION_RE.match(caption_text)
        anchor = f"tab-{len([c for c in doc.captions if c.kind == 'table']) + 1}"
        label = f"{number.group(1)}.{number.group(2)}" if number else "?"
        doc.captions.append(Caption("table", label, caption_text, anchor))
        no, rest = _split_caption(caption_text)
        return (f'<h6 class="cap tcap" id="{anchor}"><span class="cap-no">{html.escape(no)}'
                f"</span> {html.escape(rest)}</h6>")

    body = re.sub(r"<p>\s*<em>(ตารางที่ .*?)</em>\s*</p>", table_caption, body, flags=re.DOTALL)

    def heading(match: re.Match) -> str:
        """
        Adds an anchor to a chapter or section heading.

        @param match an h1, h2 or h3 element produced by Markdown
        @return the heading with an anchor; chapter and appendix titles get the number on its
                own line
        """
        level, inner = int(match.group(1)), match.group(2)
        text = strip_tags(inner)
        counter["h"] += 1
        anchor = f"h-{counter['h']:03d}"
        doc.headings.append(Heading(level, text, anchor))
        if level == 1:
            chapter = re.match(r"^(บทที่ [0-9]+|ภาคผนวก [ก-ฮ])\s+(.*)$", text)
            if chapter:
                # Inline spans split by <br>: block-level spans make Chromium repeat the
                # chapter number in the PDF outline title. The <br> drops the space between
                # number and title in Chromium's outline; rewrite_outline() puts it back.
                return (f'<h1 id="{anchor}"><span class="chap-no">{html.escape(chapter.group(1))}'
                        f'</span><br> <span class="chap-title">{html.escape(chapter.group(2))}'
                        "</span></h1>")
        return f'<h{level} id="{anchor}">{inner}</h{level}>'

    body = re.sub(r"<h([1-3])>(.*?)</h\1>", heading, body, flags=re.DOTALL)

    def keep(match: re.Match) -> str:
        """
        Marks a paragraph that introduces the table, list or figure after it.

        @param match a paragraph followed by a table caption, a list or a figure
        @return the paragraph with the class `keep-next`, or unchanged when it is body text in
                front of a figure
        """
        inner, gap, following = match.group(1), match.group(2), match.group(3)
        if following.startswith("<figure") and len(strip_tags(inner)) > FIGURE_INTRO_CHARS:
            return match.group(0)
        return f'<p class="keep-next">{inner}</p>{gap}'

    body = KEEP_NEXT_RE.sub(keep, body)
    # Chromium breaks a requirement ID at its hyphens in a narrow column; print.css keeps it whole.
    body = REQ_ID_CELL_RE.sub(r'<td class="req-id">\1</td>', body)

    def cell_code(match: re.Match) -> str:
        """
        @param match a code span without spaces inside a table cell
        @return the span kept on one line when it is short, else unchanged
        """
        code = match.group(1)
        if len(html.unescape(code)) <= SHORT_CODE_CHARS:
            return f'<code class="nw">{code}</code>'
        return match.group(0)

    def table(match: re.Match) -> str:
        """
        @param match a table
        @return the table with its short code kept on one line, and each cell that holds only a
                few characters of plain text kept on one line when the table has few columns
        """
        head = match.group(0).split("</tr>", 1)[0]
        columns = len(re.findall(r"<th[ >]", head))
        if ENDPOINT_HEADER in head and columns == len(ENDPOINT_COLUMNS):
            widths = "".join(f'<col style="width: {width}%">' for width in ENDPOINT_COLUMNS)
            fixed = ANY_CODE_RE.sub(
                lambda code: "<code>" + breakable_code(code.group(1), camel=True) + "</code>",
                match.group(0))
            return fixed.replace("<table>", f'<table class="endpoints"><colgroup>{widths}</colgroup>', 1)
        narrow = columns <= SHORT_CELL_MAX_COLUMNS

        def cell(found: re.Match) -> str:
            tag, attrs, inner = found.group(1), found.group(2), found.group(3)
            plain = html.unescape(inner).strip()
            if (narrow and "<" not in inner and "class=" not in attrs
                    and 0 < len(plain) <= SHORT_CELL_CHARS):
                attrs += ' class="nw"'
            return f"<{tag}{attrs}>" + CELL_CODE_RE.sub(cell_code, inner) + f"</{tag}>"

        return TABLE_CELL_RE.sub(cell, match.group(0))

    body = TABLE_RE.sub(table, body)
    if typography is not None and typography.break_long_code:
        body = LONG_CODE_RE.sub(
            lambda match: match.group(0) if len(html.unescape(match.group(1))) <= INLINE_CODE_CHARS
            else "<code>" + breakable_code(match.group(1)) + "</code>", body)

    def list_item(match: re.Match) -> str:
        """
        @param match a list item without a nested list
        @return the item marked with the class latin when most of its letters are Latin
        """
        letters = [char for char in strip_tags(match.group(1)) if char.isalpha()]
        latin = sum(1 for char in letters if char.isascii())
        if len(letters) >= 20 and latin / len(letters) >= LATIN_SHARE:
            return f'<li class="latin">{match.group(1)}</li>'
        return match.group(0)

    body = LIST_ITEM_RE.sub(list_item, body)
    if typography is not None and typography.break_long_code:
        body = keep_thai_together(body)
    return body


def breakable_code(code: str, camel: bool = False) -> str:
    """
    Gives the text of a code span its break points.

    @param code the escaped text of a code span, without tags
    @param camel whether the code may also break between the words of a camel-case name
    @return the text with a break point after each separator inside a name, with each
            command-line option kept on one line, and each network address kept with its port
    """
    def token(match: re.Match) -> str:
        text = match.group(0)
        if len(text) <= OPTION_CHARS and OPTION_RE.fullmatch(text):
            return f'<span class="nb">{text}</span>'
        text = CODE_BREAK_RE.sub("<wbr>", text)
        if camel:
            text = CAMEL_BREAK_RE.sub("<wbr>", text)
        return HOST_PORT_RE.sub(r'<span class="nb">\g<0></span>', text)

    return re.sub(r"\S+", token, code)


def keep_thai_together(body: str) -> str:
    """
    Wraps in a span that stays on one line (class nb): each Thai word of 5 to 12 letters found
    by the PyThaiNLP segmenter, each compound of THAI_COMPOUNDS, each reference to a numbered
    chapter, table, figure, section or appendix, each requirement ID and each number with the
    unit or the counted noun that follows it. Text inside code and inside tags is left as it is,
    and no character of the text changes. Without PyThaiNLP only the listed compounds, the
    references and a number with a Latin unit are wrapped.

    @param body HTML of the document body
    @return the HTML with those spans added
    """
    shortest, longest = THAI_WORD_CHARS

    def split(run: str) -> list[str]:
        found = thai_word_tokenize(run, engine="newmm") if thai_word_tokenize is not None else []
        return found if "".join(found) == run else [run]

    def whole(found: list[str]) -> str:
        return "".join(f'<span class="nb">{word}</span>' if shortest <= len(word) <= longest else word
                       for word in found)

    def words(match: re.Match) -> str:
        run = match.group(0)
        return run if len(run) < shortest else whole(split(run))

    def counted(match: re.Match) -> str:
        number, unit, run = match.group(1), match.group(2), match.group(3)
        if unit:
            return f'<span class="nb">{number}{unit}</span>'
        found = split(run)
        if thai_word_tokenize is None or len(found[0]) > UNIT_CHARS:
            return number + words(re.match(".*", run, re.DOTALL))
        return f'<span class="nb">{number}{found[0]}</span>' + whole(found[1:])

    def plain(part: str) -> str:
        pieces, at = [], 0
        for match in NUMBER_UNIT_RE.finditer(part):
            pieces.append(THAI_RUN_RE.sub(words, part[at:match.start()]))
            pieces.append(counted(match))
            at = match.end()
        pieces.append(THAI_RUN_RE.sub(words, part[at:]))
        return "".join(pieces)

    def text(part: str) -> str:
        pieces, at = [], 0
        for match in KEEP_TOGETHER_RE.finditer(part):
            pieces.append(plain(part[at:match.start()]))
            pieces.append(f'<span class="nb">{match.group(0)}</span>')
            at = match.end()
        pieces.append(plain(part[at:]))
        return "".join(pieces)

    parts = HTML_TAG_RE.split(body)
    depth = 0
    for index, part in enumerate(parts):
        if index % 2:
            if re.match(r"<(code|pre)[ >]", part):
                depth += 1
            elif re.match(r"</(code|pre)>", part):
                depth = max(0, depth - 1)
        elif part and not depth:
            parts[index] = text(part)
    return "".join(parts)


def _split_caption(caption: str) -> tuple[str, str]:
    """
    Splits a caption into its numbered label and its title.

    @param caption a caption such as "รูปที่ 4.1 แผนภาพ container"
    @return the label ("รูปที่ 4.1") and the rest of the caption
    """
    m = re.match(r"^((?:รูปที่|ตารางที่) \S+)\s+(.*)$", caption)
    return (m.group(1), m.group(2)) if m else (caption, "")


def cover_html(cover: dict, draft: bool, manifest: Manifest) -> str:
    """
    Builds the cover page.

    @param cover cover details; names and the course line appear only when present
    @param draft True to mark the cover as a draft
    @param manifest the document, for its title and version
    @return the cover page HTML
    """
    parts = ['<section class="cover">', f'<div class="system">{SYSTEM_NAME}</div>',
             f'<div class="doc-title">{html.escape(manifest.title)}</div>']
    for key in ("course", "institution"):
        if cover.get(key):
            parts.append(f'<div class="line">{html.escape(str(cover[key]))}</div>')
    if cover.get("team"):
        parts.append(f'<div class="line">{html.escape(str(cover["team"]))}</div>')
    members = cover.get("members") or []
    if isinstance(members, list) and members:
        parts.append('<div class="members">' +
                     "<br>".join(html.escape(m) for m in members) + "</div>")
    if cover.get("date"):
        parts.append(f'<div class="line">{html.escape(str(cover["date"]))}</div>')
    version = str(cover.get("version") or manifest.version)
    parts.append(f'<div class="version">ฉบับที่ {html.escape(version)}</div>')
    if draft:
        parts.append('<div class="draft-mark">ฉบับร่าง: ตัวเลขในกรอบสีเหลืองยังรอผลการประเมิน</div>')
    parts.append("</section>")
    return "\n".join(parts)


def contents_html(doc: Document, pages_known: bool) -> str:
    """
    Writes the contents and the lists of figures and tables. Before the first print the page
    numbers are not known, so a fixed-width "000" stands in for every number; the entries keep
    the same width, so pages do not move between the two passes.

    @param doc headings and captions of the body
    @param pages_known True when the headings and captions carry page numbers
    @return HTML of the three front sections
    """
    def entry(css: str, anchor: str, text: str, page: int | None) -> str:
        """
        Builds one line of the table of contents or of a list of figures or tables.

        @param css class of the list item (l1, l2 or cap-entry)
        @param anchor id of the heading or caption the entry links to
        @param text the entry text
        @param page the printed page, or None before the first pass
        @return one list item with dot leaders and the page number
        """
        number = str(page) if pages_known and page is not None else "000"
        return (f'<li class="{css}"><a href="#{anchor}"><span class="t">{html.escape(text)}</span>'
                f'<span class="dots"></span><span class="pg">{number}</span></a></li>')

    toc = [f'<h1 id="contents" class="front">{FRONT_TITLES[0]}</h1>', '<ul class="toc">']
    for h in doc.headings:
        if not h.in_contents or h.level > 2:
            continue
        toc.append(entry("l1" if h.level == 1 else "l2", h.anchor, h.text, h.page))
    toc.append("</ul>")
    figures = [f'<h1 id="list-of-figures" class="front">{FRONT_TITLES[1]}</h1>',
               '<ul class="toc">']
    tables = [f'<h1 id="list-of-tables" class="front">{FRONT_TITLES[2]}</h1>', '<ul class="toc">']
    for c in doc.captions:
        target = figures if c.kind == "figure" else tables
        target.append(entry("cap-entry", c.anchor, c.text, c.page))
    figures.append("</ul>")
    tables.append("</ul>")
    return "\n".join(toc + figures + tables)


def assemble(doc: Document, cover: dict, fonts_css: str, draft: bool, pages_known: bool,
             manifest: Manifest) -> str:
    """
    Joins the cover, front lists, body, styles and fonts into one HTML document.

    @param doc the converted body with its headings and captions
    @param cover cover details
    @param fonts_css the @font-face rules
    @param draft True for a draft build
    @param pages_known True in the second pass
    @param manifest the document, for its title and version
    @return the complete HTML document
    """
    css = (BUILD_DIR / manifest.style.css).read_text(encoding="utf-8")
    return ("<!DOCTYPE html>\n<html lang=\"th\">\n<head>\n<meta charset=\"utf-8\">\n"
            f"<title>{html.escape(manifest.title)}</title>\n<style>\n{fonts_css}\n{css}\n</style>\n"
            "</head>\n<body>\n" + cover_html(cover, draft, manifest) + "\n" +
            contents_html(doc, pages_known) + "\n" + doc.body + "\n</body>\n</html>\n")


def build_document(cover: dict, draft: bool, manifest: Manifest, fonts_css: str = "") -> Document:
    """
    Reads every chapter, resolves the directives and converts the result to HTML.

    @param cover cover details
    @param draft True for a draft build
    @param manifest the document whose chapters are read
    @param fonts_css @font-face rules copied into each SVG figure
    @return the document body with its headings, captions and placeholders
    @throws BuildError when a chapter file is missing
    """
    doc = Document(body="")
    sources = []
    for path in manifest.chapter_paths():
        if not path.exists():
            raise BuildError(f"chapter not found: {path}")
        sources.append(expand_directives(path.read_text(encoding="utf-8"), cover, draft, doc))
    body = markdown_to_html("\n\n".join(sources))
    doc.body = postprocess(body, doc, manifest.root, fonts_css, manifest.style)
    return doc


# --------------------------------------------------------------------------- printing


def edge_path(cli_value: str | None) -> str:
    """
    Finds the Microsoft Edge executable used to print the PDF.

    @param cli_value the --edge argument, if given
    @return the Microsoft Edge executable to print with
    @throws BuildError when no executable is found
    """
    for candidate in (cli_value, os.environ.get(EDGE_ENV), DEFAULT_EDGE, shutil.which("msedge")):
        if candidate and Path(candidate).exists():
            return candidate
    raise BuildError(f"Microsoft Edge not found; set {EDGE_ENV} or pass --edge")


def print_pdf(edge: str, html_path: Path, pdf_path: Path, profile: Path) -> None:
    """
    Prints a local HTML file to PDF with headless Edge and waits until the file is complete.
    Edge may return before the PDF is written, so the function waits for the file size to
    settle.

    @param edge Edge executable
    @param html_path the HTML file to print
    @param pdf_path where the PDF goes
    @param profile a throwaway user-data folder, so the user's Edge profile is never touched
    @throws BuildError when Edge produces no PDF within EDGE_TIMEOUT_S
    """
    if pdf_path.exists():
        pdf_path.unlink()
    command = [edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               "--no-first-run", "--disable-extensions", f"--user-data-dir={profile}",
               "--generate-pdf-document-outline", f"--print-to-pdf={pdf_path}",
               html_path.resolve().as_uri()]
    subprocess.run(command, check=False, capture_output=True, timeout=EDGE_TIMEOUT_S)
    deadline = time.monotonic() + EDGE_TIMEOUT_S
    last_size = -1
    while time.monotonic() < deadline:
        if pdf_path.exists():
            size = pdf_path.stat().st_size
            if size > 0 and size == last_size:
                return
            last_size = size
        time.sleep(1.0)
    raise BuildError(f"Edge did not write {pdf_path}")


def read_outline(pdf_path: Path) -> list[tuple[int, str, int]]:
    """
    Reads the outline (bookmarks) of a printed PDF.

    @param pdf_path a PDF printed by Edge with a document outline
    @return (depth, title, 1-based page) for every outline entry, in document order
    @throws BuildError when pypdf is not installed
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise BuildError("pypdf is missing; run with `uv run --group docs`") from exc
    reader = PdfReader(str(pdf_path))
    entries: list[tuple[int, str, int]] = []

    def walk(items, depth: int) -> None:
        """
        Appends the outline items to `entries`; pypdf gives the children of an item as a
        list right after it.

        @param items one level of pypdf's outline
        @param depth nesting depth of that level (0 for chapters)
        """
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
            else:
                page = reader.get_destination_page_number(item) + 1
                entries.append((depth, re.sub(r"\s+", " ", str(item.title)).strip(), page))

    walk(reader.outline, 0)
    return entries


def body_outline(outline: list[tuple[int, str, int]]) -> list[tuple[int, str, int]]:
    """
    Drops the outline entries of the generated front sections.

    @param outline every outline entry of a printed PDF
    @return the entries after the generated front sections (contents, lists of figures and
            tables), which is the body in document order
    """
    skip = 0
    while skip < len(outline) and _norm(outline[skip][1]).startswith("สารบัญ"):
        skip += 1
    return outline[skip:]


def assign_pages(doc: Document, outline: list[tuple[int, str, int]]) -> list[str]:
    """
    Copies outline page numbers to the headings and captions. Chromium lists every h1-h3 and
    h6 element in document order, so entries are paired by position. Chromium sometimes repeats
    the text of an element that was moved to the next page in its outline title, so a pair is
    accepted when the title holds the same characters once or twice.

    @param doc headings and captions without pages
    @param outline entries read from the first-pass PDF
    @return texts whose outline entry did not match
    """
    items = doc.ordered_items()
    entries = body_outline(outline)
    problems = []
    if len(entries) != len(items):
        problems.append(f"outline has {len(entries)} body entries, the document has {len(items)}")
    for item, (_depth, title, page) in zip(items, entries):
        if same_title(item.text, title):
            item.page = page
        else:
            problems.append(f"{item.text!r} paired with outline entry {title!r}")
            item.page = page
    return problems


def rewrite_outline(pdf_path: Path, doc: Document) -> list[str]:
    """
    Replaces the outline titles that Chromium printed with the heading and caption texts as
    written in the sources. Chromium builds each title from the glyphs it painted, so a heading
    that is laid out twice (for example one pushed to the next page) gets its text twice, and a
    chapter title split by <br> loses the space after the chapter number. Entries are paired
    by position, as in assign_pages(); the file is left unchanged when any pair does not hold
    the same characters.

    @param pdf_path a printed PDF with a document outline
    @param doc headings and captions of the body, in document order
    @return problems found while pairing; empty when every title was rewritten
    @throws BuildError when pypdf is not installed
    """
    try:
        from pypdf import PdfWriter
        from pypdf.generic import NameObject, TextStringObject
    except ImportError as exc:
        raise BuildError("pypdf is missing; run with `uv run --group docs`") from exc
    writer = PdfWriter(clone_from=str(pdf_path))
    nodes: list = []

    def collect(node) -> None:
        """
        Appends one outline level and its children to `nodes` in document order.

        @param node the first item of an outline level (an indirect reference), or None
        """
        while node is not None:
            item = node.get_object()
            nodes.append(item)
            if "/First" in item:
                collect(item["/First"])
            node = item.get("/Next")

    root = writer.root_object.get("/Outlines")
    if root is not None:
        collect(root.get_object().get("/First"))
    expected = [*FRONT_TITLES, *(item.text for item in doc.ordered_items())]
    if len(nodes) != len(expected):
        return [f"outline has {len(nodes)} entries, the document has {len(expected)}"]
    problems = []
    for node, text in zip(nodes, expected):
        title = re.sub(r"\s+", " ", str(node.get("/Title", ""))).strip()
        if not same_title(text, title):
            problems.append(f"{text!r} paired with outline entry {title!r}")
    if problems:
        return problems
    for node, text in zip(nodes, expected):
        node[NameObject("/Title")] = TextStringObject(text)
    tmp = pdf_path.with_name(pdf_path.stem + ".outline.tmp.pdf")
    with tmp.open("wb") as fh:
        writer.write(fh)
    tmp.replace(pdf_path)
    return []


def exact_title(text: str, title: str) -> bool:
    """
    Compares a heading with a finished outline title, ignoring whitespace runs.

    @param text a heading or caption as written
    @param title an outline title of the finished PDF
    @return True when both are the same text once whitespace runs are collapsed
    """
    return " ".join(text.split()) == " ".join(title.split())


def same_title(text: str, title: str) -> bool:
    """
    Compares a heading with the outline title Chromium printed for it.

    @param text a heading or caption as written
    @param title the outline title Chromium printed for it
    @return True when the title holds the same characters, once or repeated twice
    """
    a, b = Counter(_norm(text)), Counter(_norm(title))
    return b == a or b == a + a


def _norm(text: str) -> str:
    """
    Removes all whitespace from a title so titles can be matched.

    @param text a heading or outline title
    @return the title with whitespace removed, for matching
    """
    return re.sub(r"\s+", "", text)


# --------------------------------------------------------------------------- checks


def lint_sources(manifest: Manifest) -> tuple[list[str], list[str]]:
    """
    Checks the sources before printing: every SVG parses, every figure and table is mentioned
    in the text before it appears, captions are numbered in order per chapter, figure file
    names match their numbers, and the Thai writing patterns that a script can see are absent.

    @param manifest the document whose chapters and figures are checked
    @return (errors, warnings)
    """
    errors: list[str] = []
    warnings: list[str] = []
    for svg in sorted(manifest.figures_dir.glob("*.svg")):
        try:
            root = ET.parse(svg).getroot()
        except ET.ParseError as exc:
            errors.append(f"{svg.name}: does not parse ({exc})")
            continue
        tags = [child.tag.split("}")[-1] for child in list(root)[:2]]
        if tags != ["title", "desc"]:
            warnings.append(f"{svg.name}: first children should be <title> and <desc>")
    for name, path in zip(manifest.chapters, manifest.chapter_paths()):
        if not path.exists():
            errors.append(f"missing chapter {name}")
            continue
        text = path.read_text(encoding="utf-8")
        prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for needle, why in LINT_PATTERNS:
            if needle in prose:
                warnings.append(f"{name}: {why} ({needle!r})")
        if manifest.no_config_names and name.startswith(manifest.no_config_names):
            for m in CONFIG_NAME_RE.finditer(prose):
                warnings.append(f"{name}: configuration name in prose ({m.group(0)!r})")
        expected = {"รูปที่": 0, "ตารางที่": 0}
        for m in re.finditer(r"^\*((รูปที่|ตารางที่) ([0-9]+|[ก-ฮ])\.([0-9]+)) [^*]+\*\s*$", text,
                             flags=re.MULTILINE):
            label, kind, _chapter, number = m.group(1), m.group(2), m.group(3), int(m.group(4))
            expected[kind] += 1
            if number != expected[kind]:
                errors.append(f"{name}: {label} is out of order (expected {kind} "
                              f"{_chapter}.{expected[kind]})")
            before = text[:m.start()]
            if kind == "รูปที่":
                image = before.rstrip().splitlines()[-1] if before.strip() else ""
                before = before[: before.rfind(image)] if image else before
                file_match = FIG_FILE_RE.search(image)
                if (file_match and _chapter.isdigit()
                        and (int(file_match.group(1)), int(file_match.group(2)))
                        != (int(_chapter), number)):
                    errors.append(f"{name}: {label} uses {file_match.group(0)}")
            else:
                before = before.rstrip()
            mentions = re.findall(re.escape(label) + r"(?![0-9])", before)
            if not mentions:
                errors.append(f"{name}: {label} is not mentioned in the text before it appears")
    return errors, warnings


def _page_list(pages: set[int]) -> str:
    """
    Formats page numbers as short ranges.

    @param pages 1-based page numbers
    @return text such as "1-40, 44"
    """
    ordered = sorted(pages)
    runs: list[str] = []
    start = prev = ordered[0]
    for page in ordered[1:] + [None]:
        if page is not None and page == prev + 1:
            prev = page
            continue
        runs.append(str(start) if start == prev else f"{start}-{prev}")
        if page is not None:
            start = prev = page
    return ", ".join(runs)


def embedded_fonts(reader) -> dict[str, set[int]]:
    """
    Lists the fonts of a PDF with the pages that use them, including the fonts inside form
    XObjects, which is where Chromium puts the text of an SVG figure.

    @param reader a pypdf PdfReader
    @return font name without the subset prefix (Type 3 fonts as "Type3") to 1-based pages
    """
    found: dict[str, set[int]] = {}

    def walk(resources, page_no: int, seen: set[int]) -> None:
        """
        Adds the fonts of one resource dictionary and of the XObjects it holds.

        @param resources a PDF resource dictionary, or None
        @param page_no the page being read
        @param seen ids of XObjects already read on this page
        """
        if not resources:
            return
        for font in (resources.get("/Font") or {}).values():
            font = font.get_object()
            if str(font.get("/Subtype", "")) == "/Type3":
                name = "Type3"
            else:
                name = str(font.get("/BaseFont", "")).split("+", 1)[-1].lstrip("/")
            found.setdefault(name, set()).add(page_no)
        for xobject in (resources.get("/XObject") or {}).values():
            xobject = xobject.get_object()
            if id(xobject) in seen:
                continue
            seen.add(id(xobject))
            walk(xobject.get("/Resources"), page_no, seen)

    for page_no, page in enumerate(reader.pages, 1):
        walk(page.get("/Resources"), page_no, set())
    return found


def check_text_layer(pdf_path: Path, reader, manifest: Manifest) -> bool:
    """
    Checks that the Thai text of the PDF can be copied and searched. Chromium writes a Thai
    cluster whose glyphs do not map one to one onto characters (sara am, which the shaper splits
    into two glyphs, and the vowel and tone mark pairs that IBM Plex draws as one glyph) as an
    ActualText span. Readers that use ActualText, which include PDFium (the engine of the Edge
    and Chrome viewers), Acrobat and PyMuPDF, get the text back exactly; readers that ignore it,
    such as pypdf, lose the tone marks and split sara am. The check therefore reads the text
    with pypdfium2 and compares it with the Markdown sources: no replacement characters, at
    least 95 per cent of the source's tone marks and sara am, and a search hit for at least
    95 per cent of the source's occurrences of a few common words. The pypdf counts are printed
    for comparison only.

    @param pdf_path the PDF to check
    @param reader the same PDF opened with pypdf
    @param manifest the document whose Markdown sources the PDF is compared with
    @return True when the check fails
    """
    try:
        import pypdfium2 as pdfium
    except ImportError:
        print("check: FAIL: pypdfium2 is missing; run with `uv run --group docs`", file=sys.stderr)
        return True
    source = manifest.source_text()
    document = pdfium.PdfDocument(str(pdf_path))
    try:
        pages = [document[i].get_textpage() for i in range(len(document))]
        text = "".join(page.get_text_range() for page in pages)
        hits = {}
        for word in SEARCH_WORDS:
            count = 0
            for page in pages:
                searcher = page.search(word)
                while searcher.get_next():
                    count += 1
            hits[word] = count
    finally:
        document.close()
    failed = False
    bad = text.count("�")
    if bad:
        print(f"check: FAIL: the text layer has {bad} replacement characters", file=sys.stderr)
        failed = True
    marks = []
    for char, label in THAI_MARKS:
        in_pdf, in_source = text.count(char), source.count(char)
        marks.append(f"{label} {in_pdf}/{in_source}")
        if in_pdf < 0.95 * in_source:
            print(f"check: FAIL: the text layer has {in_pdf} {label}, the sources {in_source}",
                  file=sys.stderr)
            failed = True
    print("check: text layer (PDFium) against the sources: " + ", ".join(marks))
    pypdf_text = "".join((page.extract_text() or "") for page in reader.pages)
    found = []
    for word in SEARCH_WORDS:
        in_source = source.count(word)
        found.append(f"{word} {hits[word]}/{in_source} (pypdf {pypdf_text.count(word)})")
        if hits[word] < 0.95 * in_source:
            print(f"check: FAIL: searching the PDF for {word} finds {hits[word]}, the sources "
                  f"have {in_source}", file=sys.stderr)
            failed = True
    print("check: search hits (PDFium) against the sources: " + "; ".join(found))
    print(f"check: sara am followed by an extracted space: {text.count(chr(0x0E33) + ' ')} of "
          f"{text.count(chr(0x0E33))} (PDFium adds the space when it copies plain text)")
    return failed


# The smallest share of the text that must print at the body size. Tables, captions, headings and
# code print at other sizes, so the share is far below 1 even in a correct document; in a scaled
# document it is close to 0.
BODY_SIZE_SHARE = 0.15


def printed_text_sizes(pdf_path: Path) -> dict[float, int]:
    """
    Counts the characters of a PDF by the size they print at: the font size times the scale of
    the text matrix. Edge prints a whole document smaller when one element is wider than the
    text area, and the font size alone does not show that.

    @param pdf_path the PDF to read
    @return printed size in points, rounded to one decimal, mapped to a count of sampled
            characters
    @throws ImportError when pypdfium2 is not installed
    """
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_raw

    sizes: dict[float, int] = {}
    document = pdfium.PdfDocument(str(pdf_path))
    matrix = pdfium_raw.FS_MATRIX()
    for index in range(len(document)):
        textpage = document[index].get_textpage()
        for char in range(0, pdfium_raw.FPDFText_CountChars(textpage), 5):
            if pdfium_raw.FPDFText_GetMatrix(textpage, char, matrix):
                size = round(pdfium_raw.FPDFText_GetFontSize(textpage, char) * abs(matrix.a), 1)
                sizes[size] = sizes.get(size, 0) + 1
    return sizes


def check_body_size(pdf_path: Path, style: Typography) -> bool:
    """
    Checks that the body text prints at the size the typography sets. A different size means
    that Edge scaled the document down to fit an element wider than the text area (a table cell
    with a long unbreakable string, a wide image).

    @param pdf_path the PDF to check
    @param style the typography of the document
    @return True when the check fails
    """
    if not style.body_pt:
        return False
    try:
        sizes = printed_text_sizes(pdf_path)
    except ImportError:
        print("check: FAIL: pypdfium2 is missing; run with `uv run --group docs`", file=sys.stderr)
        return True
    total = sum(sizes.values())
    at_size = sum(count for size, count in sizes.items() if abs(size - style.body_pt) <= 0.15)
    share = at_size / total if total else 0.0
    common = max(sizes, key=sizes.get) if sizes else 0.0
    print(f"check: {share:.0%} of the text prints at {style.body_pt:g} pt, the body size of the "
          f"{style.name} typography (most common size {common:g} pt)")
    if share < BODY_SIZE_SHARE:
        print("check: FAIL: the body text does not print at its size. Edge scaled the document "
              "to fit an element wider than the text area; find the table cell, code block or "
              "image that does not wrap", file=sys.stderr)
        return True
    return False


def check_pdf(pdf_path: Path, draft: bool, manifest: Manifest) -> int:
    """
    Checks a built PDF: page count, embedded fonts (only those of the document's typography,
    which include Segoe UI Symbol for Greek letters, math signs, subscripts and the check boxes
    of the quoted OCR prompt), the printed size of the body text, the Thai text layer read with
    PDFium, contents page numbers against the PDF outline, and unfilled placeholders.

    @param pdf_path the PDF to check
    @param draft True when checking a draft, where placeholders are expected
    @param manifest the document the PDF was built from
    @return 0 when every check passes, 1 otherwise
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        print("check: pypdf is missing; run with `uv run --group docs`", file=sys.stderr)
        return 1
    if not pdf_path.exists():
        print(f"check: {pdf_path} does not exist; build it first", file=sys.stderr)
        return 1
    failed = False
    reader = PdfReader(str(pdf_path))
    print(f"check: {pdf_path.name}: {len(reader.pages)} pages")
    fonts = embedded_fonts(reader)
    print("check: fonts: " + ", ".join(f"{name} (pages {_page_list(pages)})"
                                       for name, pages in sorted(fonts.items())))
    style = manifest.style
    if not any(f.startswith(style.required_font) for f in fonts):
        print(f"check: FAIL: {style.required_font} is not embedded", file=sys.stderr)
        failed = True
    stray = sorted(f for f in fonts if not f.startswith(style.allowed_fonts))
    if stray:
        print(f"check: FAIL: fonts outside the {style.name} typography are embedded: " +
              ", ".join(stray) + ". A figure or a character the document's fonts lack fell "
              "back to another font.", file=sys.stderr)
        failed = True
    failed = check_body_size(pdf_path, style) or failed
    failed = check_text_layer(pdf_path, reader, manifest) or failed
    toc_file = pdf_path.with_name(pdf_path.stem + "." + TOC_FILE_NAME)
    if toc_file.exists():
        printed = json.loads(toc_file.read_text(encoding="utf-8"))
        outline = read_outline(pdf_path)
        entries = body_outline(outline)
        mismatches = 0
        front = [title for _depth, title, _page in outline[:len(outline) - len(entries)]]
        if front != list(FRONT_TITLES):
            mismatches += 1
            print(f"check: front outline titles are {front}, expected {list(FRONT_TITLES)}",
                  file=sys.stderr)
        if len(entries) != len(printed):
            mismatches += 1
            print(f"check: the outline has {len(entries)} body entries, the contents data has "
                  f"{len(printed)}", file=sys.stderr)
        for entry, (_depth, title, page) in zip(printed, entries):
            if not exact_title(entry["text"], title) or page != entry["page"]:
                mismatches += 1
                print(f"check: printed page {entry['page']} for {entry['text']!r}, the outline "
                      f"has page {page} for {title!r}", file=sys.stderr)
        listed = sum(1 for e in printed if e["listed"])
        print(f"check: contents and list entries: {listed}, outline entries compared: "
              f"{min(len(entries), len(printed))}, mismatches: {mismatches}")
        failed = failed or mismatches > 0
    else:
        print(f"check: FAIL: {toc_file.name} not found next to the PDF", file=sys.stderr)
        failed = True
    remaining = [m.group(0) for m in METRIC_RE.finditer(manifest.source_text())]
    text = "".join((page.extract_text() or "") for page in reader.pages)
    in_pdf = len(METRIC_RE.findall(text))
    print(f"check: unfilled placeholders: {len(remaining)} in the sources, {in_pdf} in the PDF text")
    if remaining and not draft:
        print("check: FAIL: fill every {{metric:...}} placeholder before the final build",
              file=sys.stderr)
        failed = True
    print("check: " + ("FAILED" if failed else "OK"))
    return 1 if failed else 0


# --------------------------------------------------------------------------- main


def build(manifest: Manifest, draft: bool, fonts_dir: Path, edge_arg: str | None,
          keep_html: bool) -> Path:
    """
    Builds the PDF in two passes.

    @param manifest the document to build
    @param draft True for a draft build
    @param fonts_dir folder with the IBM Plex woff2 files
    @param edge_arg Edge executable from the command line, if any
    @param keep_html True to keep the printed HTML in docs/spec/build/out/
    @return the PDF path
    @throws BuildError when a tool or input is missing or a placeholder is unfilled
    """
    errors, warnings = lint_sources(manifest)
    for w in warnings:
        print(f"warning: {w}")
    if errors:
        raise BuildError("source checks failed:\n  " + "\n  ".join(errors))
    cover = load_cover(manifest.cover_file)
    fonts_css = font_face_css(fonts_dir, manifest.style)
    doc = build_document(cover, draft, manifest, fonts_css)
    for w in doc.warnings:
        print(f"warning: {w}")
    if doc.placeholders and not draft:
        unique = sorted(set(doc.placeholders))
        raise BuildError(f"{len(unique)} placeholders are unfilled; build with --draft or fill:"
                         "\n  " + "\n  ".join(unique))
    edge = edge_path(edge_arg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = manifest.draft_pdf if draft else manifest.final_pdf
    html_path = OUT_DIR / (pdf_path.stem + ".html")
    pass1 = OUT_DIR / (pdf_path.stem + ".pass1.pdf")
    with tempfile.TemporaryDirectory(dir=OUT_DIR, ignore_cleanup_errors=True) as profile:
        html_path.write_text(assemble(doc, cover, fonts_css, draft, False, manifest),
                             encoding="utf-8")
        print_pdf(edge, html_path, pass1, Path(profile))
        for problem in assign_pages(doc, read_outline(pass1)):
            print(f"warning: outline: {problem}")
        html_path.write_text(assemble(doc, cover, fonts_css, draft, True, manifest),
                             encoding="utf-8")
        print_pdf(edge, html_path, pdf_path, Path(profile))
    pass1.unlink(missing_ok=True)
    for problem in rewrite_outline(pdf_path, doc):
        print(f"warning: outline titles not rewritten: {problem}")
    printed = []
    for item in doc.ordered_items():
        listed = isinstance(item, Caption) or (item.in_contents and item.level <= 2)
        printed.append({"text": item.text, "page": item.page, "listed": listed})
    toc_file = pdf_path.with_name(pdf_path.stem + "." + TOC_FILE_NAME)
    toc_file.write_text(json.dumps(printed, ensure_ascii=False, indent=1), encoding="utf-8")
    if not keep_html:
        html_path.unlink(missing_ok=True)
    from pypdf import PdfReader
    pages = len(PdfReader(str(pdf_path)).pages)
    figures = sum(1 for c in doc.captions if c.kind == "figure")
    tables = sum(1 for c in doc.captions if c.kind == "table")
    shown = pdf_path.relative_to(REPO_ROOT) if pdf_path.is_relative_to(REPO_ROOT) else pdf_path
    print(f"built {shown}: {pages} pages, {len(doc.headings)} headings, "
          f"{figures} figures, {tables} tables, {len(set(doc.placeholders))} placeholders")
    if draft and doc.placeholders:
        print("placeholders to fill (report#key):")
        for p in sorted(set(doc.placeholders)):
            print(f"  {p}")
    return pdf_path


def main(argv: list[str] | None = None) -> int:
    """
    Command-line entry point.

    @param argv arguments without the program name (None reads sys.argv)
    @return the process exit code: 0 success, 1 failed check, 2 build error
    """
    parser = argparse.ArgumentParser(
        description="Build a Thai PDF document (the specification by default).")
    parser.add_argument("--doc", type=Path, default=SPEC_DIR,
                        help=f"document folder holding {MANIFEST_NAME} (default docs/spec; "
                             "for example docs/nlp-report)")
    parser.add_argument("--draft", action="store_true",
                        help="build docs/spec/build/out/<pdf name>-draft.pdf; placeholders stay "
                             "visible")
    parser.add_argument("--check", action="store_true",
                        help="check the PDF (fonts, contents pages, placeholders); with --draft, "
                             "builds the draft first")
    parser.add_argument("--fonts-dir", type=Path, default=DEFAULT_FONTS_DIR,
                        help="folder with the IBM Plex woff2 files (default frontend/public/fonts)")
    parser.add_argument("--edge", help=f"Microsoft Edge executable (default ${EDGE_ENV} or the "
                                       "standard install path)")
    parser.add_argument("--keep-html", action="store_true",
                        help="keep the printed HTML in docs/spec/build/out/")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        manifest = load_manifest(resolve_doc_dir(args.doc))
        if args.check and not args.draft:
            return check_pdf(manifest.final_pdf, False, manifest)
        pdf = build(manifest, args.draft, args.fonts_dir, args.edge, args.keep_html)
        if args.check:
            return check_pdf(pdf, args.draft, manifest)
        return 0
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
