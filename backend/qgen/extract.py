"""
File extraction: PDF, DOCX, HTML, TXT and Markdown lessons become one normalized lesson text.

Every format ends the same way. The extracted text, with Markdown headings ("# Title",
"## Section") where the format marks them, goes through qgen.text.normalize(), which also repairs
the scrambled Thai vowels and tone marks that PDF fonts produce, and qgen.text.detect_language().
Later stages never see how the lesson was stored.

- PDF, page by page. The text layer comes from pypdf (pypdfium2's text scrambles Thai vowel marks;
  pypdfium2 only renders pages and measures their images). Thai repairs come first: glyphs that
  the PDF's fonts map to no character (Chrome, Edge and Google Docs do this for tone marks drawn
  above a vowel) are restored with a Thai unigram word model; PowerPoint's SARA AM, written as a
  zero-width "space" glyph plus SARA AA ("นำมา" comes out "น ามา"), is put back
  (repair_thai_splits, which also closes gaps like "เป็ น"); a font whose only SARA AA glyph is
  mapped to SARA AM gets SARA AA back (_fix_swapped_sara_aa). Bullets glued to their text ("•Identifier", Wingdings bullets) become "- " items. Then each page
  is read by the method its content calls for (OCR_MODES): its text layer, or, when the text
  layer is (almost) empty and the page draws a picture, the text a local vision model reads from
  the rendered page (qgen.ocr); a page with neither is empty. A photo gives no text.
  Slide decks (landscape pages from presentation software, or short landscape pages) keep each
  slide together under a "## Slide N: <title line>" heading, so chunk_lesson breaks between
  slides; lines that repeat on most slides (footers, the course name) and bare page numbers are
  dropped. Other PDFs read as before: header and footer lines that repeat at the top or bottom of
  pages are dropped, lines that the PDF wrapped are joined back into paragraphs, pages are joined
  with blank lines, and there are no headings. ExtractedDocument.page_info says how each page
  was read (method, characters, OCR seconds, model), for the CLI trace and the app.
- DOCX (python-docx): Title and Heading styles become Markdown headings, list paragraphs become
  "- " items, and table rows become one line with " | " between cells.
- HTML (BeautifulSoup): scripts, styles, menus, page headers and footers and sidebars are dropped;
  h1 to h6 become headings; paragraphs, list items and table rows become lines.
- TXT and MD: UTF-8, with a fallback to Thai Windows (cp874, a superset of TIS-620).

The upper-case module constants are the tuning knobs. Where to look when something is wrong:

- A real page reported as without text, or an empty page missed: PDF_MIN_PAGE_CHARS.
- Pages with text in pictures not read, or text pages sent to OCR: PDF_OCR_MAX_TEXT_CHARS,
  PDF_OCR_MIN_IMAGE_SHARE. OCR misreads or is slow: PDF_OCR_DPI and qgen.ocr's model knobs.
  OCR repeats the text layer on a page: PDF_OCR_DUPLICATE_SCORE. OCR replies cut off page after
  page: PDF_OCR_CUT_OFFS_BEFORE_RESET; OCR stops after errors: PDF_OCR_MAX_FAILURES.
- A slide deck read as a document, or the other way round: SLIDE_MIN_ASPECT,
  SLIDE_MAX_MEDIAN_CHARS, SLIDE_PRODUCERS. Odd slide headings: SLIDE_TITLE_MAX_CHARS.
- Slide footers or page numbers left in the text, or slide lines removed: SLIDE_REPEAT_PAGE_SHARE,
  SLIDE_REPEAT_MIN_PAGES.
- Running headers or page numbers left in a document's text, or body lines removed:
  PDF_EDGE_LINES, PDF_REPEAT_PAGE_SHARE, PDF_REPEAT_MIN_PAGES.
- Bullets glued to text, or a line start taken for a bullet: PDF_BULLETS.
- "นำ" left as "น า", "เป็ น" left split, or a SARA AA turned into SARA AM: repair_thai_splits
  and _fix_swapped_sara_aa.
- PDF paragraphs broken at every line, or separate paragraphs run together: PDF_SHORT_LINE_RATIO.
- Thai words glued together or split by stray spaces where PDF lines were joined:
  PDF_THAI_LINE_JOINER.
- Thai tone marks or vowels missing or wrong in a PDF (see the "restored ..." warning):
  PDF_GLYPH_CANDIDATES, PDF_GLYPH_MAX_VOTE, PDF_GLYPH_CONTEXT_CHARS. Slow PDF: PDF_GLYPH_SAMPLES.
- Word headings not recognized: DOCX_HEADING_LEVELS.
- Menus, cookie banners or other boilerplate in HTML text: HTML_DROP_TAGS and HTML_DROP_ROLES.
- Garbled Thai from a .txt file: TEXT_FALLBACK_ENCODING.
- Garbled Thai vowels and tone marks: qgen.text.normalize() and its THAI_PUA_TO_STANDARD table.
"""

from __future__ import annotations

import codecs
import functools
import io
import math
import re
import statistics
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

import docx
import pypdf
from bs4 import BeautifulSoup
from bs4.dammit import EncodingDetector
from bs4.element import NavigableString, PreformattedString, Tag
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, StreamObject
from pythainlp.corpus import thai_words, tnc
from pythainlp.tokenize import word_tokenize
from rapidfuzz import fuzz

from qgen.ocr import OcrClient, OllamaOcr, reset_ocr_client
from qgen.text import THAI_PUA_TO_STANDARD, detect_language, normalize, visible_length

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".html", ".htm")
"""File name extensions that extract_bytes() reads, compared in lower case."""

OCR_MODES = ("auto", "always", "never")
"""
How PDF pages get OCR (qgen.ocr). "auto" (the default) reads a page with the OCR model when its
text layer has fewer than PDF_OCR_MAX_TEXT_CHARS characters and it draws a picture covering at
least PDF_OCR_MIN_IMAGE_SHARE of the page, and adds the lines the model finds that the text layer
lacks. "always" reads every page with the model and uses its text instead of the text layer (for
a PDF whose text layer is wrong). "never" reads the text layer only.
"""

PDF_MIN_PAGE_CHARS = 20
"""
Fewest visible characters (whitespace not counted) a PDF page needs, after its repeated header
and footer lines are dropped, to count as having text. A page below this is listed in
pages_without_text and warned about. A text page holds hundreds of characters; a scanned page
holds none, or only a scanner's stamp, which repeats on every page and is dropped as a footer.
A nearly empty page (only a chapter title) can be flagged too, which costs only a warning.
"""

PDF_OCR_MAX_TEXT_CHARS = 40
"""
In "auto" mode, a page whose text layer has fewer visible characters than this (after the Thai
repairs and the header/footer removal) is a candidate for OCR. On the private evaluation corpus
(22 lecture decks, 1,082 pages), 133 pages are under 40; 126 of them show a picture covering at
least a tenth of the page (photos, slides saved as pictures, screenshots of diagrams), 7 are
blank or carry only an icon. On picture pages the text layer is a title of 5 to 39 characters or
nothing; the next pages up have 42 characters and more, text that the picture only illustrates.
"""

PDF_OCR_MIN_IMAGE_SHARE = 0.1
"""
In "auto" mode, the share of the page that its largest picture must cover for the page to be read
with OCR. On the evaluation corpus the largest pictures of the 133 pages under
PDF_OCR_MAX_TEXT_CHARS cover 10% or more on 126 pages (photos, pictures of text), 1 to 5% on 4 (a
logo, an icon), 9.8%
on one closing picture, and nothing on 2. A page with no picture never needs OCR: text drawn as
vector shapes is not read (a limitation).
"""

PDF_OCR_DPI = 150
"""
Resolution at which a page is rendered for OCR. A 13.3 x 7.5 inch 16:9 slide becomes 2,000 x
1,125 pixels, near the 1,800-pixel long side Typhoon OCR is trained on. On 4 Thai and 4 English
pages (evaluation/reports/extraction.md) Typhoon OCR's median Thai character error rate was 0.092 at 100 dpi,
0.077 at 150 and 0.066 at 200, English 0.021 at all three, for 1,504 / 3,016 / 4,239 prompt
tokens: 100 dpi loses Thai detail, 200 adds 40% more image tokens for a gain within the noise of
four pages.
"""

PDF_OCR_MAX_FAILURES = 2
"""
OCR calls that may fail in a row before the rest of the document's OCR pages are skipped (they
keep their text layer, and a warning says why): a server that is down fails every page.
"""

PDF_OCR_CUT_OFFS_BEFORE_RESET = 2
"""
Cut-off OCR replies in a row (Ollama stopped them for repeating themselves) after which the OCR
model is reloaded (qgen.ocr.reset_ocr_client) and the page read once more. A photo's looping
description is cut off now and then (1 of 11 sample photos); but in one evaluation run every
reply was cut off after about 7 s, 56 pages in a row, title slides included that Typhoon OCR
reads fine on a freshly loaded model. A reload costs a few seconds.
"""

PDF_OCR_DUPLICATE_SCORE = 85
"""
In "auto" mode an OCR line (no longer than the text layer) is left out when it matches part of the
page's text layer at least this well (rapidfuzz partial_ratio, 0-100, compared without spaces):
the model reads the slide title that the text layer already has, often with a letter or two
wrong. On the 27 text pages of evaluation/eval_extract.py's sample, 194 of the 201 lines Typhoon OCR
read score 85 or more against their page's text layer (82 of 85 Thai, 112 of 116 English); the
other 7 score 60 to 79 (misread lines, text inside pictures). 80 would catch no more, 90 four
fewer.
"""

SLIDE_MIN_ASPECT = 1.2
"""
Width / height of a page in landscape, the first sign of a slide: 16:9 is 1.78, 4:3 is 1.33,
A4 landscape (Microsoft Print to PDF, iOS) 1.41, US Letter landscape (PowerPoint for Mac) 1.29.
Portrait documents are 0.71 to 0.77.
"""

SLIDE_MAX_MEDIAN_CHARS = 700
"""
A landscape PDF whose median page holds at most this many visible characters is read as slides
even without a presentation program in its metadata. The 22 evaluation decks have medians of 63
to 459 visible characters per page (190 to 459 on the English-only decks, 63 to 219 on those with Thai);
a landscape page of running text holds several times that.
"""

SLIDE_PRODUCERS = re.compile(r"powerpoint|keynote|impress|google slides|beamer|canva|prezi",
                             re.IGNORECASE)
"""
Presentation programs, matched against the PDF's /Creator and /Producer: a landscape PDF they made
is a slide deck whatever its pages hold.
"""

SLIDE_REPEAT_PAGE_SHARE = 0.5
"""
Share of a deck's slides on which a line must appear, anywhere on the slide, to be dropped as a
footer or header (course name, chapter title, lecturer). Lines are compared in lower case with
spaces and punctuation removed, and apart from a number that follows the slide number, so
"Chapter 2 Cell Structure 6" and "Chapter 2 Cell Structure 7" are one line. Slide decks put
footers anywhere in the text order: in one iOS-exported evaluation deck, 49 of the 83 footers are
not the last line of their page and 15 come out in the middle. At 0.5 the footers of every
evaluation deck go; in another, a footer copied from a different chapter stays on the 39% of
slides that have it.
"""

SLIDE_REPEAT_MIN_PAGES = 4
"""Fewest slides a deck needs before a repeated line is dropped: in a 3-slide deck a line on 2 slides
is more likely content than a footer."""

SLIDE_TITLE_MAX_CHARS = 90
"""
Longest first line (visible characters) that becomes the slide's title in its "## Slide N: <title>"
heading. A longer first line is body text that starts at the top, and the heading is then
"## Slide N" alone.
"""

PDF_BULLETS = frozenset(
    "•▪●○◦■□◆◇►▶➢➤✓✔"
    "❖⚫‣⁃◘∙"
) | frozenset(chr(code) for code in range(0xF020, 0xF100))
"""
Characters that start a bulleted line in a PDF: bullets, squares, triangles, arrows and check
marks, plus the Private Use Area codes that Symbol and Wingdings bullets come out as
(U+F020-U+F0FF; e.g. U+F0A7 square, U+F0D8 arrowhead, U+F0FC check). At the start of a line they
become "- ", with or without a space after them ("•Identifier" is how PowerPoint for Mac and iOS
write every bullet). Dashes are not on the list: "-1" and "–" start ordinary lines too.
"""

PDF_EDGE_LINES = 2
"""How many lines at the top and at the bottom of each PDF page can be a header or a footer."""

PDF_REPEAT_PAGE_SHARE = 0.5
"""
Share of a PDF's pages on which a top or bottom line must appear to be dropped as a running header
or footer. Lines are compared in lower case with every number replaced, so "Page 3 of 10" and
"Page 4 of 10" are the same line. At 0.5, headers that alternate between odd and even pages
(book title / chapter title) are still caught.
"""

PDF_REPEAT_MIN_PAGES = 2
"""
Fewest pages a PDF needs before any line is dropped as a header or footer. At 2, a line must be at
the top or bottom of both pages; at 3, the browser's date/title header and URL/page-number footer
stayed in all 12 two-page PDFs of our 80 test PDFs.
"""

PDF_SHORT_LINE_RATIO = 0.75
"""
A PDF line shorter than this share of the document's full line width ends its paragraph; a longer
line was wrapped by the page edge and is joined to the next one. The full width is the 90th
percentile of line lengths in the document, in visible characters. Raise it if paragraphs run
together; lower it if paragraphs break at every line. On our 80 Chrome-printed test PDFs, 0.6 /
0.75 / 0.85 / 0.9 found 70-82% / 82-88% / 89-94% / 93-96% of paragraph breaks, and 95-98% /
95-98% / 94-97% / 78-89% of the breaks they made were real. A missed break only joins two
paragraphs; a wrong one cuts a sentence, so we keep 0.75.
"""

PDF_THAI_LINE_JOINER = ""
"""
What goes between two Thai PDF lines that are joined into one paragraph. Thai has no spaces
between words, and a PDF wraps Thai lines between words, so the lines join with nothing. A line
that ends with a space in the PDF keeps that space. On our 60 Thai test PDFs, joining with a space
instead added about 1,100 spaces that are not in the lesson.
"""

PDF_GLYPH_CANDIDATES = (
    "\u0e48", "\u0e49", "\u0e4a", "\u0e4b", "\u0e4c",  # tone marks, THANTHAKHAT
    "\u0e31", "\u0e34", "\u0e35", "\u0e36", "\u0e37", "\u0e47", "\u0e4d",  # upper vowels, NIKHAHIT
    "\u0e38", "\u0e39", "\u0e3a",  # lower vowels, PHINTHU
    "\u0e48\u0e4d", "\u0e49\u0e4d", "\u0e4a\u0e4d", "\u0e4b\u0e4d",  # tone mark + NIKHAHIT
    "\u0e0d", "\u0e10",  # YO YING and THO THAN, drawn without their lower tail
    "",
)
"""
What a PDF glyph with no Unicode mapping can stand for, most common first (ties in the vote go to
the earlier one). In Thai PDFs printed by Chrome, these glyphs are the shifted forms of tone marks
and upper vowels, and some fonts draw a tone mark and the circle of SARA AM (NIKHAHIT) as one glyph;
"" means the glyph adds no character.
"""

PDF_GLYPH_SAMPLES = 60
"""
Most places per unmapped glyph that are scored to decide which character it draws, spread evenly
over the document. Each place costs one newmm segmentation per candidate: more places make the
choice steadier and the PDF slower.
"""

PDF_GLYPH_MAX_VOTE = 5.0
"""
Cap on the weight of one place's vote for an unmapped glyph's character. A vote weighs the winning
candidate's lead in log probability over the runner-up (natural log; 5.0 means 150 times as
likely). 0 makes every vote weigh 1.
"""

PDF_GLYPH_CONTEXT_CHARS = 20
"""Thai characters on each side of an unmapped glyph that are scored with each candidate."""

DOCX_HEADING_LEVELS: dict[str, int] = {
    "title": 1,
    "heading 1": 1,
    "heading 2": 2,
    "heading 3": 3,
    "heading 4": 4,
    "heading 5": 5,
    "heading 6": 6,
}
"""
Word paragraph style names (lower case) that become Markdown headings, with their level. A style
based on one of these counts too, and so does any style or paragraph with a Word outline level
1 to 6, which is how custom and translated heading styles are marked.
"""

DOCX_SKIPPED_STYLE_PREFIXES = ("toc", "table of figures")
"""Word paragraph styles (lower-case name prefixes) whose paragraphs are dropped: tables of
contents repeat the headings with page numbers."""

HTML_DROP_TAGS = frozenset(
    {
        "script", "style", "noscript", "template", "nav", "header", "footer", "aside", "svg",
        "canvas", "iframe", "object", "embed", "audio", "video", "select", "button", "textarea",
    }
)
"""
HTML elements dropped with everything inside them: code, menus, page banners, sidebars, media and
form controls. A <header> inside <article> or <main> stays, because it holds the article's title.
"""

HTML_DROP_ROLES = frozenset({"navigation", "banner", "contentinfo", "complementary", "search"})
"""ARIA roles dropped like HTML_DROP_TAGS, for sites that build menus out of <div>s."""

HTML_LAYOUT_CELL_CHARS = 400
"""
A table with a cell longer than this many characters, or with a heading or another table inside,
is a page-layout table (common on older Thai school sites): its cells are read as ordinary blocks
instead of being flattened into " | " rows.
"""

HTML_MAX_LINK_DENSITY = 0.75
"""
A list, table or <div> whose text is at least this share link text (with two links or more, and
no heading inside) is a menu, a language list or a box of related links, and is dropped. Body
paragraphs with many links stay: Wikipedia's run at about 0.1 to 0.3. Checked from the innermost
element out, so a menu is dropped before the section around it is measured.
"""

TEXT_FALLBACK_ENCODING = "cp874"
"""
Encoding tried for .txt and .md files (and HTML without a declared charset) that are not valid
UTF-8. cp874 is Thai Windows, a superset of TIS-620, the usual non-Unicode Thai encoding.
"""

_FULL_WIDTH_PERCENTILE = 0.9
# Placeholders for unmapped PDF glyphs: Supplementary Private Use Area-A and -B, never in lessons.
_PLACEHOLDER_FIRST = 0xF0000
_PLACEHOLDER_LAST = 0x10FFFC
_PLACEHOLDER = re.compile("[\U000f0000-\U0010fffc]")
# The placeholder for a SARA AA glyph that its font maps to SARA AM (_fix_swapped_sara_aa).
_SWAPPED_SARA_AA = "\U0010fffd"
_CMAP_BFCHAR = re.compile(rb"beginbfchar.*?endbfchar", re.DOTALL)
_CMAP_BFRANGE = re.compile(rb"beginbfrange(.*?)endbfrange", re.DOTALL)
# One "<source code> <Unicode value>" entry; matched one after another, so the pairing holds.
_CMAP_ENTRY = re.compile(rb"<([0-9A-Fa-f]*)>(\s*)<([0-9A-Fa-f]*)>")
# One bfrange entry: <first> <last> followed by <first value> or by [<value> <value> ...].
_CMAP_RANGE = re.compile(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(<[0-9A-Fa-f]*>|\[[^\]]*\])")
_CMAP_END = re.compile(rb"endcmap")
# A Thai consonant, the spaces PowerPoint's zero-width NIKHAHIT glyph becomes, (a tone mark), then
# SARA AA: the two halves of SARA AM. No Thai word starts with SARA AA.
_SPLIT_SARA_AM = re.compile("([ก-ฮ])[  ]+([่-๋]?)า")
# A consonant with its tone mark (standard, or a private-use glyph of an old Thai font), spaces,
# then SARA AA: the tone glyph of a tall consonant drawn with a gap ("ป่ า" for "ป่า").
_GAPPED_SARA_AA = re.compile(
    "([ก-ฮ][่-๋---])[  ]+า")
# MAI HAN-AKAT or MAITAIKHU (standard or private-use), a tone mark or THANTHAKHAT, spaces, then a
# consonant: these vowels never end a syllable, so the spaces are a gap pypdf left ("เป็ น").
_GAPPED_CLOSED_VOWEL = re.compile(
    "([ั็][่-์--]?)[  ]+"
    "(?=[ก-ฮ])")
_THAI_CONSONANT = re.compile("[ก-ฮ]")
_SARA_E = "เ"
_SLIDE_KEY_DROP = re.compile(r"[\W_]+")
_FALSE_HEADING = re.compile(r"^(\s*#{1,6})[ \t]+(?=\S)")
_HEADING_LINE = re.compile(r"^#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", re.MULTILINE)
_DIGIT_RUN = re.compile(r"\d+")
_PDF_LIST_ITEM = re.compile(
    r"(?:[-\u2022\u25cf\u25cb\u25aa\u25a0\u25c6\u25e6*\u2013]"  # bullets and dashes
    r"|\(?\d{1,3}[.)]"  # 1.  2)  (3)
    r"|\(?[a-zA-Z\u0e01-\u0e2e][.)])\s"  # a)  and Thai-letter items
)
_THAI_LETTER = re.compile("[\u0e01-\u0e4f]")
_LATIN_LETTER = re.compile("[A-Za-z]")
_HTML_SPACE = re.compile(r"\s+")
_MARKDOWN_NOT_PARAGRAPH = re.compile(r"#|>|[-*+]\s|\d+[.)]\s|\|")
_HTML_HEADINGS = {f"h{level}": level for level in range(1, 7)}
_HTML_LINK_CONTAINERS = ("ul", "ol", "dl", "table", "div", "section")
_HTML_BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "body", "caption", "center", "dd", "details",
        "dialog", "div", "dl", "dt", "fieldset", "figcaption", "figure", "form", "hgroup", "hr",
        "html", "legend", "li", "main", "menu", "ol", "p", "pre", "section", "summary", "table",
        "tbody", "td", "tfoot", "th", "thead", "tr", "ul", *_HTML_HEADINGS,
    }
)
_HTML_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.IGNORECASE)
_THAI_CHARSETS = {"tis-620", "tis620", "iso-8859-11", "iso8859-11", "windows-874", "x-windows-874"}
_BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)
_DOCX_SKIPPED_ELEMENTS = frozenset(
    # Paragraph and run properties hold tab-stop definitions (w:tab) that are not text; deleted
    # and moved-away revisions are not in the document any more; text boxes float outside the flow.
    {qn("w:pPr"), qn("w:rPr"), qn("w:del"), qn("w:moveFrom"), qn("w:txbxContent")}
)


class UnsupportedFileError(ValueError):
    """Raised for a file type we don't read, and for a file that holds no text at all."""


class NoTextLayerError(UnsupportedFileError):
    """
    Raised for a PDF without a text layer that OCR was not asked to read (ocr="never") or could
    not read.

    @param message what went wrong
    @param ocr_pages 1-based numbers of the pages that "auto" OCR would read
    """

    def __init__(self, message: str, ocr_pages: list[int]):
        super().__init__(message)
        self.ocr_pages = ocr_pages


ProgressCallback = Callable[[int, int, str], None]
"""on_progress(done, total, message): OCR pages read so far, OCR pages to read, what happens."""


@dataclass
class PageInfo:
    """
    How one PDF page was read.

    @param number the 1-based page number
    @param method "text" (its text layer), "ocr" (text the OCR model read from the rendered page,
           with the text layer's own lines in "auto" mode) or "empty" (no text)
    @param chars visible characters of the page's text in the lesson (whitespace not counted)
    @param text_chars visible characters of its text layer, after the Thai repairs and the
           header/footer removal
    @param image_share the share of the page its largest picture covers, 0 to 1
    @param needs_ocr whether "auto" mode reads it with OCR (PDF_OCR_MAX_TEXT_CHARS,
           PDF_OCR_MIN_IMAGE_SHARE), whatever mode actually ran
    @param ocr_seconds how long its OCR call took, or None if it got none
    @param ocr_chars visible characters the OCR model returned (after cleaning), or None
    @param model the OCR model that read it, or None
    @param error why its OCR failed or was skipped, or None
    @param cut_off whether Ollama cut the OCR reply off for repeating itself (no text kept)
    """

    number: int
    method: str
    chars: int
    text_chars: int
    image_share: float = 0.0
    needs_ocr: bool = False
    ocr_seconds: float | None = None
    ocr_chars: int | None = None
    model: str | None = None
    error: str | None = None
    cut_off: bool = False

    def to_dict(self) -> dict[str, Any]:
        """
        @return the page as JSON-ready values, image_share and ocr_seconds rounded
        """
        data = asdict(self)
        data["image_share"] = round(self.image_share, 3)
        if self.ocr_seconds is not None:
            data["ocr_seconds"] = round(self.ocr_seconds, 2)
        return data


@dataclass
class ExtractedDocument:
    """
    One file's text, ready to be chunked.

    @param title the first Markdown heading, else the HTML <title>, else the file name stem; for a
                 slide deck, its first slide's title line
    @param text the normalized text (qgen.text.normalize), with Markdown headings where the
                format has them ("## Slide N: <title>" for each slide of a deck)
    @param lang "th" or "en", from qgen.text.detect_language
    @param source the file name, without its directory
    @param pages the number of pages for a PDF, else None
    @param warnings what a reader should check, e.g. "page 3 has no text layer (scanned?)"
    @param pages_without_text 1-based numbers of the PDF pages that ended with no text (under
           PDF_MIN_PAGE_CHARS), OCR included
    @param page_info how each PDF page was read, one PageInfo per page; empty for other formats
    @param slides whether the PDF was read as a slide deck
    @param repairs Thai repairs in a PDF's text layer: "glyphs" (unmapped glyphs restored),
           "sara_am" (split SARA AM put back), "sara_aa" (SARA AA mapped to SARA AM); only the
           kinds that occurred
    @param ocr_mode the OCR_MODES value the PDF was read with, or None for other formats
    """

    title: str
    text: str
    lang: str
    source: str
    pages: int | None
    warnings: list[str] = field(default_factory=list)
    pages_without_text: list[int] = field(default_factory=list)
    page_info: list[PageInfo] = field(default_factory=list)
    slides: bool = False
    repairs: dict[str, int] = field(default_factory=dict)
    ocr_mode: str | None = None

    @property
    def text_page_share(self) -> float | None:
        """
        @return the share of PDF pages that have text, OCR included (the extraction metric), or
                None for formats without pages
        """
        if not self.pages:
            return None
        return 1 - len(self.pages_without_text) / self.pages

    @property
    def ocr_pages(self) -> list[int]:
        """
        @return the 1-based numbers of the pages whose text came from OCR
        """
        return [page.number for page in self.page_info if page.method == "ocr"]

    @property
    def ocr_seconds(self) -> float:
        """
        @return the seconds spent in OCR calls, failed ones included
        """
        return sum(page.ocr_seconds or 0.0 for page in self.page_info)

    @property
    def ocr_model(self) -> str | None:
        """
        @return the OCR model that read at least one page, or None
        """
        return next((page.model for page in self.page_info if page.model), None)

    def summary(self) -> dict[str, Any]:
        """
        @return what extraction measured, JSON-ready (the CLI's "extract" stage and the library's
                record of a lesson's source): pages, text / OCR / empty page counts, OCR
                candidates, OCR seconds and model, slides, Thai repairs, warnings and every page
        """
        methods = Counter(page.method for page in self.page_info)
        return {
            "chars": len(self.text), "pages": self.pages, "slides": self.slides,
            "ocr": self.ocr_mode, "text_pages": methods["text"], "ocr_pages": methods["ocr"],
            "empty_pages": methods["empty"],
            "ocr_candidates": [page.number for page in self.page_info if page.needs_ocr],
            "ocr_cut_off": sum(1 for page in self.page_info if page.cut_off),
            "ocr_seconds": round(self.ocr_seconds, 2), "ocr_model": self.ocr_model,
            "repairs": dict(self.repairs), "warnings": list(self.warnings),
            "page_info": [page.to_dict() for page in self.page_info],
        }


def extract_file(path: str | Path, *, ocr: str = "auto", ocr_client: OcrClient | None = None,
                 ocr_model: str | None = None,
                 on_progress: ProgressCallback | None = None) -> ExtractedDocument:
    """
    Reads a lesson file and extracts its text.

    @param path the file to read; its extension picks the parser
    @param ocr how PDF pages get OCR: one of OCR_MODES
    @param ocr_client the OCR client for PDF pages, or None to make a qgen.ocr.OllamaOcr when a
           page needs one (closed again before returning)
    @param ocr_model the model that client uses, or None for qgen.ocr.DEFAULT_OCR_MODEL (ignored
           when ocr_client is given)
    @param on_progress called as OCR pages are read, or None
    @return the extracted document
    @throws UnsupportedFileError if the extension is not in SUPPORTED_EXTENSIONS, the file can't
            be parsed, or it holds no text (NoTextLayerError: a PDF without a text layer that OCR
            did not read)
    @throws ValueError if ocr is not one of OCR_MODES
    @throws OSError if the file can't be read
    """
    path = Path(path)
    _require_supported(path.name)
    return extract_bytes(path.read_bytes(), path.name, ocr=ocr, ocr_client=ocr_client,
                         ocr_model=ocr_model, on_progress=on_progress)


def extract_bytes(data: bytes, filename: str, *, ocr: str = "auto",
                  ocr_client: OcrClient | None = None, ocr_model: str | None = None,
                  on_progress: ProgressCallback | None = None) -> ExtractedDocument:
    """
    Extracts the text of an uploaded lesson file.

    @param data the file's bytes
    @param filename the file's name; only its extension and stem are used, and a directory part
           (with / or \\) is ignored
    @param ocr how PDF pages get OCR: one of OCR_MODES ("auto" by default)
    @param ocr_client the OCR client for PDF pages, or None to make a qgen.ocr.OllamaOcr when a
           page needs one (closed again before returning)
    @param ocr_model the model that client uses, or None for qgen.ocr.DEFAULT_OCR_MODEL (ignored
           when ocr_client is given)
    @param on_progress called as OCR pages are read, or None
    @return the extracted document
    @throws UnsupportedFileError if the extension is not in SUPPORTED_EXTENSIONS, the file can't
            be parsed (damaged, password-protected), or it holds no text (NoTextLayerError: a PDF
            without a text layer that OCR did not read)
    @throws ValueError if ocr is not one of OCR_MODES
    """
    if ocr not in OCR_MODES:
        raise ValueError(f"ocr must be one of {', '.join(OCR_MODES)}, got {ocr!r}")
    source = PureWindowsPath(filename).name
    extension = _require_supported(source)
    warnings: list[str] = []
    page_title: str | None = None
    pdf: _PdfResult | None = None

    if extension == ".pdf":
        reader = _OcrReader(ocr_client, ocr_model)
        try:
            pdf = _extract_pdf(data, source, warnings, ocr, reader, on_progress)
        finally:
            reader.close()
        raw = pdf.text
    elif extension == ".docx":
        raw = _extract_docx(data, source)
    elif extension in (".html", ".htm"):
        raw, page_title = _extract_html(data, source, warnings)
    else:
        raw = _decode_text(data, source, warnings)
        if extension == ".md":
            raw = _markdown_structure(raw)

    text = normalize(raw)
    if not any(ch.isalnum() for ch in text):
        raise UnsupportedFileError(f"{source} contains no text")
    title = _title(text, page_title, source)
    if pdf is not None and pdf.slides:
        # A deck's first line is usually a course name or code, a chapter number or the subject's
        # general name (18 of 22 decks in the evaluation corpus); the file name usually names the
        # lesson.
        title = normalize(" ".join(re.split(r"[_+]+", PurePath(source).stem))) or source
    return ExtractedDocument(
        title=title,
        text=text,
        lang=detect_language(text),
        source=source,
        pages=None if pdf is None else len(pdf.page_info),
        warnings=warnings,
        pages_without_text=[] if pdf is None else pdf.pages_without_text,
        page_info=[] if pdf is None else pdf.page_info,
        slides=pdf is not None and pdf.slides,
        repairs={} if pdf is None else pdf.repairs,
        ocr_mode=None if pdf is None else ocr,
    )


def _require_supported(source: str) -> str:
    """
    @param source a file name
    @return its extension in lower case
    @throws UnsupportedFileError if the extension is not in SUPPORTED_EXTENSIONS
    """
    extension = PurePath(source).suffix.lower()
    if extension in SUPPORTED_EXTENSIONS:
        return extension
    hint = "; save it as .docx first" if extension in (".doc", ".rtf", ".odt") else ""
    raise UnsupportedFileError(
        f"{source}: unsupported file type {extension or '(none)'!r}{hint}; "
        f"supported: {' '.join(SUPPORTED_EXTENSIONS)}"
    )


def _title(text: str, page_title: str | None, source: str) -> str:
    """
    @param text the normalized document text
    @param page_title the HTML <title>, if any
    @param source the file name
    @return the first heading's text, else the page title, else the file name stem
    """
    for heading in _HEADING_LINE.finditer(text):
        title = heading.group(1).strip()
        if title:
            return title
    if page_title and normalize(page_title):
        return normalize(page_title)
    return normalize(PurePath(source).stem) or source


# ---------------------------------------------------------------- PDF


@dataclass
class _PdfResult:
    """
    What _extract_pdf found.

    @param text the document's text, before normalize()
    @param page_info how each page was read
    @param pages_without_text 1-based pages that ended under PDF_MIN_PAGE_CHARS
    @param slides whether it was read as a slide deck
    @param repairs the Thai repairs, by kind
    """

    text: str
    page_info: list[PageInfo]
    pages_without_text: list[int]
    slides: bool
    repairs: dict[str, int]


class _OcrReader:
    """
    The OCR client of one extraction: the caller's, or an OllamaOcr made on first use and closed
    by close().

    @param client the caller's client, or None
    @param model the model for a client made here, or None for the default
    """

    def __init__(self, client: OcrClient | None, model: str | None):
        self._client = client
        self._model = model
        self._owned = client is None

    def get(self) -> OcrClient:
        """
        @return the OCR client, made now if it is ours and not made yet
        """
        if self._client is None:
            self._client = OllamaOcr(self._model)
        return self._client

    def close(self) -> None:
        """Closes the client if this reader made it."""
        if self._owned and self._client is not None:
            self._client.close()


def _extract_pdf(data: bytes, source: str, warnings: list[str], ocr: str, ocr_reader: _OcrReader,
                 on_progress: ProgressCallback | None) -> _PdfResult:
    """
    Extracts a PDF's text page by page: text layer with Thai repairs, OCR where the page calls for
    it, header/footer removal, then slides under headings or pages as paragraphs.

    @param data the PDF bytes
    @param source the file name, for messages
    @param warnings receives warnings: pages without text, dropped header/footer lines, Thai
           repairs, OCR failures
    @param ocr one of OCR_MODES
    @param ocr_reader gives the OCR client when a page needs one
    @param on_progress called as OCR pages are read, or None
    @return the text and what was measured
    @throws UnsupportedFileError if the PDF can't be read, is password-protected, or has no text
            (NoTextLayerError when OCR did not read the pages that need it)
    """
    page_texts, repairs, metadata = pdf_text_layer(data, source, warnings)
    layers = [_tidy_lines(text) for text in page_texts]
    document = _PdfPages(data, len(layers), warnings)
    try:
        slides = _is_slide_deck(metadata, document.sizes, layers)
        layers, removed_keys, dropped = _drop_repeated_lines(layers, slides, set())
        page_info = [
            PageInfo(number=number, method="text", chars=0, text_chars=_page_chars(lines),
                     image_share=document.image_shares[number - 1])
            for number, lines in enumerate(layers, start=1)
        ]
        for page in page_info:
            page.needs_ocr = (page.text_chars < PDF_OCR_MAX_TEXT_CHARS
                              and page.image_share >= PDF_OCR_MIN_IMAGE_SHARE)
        final = _read_with_ocr(layers, page_info, ocr, ocr_reader, document, on_progress,
                               warnings)
    finally:
        document.close()
    if any(page.method == "ocr" for page in page_info):
        final, _, dropped_after = _drop_repeated_lines(final, slides, removed_keys)
        dropped += dropped_after
    if dropped:
        warnings.append(f"dropped {dropped} header/footer lines that repeat across "
                        f"{'slides' if slides else 'pages'}")

    for page, lines in zip(page_info, final, strict=True):
        page.chars = _page_chars(lines)
        if not page.chars:  # nothing left, or only a footer that OCR read too
            page.method = "empty"
    pages_without_text = [page.number for page in page_info if page.chars < PDF_MIN_PAGE_CHARS]
    if not any(char.isalnum() for lines in final for line in lines for char in line):
        raise _no_text_error(source, page_info, ocr)
    _warn_pages_without_text(page_info, pages_without_text, ocr, warnings)

    full_width = _full_line_width(final)
    if slides:
        text = _format_slides(final, full_width)
    else:
        text = "\n\n".join(
            joined for joined in (_join_wrapped_lines(lines, full_width) for lines in final)
            if joined
        )
    return _PdfResult(text=text, page_info=page_info, pages_without_text=pages_without_text,
                      slides=slides, repairs=dict(repairs))


def pdf_text_layer(data: bytes, source: str = "the PDF", warnings: list[str] | None = None
                   ) -> tuple[list[str], dict[str, int], str]:
    """
    Reads each page's text layer with pypdf and the Thai repairs, before any header/footer
    removal or OCR (what OCR is compared against in evaluation/eval_extract.py).

    @param data the PDF bytes
    @param source the file name, for messages
    @param warnings receives warnings about the repairs, or None
    @return (each page's text, the Thai repairs by kind: "glyphs", "sara_am", "aa_space",
            "mark_space", "sara_aa"; the PDF's /Creator and /Producer)
    @throws UnsupportedFileError if the PDF can't be read or is password-protected
    """
    warnings = [] if warnings is None else warnings
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnsupportedFileError(f"{source} is password-protected")
        try:
            _mark_unmapped_glyphs(reader)
        except Exception as error:  # an odd font must not cost us the text, only the repair
            warnings.append(f"could not check the PDF's fonts for unmapped glyphs ({error})")
        try:
            _fix_swapped_sara_aa(reader)
        except Exception as error:
            warnings.append(f"could not check the PDF's fonts for a swapped SARA AA ({error})")
        page_texts = [page.extract_text() or "" for page in reader.pages]
        metadata = _pdf_metadata(reader)
    except UnsupportedFileError:
        raise
    except Exception as error:  # pypdf raises many unrelated types on damaged files
        raise UnsupportedFileError(f"{source}: cannot read the PDF ({error})") from error

    repairs: Counter[str] = Counter()
    swapped = sum(text.count(_SWAPPED_SARA_AA) for text in page_texts)
    page_texts = [text.replace(_SWAPPED_SARA_AA, "า") for text in page_texts]
    page_texts, restored = _restore_unmapped_glyphs(page_texts)
    if restored:
        guesses = ", ".join(
            f"{_char_label(char)} x{count}" for char, count in restored.most_common()
        )
        warnings.append(
            f"restored {restored.total()} Thai glyphs that the PDF's fonts map to no character, "
            f"guessed from Thai word frequencies: {guesses}"
        )
        repairs["glyphs"] = restored.total()
    for index, text in enumerate(page_texts):
        page_texts[index], counts = repair_thai_splits(text)
        repairs.update(counts)
    if repairs["sara_am"]:
        warnings.append(f"put back {repairs['sara_am']} Thai SARA AM that the PDF splits into a "
                        "space and SARA AA (\"น ามา\" for \"นำมา\")")
    if swapped:
        repairs["sara_aa"] = swapped
        warnings.append(f"put back {swapped} Thai SARA AA that the PDF's font maps to SARA AM")
    return page_texts, dict(repairs), metadata


def repair_thai_splits(text: str) -> tuple[str, dict[str, int]]:
    """
    Puts back the Thai SARA AM that PowerPoint's PDF export splits in two, and closes the gaps
    pypdf leaves inside Thai syllables.

    PowerPoint draws SARA AM (U+0E33) as a NIKHAHIT glyph plus a SARA AA glyph and maps the
    zero-width NIKHAHIT glyph to a space; the NIKHAHIT comes before a tone mark. So "นำมา" comes out
    "น ามา" and "น้ำ" "น ้า". No Thai word begins with SARA AA (U+0E32), so a Thai consonant,
    spaces, an optional tone mark and SARA AA is this split: it becomes the consonant, the tone
    mark and SARA AM ("sara_am"). Two other gaps hold a real SARA AA, and only the spaces go
    ("aa_space"): after SARA E one or two consonants back the vowel is เ-า ("เพร าะ", "เข ้า"), and
    a tone mark before the spaces is a tall consonant's tone glyph drawn with a gap ("ป่ า",
    "กระเป๋ า"). Spaces after MAI HAN-AKAT or MAITAIKHU (with its tone mark) before a consonant go
    too ("mark_space"): those vowels never end a syllable ("เป็ น" for "เป็น").

    @param text a PDF page's text as pypdf returns it
    @return (the repaired text, how many repairs of each kind: "sara_am", "aa_space",
            "mark_space"; kinds that did not occur are left out)
    """
    counts = {"sara_am": 0, "aa_space": 0, "mark_space": 0}

    def split_am(match: re.Match[str]) -> str:
        consonant, tone = match.group(1), match.group(2)
        before = match.start() - 1
        if before >= 0 and _THAI_CONSONANT.match(text[before]):
            before -= 1
        if before >= 0 and text[before] == _SARA_E:
            counts["aa_space"] += 1
            return consonant + tone + "า"
        counts["sara_am"] += 1
        return consonant + tone + "ำ"

    def gapped_aa(match: re.Match[str]) -> str:
        counts["aa_space"] += 1
        return match.group(1) + "า"

    def gapped_vowel(match: re.Match[str]) -> str:
        counts["mark_space"] += 1
        return match.group(1)

    text = _SPLIT_SARA_AM.sub(split_am, text)
    text = _GAPPED_SARA_AA.sub(gapped_aa, text)
    text = _GAPPED_CLOSED_VOWEL.sub(gapped_vowel, text)
    return text, {kind: count for kind, count in counts.items() if count}


def _tidy_lines(text: str) -> list[str]:
    """
    @param text a page's text (text layer or OCR)
    @return its non-blank lines with bullets written as "- " (_tidy_bullet); a line that was only
            a bullet is left out. A line that would read as a Markdown heading ("# inference
            path", a code comment on a slide) loses the space after its "#" marks: a PDF's only
            headings are the slide headings, and a stray one would cut a chunk inside a slide.
    """
    lines = (_tidy_bullet(line) for line in text.split("\n"))
    return [_FALSE_HEADING.sub(r"\1", line) for line in lines if line.strip()]


def _tidy_bullet(line: str) -> str:
    """
    @param line one line of a PDF page
    @return the line with a leading bullet (PDF_BULLETS, glued to its text or not) written as
            "- "; other lines unchanged, so a space at the end still tells _join_wrapped_lines
            how the PDF wrapped it
    """
    stripped = line.lstrip()
    if stripped and stripped[0] in PDF_BULLETS:
        rest = stripped[1:].lstrip()
        while rest and rest[0] in PDF_BULLETS:  # "• • text", or a bullet drawn twice
            rest = rest[1:].lstrip()
        return f"- {rest}" if rest.strip() else ""
    return line


def _page_chars(lines: list[str]) -> int:
    """
    @param lines one page's lines
    @return their visible characters, whitespace not counted
    """
    return visible_length("".join("".join(lines).split()))


def _pdf_metadata(reader: pypdf.PdfReader) -> str:
    """
    @param reader an open PDF
    @return its /Creator and /Producer joined, or "" (a damaged info dictionary gives "")
    """
    try:
        info = reader.metadata or {}
        return " ".join(str(info.get(key) or "") for key in ("/Creator", "/Producer"))
    except Exception:  # an unreadable info dictionary only costs the slide hint
        return ""


class _PdfPages:
    """
    The PDF opened with pypdfium2: page sizes, each page's largest picture, and page rendering for
    OCR. If pypdfium2 can't open the file, sizes come from nothing (no slides) and no page has a
    picture, with a warning.

    @param data the PDF bytes
    @param n_pages the page count pypdf found
    @param warnings receives a warning if pypdfium2 can't open the file
    """

    def __init__(self, data: bytes, n_pages: int, warnings: list[str]):
        import pypdfium2 as pdfium  # imported here: only PDFs need it

        self.sizes: list[tuple[float, float]] = []
        self.image_shares: list[float] = [0.0] * n_pages
        try:
            self._document = pdfium.PdfDocument(data)
            for index in range(min(n_pages, len(self._document))):
                page = self._document[index]
                width, height = page.get_size()
                self.sizes.append((width, height))
                self.image_shares[index] = _largest_image_share(page, width, height)
                page.close()
        except Exception as error:  # pdfium refuses a file pypdf reads: no OCR, no slides
            self._document = None
            self.sizes = []
            warnings.append(f"could not open the PDF to render its pages ({error}); "
                            "pictures are not read")

    def render_png(self, number: int, dpi: float = PDF_OCR_DPI) -> bytes:
        """
        @param number a 1-based page number
        @param dpi the resolution
        @return the page as PNG bytes
        @throws RuntimeError if the document could not be opened
        """
        if self._document is None:
            raise RuntimeError("the PDF could not be opened for rendering")
        page = self._document[number - 1]
        try:
            image = page.render(scale=dpi / 72).to_pil()
        finally:
            page.close()
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def close(self) -> None:
        """Closes the pypdfium2 document."""
        if self._document is not None:
            self._document.close()
            self._document = None


def _largest_image_share(page, width: float, height: float) -> float:
    """
    @param page a pypdfium2 page
    @param width its width in points
    @param height its height in points
    @return the share of the page covered by its largest picture (image objects, also inside form
            XObjects), 0 to 1
    """
    import pypdfium2.raw as pdfium_c

    area = width * height
    if area <= 0:
        return 0.0
    best = 0.0
    for obj in page.get_objects(max_depth=4):
        if obj.type != pdfium_c.FPDF_PAGEOBJ_IMAGE:
            continue
        left, bottom, right, top = obj.get_bounds()
        covered = max(0.0, min(right, width) - max(left, 0.0)) * max(
            0.0, min(top, height) - max(bottom, 0.0))
        best = max(best, covered / area)
    return min(best, 1.0)


def _is_slide_deck(metadata: str, sizes: list[tuple[float, float]],
                   pages: list[list[str]]) -> bool:
    """
    @param metadata the PDF's /Creator and /Producer
    @param sizes each page's (width, height) in points, or [] if unknown
    @param pages each page's text-layer lines
    @return whether it reads as slides: most pages landscape (SLIDE_MIN_ASPECT) and either made by
            a presentation program (SLIDE_PRODUCERS) or with short pages (median at most
            SLIDE_MAX_MEDIAN_CHARS visible characters)
    """
    if not sizes:
        return False
    landscape = sum(1 for width, height in sizes if height > 0 and width / height >= SLIDE_MIN_ASPECT)
    if landscape * 2 <= len(sizes):
        return False
    if SLIDE_PRODUCERS.search(metadata):
        return True
    return statistics.median(_page_chars(lines) for lines in pages) <= SLIDE_MAX_MEDIAN_CHARS


def _read_with_ocr(layers: list[list[str]], page_info: list[PageInfo], ocr: str,
                   ocr_reader: _OcrReader, document: _PdfPages,
                   on_progress: ProgressCallback | None, warnings: list[str]) -> list[list[str]]:
    """
    Reads the pages that the OCR mode picks with the OCR model and merges what it finds.

    @param layers each page's text-layer lines (after header/footer removal)
    @param page_info each page's record; method, ocr_seconds, ocr_chars, model and error are set
           here
    @param ocr one of OCR_MODES
    @param ocr_reader gives the OCR client
    @param document renders the pages
    @param on_progress called before the first OCR page and after each one, or None
    @param warnings receives a warning if OCR failed or was skipped
    @return each page's lines: the text layer, or in "auto" its lines plus the OCR lines it lacks,
            or in "always" the OCR lines (the text layer when OCR found nothing)
    """
    if ocr == "never":
        return layers
    chosen = [page for page in page_info if ocr == "always" or page.needs_ocr]
    if not chosen:
        return layers
    final = [list(lines) for lines in layers]
    failures, cut_offs, skipped_error = 0, 0, None
    failed: list[int] = []
    if on_progress is not None:
        on_progress(0, len(chosen), f"OCR on {len(chosen)} of {len(page_info)} pages")
    for done, page in enumerate(chosen, start=1):
        if skipped_error is not None:
            page.error = f"skipped: {skipped_error}"
            failed.append(page.number)
            continue
        started = time.perf_counter()
        try:
            client = ocr_reader.get()
            image = document.render_png(page.number)
            result = client.read(image)
            seconds = result.seconds
            cut_offs = cut_offs + 1 if result.aborted else 0
            if cut_offs >= PDF_OCR_CUT_OFFS_BEFORE_RESET:
                reset_ocr_client(client)  # a stuck model cuts off every reply: start it afresh
                result = client.read(image)
                seconds += result.seconds
                cut_offs = 1 if result.aborted else 0
        except Exception as error:  # LLMError, timeouts, a page pdfium can't render
            page.ocr_seconds = time.perf_counter() - started
            page.error = f"{type(error).__name__}: {error}"
            failed.append(page.number)
            failures += 1
            if failures >= PDF_OCR_MAX_FAILURES:
                skipped_error = page.error
        else:
            failures = 0
            page.ocr_seconds = seconds
            page.model = result.model
            page.cut_off = result.aborted
            ocr_lines = _tidy_lines(result.text)
            page.ocr_chars = _page_chars(ocr_lines)
            if ocr == "always":
                merged = ocr_lines or layers[page.number - 1]
            else:
                merged = _merge_ocr_lines(layers[page.number - 1], ocr_lines)
            # "auto": the page is an OCR page only when OCR added a line the text layer lacks.
            if page.ocr_chars and (ocr == "always" or merged != layers[page.number - 1]):
                page.method = "ocr"
            final[page.number - 1] = merged
        if on_progress is not None:
            on_progress(done, len(chosen), f"OCR page {page.number} ({done} of {len(chosen)})")
    if failed:
        error = next(page.error for page in page_info if page.number == failed[0])
        warnings.append(f"OCR failed on {_page_list(failed)} ({error}); they keep their text "
                        "layer")
    cut = [page.number for page in chosen if page.cut_off]
    if cut:
        warning = (f"Ollama cut off the OCR reply on {_page_list(cut)} for repeating itself; "
                   "those pages keep only their text layer")
        read = [page for page in chosen if page.ocr_seconds is not None and not page.error]
        if len(cut) == len(read) >= 3:
            warning += ("; every reply was cut off: if these pages show text, restart Ollama and "
                        "read the file again")
        warnings.append(warning)
    return final


def _merge_ocr_lines(text_lines: list[str], ocr_lines: list[str]) -> list[str]:
    """
    @param text_lines a page's text-layer lines
    @param ocr_lines the lines the OCR model read from the same page
    @return the text-layer lines, then the OCR lines that don't match part of the text layer
            (PDF_OCR_DUPLICATE_SCORE): the text layer is exact, OCR adds what is in pictures. An
            OCR line longer than the whole text layer always stays: it holds something new even
            when it starts with the slide's title.
    """
    layer = "".join("".join(text_lines).split()).casefold()
    merged = list(text_lines)
    for line in ocr_lines:
        squashed = "".join(line.split()).casefold()
        if layer and len(squashed) <= len(layer) and (
                squashed in layer
                or fuzz.partial_ratio(squashed, layer) >= PDF_OCR_DUPLICATE_SCORE):
            continue
        merged.append(line)
    return merged


def _drop_repeated_lines(pages: list[list[str]], slides: bool, known: set[str]
                         ) -> tuple[list[list[str]], set[str], int]:
    """
    Drops headers, footers and page numbers: in a document the top or bottom lines that repeat on
    enough pages (_drop_running_lines), in a slide deck any line that repeats on enough slides and
    bare page numbers.

    @param pages each page's lines
    @param slides whether the PDF is a slide deck
    @param known keys (of _slide_line_key or _running_line_key) found by an earlier pass, dropped
           wherever they are allowed to be
    @return (the pages without those lines, every key dropped, how many lines were dropped)
    """
    if not slides:
        return _drop_running_lines(pages, known)
    repeated = set(known)
    if len(pages) >= SLIDE_REPEAT_MIN_PAGES:
        repeated |= _repeated_slide_keys(pages)
    kept_pages = []
    dropped = 0
    for number, lines in enumerate(pages, start=1):
        # A line without a letter or digit ("-", "->" from a diagram) says nothing on a slide.
        kept = [line for line in lines
                if not _is_repeated_slide_line(line, repeated) and line.strip() != str(number)
                and any(char.isalnum() for char in line)]
        dropped += len(lines) - len(kept)
        kept_pages.append(kept)
    return kept_pages, repeated, dropped


def _repeated_slide_keys(pages: list[list[str]]) -> set[str]:
    """
    Finds a deck's footers and headers: lines on at least SLIDE_REPEAT_PAGE_SHARE of the slides.

    A line counts as the same line on every slide where it is the same apart from spaces,
    punctuation and case ("Course Title · Lecturer"), or the same apart from numbers when one
    of its numbers follows the slide number ("Chapter 2 Sample Topic 6" on slide 6,
    "... 7" on slide 7, with or without the number). Lines that differ in numbers that do not
    follow the slide numbers ("Exercise 1" on slide 9) stay.

    @param pages each slide's lines
    @return the keys of the repeated lines: _slide_line_key keys, and "~" + the key without
            numbers for lines that carry the page number
    """
    needed = max(2, math.ceil(SLIDE_REPEAT_PAGE_SHARE * len(pages)))
    exact: Counter[str] = Counter()
    numbered: dict[str, list[tuple[int, list[int]]]] = {}
    for number, lines in enumerate(pages, start=1):
        keys = {_slide_line_key(line) for line in lines}
        exact.update(keys)
        bare_keys: dict[str, list[int]] = {}
        for key in keys:
            bare = _DIGIT_RUN.sub("", key)
            if bare:
                bare_keys.setdefault(bare, []).extend(int(n) for n in _DIGIT_RUN.findall(key))
        for bare, numbers in bare_keys.items():
            numbered.setdefault(bare, []).append((number, numbers))
    repeated = {key for key, count in exact.items() if count >= needed and _DIGIT_RUN.sub("", key)}
    for bare, places in numbered.items():
        if len(places) < needed:
            continue
        offsets = Counter(n - number for number, numbers in places for n in set(numbers))
        with_number = sum(1 for _, numbers in places if numbers)
        # The page number may be left out on some slides ("Chapter 2 ..." alone).
        if with_number and offsets and offsets.most_common(1)[0][1] >= 0.8 * with_number:
            repeated.add("~" + bare)
    return repeated


def _is_repeated_slide_line(line: str, repeated: set[str]) -> bool:
    """
    @param line one line of a slide
    @param repeated keys from _repeated_slide_keys
    @return whether the line is one of the deck's repeated lines
    """
    key = _slide_line_key(line)
    return key in repeated or ("~" + _DIGIT_RUN.sub("", key)) in repeated


def _slide_line_key(line: str) -> str:
    """
    @param line one line of a slide
    @return the line in lower case without spaces or punctuation (numbers kept)
    """
    return _SLIDE_KEY_DROP.sub("", line.casefold())


def _no_text_error(source: str, page_info: list[PageInfo], ocr: str) -> UnsupportedFileError:
    """
    @param source the file name
    @param page_info every page's record (all without text)
    @param ocr the OCR mode that ran
    @return the error for a PDF that ended with no text, saying what OCR did or could do
    """
    candidates = [page.number for page in page_info if page.needs_ocr]
    n = len(page_info)
    if ocr == "never":
        hint = (f"; {len(candidates)} of them are pictures: read them with OCR (--ocr auto)"
                if candidates else "")
        return NoTextLayerError(f"{source} has no text layer on any of its {n} pages{hint}",
                                candidates)
    errors = [page.error for page in page_info if page.error]
    if errors:
        return NoTextLayerError(f"{source} has no text layer on any of its {n} pages and OCR "
                                f"failed ({errors[0]})", candidates)
    if not any(page.ocr_seconds is not None for page in page_info):
        return NoTextLayerError(f"{source} has no text layer on any of its {n} pages and no "
                                "pictures to read with OCR", candidates)
    read = [page for page in page_info if page.ocr_seconds is not None]
    if all(page.cut_off for page in read):
        return UnsupportedFileError(
            f"{source}: Ollama cut off every OCR reply ({len(read)} pages) for repeating itself; "
            "restart Ollama and upload the file again")
    return UnsupportedFileError(f"{source}: OCR found no text on any of its {n} pages")


def _warn_pages_without_text(page_info: list[PageInfo], pages_without_text: list[int], ocr: str,
                             warnings: list[str]) -> None:
    """
    @param page_info every page's record
    @param pages_without_text the pages under PDF_MIN_PAGE_CHARS
    @param ocr the OCR mode that ran
    @param warnings receives a warning for pages without text: those OCR read and found nothing
            on (photos), and those it did not read (it could not, or it was not asked to). A
            short page whose text OCR read (a title over a picture) gets no warning.
    """
    by_number = {page.number: page for page in page_info}
    read = [n for n in pages_without_text
            if by_number[n].ocr_seconds is not None and not by_number[n].error]
    photos = [n for n in read if not by_number[n].ocr_chars and not by_number[n].cut_off]
    unread = [n for n in pages_without_text if n not in read]
    if photos:
        warnings.append(f"OCR found no text on {_page_list(photos)} (photos?)")
    if unread:
        warning = _scanned_pages_warning(unread)
        could_read = [n for n in unread if by_number[n].needs_ocr]
        if ocr == "never" and could_read:
            warning += f"; {_page_list(could_read)} could be read with OCR (--ocr auto)"
        warnings.append(warning)


def _page_list(numbers: list[int]) -> str:
    """
    @param numbers ascending 1-based page numbers
    @return "page 3" or "pages 2-4, 9, 11-12"
    """
    if len(numbers) == 1:
        return f"page {numbers[0]}"
    ranges: list[list[int]] = []
    for number in numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return "pages " + ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


def _format_slides(pages: list[list[str]], full_width: float) -> str:
    """
    Writes each slide with text as a "## Slide N: <title>" heading and its paragraphs.

    The title is the slide's first line when it is short (SLIDE_TITLE_MAX_CHARS), not a list
    item and not the slide's only line; it is taken out of the body. Slides without text get no
    heading.

    @param pages each slide's final lines
    @param full_width the length of a full line, from _full_line_width()
    @return the deck's text
    """
    blocks: list[str] = []
    for number, lines in enumerate(pages, start=1):
        if not lines:
            continue
        first = " ".join(lines[0].split())
        title = None
        # A slide whose only line is its title keeps that line as text: in our end-to-end run
        # the generator quoted such a heading, "## Slide 4: ..." and all, as its evidence.
        if (len(lines) > 1 and not first.startswith("- ")
                and visible_length(first) <= SLIDE_TITLE_MAX_CHARS
                and any(char.isalnum() for char in first)):
            title, lines = first, lines[1:]
        heading = f"## Slide {number}: {title}" if title else f"## Slide {number}"
        body = _join_slide_lines(lines, full_width) if lines else ""
        blocks.append(f"{heading}\n\n{body}" if body else heading)
    return "\n\n".join(blocks)


def _join_slide_lines(lines: list[str], full_width: float) -> str:
    """
    Joins a slide's lines into paragraphs.

    On a slide a line is usually a paragraph of its own (a bullet, a label, a list item without a
    bullet), so a line joins the one before only when that one does not end in . ! ? : ; or ),
    the line itself starts neither a list item nor a capitalized Latin word, and either the line
    before ran to the right margin (PDF_SHORT_LINE_RATIO of the deck's full line width: a wrapped
    bullet, or Thai text the slide wrapped) or the line starts with a lower-case Latin letter (a
    bullet wrapped inside a narrow text box: "- First bullet wraps onto" / "the next line").

    @param lines the slide's lines after its title
    @param full_width the length of a full line, from _full_line_width()
    @return the slide's paragraphs, one per line
    """
    paragraphs: list[str] = []
    current = ""
    current_long = current_ends_with_space = False
    for raw in lines:
        line = raw.strip()
        if (current and (current_long or "a" <= line[0] <= "z")
                and current[-1] not in ".!?:;)"
                and not _PDF_LIST_ITEM.match(line) and not ("A" <= line[0] <= "Z")):
            current += _line_joiner(current, line, current_ends_with_space) + line
        else:
            if current:
                paragraphs.append(current)
            current = line
        current_long = visible_length(line) >= PDF_SHORT_LINE_RATIO * full_width
        current_ends_with_space = raw[-1:].isspace()
    if current:
        paragraphs.append(current)
    return "\n".join(paragraphs)


def _mark_unmapped_glyphs(reader: pypdf.PdfReader) -> None:
    """
    Gives every glyph that a font's /ToUnicode map sends to U+0000 its own placeholder character.

    Chrome, Edge and Google Docs write Thai PDFs this way: a tone mark or vowel drawn in a shifted
    position (above another vowel, or with SARA AM) is a separate glyph with no Unicode value, so
    pypdf would return NUL for it and the mark would be lost. With a placeholder per glyph,
    _restore_unmapped_glyphs() can work out which character each glyph draws. The fonts are
    changed in memory only.

    @param reader an open PDF
    """
    next_placeholder = _PLACEHOLDER_FIRST
    seen: set[int] = set()
    for font in _pdf_fonts(reader):
        if id(font) in seen or "/ToUnicode" not in font:
            continue
        seen.add(id(font))
        to_unicode = font["/ToUnicode"].get_object()
        if not isinstance(to_unicode, StreamObject):
            continue
        cmap = to_unicode.get_data()

        def placeholder(entry: re.Match[bytes]) -> bytes:
            nonlocal next_placeholder
            if entry.group(3).strip(b"0") or not entry.group(3):
                return entry.group(0)
            target = chr(next_placeholder).encode("utf-16-be").hex().upper().encode()
            next_placeholder = min(next_placeholder + 1, _PLACEHOLDER_LAST)
            return b"<" + entry.group(1) + b">" + entry.group(2) + b"<" + target + b">"

        patched = _CMAP_BFCHAR.sub(
            lambda section: _CMAP_ENTRY.sub(placeholder, section.group(0)), cmap
        )
        if patched != cmap:
            stream = DecodedStreamObject()
            stream.set_data(patched)
            font[NameObject("/ToUnicode")] = stream


def _fix_swapped_sara_aa(reader: pypdf.PdfReader) -> None:
    """
    Maps a font's SARA AA glyph back to SARA AA where PowerPoint mapped it to SARA AM.

    PowerPoint writes one /ToUnicode entry per glyph. SARA AM is drawn as a zero-width NIKHAHIT
    glyph (mapped to a space) plus the SARA AA glyph, and when a font's first use of the SARA AA
    glyph was inside a SARA AM, that glyph is mapped to SARA AM for good: every SARA AA in the
    font then reads as SARA AM ("กำร" for "การ"), on whole slides of two of the seven Thai
    evaluation decks. The sign is a font with a zero-width glyph mapped to a space, a glyph mapped to SARA AM
    and none mapped to SARA AA; its SARA AM glyphs then get the _SWAPPED_SARA_AA placeholder,
    which _extract_pdf turns into SARA AA and counts. (A real SARA AM in such a font reads as
    "space + SARA AA" and repair_thai_splits puts it back.) A font with both a SARA AA and a SARA AM
    glyph is left alone. The fonts are changed in memory only.

    @param reader an open PDF
    """
    target = _SWAPPED_SARA_AA.encode("utf-16-be").hex().upper().encode()
    seen: set[int] = set()
    for font in _pdf_fonts(reader):
        if id(font) in seen or "/ToUnicode" not in font:
            continue
        seen.add(id(font))
        to_unicode = font["/ToUnicode"].get_object()
        if not isinstance(to_unicode, StreamObject):
            continue
        cmap = to_unicode.get_data()
        texts: dict[int, tuple[bytes, str]] = {}
        for source_hex, code, text in _cmap_entries(cmap):
            texts[code] = (source_hex, text)
        sara_am = [source for source, text in texts.values() if text == "ำ"]
        if not sara_am or any(text == "า" for _, text in texts.values()):
            continue
        width_of = _code_widths(font)
        if not any(text == " " and width_of(code) == 0 for code, (_, text) in texts.items()):
            continue
        patch = (b"\n%d beginbfchar\n" % len(sara_am)
                 + b"".join(b"<" + source + b"> <" + target + b">\n" for source in sara_am)
                 + b"endbfchar\n")
        ends = list(_CMAP_END.finditer(cmap))
        at = ends[-1].start() if ends else len(cmap)
        stream = DecodedStreamObject()
        stream.set_data(cmap[:at] + patch + cmap[at:])
        font[NameObject("/ToUnicode")] = stream


def _cmap_entries(cmap: bytes) -> list[tuple[bytes, int, str]]:
    """
    @param cmap a /ToUnicode CMap stream
    @return its mappings in file order as (source code in hex, code, text), from bfchar entries
            and expanded bfrange entries (ranges over 65,536 codes are skipped)
    """
    entries: list[tuple[bytes, int, str]] = []
    for section in _CMAP_BFCHAR.finditer(cmap):
        for source_hex, _, target in _CMAP_ENTRY.findall(section.group(0)):
            if source_hex:
                entries.append((source_hex.upper(), int(source_hex, 16), _utf16_text(target)))
    for section in _CMAP_BFRANGE.finditer(cmap):
        for first, last, value in _CMAP_RANGE.findall(section.group(1)):
            low, high = int(first, 16), int(last, 16)
            if high < low or high - low > 0xFFFF:
                continue
            digits = len(first)
            if value.startswith(b"<"):
                start = _utf16_text(value[1:-1])
                if not start:
                    continue
                for offset, code in enumerate(range(low, high + 1)):
                    text = start[:-1] + chr(min(ord(start[-1]) + offset, 0x10FFFF))
                    entries.append((b"%0*X" % (digits, code), code, text))
            else:
                values = re.findall(rb"<([0-9A-Fa-f]*)>", value)
                for code, target in zip(range(low, high + 1), values):
                    entries.append((b"%0*X" % (digits, code), code, _utf16_text(target)))
    return entries


def _utf16_text(hex_value: bytes) -> str:
    """
    @param hex_value a CMap destination in hex (UTF-16BE)
    @return its text, or "" if it is not valid UTF-16BE
    """
    try:
        return bytes.fromhex(hex_value.decode("ascii")).decode("utf-16-be")
    except (ValueError, UnicodeDecodeError):
        return ""


def _code_widths(font: DictionaryObject) -> Callable[[int], float | None]:
    """
    @param font a font dictionary
    @return a function from a character code to its advance width (thousandths of the font
            size), or None where it is unknown: from /W and /DW for a Type0 font with an Identity
            encoding (code = CID), from /FirstChar and /Widths for a simple font
    """
    if font.get("/Subtype") == "/Type0":
        if font.get("/Encoding") not in ("/Identity-H", "/Identity-V"):
            return lambda code: None
        descendants = font.get("/DescendantFonts")
        descendant = descendants.get_object()[0].get_object() if descendants else None
        if not isinstance(descendant, DictionaryObject):
            return lambda code: None
        default = float(descendant.get("/DW", 1000))
        listed: dict[int, float] = {}
        ranges: list[tuple[int, int, float]] = []
        widths = descendant.get("/W")
        items = [item.get_object() for item in (widths.get_object() if widths else [])]
        index = 0
        while index + 1 < len(items):
            first, following = int(items[index]), items[index + 1]
            if isinstance(following, list):
                for offset, width in enumerate(following):
                    listed[first + offset] = float(width.get_object())
                index += 2
            elif index + 2 < len(items):
                ranges.append((first, int(following), float(items[index + 2])))
                index += 3
            else:
                break

        def cid_width(code: int) -> float:
            if code in listed:
                return listed[code]
            return next((width for low, high, width in ranges if low <= code <= high), default)

        return cid_width
    first_char = int(font.get("/FirstChar", 0))
    simple = font.get("/Widths")
    simple = [float(width.get_object()) for width in simple.get_object()] if simple else []
    return lambda code: (simple[code - first_char]
                         if 0 <= code - first_char < len(simple) else None)


def _pdf_fonts(reader: pypdf.PdfReader):
    """
    @param reader an open PDF
    @return a generator of the font dictionaries used by its pages and their form XObjects
    """
    pending = [page.get("/Resources") for page in reader.pages]
    visited: set[int] = set()
    while pending:
        resources = pending.pop()
        resources = resources.get_object() if resources is not None else None
        if not isinstance(resources, DictionaryObject) or id(resources) in visited:
            continue
        visited.add(id(resources))
        fonts = resources.get("/Font")
        fonts = fonts.get_object() if fonts is not None else {}
        for font in fonts.values():
            font = font.get_object()
            if isinstance(font, DictionaryObject):
                yield font
        xobjects = resources.get("/XObject")
        xobjects = xobjects.get_object() if xobjects is not None else {}
        for xobject in xobjects.values():
            xobject = xobject.get_object()
            if isinstance(xobject, DictionaryObject) and xobject.get("/Subtype") == "/Form":
                pending.append(xobject.get("/Resources"))


def _restore_unmapped_glyphs(page_texts: list[str]) -> tuple[list[str], Counter[str]]:
    """
    Replaces each placeholder from _mark_unmapped_glyphs() with the character its glyph draws.

    One glyph always draws the same character, so each glyph is decided once, by a vote over up to
    PDF_GLYPH_SAMPLES of its places. At each place, every candidate in PDF_GLYPH_CANDIDATES is put
    into the Thai text around it and scored (newmm words, Thai National Corpus frequencies); the
    best candidate gets a vote weighted by its lead over the runner-up, capped at
    PDF_GLYPH_MAX_VOTE. The weight lets one telling place outweigh several that barely differ
    (น้ำ and นำ are both words, but ซำ is not); the cap stops one odd place, such as a word cut by
    a line break, from outweighing many.

    A mark is only restored where it follows Thai text: pypdf sometimes puts marks drawn at an
    offset on a line of their own, and there they would attach to the wrong letter. A glyph that
    never occurs inside Thai text is dropped, as pypdf would have dropped it.

    @param page_texts each page's text as pypdf returned it
    @return (the texts with placeholders replaced, how many glyphs were restored per character)
    """
    joined = "\f".join(text.replace("\f", "\n") for text in page_texts)
    positions: dict[str, list[int]] = {}
    for match in _PLACEHOLDER.finditer(joined):
        positions.setdefault(match.group(), []).append(match.start())
    if not positions:
        return page_texts, Counter()

    replacements = {}
    for glyph, places in positions.items():
        step = max(1, len(places) // PDF_GLYPH_SAMPLES)
        votes = dict.fromkeys(PDF_GLYPH_CANDIDATES, 0.0)
        for place in places[::step][:PDF_GLYPH_SAMPLES]:
            before, after = _thai_context(joined, place)
            if not before:
                continue
            scores = sorted(
                ((_thai_log_prob(before + candidate + after), -rank, candidate)
                 for rank, candidate in enumerate(PDF_GLYPH_CANDIDATES)),
                reverse=True,
            )
            lead = scores[0][0] - scores[1][0]
            votes[scores[0][2]] += min(lead, PDF_GLYPH_MAX_VOTE) if PDF_GLYPH_MAX_VOTE else 1.0
        # max() keeps the first of equal totals: the more common candidate, or "" with no votes.
        best = max(votes, key=votes.get)
        replacements[glyph] = best if votes[best] > 0 else ""

    restored: Counter[str] = Counter()

    def restore(match: re.Match[str]) -> str:
        replacement = replacements[match.group()]
        if replacement and _follows_thai(joined, match.start()):
            restored[replacement] += 1
            return replacement
        return ""

    return _PLACEHOLDER.sub(restore, joined).split("\f"), restored


def _follows_thai(text: str, place: int) -> bool:
    """
    @param text the text holding a placeholder
    @param place the placeholder's offset
    @return whether the nearest character before it that is not a placeholder is a Thai letter or
            vowel, which a restored mark can attach to
    """
    while place > 0 and _PLACEHOLDER.match(text[place - 1]):
        place -= 1
    return place > 0 and bool(_THAI_LETTER.match(text[place - 1]))


def _thai_context(text: str, place: int) -> tuple[str, str]:
    """
    @param text the text holding a placeholder
    @param place the placeholder's offset
    @return (the Thai text just before it, the Thai text just after it), each at most
            PDF_GLYPH_CONTEXT_CHARS long and stopped by anything that is not Thai; other
            placeholders are left out
    """
    start = place
    while start > 0 and place - start < PDF_GLYPH_CONTEXT_CHARS and _in_thai_run(text[start - 1]):
        start -= 1
    end = place + 1
    while end < len(text) and end - place <= PDF_GLYPH_CONTEXT_CHARS and _in_thai_run(text[end]):
        end += 1
    return (
        _PLACEHOLDER.sub("", text[start:place]),
        _PLACEHOLDER.sub("", text[place + 1 : end]),
    )


def _in_thai_run(char: str) -> bool:
    """
    @param char one character
    @return whether it is a Thai character or a placeholder
    """
    return "\u0e01" <= char <= "\u0e5b" or bool(_PLACEHOLDER.match(char))


def _thai_log_prob(text: str) -> float:
    """
    Scores a short Thai string with a unigram word model.

    @param text Thai text without spaces
    @return the sum over its newmm words of log P(word): from Thai National Corpus frequencies; a
            word in newmm's dictionary but not in the corpus counts as seen once (the corpus
            splits many compounds, such as บางครั้ง); any other string, such as a misspelling, is
            charged a seen-half-a-time probability per character
    """
    model = _thai_unigram_model()
    total = 0.0
    for word in word_tokenize(normalize(text), engine="newmm", keep_whitespace=False):
        if word in model.log_probs:
            total += model.log_probs[word]
        elif word in model.dictionary:
            total += model.dictionary_word_log_prob
        else:
            total += model.unknown_char_log_prob * len(word)
    return total


@dataclass(frozen=True)
class _ThaiUnigramModel:
    """Word log probabilities for scoring candidate spellings."""

    log_probs: dict[str, float]
    dictionary: frozenset[str]
    dictionary_word_log_prob: float
    unknown_char_log_prob: float


@functools.cache
def _thai_unigram_model() -> _ThaiUnigramModel:
    """
    @return the unigram model built from the Thai National Corpus word frequencies and newmm's
            word list, both shipped with pythainlp; loaded once (about 0.1 s)
    """
    frequencies = dict(tnc.word_freqs())
    total = sum(frequencies.values())
    return _ThaiUnigramModel(
        log_probs={word: math.log(count / total) for word, count in frequencies.items()},
        dictionary=thai_words(),
        dictionary_word_log_prob=math.log(1 / total),
        unknown_char_log_prob=math.log(0.5 / total),
    )


def _char_label(chars: str) -> str:
    """
    @param chars one or more characters
    @return their Unicode names without the "THAI CHARACTER " prefix, e.g. "MAI THO+NIKHAHIT"
    """
    return "+".join(
        unicodedata.name(char, repr(char)).removeprefix("THAI CHARACTER ") for char in chars
    )


def _drop_running_lines(pages: list[list[str]], known: set[str] = frozenset()
                        ) -> tuple[list[list[str]], set[str], int]:
    """
    Drops header and footer lines: top or bottom lines that repeat on enough pages.

    @param pages each page's non-blank lines
    @param known _running_line_key keys found by an earlier pass, dropped at the edges too
    @return (the pages without those lines, the keys dropped, how many lines were dropped)
    """
    if len(pages) < PDF_REPEAT_MIN_PAGES and not known:
        return pages, set(), 0
    repeated = set(known)
    if len(pages) >= PDF_REPEAT_MIN_PAGES:
        pages_per_key: Counter[str] = Counter()
        for lines in pages:
            pages_per_key.update({_running_line_key(lines[i])
                                  for i in _edge_indexes(len(lines))})
        needed = max(2, math.ceil(PDF_REPEAT_PAGE_SHARE * len(pages)))
        repeated |= {key for key, count in pages_per_key.items() if count >= needed}

    kept_pages = []
    dropped = 0
    for lines in pages:
        edges = _edge_indexes(len(lines))
        kept = [
            line
            for i, line in enumerate(lines)
            if i not in edges or _running_line_key(line) not in repeated
        ]
        dropped += len(lines) - len(kept)
        kept_pages.append(kept)
    return kept_pages, repeated, dropped


def _edge_indexes(n_lines: int) -> set[int]:
    """
    @param n_lines number of lines on a page
    @return indexes of the first and last PDF_EDGE_LINES lines
    """
    top = range(min(PDF_EDGE_LINES, n_lines))
    bottom = range(max(0, n_lines - PDF_EDGE_LINES), n_lines)
    return set(top) | set(bottom)


def _running_line_key(line: str) -> str:
    """
    @param line one PDF line
    @return the line in lower case with spaces collapsed and every number (Arabic or Thai digits)
            replaced by "#", so page numbers don't make a running header look unique
    """
    return _DIGIT_RUN.sub("#", " ".join(line.split()).casefold())


def _scanned_pages_warning(page_numbers: list[int]) -> str:
    """
    @param page_numbers ascending 1-based page numbers
    @return "page 3 has no text layer (scanned?)" or "pages 2-4, 9 have no text layer (scanned?)"
    """
    verb = "has" if len(page_numbers) == 1 else "have"
    return f"{_page_list(page_numbers)} {verb} no text layer (scanned?)"


def _full_line_width(pages: list[list[str]]) -> float:
    """
    @param pages each page's lines
    @return the length, in visible characters, of a line that runs to the right margin: the
            _FULL_WIDTH_PERCENTILE percentile of all line lengths
    """
    lengths = sorted(visible_length(line.strip()) for lines in pages for line in lines)
    if not lengths:
        return 0.0
    return float(lengths[int(_FULL_WIDTH_PERCENTILE * (len(lengths) - 1))])


def _join_wrapped_lines(lines: list[str], full_width: float) -> str:
    """
    Joins the lines of one PDF page back into paragraphs.

    A line ends its paragraph if it is short (under PDF_SHORT_LINE_RATIO of the full width) or the
    next line starts a list item; otherwise the page edge wrapped it and the next line continues it.

    @param lines the page's non-blank lines, as pypdf returned them
    @param full_width the length of a full line, from _full_line_width()
    @return the page's paragraphs, one per line
    """
    paragraphs: list[str] = []
    current = ""
    current_ends_with_space = False
    for raw in lines:
        line = raw.strip()
        if current and _PDF_LIST_ITEM.match(line):
            paragraphs.append(current)
            current = ""
        if current:
            current += _line_joiner(current, line, current_ends_with_space) + line
        else:
            current = line
        current_ends_with_space = raw[-1:].isspace()
        if visible_length(line) < PDF_SHORT_LINE_RATIO * full_width:
            paragraphs.append(current)
            current = ""
    if current:
        paragraphs.append(current)
    return "\n".join(paragraphs)


def _line_joiner(before: str, after: str, before_ends_with_space: bool) -> str:
    """
    @param before the paragraph so far
    @param after the wrapped line that continues it
    @param before_ends_with_space whether the previous PDF line ended with a space
    @return the text that goes between them: PDF_THAI_LINE_JOINER between Thai letters, nothing
            after a hyphen between Latin letters, else a space
    """
    if before_ends_with_space:
        return " "
    # Private-use glyphs from old Thai fonts are Thai marks too; normalize() maps them later.
    last = THAI_PUA_TO_STANDARD.get(before[-1], before[-1])
    if _THAI_LETTER.match(last) and _THAI_LETTER.match(after[0]):
        return PDF_THAI_LINE_JOINER
    if (
        before.endswith("-")
        and _LATIN_LETTER.match(before[-2:-1])
        and _LATIN_LETTER.match(after[0])
    ):
        return ""
    return " "


# ---------------------------------------------------------------- DOCX


@dataclass(frozen=True)
class _DocxStyle:
    """What a Word paragraph style means for extraction."""

    heading_level: int | None
    is_list: bool
    is_skipped: bool


def _extract_docx(data: bytes, source: str) -> str:
    """
    Extracts a Word document's body: paragraphs, headings, list items and tables, in order.

    Page headers and footers, footnotes, comments and text boxes are not part of the body.
    Tracked changes are read as if accepted.

    @param data the .docx bytes
    @param source the file name, for messages
    @return the text, with Markdown headings
    @throws UnsupportedFileError if the file is not a readable .docx
    """
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as error:  # BadZipFile, KeyError, PackageNotFoundError, XML errors
        raise UnsupportedFileError(f"{source}: cannot read the DOCX ({error})") from error
    styles = _docx_styles(document)
    blocks: list[tuple[str, str]] = []
    _docx_blocks(document.element.body, styles, blocks)
    return _join_blocks(blocks)


def _docx_styles(document) -> dict[str, _DocxStyle]:
    """
    @param document a python-docx Document
    @return each paragraph style id mapped to its heading level, list and skip flags, following
            the chain of base styles
    """
    by_id = {
        style.style_id: style
        for style in document.styles
        if style.type == WD_STYLE_TYPE.PARAGRAPH
    }
    result = {}
    for style_id, style in by_id.items():
        heading_level = None
        is_list = False
        chain = []
        current = style
        while current is not None and current not in chain:
            chain.append(current)
            current = current.base_style
        for member in chain:
            name = (member.name or "").lower()
            if heading_level is None:
                heading_level = DOCX_HEADING_LEVELS.get(name) or _docx_outline_level(member.element)
            is_list = is_list or _docx_numbered(member.element) or name.startswith(
                ("list bullet", "list number")
            )
        name = (style.name or "").lower()
        result[style_id] = _DocxStyle(
            heading_level=heading_level,
            is_list=is_list,
            is_skipped=name.startswith(DOCX_SKIPPED_STYLE_PREFIXES),
        )
    return result


def _docx_outline_level(element) -> int | None:
    """
    @param element a w:style or w:p element
    @return the Markdown heading level (1 to 6) of its own w:outlineLvl, or None
    """
    level = element.find(f"{qn('w:pPr')}/{qn('w:outlineLvl')}")
    if level is None:
        return None
    value = level.get(qn("w:val"), "")
    return int(value) + 1 if value.isdigit() and int(value) < 6 else None


def _docx_numbered(element) -> bool:
    """
    @param element a w:style or w:p element
    @return whether its own paragraph properties put it in a numbered or bulleted list
    """
    number_id = element.find(f"{qn('w:pPr')}/{qn('w:numPr')}/{qn('w:numId')}")
    return number_id is not None and number_id.get(qn("w:val")) != "0"


def _docx_blocks(container, styles: dict[str, _DocxStyle], blocks: list[tuple[str, str]]) -> None:
    """
    Appends the blocks of a body (or content control) in document order.

    @param container a w:body, w:sdtContent or w:customXml element
    @param styles from _docx_styles()
    @param blocks receives (kind, text) pairs; kind is "heading", "item" or "text"
    """
    for element in container.iterchildren():
        if element.tag == qn("w:p"):
            block = _docx_paragraph_block(element, styles)
            if block:
                blocks.append(block)
        elif element.tag == qn("w:tbl"):
            rows = _docx_table_rows(element)
            if rows:
                blocks.append(("text", "\n".join(rows)))
        elif element.tag == qn("w:sdt"):
            content = element.find(qn("w:sdtContent"))
            if content is not None:
                _docx_blocks(content, styles, blocks)
        elif element.tag == qn("w:customXml"):
            _docx_blocks(element, styles, blocks)


def _docx_paragraph_block(paragraph, styles: dict[str, _DocxStyle]) -> tuple[str, str] | None:
    """
    @param paragraph a w:p element
    @param styles from _docx_styles()
    @return ("heading", "## text"), ("item", "- text") or ("text", text); None for an empty
            paragraph or a table-of-contents entry
    """
    text = _docx_paragraph_text(paragraph).strip()
    if not text:
        return None
    style_ref = paragraph.find(f"{qn('w:pPr')}/{qn('w:pStyle')}")
    style_id = style_ref.get(qn("w:val")) if style_ref is not None else None
    style = styles.get(style_id) or _DocxStyle(None, False, False)
    if style.is_skipped:
        return None
    level = _docx_outline_level(paragraph) or style.heading_level
    if level:
        return "heading", "#" * level + " " + " ".join(text.split())
    if style.is_list or _docx_numbered(paragraph):
        return "item", "- " + text
    return "text", text


def _docx_paragraph_text(paragraph) -> str:
    """
    @param paragraph a w:p element
    @return its visible text: text runs, including hyperlinks, fields, inserted revisions and the
            characters of equations; tabs as tab characters and line breaks as newlines
    """
    parts: list[str] = []

    def walk(node) -> None:
        for child in node:
            tag = child.tag
            if tag in _DOCX_SKIPPED_ELEMENTS:
                continue
            if tag in (qn("w:t"), qn("m:t")):
                parts.append(child.text or "")
            elif tag == qn("w:tab"):
                parts.append("\t")
            elif tag in (qn("w:br"), qn("w:cr")):
                parts.append("\n")
            elif tag == qn("w:noBreakHyphen"):
                parts.append("-")
            else:
                walk(child)

    walk(paragraph)
    return "".join(parts)


def _docx_table_rows(table) -> list[str]:
    """
    @param table a w:tbl element
    @return one line per non-empty row, cells joined with " | "; a merged cell appears once
    """
    rows = []
    for row in table.iterchildren(qn("w:tr")):
        cells = [_docx_cell_text(cell) for cell in row.iterchildren(qn("w:tc"))]
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def _docx_cell_text(cell) -> str:
    """
    @param cell a w:tc element
    @return the text of every paragraph in the cell, nested tables included, on one line
    """
    texts = []
    for paragraph in cell.iter(qn("w:p")):
        if not any(ancestor.tag == qn("w:txbxContent") for ancestor in paragraph.iterancestors()):
            texts.append(" ".join(_docx_paragraph_text(paragraph).split()))
    return " ".join(text for text in texts if text)


# ---------------------------------------------------------------- HTML


def _extract_html(data: bytes, source: str, warnings: list[str]) -> tuple[str, str | None]:
    """
    Extracts the readable text of a web page.

    @param data the HTML bytes
    @param source the file name, for messages
    @param warnings receives a warning if the encoding had to be guessed
    @return (the text with Markdown headings, the <title> text or None)
    @throws UnsupportedFileError if the bytes are binary
    """
    soup = BeautifulSoup(_decode_html(data, source, warnings), "html.parser")
    title_tag = soup.find("title")
    page_title = _html_inline_text(title_tag) if title_tag else None
    _drop_html_boilerplate(soup)
    blocks: list[tuple[str, str]] = []
    _HtmlBlockWalker(blocks).walk(_html_content_root(soup))
    return _join_blocks(blocks), page_title or None


def _decode_html(data: bytes, source: str, warnings: list[str]) -> str:
    """
    @param data the HTML bytes
    @param source the file name, for messages
    @param warnings receives a warning if the bytes match neither the declared charset nor UTF-8
    @return the markup as text: by byte-order mark, then the <meta> charset, then like a text file
    @throws UnsupportedFileError if the bytes are binary
    """
    if not data.startswith(tuple(bom for bom, _ in _BYTE_ORDER_MARKS)):
        declared = EncodingDetector.find_declared_encoding(data, is_html=True)
        if declared:
            codec = TEXT_FALLBACK_ENCODING if declared.lower() in _THAI_CHARSETS else declared
            try:
                return data.decode(codec)
            except (LookupError, UnicodeDecodeError):
                pass
    return _decode_text(data, source, warnings)


def _drop_html_boilerplate(soup: BeautifulSoup) -> None:
    """
    Removes, in place, everything that isn't lesson content: HTML_DROP_TAGS, HTML_DROP_ROLES,
    hidden elements, comments, and blocks of links (HTML_MAX_LINK_DENSITY).

    @param soup the parsed page
    """
    for element in soup.find_all(True):
        if element.decomposed:
            continue
        dropped_tag = element.name in HTML_DROP_TAGS and not (
            element.name == "header" and element.find_parent(["article", "main"])
        )
        if dropped_tag or _html_hidden(element):
            element.decompose()
    for string in soup.find_all(string=lambda s: isinstance(s, PreformattedString)):
        string.extract()
    # Reversed document order visits children before their parents.
    for element in reversed(soup.find_all(_HTML_LINK_CONTAINERS)):
        if not element.decomposed and _html_mostly_links(element):
            element.decompose()


def _html_mostly_links(element: Tag) -> bool:
    """
    @param element an HTML list, table or block
    @return whether it holds two links or more, no heading, and at least HTML_MAX_LINK_DENSITY of
            its non-space text is link text
    """
    links = element.find_all("a")
    if len(links) < 2 or element.find(list(_HTML_HEADINGS)):
        return False
    text_length = len("".join(element.get_text().split()))
    link_length = sum(len("".join(link.get_text().split())) for link in links)
    return text_length > 0 and link_length >= HTML_MAX_LINK_DENSITY * text_length


def _html_hidden(element: Tag) -> bool:
    """
    @param element an HTML element
    @return whether a reader never sees it: hidden attribute, aria-hidden, display:none, or an
            ARIA role in HTML_DROP_ROLES
    """
    if element.attrs is None:
        return False
    return (
        element.has_attr("hidden")
        or element.get("aria-hidden") == "true"
        or str(element.get("role", "")).lower() in HTML_DROP_ROLES
        or bool(_HTML_HIDDEN_STYLE.search(str(element.get("style", ""))))
    )


def _html_content_root(soup: BeautifulSoup) -> Tag:
    """
    @param soup the page after boilerplate removal
    @return <main> (or role="main") if it has text, else the only <article> if it has text, else
            <body>, else the whole document
    """
    candidates = [soup.find("main"), soup.find(attrs={"role": "main"})]
    articles = soup.find_all("article")
    if len(articles) == 1:
        candidates.append(articles[0])
    for candidate in candidates:
        if candidate is not None and candidate.get_text(strip=True):
            return candidate
    return soup.body or soup


def _html_inline_text(element: Tag) -> str:
    """
    @param element an HTML element
    @return all its text on one line, with a space wherever a block or <br> separated parts
    """
    parts = []
    for node in element.descendants:
        if isinstance(node, NavigableString):
            if not isinstance(node, PreformattedString):
                parts.append(str(node))
        elif node.name == "br" or node.name in _HTML_BLOCK_TAGS:
            parts.append(" ")
    return " ".join("".join(parts).split())


class _HtmlBlockWalker:
    """
    Turns an HTML tree into text blocks: one per paragraph, heading, list item or table row.

    Inline text collects into the current block; a block element or <br> ends it.
    """

    def __init__(self, blocks: list[tuple[str, str]]):
        """
        @param blocks receives (kind, text) pairs; kind is "heading", "item" or "text"
        """
        self.blocks = blocks
        self.inline: list[str] = []
        self.item_pending = False

    def walk(self, element: Tag) -> None:
        """
        Visits an element's children in order.

        @param element the element to read
        """
        for child in element.children:
            if isinstance(child, NavigableString):
                if not isinstance(child, PreformattedString):
                    self.inline.append(_HTML_SPACE.sub(" ", str(child)))
            elif child.name in _HTML_HEADINGS:
                self.flush()
                text = _html_inline_text(child)
                if text:
                    self.blocks.append(("heading", "#" * _HTML_HEADINGS[child.name] + " " + text))
            elif child.name in ("head", "title"):
                continue
            elif child.name == "br":
                self.inline.append("\n")
            elif child.name == "pre":
                self.flush()
                lines = child.get_text().split("\n")
                self.blocks.extend(("text", line) for line in lines if line.strip())
            elif child.name == "table" and not _html_layout_table(child):
                self.flush()
                self.read_table(child)
            elif child.name == "li":
                self.flush()
                self.item_pending = True
                self.walk(child)
                self.flush()
                self.item_pending = False
            elif child.name in _HTML_BLOCK_TAGS:
                self.flush()
                self.walk(child)
                self.flush()
            else:
                self.walk(child)

    def flush(self) -> None:
        """Ends the current block, if it has any text, one block per <br>-separated line."""
        lines = [" ".join(line.split()) for line in "".join(self.inline).split("\n")]
        self.inline.clear()
        for line in filter(None, lines):
            if self.item_pending:
                self.blocks.append(("item", "- " + line))
                self.item_pending = False
            else:
                self.blocks.append(("text", line))

    def read_table(self, table: Tag) -> None:
        """
        Adds a data table: its caption, then one line per row with " | " between cells.

        @param table a <table> that is not a layout table
        """
        caption = table.find("caption")
        if caption is not None and _html_inline_text(caption):
            self.blocks.append(("text", _html_inline_text(caption)))
        rows = []
        for row in table.find_all("tr"):
            if row.find_parent("table") is not table:
                continue
            cells = [
                _html_inline_text(cell) for cell in row.find_all(["td", "th"], recursive=False)
            ]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            self.blocks.append(("text", "\n".join(rows)))


def _html_layout_table(table: Tag) -> bool:
    """
    @param table a <table> element
    @return whether it lays out a page rather than holding data: role="presentation", a heading or
            a table inside it, or a cell longer than HTML_LAYOUT_CELL_CHARS
    """
    if str(table.get("role", "")).lower() in ("presentation", "none"):
        return True
    if table.find(["table", *_HTML_HEADINGS]):
        return True
    return any(
        len(cell.get_text(strip=True)) > HTML_LAYOUT_CELL_CHARS
        for cell in table.find_all(["td", "th"])
    )


# ---------------------------------------------------------------- TXT and Markdown


def _decode_text(data: bytes, source: str, warnings: list[str]) -> str:
    """
    Decodes a plain-text file: byte-order mark (UTF-8 or UTF-16), then UTF-8, then
    TEXT_FALLBACK_ENCODING, then UTF-8 with undecodable bytes replaced.

    @param data the file's bytes
    @param source the file name, for messages
    @param warnings receives a warning when the text is not UTF-8
    @return the decoded text
    @throws UnsupportedFileError if the bytes contain NUL bytes without a UTF-16 byte-order mark,
            which means a binary file
    """
    for bom, codec in _BYTE_ORDER_MARKS:
        if data.startswith(bom):
            text = data.decode(codec, errors="replace")
            _warn_replacements(text, codec, warnings)
            return text
    if b"\x00" in data:
        raise UnsupportedFileError(f"{source} looks like a binary file, not text")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        text = data.decode(TEXT_FALLBACK_ENCODING)
        warnings.append(f"not UTF-8; decoded as {TEXT_FALLBACK_ENCODING} (Thai Windows/TIS-620)")
        return text
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
        _warn_replacements(text, f"UTF-8 or {TEXT_FALLBACK_ENCODING}", warnings)
        return text


def _warn_replacements(text: str, encoding: str, warnings: list[str]) -> None:
    """
    @param text decoded text
    @param encoding the encoding it was decoded with, for the message
    @param warnings receives a warning if the text has replacement characters
    """
    replaced = text.count("\ufffd")
    if replaced:
        warnings.append(f"{replaced} bytes are not valid {encoding} and were replaced with \ufffd")


def _markdown_structure(text: str) -> str:
    """
    Puts a Markdown file's headings in the "# Title" form the chunker reads: drops YAML front
    matter and turns underlined (setext) headings into "#" and "##" headings. Other Markdown stays.

    @param text the decoded Markdown
    @return the Markdown with only "#"-style headings
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[0].strip() == "---":
        for end in range(1, len(lines)):
            if lines[end].strip() in ("---", "..."):
                lines = lines[end + 1 :]
                break
    result: list[str] = []
    for line in lines:
        underline = line.strip()
        previous = result[-1].strip() if result else ""
        before_previous = result[-2].strip() if len(result) > 1 else ""
        is_underline = len(underline) >= 2 and set(underline) in ({"="}, {"-"})
        if (
            is_underline
            and previous
            and not before_previous
            and not _MARKDOWN_NOT_PARAGRAPH.match(previous)
        ):
            result[-1] = ("# " if underline[0] == "=" else "## ") + previous
        else:
            result.append(line)
    return "\n".join(result)


# ---------------------------------------------------------------- shared


def _join_blocks(blocks: list[tuple[str, str]]) -> str:
    """
    @param blocks (kind, text) pairs in document order
    @return the blocks one per line, with a blank line around each heading (the layout of our
            test lessons)
    """
    parts: list[str] = []
    previous_kind = None
    for kind, text in blocks:
        if parts:
            parts.append("\n\n" if "heading" in (kind, previous_kind) else "\n")
        parts.append(text)
        previous_kind = kind
    return "".join(parts)
