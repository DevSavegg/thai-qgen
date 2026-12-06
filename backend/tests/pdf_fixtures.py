"""
Small PDFs and a fake OCR client for the tests of PDF pages, slides and OCR (test_pdf_pages.py,
test_app.py, test_cli.py). Every PDF is built in memory: text pages by hand (Helvetica, or a
Type0 font with a /ToUnicode map and widths for Thai glyph tricks), image-only pages with pillow.
No network, no GPU.
"""

from __future__ import annotations

import io
import time
from collections.abc import Callable, Sequence

from PIL import Image, ImageDraw

from qgen.llm import LLMError
from qgen.ocr import OcrResult, clean_ocr_text

#: A 2 x 2 RGB image (12 bytes of samples), drawn stretched over a box on the page.
_IMAGE = (b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB "
          b"/BitsPerComponent 8 /Length 12 >>\nstream\n" + bytes([30, 120, 40] * 4)
          + b"\nendstream")


def _stream(data: bytes) -> bytes:
    """
    @param data stream content
    @return a PDF stream object body
    """
    return b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"


def _write(objects: list[bytes], info: bytes | None = None) -> bytes:
    """
    @param objects the object bodies, numbered from 1 (1 is the catalog)
    @param info an /Info dictionary body, or None
    @return the PDF bytes with a correct cross-reference table
    """
    if info is not None:
        objects = [*objects, info]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    trailer = b"<< /Size %d /Root 1 0 R" % (len(objects) + 1)
    if info is not None:
        trailer += b" /Info %d 0 R" % len(objects)
    out += b"trailer\n" + trailer + b" >>\nstartxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)


def text_pdf(pages: Sequence[Sequence[str]], *, size: tuple[int, int] = (612, 792),
             producer: str | None = None,
             images: dict[int, tuple[float, float, float, float]] | None = None,
             font_size: int = 18) -> bytes:
    """
    Writes a PDF of Helvetica text lines, with an optional picture on some pages.

    @param pages each page's lines, top to bottom
    @param size the page size in points (960 x 540 is a 16:9 slide)
    @param producer the /Producer in the document info, or None for none
    @param images 1-based page number -> picture box (x, y, width, height) in points
    @param font_size the text size in points
    @return the PDF bytes
    """
    images = images or {}
    width, height = size
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",  # the page tree, written below
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        _IMAGE,
    ]
    kids = []
    for number, lines in enumerate(pages, start=1):
        operators = []
        if number in images:
            x, y, w, h = images[number]
            operators.append(f"q {w} 0 0 {h} {x} {y} cm /Im1 Do Q")
        operators += ["BT", f"/F1 {font_size} Tf", f"{font_size + 6} TL",
                      f"36 {height - 48} Td"]
        for line in lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            operators.append(f"({escaped}) Tj T*")
        operators.append("ET")
        content = "\n".join(operators).encode("cp1252")
        page_number = len(objects) + 1
        kids.append(f"{page_number} 0 R")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Resources << /Font << /F1 3 0 R >> /XObject << /Im1 4 0 R >> >> "
            f"/Contents {page_number + 1} 0 R >>".encode())
        objects.append(_stream(content))
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    info = None if producer is None else f"<< /Producer ({producer}) >>".encode()
    return _write(objects, info)


def image_pdf(n_pages: int, size: tuple[int, int] = (960, 540)) -> bytes:
    """
    @param n_pages how many pages
    @param size each page's size in pixels (saved at 72 dpi, so also in points)
    @return an image-only PDF made by pillow: every page one picture with a few shapes, no text
            layer (a scan, or slides saved as pictures)
    """
    pictures = []
    for number in range(n_pages):
        picture = Image.new("RGB", size, (250, 250, 245))
        draw = ImageDraw.Draw(picture)
        draw.rectangle([40, 40 + number * 10, size[0] - 40, 120], fill=(20, 60, 160))
        draw.ellipse([100, 200, 400, 450], fill=(200, 80, 40))
        pictures.append(picture)
    buffer = io.BytesIO()
    pictures[0].save(buffer, "PDF", save_all=True, append_images=pictures[1:], resolution=72)
    return buffer.getvalue()


def thai_type0_pdf(pages: Sequence[Sequence[Sequence[str]]], texts: dict[str, str], *,
                   widths: dict[str, int] | None = None, size: tuple[int, int] = (612, 792),
                   ranges: bool = False) -> bytes:
    """
    Writes a PDF with one Type0 font whose glyphs are named by keys: each key gets its own CID,
    the /ToUnicode map gives it texts[key] (or the key itself), and /W gives it widths[key] (or
    500). This builds the glyph tricks of PowerPoint's Thai exports, such as a zero-width glyph
    mapped to a space.

    @param pages each page's lines, a line being a list of glyph keys
    @param texts key -> the text its /ToUnicode entry gives (default: the key)
    @param widths key -> advance width in thousandths of the font size (default 500)
    @param size the page size in points
    @param ranges write the map as one-code bfrange entries instead of bfchar entries
    @return the PDF bytes
    """
    widths = widths or {}
    keys = sorted({key for lines in pages for line in lines for key in line})
    cid = {key: 1 + i for i, key in enumerate(keys)}
    targets = {key: texts.get(key, key).encode("utf-16-be").hex().upper() for key in keys}
    if ranges:
        section = [f"{len(keys)} beginbfrange",
                   *(f"<{cid[key]:04X}> <{cid[key]:04X}> <{targets[key]}>" for key in keys),
                   "endbfrange"]
    else:
        section = [f"{len(keys)} beginbfchar",
                   *(f"<{cid[key]:04X}> <{targets[key]}>" for key in keys), "endbfchar"]
    cmap = "\n".join([
        "/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
        "/CMapName /Adobe-Identity-UCS def", "/CMapType 2 def",
        "1 begincodespacerange", "<0000> <FFFF>", "endcodespacerange",
        *section,
        "endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end",
    ]).encode()
    w_array = " ".join(f"{cid[key]} [{widths.get(key, 500)}]" for key in keys)
    width, height = size
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type0 /BaseFont /ThaiTest /Encoding /Identity-H "
        b"/DescendantFonts [4 0 R] /ToUnicode 6 0 R >>",
        f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ThaiTest /CIDSystemInfo "
        f"<< /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor 5 0 R "
        f"/DW 500 /W [{w_array}] /CIDToGIDMap /Identity >>".encode(),
        b"<< /Type /FontDescriptor /FontName /ThaiTest /Flags 4 /FontBBox [0 -200 1000 900] "
        b"/ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>",
        _stream(cmap),
    ]
    kids = []
    for lines in pages:
        operators = ["BT", "/F1 14 Tf", "20 TL", f"40 {height - 50} Td"]
        for line in lines:
            operators.append("<" + "".join(f"{cid[key]:04X}" for key in line) + "> Tj T*")
        operators.append("ET")
        page_number = len(objects) + 1
        kids.append(f"{page_number} 0 R")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_number + 1} 0 R >>"
                       .encode())
        objects.append(_stream("\n".join(operators).encode()))
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    return _write(objects)


CUT_OFF = "<<cut off>>"
"""A FakeOcr reply that comes back as a reply Ollama cut off for repeating itself."""


class FakeOcr:
    """
    An OCR client that answers from a list (or a function of the call number), records what it
    was shown and how often it was reset, and can fail.

    @param replies the raw replies, one per call in order; the last repeats; CUT_OFF gives a
           cut-off reply
    @param model the model name it reports
    @param fail an exception to raise on every call, or None
    @param reply_for call number (from 0) -> raw reply, used instead of replies
    """

    def __init__(self, replies: Sequence[str] = ("",), *, model: str = "fake-ocr",
                 fail: Exception | None = None,
                 reply_for: Callable[[int], str] | None = None):
        self.replies = list(replies)
        self.model = model
        self.fail = fail
        self.reply_for = reply_for
        self.images: list[bytes] = []
        self.resets = 0
        self.closed = False

    def read(self, image_png: bytes) -> OcrResult:
        """
        @param image_png the rendered page
        @return the next reply, cleaned like the real client's
        @throws Exception the configured failure
        """
        started = time.perf_counter()
        number = len(self.images)
        self.images.append(image_png)
        if self.fail is not None:
            raise self.fail
        raw = (self.reply_for(number) if self.reply_for is not None
               else self.replies[min(number, len(self.replies) - 1)])
        seconds = time.perf_counter() - started + 0.5
        if raw == CUT_OFF:
            return OcrResult(text="", raw="", model=self.model, seconds=seconds, aborted=True)
        return OcrResult(text=clean_ocr_text(raw), raw=raw, model=self.model, seconds=seconds)

    def reset(self) -> None:
        """Counts a reload of the model."""
        self.resets += 1

    def close(self) -> None:
        """Marks the client closed."""
        self.closed = True


def ocr_down() -> FakeOcr:
    """
    @return an OCR client whose server is down
    """
    return FakeOcr(fail=LLMError("can't reach http://127.0.0.1:11434 for OCR"))
