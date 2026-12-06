"""
A small .xlsx writer for the quiz platform exports (qgen_api.quizexports): sheets of plain text and
whole numbers, nothing else. An .xlsx file is a zip of XML parts (ECMA-376, SpreadsheetML); this
writes the parts Excel, Google Sheets and the platforms' importers need: the workbook, one
worksheet per sheet, a shared strings table (text cells point into it, the form every
spreadsheet program reads) and a one-style stylesheet. No formulas, formats or widths, so no
dependency on a spreadsheet library.

Text from lessons and models is untrusted: characters XML 1.0 can't hold are dropped, and a cell
is always written as a string or a number, never as a formula.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Sequence
from typing import Any
from xml.sax.saxutils import escape, quoteattr

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
"""The SpreadsheetML namespace."""

REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
"""The relationships namespace (r:id attributes)."""

MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
"""The media type of an .xlsx download."""

MAX_SHEET_NAME = 31
"""Longest sheet name Excel accepts."""

_XML_ILLEGAL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")
_SHEET_NAME_ILLEGAL = re.compile(r"[\[\]:*?/\\]")

_STYLES = (
    f'<styleSheet xmlns="{MAIN_NS}">'
    '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
    '<fills count="2"><fill><patternFill patternType="none"/></fill>'
    '<fill><patternFill patternType="gray125"/></fill></fills>'
    '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
    '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
    "</styleSheet>"
)
"""The one style every cell uses (Excel asks to repair a workbook without a stylesheet)."""


def column_name(index: int) -> str:
    """
    @param index a column position, from 0
    @return its letters: "A", ..., "Z", "AA", ...
    """
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(ord("A") + rest) + name
    return name


def _clean(text: str) -> str:
    """
    @param text a cell's text
    @return it without the control characters XML 1.0 can't hold
    """
    return _XML_ILLEGAL.sub("", text)


def workbook(sheets: Sequence[tuple[str, Sequence[Sequence[Any]]]]) -> bytes:
    """
    Writes a workbook.

    @param sheets (name, rows) per sheet, in order; each row is a list of cells: text, a whole
           number (bool counts as text), or None / "" for an empty cell
    @return the .xlsx file's bytes
    @throws ValueError if there is no sheet, or two sheets get the same name
    """
    if not sheets:
        raise ValueError("a workbook needs at least one sheet")
    strings: list[str] = []
    positions: dict[str, int] = {}
    names: list[str] = []
    parts: list[str] = []
    for name, rows in sheets:
        name = _SHEET_NAME_ILLEGAL.sub("-", _clean(name)).strip()[:MAX_SHEET_NAME] or "Sheet"
        if name in names:
            raise ValueError(f"two sheets are named {name!r}")
        names.append(name)
        lines = []
        for r, row in enumerate(rows, 1):
            cells = []
            for c, value in enumerate(row):
                ref = f"{column_name(c)}{r}"
                if value is None or value == "":
                    continue
                if isinstance(value, int) and not isinstance(value, bool):
                    cells.append(f'<c r="{ref}"><v>{value}</v></c>')
                    continue
                text = _clean(str(value))
                if text not in positions:
                    positions[text] = len(strings)
                    strings.append(text)
                cells.append(f'<c r="{ref}" t="s"><v>{positions[text]}</v></c>')
            lines.append(f'<row r="{r}">{"".join(cells)}</row>')
        parts.append(f'<worksheet xmlns="{MAIN_NS}"><sheetData>{"".join(lines)}</sheetData>'
                     "</worksheet>")
    shared = "".join(f'<si><t xml:space="preserve">{escape(text)}</t></si>' for text in strings)
    n = len(parts)
    files = {
        "[Content_Types].xml": (
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            + "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/'
                      'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                      for i in range(1, n + 1))
            + '<Override PartName="/xl/sharedStrings.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
            '<Override PartName="/xl/styles.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>'),
        "_rels/.rels": (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{REL_NS}/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>"),
        "xl/workbook.xml": (
            f'<workbook xmlns="{MAIN_NS}" xmlns:r="{REL_NS}"><sheets>'
            + "".join(f'<sheet name={quoteattr(name)} sheetId="{i}" r:id="rId{i}"/>'
                      for i, name in enumerate(names, 1))
            + "</sheets></workbook>"),
        "xl/_rels/workbook.xml.rels": (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="rId{i}" Type="{REL_NS}/worksheet" '
                      f'Target="worksheets/sheet{i}.xml"/>' for i in range(1, n + 1))
            + f'<Relationship Id="rId{n + 1}" Type="{REL_NS}/sharedStrings" '
              'Target="sharedStrings.xml"/>'
            + f'<Relationship Id="rId{n + 2}" Type="{REL_NS}/styles" Target="styles.xml"/>'
            "</Relationships>"),
        "xl/sharedStrings.xml": (f'<sst xmlns="{MAIN_NS}" count="{len(strings)}" '
                                 f'uniqueCount="{len(strings)}">{shared}</sst>'),
        "xl/styles.xml": _STYLES,
    }
    files |= {f"xl/worksheets/sheet{i}.xml": part for i, part in enumerate(parts, 1)}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, xml in files.items():
            archive.writestr(path, '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                             + xml)
    return buffer.getvalue()
