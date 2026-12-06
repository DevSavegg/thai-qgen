"""
Exports of a job's problem set: DOCX for printing, CSV for a spreadsheet, JSON for other tools,
and the quiz platforms' own formats (Moodle XML, GIFT, a Kahoot spreadsheet: qgen_api.quizexports).

Each export holds the items that are not deleted (optionally only those passing or failing, the
job page's filter), in set order and numbered as the job page numbers them. The DOCX has the
questions with their options (A-F; a select-all question says "Choose all that apply", a true/false
statement "True or false"), then an answer key with each key (every key of a select-all
question), its rationale, the lesson sentence it came from (with its slide for a slide deck) and
its tags; it shows no check results, since it is the handout. CSV and JSON carry everything: type,
question form, options, keys, rationale, Bloom's level, difficulty, evidence, source sentence and
slide, lesson and chunk, check verdicts and the edited flag.

Lesson and model text is untrusted here too: a CSV cell that a spreadsheet would run as a formula
gets a leading apostrophe (CSV_FORMULA_STARTS), and characters XML can't hold are dropped from the
DOCX (python-docx refuses them).

Tuning knobs: DOCX_FONT, DOCX_FONT_PT, CSV_ENCODING, CSV_FORMULA_STARTS.
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

from qgen.schema import OPTION_LETTERS, QuestionType

from qgen_api.jobview import ItemView, JobView, item_tags, numbers_phrase, scenario_runs
from qgen_api.presets import setup_label, types_label
from qgen_api.quizexports import QUIZ_EXPORTERS, QUIZ_FILES, QUIZ_FORMATS

FORMATS = {"docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
           "csv": "text/csv; charset=utf-8", "json": "application/json; charset=utf-8",
           **QUIZ_FORMATS}
"""Export format -> its media type."""

DOCX_FONT = "Leelawadee UI"
"""
The DOCX font, for Latin and Thai text alike. It ships with Windows 10 and 11; Word on another
system substitutes a font it has. Word draws Thai with the complex-script font, so the font and
size are set for that script too (_set_font).
"""

DOCX_FONT_PT = 12
"""The DOCX body text size in points (headings keep Word's sizes)."""

CSV_ENCODING = "utf-8-sig"
"""UTF-8 with a byte-order mark: without it Excel opens Thai text as mojibake."""

CSV_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")
"""
First characters that make Excel or Google Sheets treat a cell as a formula (CSV injection, OWASP).
Such a cell gets a leading apostrophe, unless it is a plain number like "-5" or "+3.2".
"""

LETTERS = OPTION_LETTERS
"""Option labels, A-F."""

TYPE_INSTRUCTIONS = {QuestionType.MULTI: "Choose all that apply.",
                     QuestionType.TRUE_FALSE: "True or false."}
"""The line the Word handout prints under a select-all question and a true/false statement."""

_XML_ILLEGAL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")
_PLAIN_NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)?")


def item_record(view: ItemView) -> dict[str, Any]:
    """
    @param view an item with its source
    @return its fields for the CSV and JSON exports: "answer" is the key's letter ("A, C" for a
            select-all question's keys) and "key" its text (the keys joined with "; "); "answers",
            "answer_indices" and "keys" list them; "answer_index" is None for select-all; "page"
            is the slide of a slide deck's item, else None
    """
    item = view.stored.item
    letters = [LETTERS[index] for index in item.answer_indices]
    return {
        "number": view.number,
        "item_id": view.stored.id,
        "type": item.type.value,
        "form": item.form.value if item.form is not None else None,
        "stem": item.stem,
        "options": list(item.options),
        "answer": ", ".join(letters),
        "answers": letters,
        "answer_index": item.answer_index,
        "answer_indices": list(item.answer_indices),
        "key": "; ".join(item.correct_answers),
        "keys": item.correct_answers,
        "rationale": item.rationale,
        "bloom": item.bloom.value,
        "difficulty": item.difficulty.value,
        "evidence": item.evidence,
        "source_sentence": view.source,
        "page": view.page,
        "lesson_id": view.lesson_id,
        "chunk_id": view.chunk_id,
        "passed": view.stored.passed,
        "failed_checks": [check["name"] for check in view.failures],
        "warnings": [check["name"] for check in view.warnings],
        "edited": view.stored.edited,
        "checks": list(view.stored.checks),
        **scenario_fields(view),
    }


def scenario_fields(view: ItemView) -> dict[str, Any]:
    """
    @param view an item
    @return its scenario's id (the stored scenario's id, as the API names scenarios), title and
            text for the exports, or nothing for a standalone question (so standalone exports
            stay as they were)
    """
    if view.scenario is None:
        return {}
    shown = view.scenario.scenario
    return {"scenario_id": view.scenario.id, "scenario_title": shown.title,
            "scenario_text": shown.text}


def job_record(view: JobView) -> dict[str, Any]:
    """
    @param view a job
    @return what the JSON export says about the job itself
    """
    job = view.job
    return {"id": job.id, "kind": job.kind, "title": view.title, "lessons": view.lesson_ids,
            "topic": job.request.get("topic"), "setup": setup_label(job.request),
            "types": types_label(job.request),
            "request": job.request, "status": job.status, "created_at": job.created_at,
            "finished_at": job.finished_at,
            **({"question_style": "scenario", "scenarios": [
                {"scenario_id": s.id, "position": s.position, "title": s.scenario.title,
                 "text": s.scenario.text, "source": s.scenario.source.value,
                 "status": s.scenario.status.value, "edited": s.edited}
                for s in view.scenarios]} if view.scenarios else {})}


def export_json(view: JobView, items: list[ItemView]) -> bytes:
    """
    @param view the job
    @param items the items to export
    @return {"job": ..., "items": [...]} as UTF-8 JSON (Thai kept as is)
    """
    data = {"job": job_record(view), "items": [item_record(item) for item in items]}
    return json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8")


CSV_COLUMNS = ("number", "type", "form", "stem", "option_a", "option_b", "option_c", "option_d",
               "option_e", "option_f", "answer", "key", "rationale", "bloom", "difficulty",
               "evidence", "source_sentence", "page", "lesson_id", "chunk_id", "passed",
               "failed_checks", "warnings", "edited", "item_id")
"""The CSV header, in order (options a question doesn't have are blank)."""

SCENARIO_COLUMNS = ("scenario_id", "scenario_title", "scenario_text")
"""Added after CSV_COLUMNS for a scenario set: each question's scenario (blank for none)."""


def export_csv(view: JobView, items: list[ItemView]) -> bytes:
    """
    @param view the job
    @param items the items to export
    @return one row per item under CSV_COLUMNS, encoded with CSV_ENCODING
    """
    out = io.StringIO()
    columns = CSV_COLUMNS + (SCENARIO_COLUMNS if view.scenarios else ())
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\r\n")
    writer.writeheader()
    for item in items:
        record = item_record(item)
        options = record.pop("options")
        row = {
            **{name: record[name] for name in columns if name in record},
            **{f"option_{letter.lower()}": option for letter, option in zip(LETTERS, options)},
            "failed_checks": " ".join(record["failed_checks"]),
            "warnings": " ".join(record["warnings"]),
            "source_sentence": record["source_sentence"] or "",
        }
        writer.writerow({name: csv_safe(value) for name, value in row.items()})
    return out.getvalue().encode(CSV_ENCODING)


def csv_safe(value: Any) -> Any:
    """
    @param value a CSV cell
    @return text that a spreadsheet would run as a formula with a leading apostrophe; anything
            else (numbers, plain numbers in text, other text) unchanged
    """
    if (isinstance(value, str) and value.startswith(CSV_FORMULA_STARTS)
            and not _PLAIN_NUMBER.fullmatch(value)):
        return "'" + value
    return value


def xml_safe(text: str) -> str:
    """
    @param text text for the DOCX
    @return it without the control characters XML 1.0 can't hold (python-docx raises on them)
    """
    return _XML_ILLEGAL.sub("", text)


def export_docx(view: JobView, items: list[ItemView]) -> bytes:
    """
    @param view the job
    @param items the items to export
    @return a Word document: the questions with their options (and the type's instruction line),
            each scenario before its questions ("Questions 1–3 refer to the following
            scenario"), a page break, then the answer key with each key, its rationale, the
            lesson sentence it came from and its tags
    """
    document = docx.Document()
    for style in ("Normal", "Title", "Heading 1", "Heading 2"):
        _set_font(document.styles[style], DOCX_FONT, DOCX_FONT_PT if style == "Normal" else None)
    document.add_heading(xml_safe(view.title), level=1)
    document.add_paragraph(f"{len(items)} questions · job {view.job.id} · "
                           f"{xml_safe(setup_label(view.job.request))}")

    document.add_heading("Questions", level=2)
    starts = {run[0].stored.id: (scenario, run) for scenario, run in scenario_runs(items)
              if scenario is not None}
    for item in items:
        mcq = item.stored.item
        if item.stored.id in starts:
            _scenario_block(document, *starts[item.stored.id])
        question = document.add_paragraph()
        question.paragraph_format.space_before = Pt(10)
        question.paragraph_format.keep_with_next = True
        question.add_run(f"{item.number}. ").bold = True
        question.add_run(xml_safe(mcq.stem))
        instruction = TYPE_INSTRUCTIONS.get(mcq.type)
        if instruction:
            line = document.add_paragraph()
            line.paragraph_format.left_indent = Pt(18)
            line.paragraph_format.space_after = Pt(2)
            line.paragraph_format.keep_with_next = True
            line.add_run(instruction).italic = True
        for index, option in enumerate(mcq.options):
            line = document.add_paragraph(f"{LETTERS[index]}. {xml_safe(option)}")
            line.paragraph_format.left_indent = Pt(18)
            line.paragraph_format.space_after = Pt(0)
            line.paragraph_format.keep_with_next = index < len(mcq.options) - 1

    document.add_page_break()
    document.add_heading("Answer key", level=2)
    for item in items:
        mcq = item.stored.item
        key = document.add_paragraph()
        key.paragraph_format.space_before = Pt(8)
        key.paragraph_format.keep_with_next = True
        letters = ", ".join(LETTERS[index] for index in mcq.answer_indices)
        key.add_run(f"{item.number}. {letters}  ").bold = True
        key.add_run(xml_safe("; ".join(mcq.correct_answers)))
        _labelled(document, "Why: ", xml_safe(mcq.rationale))
        _labelled(document, f"Source (slide {item.page}): " if item.page is not None
                  else "Source: ", xml_safe(item.source or mcq.evidence))
        _labelled(document, "Level: ", item_tags(item)
                  + (" (edited)" if item.stored.edited else ""))
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _scenario_block(document, scenario, run: list[ItemView]) -> None:
    """
    Writes a scenario before its questions: which questions refer to it, its title and its text.

    @param document the Word document
    @param scenario the scenario (a StoredScenario)
    @param run its questions in the export
    """
    numbers = [item.number for item in run]
    intro = document.add_paragraph()
    intro.paragraph_format.space_before = Pt(14)
    intro.paragraph_format.keep_with_next = True
    word = "refers" if len(numbers) == 1 else "refer"
    intro.add_run(f"{numbers_phrase(numbers)} {word} to the following scenario.").italic = True
    title = document.add_paragraph()
    title.paragraph_format.keep_with_next = True
    title.add_run(xml_safe(scenario.scenario.title)).bold = True
    parts = [part.strip() for part in scenario.scenario.text.split("\n\n") if part.strip()]
    for index, part in enumerate(parts):
        line = document.add_paragraph(xml_safe(part))
        line.paragraph_format.left_indent = Pt(12)
        line.paragraph_format.keep_with_next = index == len(parts) - 1


def _labelled(document, label: str, text: str) -> None:
    """
    Adds an indented line with an italic label.

    @param document the Word document
    @param label the label, e.g. "Why: "
    @param text the text after it
    """
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Pt(18)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.add_run(label).italic = True
    paragraph.add_run(text)


def _set_font(style, name: str, size_pt: float | None) -> None:
    """
    Sets a style's font for every script, Thai included (Word takes Thai from the complex-script
    attributes, which python-docx's font.name and font.size don't set).

    @param style a python-docx paragraph style
    @param name the font name
    @param size_pt the size in points, or None to keep the style's
    """
    style.font.name = name
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.get_or_add_rFonts()  # python-docx keeps the schema's element order
    for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attribute), name)
    for theme in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(theme), None)  # a theme font would win over the name
    if size_pt is not None:
        style.font.size = Pt(size_pt)
        size_cs = rpr.find(qn("w:szCs"))
        if size_cs is None:
            size_cs = OxmlElement("w:szCs")
            rpr.find(qn("w:sz")).addnext(size_cs)  # szCs comes right after sz in the schema
        size_cs.set(qn("w:val"), str(int(size_pt * 2)))


def filename(job_id: int, fmt: str) -> str:
    """
    @param job_id the job
    @param fmt a FORMATS key
    @return the download's file name, e.g. "qgen-job-3.docx" or "qgen-job-3-moodle.xml"
    """
    return f"qgen-job-{job_id}{QUIZ_FILES.get(fmt, '.' + fmt)}"


EXPORTERS = {"docx": export_docx, "csv": export_csv, "json": export_json, **QUIZ_EXPORTERS}
"""Export format -> the function that writes it."""
