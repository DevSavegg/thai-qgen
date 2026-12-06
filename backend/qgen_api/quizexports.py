"""
Exports to quiz platforms: Moodle XML and GIFT (both import into a Moodle question bank), a
Kahoot spreadsheet (.xlsx, Kahoot's quiz import) and a Wayground spreadsheet (.xlsx; Wayground is
Quizizz's new name, and its spreadsheet import takes Quizizz's template).

- Moodle XML: one category per set ($course$/top/Thai-QGen/<set>), then one question per item.
  Single answer: multichoice with one key at 100%. Select all: multichoice with <single>false,
  each key worth 100% / keys and each wrong option -100% / wrong options, so ticking every box
  scores 0. True/false: truefalse. The rationale is the general feedback. The options keep the
  set's order (the planner balanced the key positions; shuffleanswers is off).
- GIFT: the same coverage in Moodle's text format: "=key ~wrong" for single answer, "~%50%key
  ~%-100%wrong" for select-all, TRUE / FALSE for statements, the rationale after "####" (general
  feedback). GIFT's special characters (~ = # { } : and the backslash) are escaped with a
  backslash, and line breaks are written as \\n.
- Kahoot: the layout of Kahoot's quiz template (questions from row KAHOOT_FIRST_ROW, column B;
  answers 1-4; time limit; the correct answers' numbers, "1,3" for several). Kahoot takes 2-4
  answers, questions up to KAHOOT_QUESTION_MAX characters and answers up to KAHOOT_ANSWER_MAX
  (Kahoot's help article). A true/false statement is a two-answer quiz question. Items that don't
  fit are left out, and a second sheet ("Left out") says which and why; Kahoot reads the first
  sheet only.
- Wayground: the columns of the Quizizz/Wayground spreadsheet template (WAYGROUND_HEADINGS, row
  1; one question per row after it). Single answer and true/false are "Multiple Choice" with the
  key's option number; select-all is "Checkbox" with the keys' numbers ("1,3"); the rationale is
  the Answer explanation. The template has 5 option columns, so a question with more options goes
  on the "Left out" sheet with the reason. A scenario question keeps its scenario: the scenario's
  title and text go before its stem in the Question Text. Wayground's help pages say an import
  must follow the template the platform provides, but publish no column list or character limits;
  these headings are the template's as it has long been circulated
  (cf.quizizz.com/xlsx/samplefile.xlsx), not checked against the current download.

The grades Moodle accepts are a fixed list (100, 50, 33.33333, 25, 20, ...); 100/k for 1-5 keys
or wrong options is always on it.

Tuning knobs: CATEGORY_ROOT, KAHOOT_TIME_LIMIT_S, KAHOOT_QUESTION_MAX, KAHOOT_ANSWER_MAX,
KAHOOT_MAX_ANSWERS, WAYGROUND_TIME_S, WAYGROUND_MAX_OPTIONS.
"""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence

from qgen.schema import MCQItem, QuestionType

from qgen_api.jobview import ItemView, JobView, numbers_phrase, scenario_runs
from qgen_api.xlsx import MEDIA_TYPE as XLSX_TYPE
from qgen_api.xlsx import workbook

CATEGORY_ROOT = "$course$/top/Thai-QGen"
"""The Moodle question bank category the sets go under (one subcategory per set)."""

KAHOOT_SCENARIO_NOTE = ("part of a scenario set; Kahoot can't show the scenario (its questions "
                        "take 120 characters)")
"""Why a scenario question is left out of the Kahoot spreadsheet."""

KAHOOT_TIME_LIMIT_S = 30
"""Seconds per question in the Kahoot sheet (Kahoot takes 5, 10, 20, 30, 60 or 120)."""

KAHOOT_QUESTION_MAX = 120
"""Most characters in a Kahoot question."""

KAHOOT_ANSWER_MAX = 75
"""Most characters in a Kahoot answer."""

KAHOOT_MAX_ANSWERS = 4
"""Most answers a Kahoot quiz question takes (at least 2)."""

KAHOOT_FIRST_ROW = 9
"""The template's first question row; rows 1-7 hold notes and row 8 the column headings."""

KAHOOT_HEADINGS = ("", "Question - max 120 characters", "Answer 1 - max 75 characters",
                   "Answer 2 - max 75 characters", "Answer 3 - max 75 characters",
                   "Answer 4 - max 75 characters",
                   "Time limit (sec) – 5, 10, 20, 30, 60, 90, 120, or 240 secs",
                   "Correct answer(s) - choose at least one")
"""Row 8 of Kahoot's quiz template, columns A-H."""

WAYGROUND_HEADINGS = ("Question Text", "Question Type", "Option 1", "Option 2", "Option 3",
                      "Option 4", "Option 5", "Correct Answer", "Time in seconds", "Image Link",
                      "Answer explanation")
"""Row 1 of the Quizizz/Wayground spreadsheet template, columns A-K."""

WAYGROUND_MAX_OPTIONS = 5
"""Option columns in the Wayground template (a question needs at least 2)."""

WAYGROUND_TIME_S = 30
"""Seconds per question (the template's default; it takes 5, 10, 20, 30, 45, 60, 90, 120, 180,
300, 600 or 900)."""

WAYGROUND_TYPES = {QuestionType.SINGLE: "Multiple Choice", QuestionType.MULTI: "Checkbox",
                   QuestionType.TRUE_FALSE: "Multiple Choice"}
"""The template's Question Type for each of ours."""

_XML_ILLEGAL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")
_GIFT_SPECIAL = re.compile(r"([\\~=#{}:])")


def _clean(text: str) -> str:
    """
    @param text lesson or model text
    @return it without the control characters XML 1.0 can't hold
    """
    return _XML_ILLEGAL.sub("", text)


def fraction(share: float) -> str:
    """
    @param share a grade in percent, e.g. 100 / 3
    @return it as Moodle writes it: "33.33333", "-50", "100"
    """
    return f"{share:.7g}"


def multi_weights(item: MCQItem) -> list[float]:
    """
    @param item a select-all question
    @return each option's grade in percent: 100 / keys for a key, -100 / wrong options for the
            others (ticking every box scores 0)
    """
    keys = set(item.answer_indices)
    wrong = item.n_options - len(keys)
    return [100 / len(keys) if index in keys else -100 / wrong for index in range(item.n_options)]


def category_path(view: JobView) -> str:
    """
    @param view a job
    @return its Moodle category, e.g. "$course$/top/Thai-QGen/Plants (set 3)" (the lesson's
            title, or "Topic: <topic>"); a "/" inside the name is doubled, as Moodle reads a
            literal slash in a category path
    """
    request = view.job.request
    if view.job.kind == "topic":
        name = f"Topic: {request.get('topic', '')}"
    else:
        lesson_id = request.get("lesson_id", "")
        name = view.titles.get(lesson_id) or lesson_id
    return f"{CATEGORY_ROOT}/{name.replace('/', '//')} (set {view.job.id})"


def _html_text(text: str, lang: str) -> str:
    """
    @param text plain text
    @param lang its language
    @return it as one HTML paragraph with its lang attribute (escaped)
    """
    return f'<p lang="{lang}">{html.escape(_clean(text))}</p>'


def _text(parent: ET.Element, tag: str, value: str, fmt: str | None = "html",
          **attrs: str) -> ET.Element:
    """
    @param parent the element to add to
    @param tag the new element's tag
    @param value its <text>
    @param fmt its format attribute, or None for none
    @param attrs more attributes
    @return the new element, holding <text>value</text>
    """
    element = ET.SubElement(parent, tag, {**({"format": fmt} if fmt else {}), **attrs})
    ET.SubElement(element, "text").text = value
    return element


def export_moodle(view: JobView, items: Sequence[ItemView]) -> bytes:
    """
    @param view the job
    @param items the items to export
    @return a Moodle XML question file (UTF-8): the set's category, then every item; a scenario
            comes first as a description question, then its questions
    """
    quiz = ET.Element("quiz")
    category = ET.SubElement(quiz, "question", {"type": "category"})
    _text(category, "category", _clean(category_path(view)), fmt=None)
    starts = {run[0].stored.id: (scenario, run) for scenario, run in scenario_runs(list(items))
              if scenario is not None}
    for item in items:
        mcq, lang = item.stored.item, item.lang
        if item.stored.id in starts:
            scenario, run = starts[item.stored.id]
            description = ET.SubElement(quiz, "question", {"type": "description"})
            _text(description, "name", f"Scenario {scenario.position + 1}: "
                                       f"{_clean(scenario.scenario.title)[:60]}", fmt=None)
            _text(description, "questiontext", scenario_html(scenario, run, lang))
            _text(description, "generalfeedback", "")
            ET.SubElement(description, "defaultgrade").text = "0"
            ET.SubElement(description, "penalty").text = "0"
            ET.SubElement(description, "hidden").text = "0"
        kind = "truefalse" if mcq.type is QuestionType.TRUE_FALSE else "multichoice"
        question = ET.SubElement(quiz, "question", {"type": kind})
        _text(question, "name", f"Q{item.number:02d} {_clean(mcq.stem)[:60]}", fmt=None)
        _text(question, "questiontext", _html_text(mcq.stem, lang))
        _text(question, "generalfeedback", _html_text(mcq.rationale, lang))
        ET.SubElement(question, "defaultgrade").text = "1"
        ET.SubElement(question, "penalty").text = (
            "1" if mcq.type is QuestionType.TRUE_FALSE else "0.3333333")
        ET.SubElement(question, "hidden").text = "0"
        if mcq.type is QuestionType.TRUE_FALSE:
            for word, right in (("true", mcq.is_true), ("false", not mcq.is_true)):
                answer = _text(question, "answer", word, fmt="moodle_auto_format",
                               fraction="100" if right else "0")
                _text(answer, "feedback", "")
            continue
        multi = mcq.type is QuestionType.MULTI
        ET.SubElement(question, "single").text = "false" if multi else "true"
        ET.SubElement(question, "shuffleanswers").text = "false"
        ET.SubElement(question, "answernumbering").text = "ABCD"
        weights = (multi_weights(mcq) if multi else
                   [100.0 if index == mcq.answer_index else 0.0 for index in range(mcq.n_options)])
        for option, weight in zip(mcq.options, weights):
            answer = _text(question, "answer", _html_text(option, lang),
                           fraction=fraction(weight))
            _text(answer, "feedback", "")
    ET.indent(quiz, space=" ")
    return (b'<?xml version="1.0" encoding="UTF-8"?>\n'
            + ET.tostring(quiz, encoding="unicode").encode("utf-8") + b"\n")


def scenario_html(scenario, run: Sequence[ItemView], lang: str) -> str:
    """
    @param scenario a StoredScenario
    @param run its questions in the export
    @param lang the lesson language
    @return the description question's HTML: which questions refer to it, its title, its text
    """
    numbers = [item.number for item in run]
    word = "refers" if len(numbers) == 1 else "refer"
    parts = [part.strip() for part in scenario.scenario.text.split("\n\n") if part.strip()]
    return (f"<p><em>{html.escape(numbers_phrase(numbers))} {word} to the following "
            f"scenario.</em></p>"
            + _html_text(scenario.scenario.title, lang).replace("<p", "<p><strong", 1)
            .replace("</p>", "</strong></p>", 1)
            + "".join(_html_text(part, lang) for part in parts))


def gift_escape(text: str) -> str:
    """
    @param text plain text
    @return it for GIFT: ~ = # { } : and the backslash escaped with a backslash, line breaks
            written as \\n
    """
    escaped = _GIFT_SPECIAL.sub(r"\\\1", _clean(text).strip())
    return re.sub(r"\r\n|\r|\n", r"\\n", escaped)


def export_gift(view: JobView, items: Sequence[ItemView]) -> bytes:
    """
    @param view the job
    @param items the items to export
    @return a GIFT file (UTF-8): the set's category, then one question per item, a blank line
            between them; a scenario comes first as a description item (text without answers)
    """
    blocks = [f"// Thai-QGen, question set {view.job.id}: {_clean(view.title)}",
              f"$CATEGORY: {_clean(category_path(view))}"]
    starts = {run[0].stored.id: (scenario, run) for scenario, run in scenario_runs(list(items))
              if scenario is not None}
    for item in items:
        mcq = item.stored.item
        if item.stored.id in starts:
            scenario, run = starts[item.stored.id]
            numbers = [i.number for i in run]
            word = "refers" if len(numbers) == 1 else "refer"
            text = (f"{numbers_phrase(numbers)} {word} to the following scenario.\n\n"
                    f"{scenario.scenario.title}\n\n{scenario.scenario.text}")
            blocks.append(f"::S{scenario.position + 1:02d}:: {gift_escape(text)}")
        if mcq.type is QuestionType.TRUE_FALSE:
            answers = "TRUE" if mcq.is_true else "FALSE"
        elif mcq.type is QuestionType.MULTI:
            answers = " ".join(f"~%{fraction(weight)}%{gift_escape(option)}"
                               for option, weight in zip(mcq.options, multi_weights(mcq))) + " "
        else:
            answers = " ".join(("=" if index == mcq.answer_index else "~") + gift_escape(option)
                               for index, option in enumerate(mcq.options)) + " "
        blocks.append(f"::Q{item.number:02d}:: {gift_escape(mcq.stem)} "
                      f"{{{answers}####{gift_escape(mcq.rationale)}}}")
    return ("\n\n".join(blocks) + "\n").encode("utf-8")


def kahoot_problem(mcq: MCQItem) -> str | None:
    """
    @param mcq a question
    @return why Kahoot can't take it (too many options, a question or answer too long), or None
            if it fits
    """
    if not 2 <= mcq.n_options <= KAHOOT_MAX_ANSWERS:
        return f"{mcq.n_options} options; Kahoot takes 2 to {KAHOOT_MAX_ANSWERS}"
    if len(mcq.stem) > KAHOOT_QUESTION_MAX:
        return (f"the question has {len(mcq.stem)} characters; Kahoot takes "
                f"{KAHOOT_QUESTION_MAX}")
    for index, option in enumerate(mcq.options):
        if len(option) > KAHOOT_ANSWER_MAX:
            return (f"answer {index + 1} has {len(option)} characters; Kahoot takes "
                    f"{KAHOOT_ANSWER_MAX}")
    return None


def kahoot_split(items: Sequence[ItemView]) -> tuple[list[ItemView], list[tuple[ItemView, str]]]:
    """
    @param items the items to export
    @return the ones that fit Kahoot, and the others with the reason each was left out (every
            scenario question: Kahoot can't show its scenario)
    """
    fit, left = [], []
    for item in items:
        problem = (KAHOOT_SCENARIO_NOTE if item.scenario is not None
                   else kahoot_problem(item.stored.item))
        if problem is None:
            fit.append(item)
        else:
            left.append((item, problem))
    return fit, left


def export_kahoot(view: JobView, items: Sequence[ItemView]) -> bytes:
    """
    @param view the job
    @param items the items to export
    @return an .xlsx in the layout of Kahoot's quiz template (first sheet), with a "Left out"
            sheet naming the items that don't fit Kahoot's limits and why
    """
    fit, left = kahoot_split(items)
    scenario_note = ([["", "Scenario sets are left out: " + KAHOOT_SCENARIO_NOTE + "."]]
                     if any(item.scenario is not None for item in items) else [])
    notes = [[], ["", f"Thai-QGen, question set {view.job.id}: {view.title}"], *scenario_note,
             ["", f"{len(fit)} of {len(items)} questions fit Kahoot's quiz import"
                  + (f"; {len(left)} left out (see the Left out sheet)." if left else ".")],
             ["", "In Kahoot: Create, Quiz, Add question, Import spreadsheet, then upload this "
                  "file."], *([[]] * (3 - len(scenario_note))), list(KAHOOT_HEADINGS)]
    rows = [[n, item.stored.item.stem, *item.stored.item.options,
             *[""] * (KAHOOT_MAX_ANSWERS - item.stored.item.n_options), KAHOOT_TIME_LIMIT_S,
             ",".join(str(index + 1) for index in item.stored.item.answer_indices)]
            for n, item in enumerate(fit, 1)]
    left_rows = [["Question", "Number in the set", "Why it was left out"]]
    left_rows += [[item.stored.item.stem, item.number, why] for item, why in left]
    return workbook([("Kahoot", notes + rows), ("Left out", left_rows)])


def wayground_problem(mcq: MCQItem) -> str | None:
    """
    @param mcq a question
    @return why the Wayground template can't take it (too many options), or None if it fits
    """
    if not 2 <= mcq.n_options <= WAYGROUND_MAX_OPTIONS:
        return (f"{mcq.n_options} options; the Wayground template has {WAYGROUND_MAX_OPTIONS} "
                "option columns")
    return None


def wayground_text(item: ItemView) -> str:
    """
    @param item a question to export
    @return its Question Text: the stem, after its scenario's title and text for a scenario
            question (Wayground shows the text as written, line breaks included)
    """
    stem = _clean(item.stored.item.stem)
    if item.scenario is None:
        return stem
    scenario = item.scenario.scenario
    return _clean(f"{scenario.title}\n\n{scenario.text.strip()}\n\n{stem}")


def export_wayground(view: JobView, items: Sequence[ItemView]) -> bytes:
    """
    @param view the job
    @param items the items to export
    @return an .xlsx in the layout of the Quizizz/Wayground spreadsheet template (first sheet),
            with a "Left out" sheet naming the items that don't fit and why
    """
    fit, left = [], []
    for item in items:
        problem = wayground_problem(item.stored.item)
        if problem is None:
            fit.append(item)
        else:
            left.append((item, problem))
    rows: list[list] = [list(WAYGROUND_HEADINGS)]
    for item in fit:
        mcq = item.stored.item
        options = [_clean(option) for option in mcq.options]
        rows.append([wayground_text(item), WAYGROUND_TYPES[mcq.type], *options,
                     *[""] * (WAYGROUND_MAX_OPTIONS - len(options)),
                     ",".join(str(index + 1) for index in mcq.answer_indices), WAYGROUND_TIME_S,
                     "", _clean(mcq.rationale)])
    left_rows = [["Question", "Number in the set", "Why it was left out"]]
    left_rows += [[item.stored.item.stem, item.number, why] for item, why in left]
    left_rows += [[], [f"Thai-QGen, question set {view.job.id}: {view.title}. {len(fit)} of "
                       f"{len(items)} questions fit. In Wayground: Create, Assessment, Import "
                       "worksheets/questions, Spreadsheet, then upload this file."]]
    return workbook([("Wayground", rows), ("Left out", left_rows)])


QUIZ_FORMATS = {"moodle": "application/xml; charset=utf-8",
                "gift": "text/plain; charset=utf-8", "kahoot": XLSX_TYPE,
                "wayground": XLSX_TYPE}
"""Quiz export format -> its media type."""

QUIZ_FILES = {"moodle": "-moodle.xml", "gift": "-gift.txt", "kahoot": "-kahoot.xlsx",
              "wayground": "-wayground.xlsx"}
"""Quiz export format -> the end of its file name (after "qgen-job-<id>")."""

QUIZ_EXPORTERS = {"moodle": export_moodle, "gift": export_gift, "kahoot": export_kahoot,
                  "wayground": export_wayground}
"""Quiz export format -> the function that writes it."""
