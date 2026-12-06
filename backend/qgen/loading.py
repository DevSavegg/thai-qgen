"""
Reading lesson files into text, shared by the `qgen` command and the JSON API.

A lesson is a data/test lesson JSON ({"id", "title", "lang", "text"}) or any format
qgen.extract reads (.pdf .docx .txt .md .html .htm). load_lesson reads a path, load_lesson_bytes
an upload's bytes; both return a LoadedLesson with the text, its id, title and language, and what
extraction measured (pages, OCR pages and seconds, Thai repairs) for the trace.

LIBRARY_FILE and QDRANT_FOLDER name the two parts of a library directory: the SQLite store
(qgen.library) and the Qdrant local-mode folder (qgen.retrieve).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

from qgen.extract import ProgressCallback, extract_bytes
from qgen.ocr import OcrClient
from qgen.text import detect_language, normalize

LIBRARY_FILE = "library.sqlite"
"""The SQLite file inside --library-dir."""


QDRANT_FOLDER = "qdrant"
"""The Qdrant local-mode folder inside --library-dir."""


@dataclass
class LoadedLesson:
    """
    A lesson file read into text, with what extraction measured.

    @param lesson_id the lesson's id (the JSON "id", else the file name stem)
    @param title the lesson title
    @param text the lesson text (normalized for files that went through qgen.extract)
    @param lang "th" or "en"
    @param source the file name
    @param seconds how long reading and extracting took
    @param info extraction details for the trace: "format", then for files that went through
           qgen.extract ExtractedDocument.summary(): chars, pages, slides, ocr mode, text / OCR /
           empty pages, OCR candidates, OCR seconds and model, Thai repairs, warnings, page_info
    """

    lesson_id: str
    title: str | None
    text: str
    lang: str
    source: str
    seconds: float
    info: dict[str, Any] = field(default_factory=dict)


def load_lesson(path: str | Path, *, ocr: str = "auto", ocr_client: OcrClient | None = None,
                ocr_model: str | None = None,
                on_progress: ProgressCallback | None = None) -> LoadedLesson:
    """
    Reads a lesson file: a data/test lesson JSON, or any format qgen.extract supports.

    @param path the file
    @param ocr how PDF pages get OCR (qgen.extract.OCR_MODES)
    @param ocr_client the OCR client, or None to make one for ocr_model when a page needs it
    @param ocr_model the OCR model, or None for qgen.ocr.DEFAULT_OCR_MODEL
    @param on_progress called as OCR pages are read (done, total, message), or None
    @return the lesson text with its id, title and language
    @throws FileNotFoundError if the file doesn't exist
    @throws UnsupportedFileError if the format isn't supported or the file has no text
    @throws ValueError if a .json file is not a lesson JSON with a "text" field, or ocr is unknown
    """
    path = Path(path)
    return load_lesson_bytes(path.read_bytes(), path.name, ocr=ocr, ocr_client=ocr_client,
                             ocr_model=ocr_model, on_progress=on_progress)


def load_lesson_bytes(data: bytes, filename: str, *, ocr: str = "auto",
                      ocr_client: OcrClient | None = None, ocr_model: str | None = None,
                      on_progress: ProgressCallback | None = None) -> LoadedLesson:
    """
    Reads a lesson from a file's bytes (an upload): a data/test lesson JSON, or any format
    qgen.extract supports.

    @param data the file's bytes
    @param filename the file's name; its extension picks the reader, a directory part is ignored
    @param ocr how PDF pages get OCR (qgen.extract.OCR_MODES)
    @param ocr_client the OCR client, or None to make one for ocr_model when a page needs it
    @param ocr_model the OCR model, or None for qgen.ocr.DEFAULT_OCR_MODEL
    @param on_progress called as OCR pages are read (done, total, message), or None
    @return the lesson text with its id (the JSON "id", else the file name stem), title and
            language; seconds counts the reading and extraction (OCR included)
    @throws UnsupportedFileError if the format isn't supported or the file has no text
    @throws ValueError if a .json file is not UTF-8 JSON, or not a lesson with a "text" field, or
            ocr is unknown
    """
    name = PureWindowsPath(filename).name
    stem = PureWindowsPath(name).stem
    started = time.perf_counter()
    if name.lower().endswith(".json"):
        try:
            payload = json.loads(data.decode("utf-8-sig"))
        except ValueError as e:  # UnicodeDecodeError and JSONDecodeError both are
            raise ValueError(f"{name} is not UTF-8 JSON ({e})") from e
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            raise ValueError(f"{name} is not a lesson JSON with a 'text' field")
        text = normalize(payload["text"])
        lang = payload.get("lang") or detect_language(text)
        return LoadedLesson(
            lesson_id=payload.get("id") or stem, title=payload.get("title"), text=text, lang=lang,
            source=name, seconds=time.perf_counter() - started,
            info={"format": "json", "chars": len(text)},
        )
    document = extract_bytes(data, name, ocr=ocr, ocr_client=ocr_client, ocr_model=ocr_model,
                             on_progress=on_progress)
    return LoadedLesson(
        lesson_id=stem, title=document.title, text=document.text, lang=document.lang,
        source=document.source, seconds=time.perf_counter() - started,
        info={"format": PureWindowsPath(name).suffix.lower().lstrip("."), **document.summary()},
    )
