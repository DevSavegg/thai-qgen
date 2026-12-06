"""
OCR of rendered PDF pages with a local vision model in Ollama.

qgen.extract renders a page that has little or no text layer (pypdfium2, PDF_OCR_DPI) and hands
the PNG to an OCR client, which returns the page's text, or "" for a page without text (a photo).
Nothing leaves the host: the client talks to the Ollama server at
qgen.pipeline.DEFAULT_OLLAMA_URL (QGEN_OLLAMA_URL), and lesson files are never sent anywhere else.

Each model gets the prompt it works best with (OCR_MODELS): Typhoon OCR its own training prompt,
GLM-OCR its "Text Recognition:" task prompt, general vision models (Gemma 3, Qwen3-VL) a plain
transcription instruction that asks for NO_TEXT when there is nothing to read. Any other Ollama
vision model can be named too (--ocr-model); it gets the plain instruction.

The reply is cleaned (clean_ocr_text) before anyone sees it: figure descriptions (Typhoon OCR
describes every picture inside <figure>), page-number tags, Markdown and HTML markup are removed,
HTML tables become one " | " line per row, an answer that only says there is no text becomes "",
and a line the model repeats in a loop is kept at most OCR_MAX_REPEATS times. OCR must give
nothing for a photo, never a description of it.

Which model is the default, and why, is measured by evaluation/eval_extract.py
(evaluation/reports/extraction.md): character error rate against pages whose text layer is good, Thai and
English apart, seconds per page on the RTX 4060, and how often a model invents text on photo-only
pages.

Tuning knobs: DEFAULT_OCR_MODEL, OCR_MODELS, OCR_ALIASES, OCR_NUM_CTX, OCR_MAX_TOKENS,
OCR_TIMEOUT_S, OCR_KEEP_ALIVE, OCR_MAX_REPEATS, OCR_NO_TEXT_ANSWERS, OCR_DESCRIPTION_OPENERS.
"""

from __future__ import annotations

import base64
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from bs4 import BeautifulSoup

from qgen import remote
from qgen.llm import LLMError

DEFAULT_OCR_MODEL = "scb10x/typhoon-ocr1.5-3b"
"""
The OCR model qgen uses unless told otherwise (--ocr-model, the app's upload). Chosen by
evaluation/eval_extract.py on 12 Thai and 15 English text pages and 12 photo-only pages of the
private evaluation corpus (evaluation/reports/extraction.md): the best Thai by far (median
character error rate 0.037 against the text layer; Gemma 3 4B 0.41, GLM-OCR 0.58) and as good as the others on English (0.007),
about 6 s per page. On 11 photo-only pages it kept text on 3: two marks really in the photos (a
TV news logo, a small watermark) and one invented line. The numbers of every candidate are in
OCR_MODELS' docstring.
"""

TYPHOON_OCR_PROMPT = """Extract all text from the image.

Instructions:
- Only return the clean Markdown.
- Do not include any explanation or extra text.
- You must include all information on the page.

Formatting Rules:
- Tables: Render tables using <table>...</table> in clean HTML format.
- Equations: Render equations using LaTeX syntax with inline ($...$) and block ($$...$$).
- Images/Charts/Diagrams: Wrap any clearly defined visual areas (e.g. charts, diagrams, pictures) in:

<figure>
Describe the image's main elements (people, objects, text), note any contextual clues (place, event, culture), mention visible text and its meaning, provide deeper analysis when relevant (especially for financial charts, graphs, or documents), comment on style or architecture if relevant, then give a concise overall summary. Describe in Thai.
</figure>

- Page Numbers: Wrap page numbers in <page_number>...</page_number> (e.g., <page_number>14</page_number>).
- Checkboxes: Use ☐ for unchecked and ☑ for checked boxes."""
"""
Typhoon OCR 1.5's own prompt, as its model card and Ollama page give it (the model is trained on
it and should get no other). Its <figure> descriptions are removed by clean_ocr_text.
"""

PLAIN_OCR_PROMPT = (
    "Transcribe all the text in this image exactly as written, in reading order, in its original "
    "language (Thai or English). Output only the text, one line per line of text. Do not "
    "translate, explain or describe pictures. If the image contains no text, reply with exactly: "
    "NO_TEXT"
)
"""The instruction for general vision models (Gemma 3, Qwen3-VL, any model named by the user)."""

NO_TEXT_TOKEN = "NO_TEXT"
"""What PLAIN_OCR_PROMPT asks a model to answer for an image without text."""


@dataclass(frozen=True)
class OcrModel:
    """
    How to ask one model for a page's text.

    @param prompt the user message sent with the image
    @param options Ollama options (temperature, repeat_penalty, ...); num_ctx and num_predict are
           added from OCR_NUM_CTX and max_tokens
    @param think the request's "think" field, or None to leave it out
    @param max_tokens cap on the reply in tokens, thinking included; None for OCR_MAX_TOKENS
    """

    prompt: str
    options: dict[str, Any] = field(default_factory=dict)
    think: bool | None = None
    max_tokens: int | None = None


OCR_MODELS: dict[str, OcrModel] = {
    "scb10x/typhoon-ocr1.5-3b": OcrModel(TYPHOON_OCR_PROMPT,
                                         {"temperature": 0.1, "top_p": 0.6, "repeat_penalty": 1.1}),
    "gemma3:4b": OcrModel(PLAIN_OCR_PROMPT, {"temperature": 0.0}),
    "qwen3-vl:2b": OcrModel(PLAIN_OCR_PROMPT, {"temperature": 0.0}, think=True, max_tokens=5120),
    "glm-ocr:q8_0": OcrModel("Text Recognition:", {"temperature": 0.0}),
}
"""
The OCR candidates we measured (evaluation/eval_extract.py, evaluation/reports/extraction.md), each with its
prompt and sampling options; median character error rate against the text layer, Thai / English,
and median seconds per page on the RTX 4060:

- scb10x/typhoon-ocr1.5-3b (the default): 0.037 / 0.007 on 12 + 15 pages, 6 s; on 11
  photo-only pages it describes the photo inside <figure> (removed), keeps text on 3 (two marks
  that are in the photos, one invented line) and loops on 1 (cut off by Ollama). Uses the
  temperature, top_p and repetition penalty from its model card.
- gemma3:4b: 0.41 / 0.003, 2 s (a fixed 256-token view of the page, too coarse for small Thai
  print, and for the photos' small marks: it kept text on none of the 11).
- glm-ocr:q8_0: 0.58 / 0.15 on 4 + 4 pages, 2.4 s; on Thai it writes text that is not on the
  page and loops.
- qwen3-vl:2b: Ollama's tag is the thinking build, and "think": false does not stop it; it
  thought through its whole 5,120-token budget and answered nothing (45 s per page).

A model not listed here gets PLAIN_OCR_PROMPT at temperature 0.
"""

OCR_ALIASES = {
    "typhoon-ocr": "scb10x/typhoon-ocr1.5-3b",
    "gemma": "gemma3:4b",
    "qwen-vl": "qwen3-vl:2b",
    "glm-ocr": "glm-ocr:q8_0",
}
"""Short names accepted by --ocr-model."""

OCR_NUM_CTX = 8192
"""
Context window for an OCR call, in tokens: the image plus the prompt plus the reply. At
PDF_OCR_DPI a slide is 3,084 prompt tokens for Typhoon OCR on 16:9, 2,958 to 3,016 on A4 or Letter
landscape and 2,404 on 4:3 (Qwen2.5-VL counts 28 x 28 pixel patches), about 2,300 for Qwen3-VL
and 340 for Gemma 3 (a fixed 256 image tokens); the longest reply on our sample was 1,188 tokens.
8,192 leaves room; a different num_ctx would reload the model.
"""

OCR_MAX_TOKENS = 2048
"""
Cap on the reply, in tokens. The densest Thai slide of our sample came to 1,188 tokens; the cap
stops a model that loops (repeats a line until it runs out of tokens) from taking minutes.
"""

OCR_TIMEOUT_S = 900.0
"""
Seconds to wait for one page. On an idle RTX 4060, loading Typhoon OCR took 15 to 26 s and its
densest page (1,188 tokens) about 20 s; with the GPU shared with another process, the same page
took 12 minutes (709 s). Reading runs in the background (the app's worker, the CLI's progress lines), so waiting
is better than losing the page; a server that is really stuck fails each page after this long,
and PDF_OCR_MAX_FAILURES of those stop OCR for the rest of the file.
"""

OCR_KEEP_ALIVE = "5m"
"""
How long Ollama keeps the OCR model loaded after the last page. Long enough for a whole deck, short
enough that the generator gets the GPU back soon after (the 8 GB card cannot hold both).
"""

OCR_MAX_REPEATS = 2
"""How many times in a row the same line may appear in a reply; more is a model stuck in a loop."""

OCR_LOOP_ERROR = "token repeat limit"
"""
The part of Ollama's error (HTTP 500 "prediction aborted, token repeat limit reached") that means
it cut off a reply repeating itself; OllamaOcr.read returns that page with no text.
"""

OCR_NO_TEXT_ANSWERS = (
    "no_text", "no text", "notext", "none", "n/a", "there is no text", "there is no text in the image",
    "there is no text in this image", "the image does not contain any text",
    "the image contains no text", "this image contains no text", "no visible text",
    "ไม่มีข้อความ", "ไม่มีข้อความในภาพ", "ไม่พบข้อความ",
)
"""
Whole answers (compared in lower case, without punctuation and surrounding spaces) that mean "this
page has no text"; they become "". Models phrase it in many ways even when asked for NO_TEXT.
"""

OCR_DESCRIPTION_OPENERS = (
    "the image shows", "the image depicts", "this image shows", "this image depicts",
    "the picture shows", "this picture shows", "the photo shows", "this photo shows",
    "the image features", "this is an image of", "this is a photo of", "the image is a",
)
"""
Openings (lower case) of a reply that describes the picture instead of transcribing it. A reply
that starts with one of these is dropped whole: on a photo there is nothing to transcribe, and a
description is not lesson text.
"""

_FIGURE = re.compile(r"<figure\b[^>]*>.*?(?:</figure>|\Z)", re.DOTALL | re.IGNORECASE)
_PAGE_NUMBER = re.compile(r"<page_number\b[^>]*>.*?(?:</page_number>|\Z)", re.DOTALL | re.IGNORECASE)
_TABLE = re.compile(r"<table\b.*?(?:</table>|\Z)", re.DOTALL | re.IGNORECASE)
_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)
# HTML tags an OCR model writes; other <...> text ("#include <iostream>") is lesson text.
_TAG = re.compile(r"</?(?:table|thead|tbody|tfoot|tr|td|th|caption|p|div|span|b|i|u|em|strong|"
                  r"sup|sub|ul|ol|li|h[1-6]|hr|img|figure|figcaption|page_number|center|font)"
                  r"\b[^<>]*>", re.IGNORECASE)
_FENCE = re.compile(r"^\s*```[\w+-]*\s*$")
_IMAGE_LINK = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HEADING_MARKS = re.compile(r"^\s{0,3}#{1,6}\s+")
_LIST_MARK = re.compile(r"^(\s*)[*+]\s+")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ANSWER_PUNCTUATION = re.compile(r"[\s.,:;!\"'`*_()\[\]{}<>-]+")


@dataclass
class OcrResult:
    """
    One page read by an OCR model.

    @param text the cleaned text (clean_ocr_text); "" when the page has no text
    @param raw the model's reply as it came
    @param model the model that read it
    @param seconds wall-clock seconds of the call (model loading included)
    @param prompt_tokens tokens in the prompt (image included), if the server says
    @param completion_tokens tokens in the reply, if the server says
    @param load_s seconds the server spent loading the model
    @param aborted true when Ollama stopped the reply because it repeated itself (text is "")
    """

    text: str
    raw: str
    model: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    load_s: float = 0.0
    aborted: bool = False


class OcrClient(Protocol):
    """What qgen.extract needs from an OCR backend (tests pass a fake)."""

    model: str

    def read(self, image_png: bytes) -> OcrResult:
        """
        @param image_png one rendered page as PNG bytes
        @return its text
        @throws LLMError if the server can't be reached or answers with an error
        """

    def close(self) -> None:
        """Releases the client's connections."""


def reset_ocr_client(client: OcrClient) -> None:
    """
    Asks a client to start its model afresh, if it can (OllamaOcr.reset); other clients are left
    as they are.

    @param client an OCR client
    """
    reset = getattr(client, "reset", None)
    if callable(reset):
        reset()


def resolve_ocr_model(model: str | None) -> str:
    """
    @param model a model name, an OCR_ALIASES short name, or None
    @return the Ollama model name (DEFAULT_OCR_MODEL for None or "")
    """
    if not model:
        return DEFAULT_OCR_MODEL
    return OCR_ALIASES.get(model, model)


class OllamaOcr:
    """
    OCR through Ollama's native chat API: one request per page, the PNG as the message's image.

    @param model a model name or OCR_ALIASES short name; None for DEFAULT_OCR_MODEL
    @param base_url the Ollama server; None for qgen.pipeline.DEFAULT_OLLAMA_URL
    @param timeout seconds to wait for one page
    @param transport replacement HTTP transport (tests)
    """

    def __init__(self, model: str | None = None, base_url: str | None = None, *,
                 timeout: float = OCR_TIMEOUT_S, transport: httpx.BaseTransport | None = None):
        self.model = resolve_ocr_model(model)
        self.spec = OCR_MODELS.get(self.model, OcrModel(PLAIN_OCR_PROMPT, {"temperature": 0.0}))
        self._binding = remote.bind(base_url or _default_ollama_url())
        self._http = self._binding.client(timeout=timeout, transport=transport)

    def read(self, image_png: bytes) -> OcrResult:
        """
        Ollama stops a reply that keeps repeating the same tokens ("prediction aborted, token
        repeat limit reached"); that comes back as a result with no text and aborted set, not as
        an error. It happens when Typhoon OCR's description of a photo loops (one of our sample
        photos, every time), and once it came back for every page in a row (see reset).

        @param image_png one rendered page as PNG bytes
        @return the page's cleaned text and the call's numbers
        @throws LLMError if the server can't be reached or answers with an error (an unknown model
                included: pull it with `ollama pull <model>`)
        @throws httpx.TimeoutException if the page takes longer than the timeout
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "keep_alive": OCR_KEEP_ALIVE,
            "options": {**self.spec.options, "num_ctx": OCR_NUM_CTX,
                        "num_predict": self.spec.max_tokens or OCR_MAX_TOKENS},
            "messages": [{"role": "user", "content": self.spec.prompt,
                          "images": [base64.b64encode(image_png).decode("ascii")]}],
        }
        if self.spec.think is not None:
            payload["think"] = self.spec.think
        started = time.perf_counter()
        if self._binding.remote:
            return self._read_remote(payload, started)
        try:
            response = self._http.post("/api/chat", json=payload)
        except httpx.ConnectError as e:
            raise LLMError(f"can't reach {self._http.base_url} for OCR — is Ollama running? "
                           f"({e})") from e
        seconds = time.perf_counter() - started
        if not response.is_success:
            try:
                detail = response.json().get("error", response.text)
            except ValueError:
                detail = response.text
            if OCR_LOOP_ERROR in str(detail).lower():
                return OcrResult(text="", raw="", model=self.model, seconds=seconds, aborted=True)
            raise LLMError(f"OCR with {self.model} -> {response.status_code}: {detail}")
        data = response.json()
        raw = (data.get("message") or {}).get("content") or ""
        return OcrResult(text=clean_ocr_text(raw), raw=raw, model=data.get("model", self.model),
                         seconds=seconds, prompt_tokens=data.get("prompt_eval_count"),
                         completion_tokens=data.get("eval_count"),
                         load_s=(data.get("load_duration") or 0) / 1e9)

    def _read_remote(self, payload: dict[str, Any], started: float) -> OcrResult:
        """
        read() for the remote inference server: streamed and retried by qgen.remote. A reply that
        Ollama cut off for repeating itself arrives as an error line in the stream and becomes an
        aborted result, as on the local path.

        @param payload the /api/chat body read() built
        @param started perf_counter() value when the page started
        @return the page's cleaned text and the call's numbers
        @throws LLMError if the server refuses the page or still fails after every try
        """
        try:
            data, _ = remote.post_json(self._http, "/api/chat", payload, binding=self._binding)
        except remote.RemoteError as e:
            seconds = time.perf_counter() - started
            if OCR_LOOP_ERROR in e.detail.lower():
                return OcrResult(text="", raw="", model=self.model, seconds=seconds, aborted=True)
            raise LLMError(f"OCR with {self.model}: {e}") from e
        seconds = time.perf_counter() - started
        raw = (data.get("message") or {}).get("content") or ""
        return OcrResult(text=clean_ocr_text(raw), raw=raw, model=data.get("model", self.model),
                         seconds=seconds, prompt_tokens=data.get("prompt_eval_count"),
                         completion_tokens=data.get("eval_count"),
                         load_s=(data.get("load_duration") or 0) / 1e9)

    def reset(self) -> None:
        """
        Unloads the model from Ollama (keep_alive 0), so the next page loads it afresh. Once,
        every reply of our evaluation's run came back cut off for repeating itself after about
        7 s, on pages Typhoon OCR reads without trouble on a freshly loaded model; qgen.extract
        resets the model after PDF_OCR_CUT_OFFS_BEFORE_RESET cut-off replies in a row.

        @throws LLMError if the server can't be reached
        """
        if self._binding.remote:
            try:
                remote.post_json(self._http, "/api/generate", {"model": self.model, "keep_alive": 0},
                                 binding=self._binding)
            except remote.RemoteError as e:
                raise LLMError(f"can't reach the model server to reload {self.model} ({e})") from e
            return
        try:
            self._http.post("/api/generate", json={"model": self.model, "keep_alive": 0})
        except httpx.ConnectError as e:
            raise LLMError(f"can't reach {self._http.base_url} to reload {self.model} ({e})") from e

    def close(self) -> None:
        """Closes the HTTP connections."""
        self._http.close()


def _default_ollama_url() -> str:
    """
    @return qgen.pipeline.DEFAULT_OLLAMA_URL (QGEN_OLLAMA_URL, else 127.0.0.1), imported at call
            time: qgen.pipeline imports the retrieval stack, which extraction alone does not need
    """
    from qgen.pipeline import DEFAULT_OLLAMA_URL

    return DEFAULT_OLLAMA_URL


def clean_ocr_text(reply: str) -> str:
    """
    Turns a model's OCR reply into plain lesson text.

    Removed: <figure> blocks (picture descriptions), <page_number> tags with their number, code
    fences (their code stays), Markdown image links, heading marks and bold marks. HTML tables
    become one line per row with " | " between cells; the other HTML tags models write go (a <br>
    is a line break), while other text in angle brackets stays ("#include <iostream>"). "* " and
    "+ " list items become "- ". A line repeated more than OCR_MAX_REPEATS times in a row is kept
    OCR_MAX_REPEATS times. A reply that only says the page has no text (OCR_NO_TEXT_ANSWERS,
    NO_TEXT_TOKEN) or that describes the picture (OCR_DESCRIPTION_OPENERS) becomes "".

    @param reply the model's reply
    @return the text, lines without surrounding spaces, no blank lines; "" for no text
    """
    text = _FIGURE.sub("\n", reply)
    text = _PAGE_NUMBER.sub("\n", text)
    text = _TABLE.sub(lambda table: "\n" + _table_rows(table.group()) + "\n", text)
    text = _BREAK.sub("\n", text)
    text = _TAG.sub("", text)
    text = text.replace(NO_TEXT_TOKEN, "\n")
    lines: list[str] = []
    for raw_line in text.replace("\r", "\n").split("\n"):
        if _FENCE.match(raw_line):
            continue
        line = _IMAGE_LINK.sub("", raw_line)
        line = _HEADING_MARKS.sub("", line)
        line = _LIST_MARK.sub(r"\1- ", line)
        line = _BOLD.sub(r"\1", line)
        line = " ".join(line.split())
        if not line:
            continue
        repeats = 0
        for previous in reversed(lines):
            if previous != line:
                break
            repeats += 1
        if repeats >= OCR_MAX_REPEATS:
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    answer = _ANSWER_PUNCTUATION.sub(" ", cleaned.casefold()).strip()
    if not answer or answer in OCR_NO_TEXT_ANSWERS:
        return ""
    if answer.startswith(OCR_DESCRIPTION_OPENERS):
        return ""
    return cleaned


def _table_rows(table_html: str) -> str:
    """
    @param table_html one HTML <table> from an OCR reply (possibly cut off)
    @return its rows, one per line, cells joined with " | "
    """
    soup = BeautifulSoup(table_html, "html.parser")
    rows = []
    for row in soup.find_all("tr"):
        cells = [" ".join(cell.get_text(" ").split()) for cell in row.find_all(["td", "th"])]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)
