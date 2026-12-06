"""
Fakes and helpers for the web server's tests.

The fake generator writes one valid item per sentence of the excerpt it is shown, the fake verifier
knows each key from the sentence in the stem, and the fake embedder makes bag-of-words vectors, so
a whole job runs through the real pipeline with no model server. Fakes hands them to the app's
client factory. The request helpers speak the JSON API (docs/api/openapi.yaml); the readers parse
the export formats back.
"""

from __future__ import annotations

import html
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib

import numpy as np
from pdf_fixtures import FakeOcr

import qgen_api.worker as worker_module
from qgen import extract as qextract
from qgen import pipeline, remote
from qgen.llm import LLMResult
from qgen_api.worker import Clients

PLANTS = (
    "# Plants\n\n"
    "## Leaves\n\n"
    "Photosynthesis takes place in the chloroplasts of leaf cells. Chlorophyll absorbs mostly red "
    "and blue light. The process releases oxygen as a by-product.\n\n"
    "## Roots\n\n"
    "Roots absorb water and minerals from the soil. Root hairs increase the surface area for "
    "absorption. Some roots store food such as starch."
)
SOIL = (
    "# Soil\n\n"
    "## Water in soil\n\n"
    "Roots absorb water and minerals from the soil. Soil holds water between its grains. Clay "
    "soil keeps more water than sandy soil does.\n\n"
    "## Life in soil\n\n"
    "Earthworms mix the soil and dig long tunnels. Fungi break down dead leaves into humus. Ants "
    "carry seeds into their nests."
)
THAI = (
    "# ดีเอ็นเอ\n\n"
    "ดีเอ็นเอเป็นสารพันธุกรรมของสิ่งมีชีวิต ดีเอ็นเอประกอบด้วยนิวคลีโอไทด์จำนวนมาก "
    "นิวคลีโอไทด์แต่ละหน่วยมีน้ำตาลดีออกซีไรโบส หมู่ฟอสเฟต และเบส"
)
KEYS = ["amber", "basil", "cedar", "delta", "ember", "fable", "grove", "haven", "ivory", "jewel",
        "karma", "lemon", "maple"]
HOSTILE = "<script>alert(1)</script>"

OFFLINE = {"backend": "local", "reachable": False, "round_trip_ms": None, "models": []}
"""What the tests' health check reports about the model server (no request leaves the test)."""


def lesson_json(lesson_id, text, title=None):
    """
    @param lesson_id the lesson's id
    @param text its Markdown text
    @param title its title, or None
    @return a lesson JSON file's bytes
    """
    return json.dumps({"id": lesson_id, "title": title, "lang": None, "text": text},
                      ensure_ascii=False).encode("utf-8")


FORM_STEMS = {"what": "What code word is filed with", "which": "Which code word is filed with",
              "why": "Why is a code word filed with", "how": "How is a code word filed with",
              "when": "When is a code word filed with", "where": "Where is a code word filed with",
              "who": "Who files a code word with", "how_much": "How many code words are filed with",
              "what_if": "What happens if a code word is filed with"}
"""How the fake generator starts a stem asked in each question form (qgen.forms classifies each
one as its form), so the form check passes as it would for a model that follows the plan."""


def item_for(sentence, bloom, difficulty, form=None):
    """One valid item per sentence; the key is a code word that never echoes the stem."""
    h = zlib.crc32(sentence.encode())
    return {"bloom": bloom, "difficulty": difficulty, "evidence": sentence,
            "stem": f"{FORM_STEMS.get(form, FORM_STEMS['which'])} the statement '{sentence}'?",
            "correct_answer": KEYS[h % len(KEYS)],
            "distractors": [KEYS[(h + j) % len(KEYS)] for j in (3, 5, 7)],
            "rationale": "The excerpt says so."}


class ExcerptGenerator:
    """Writes items from the sentences of the excerpt it is shown; the seed picks where to start,
    so a regeneration (a new seed) usually asks about another sentence."""

    model = "fake-gen"

    def __init__(self):
        self.calls = []
        self.fail = None
        self.extra_option = None

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        self.calls.append({"messages": messages, "seed": seed})
        if self.fail is not None:
            raise self.fail
        content = messages[-1]["content"]
        excerpt = content.split("<excerpt>\n", 1)[1].split("\n</excerpt>", 1)[0]
        n = schema["properties"]["items"]["minItems"]
        labels = re.findall(r"^\d+\. bloom: (\w+) .*?difficulty: (\w+)(?:, form: (\w+))?", content,
                            re.MULTILINE)
        sentences = [s for line in excerpt.split("\n") if line.strip() and not line.startswith("#")
                     for s in re.split(r"(?<=[.\s])\s+(?=\S)", line.strip()) if s]
        start = (seed or 0) % len(sentences)
        items = [item_for(sentences[(start + i) % len(sentences)], *labels[i]) for i in range(n)]
        if self.extra_option:
            for item in items:
                item["distractors"][0] = self.extra_option
        return LLMResult(json.dumps({"items": items}, ensure_ascii=False), self.model, 100, 50,
                         1.0, {"load_s": 0.1, "prompt_s": 0.2, "generate_s": 0.5, "total_s": 0.8})


class KeyVerifier:
    """Knows each item's key from the sentence in its stem, so it confirms the key."""

    model = "fake-verifier"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, *, schema=None, temperature=0.0, max_tokens=None, seed=None):
        self.calls += 1
        content = messages[-1]["content"]
        options = dict(re.findall(r"^([ABCD])\. (.+)$", content, re.MULTILINE))
        found = re.search(r"statement '(.+)'\?", content)
        key = item_for(found.group(1), "remember", "easy")["correct_answer"] if found else None
        correct = [label for label, text in options.items() if text == key]
        best = correct[0] if correct else "A"
        if "confidence" in schema["properties"]:
            reply = {"reasoning": "a guess", "best_option": best, "confidence": "low"}
        else:
            reply = {"reasoning": "checked", "supported": {k: k in correct for k in "ABCD"},
                     "best_option": best}
        return LLMResult(json.dumps(reply), self.model, 80, 20, 0.5,
                         {"total_s": 0.4, "load_s": 0.05, "generate_s": 0.3})


class FakeEmbedder:
    """Bag-of-words vectors, named like the app's embedder so the index status counts them."""

    model = "bge-m3"

    def _vectors(self, texts):
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 256] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def embed_documents(self, texts):
        return self._vectors(texts)

    def embed_queries(self, texts):
        return self._vectors(texts)

    def close(self):
        pass


OCR_PAGES = [
    "Photosynthesis\n* Chlorophyll absorbs mostly red and blue light. The process releases "
    "oxygen as a by-product.",
    "<figure>A photo of a green forest</figure>",
    "Roots\n* Roots absorb water and minerals from the soil. Root hairs increase the surface "
    "area for absorption.",
]
"""What the fake OCR model reads from the three pages of an image-only slide PDF."""


class Fakes:
    """The clients the app's factory hands out, respecting each job's verifier and embedder."""

    def __init__(self):
        self.generator = ExcerptGenerator()
        self.verifier = KeyVerifier()
        self.embedder = FakeEmbedder()
        self.ocr = FakeOcr(OCR_PAGES, model="fake-ocr")
        self.settings = []

    def __call__(self, settings):
        self.settings.append(dict(settings))
        return Clients(generator=self.generator,
                       verifier=self.verifier if settings.get("verifier") else None,
                       embedder=self.embedder if settings.get("embedder") else None,
                       ocr=self.ocr)


def item_properties(schema):
    """@return the properties of one item of a generation call's schema"""
    ref = schema["properties"]["items"]["items"]["$ref"].rsplit("/", 1)[1]
    return schema["$defs"][ref]["properties"]


class TypedGenerator(ExcerptGenerator):
    """Writes the question type and option count each call's schema asks for: single-answer and
    select-all questions about code words, true/false statements as the slot asks (true or
    false)."""

    def chat(self, messages, *, schema=None, temperature=0.7, max_tokens=None, seed=None):
        self.calls.append({"messages": messages, "seed": seed})
        content = messages[-1]["content"]
        excerpt = content.split("<excerpt>\n", 1)[1].split("\n</excerpt>", 1)[0]
        n = schema["properties"]["items"]["minItems"]
        slots = re.findall(r"^\d+\. bloom: (\w+) .*?difficulty: (\w+)"
                           r"(?:, form: (\w+)|, a (true|false) statement)?", content, re.MULTILINE)
        sentences = [s for line in excerpt.split("\n") if line.strip() and not line.startswith("#")
                     for s in re.split(r"(?<=[.\s])\s+(?=\S)", line.strip()) if s]
        start = (seed or 0) % len(sentences)
        props = item_properties(schema)
        items = []
        for i in range(n):
            bloom, difficulty, form, truth = slots[i]
            sentence = sentences[(start + i) % len(sentences)]
            base = item_for(sentence, bloom, difficulty, form or None)
            h = zlib.crc32(sentence.encode())
            if "statement" in props:
                words = " ".join(sentence.split()[:3])
                items.append({"bloom": bloom, "difficulty": difficulty, "evidence": sentence,
                              "statement": f"The code word {base['correct_answer']} goes with the "
                                           f"sentence that begins '{words}'.",
                              "is_true": truth != "false", "rationale": "The excerpt says so."})
            elif "correct_answers" in props:
                k = props["correct_answers"]["maxItems"] + 1
                words = [KEYS[(h + j) % len(KEYS)] for j in range(k)]
                items.append({"bloom": bloom, "difficulty": difficulty, "evidence": sentence,
                              "stem": f"Which code words are filed with the statement "
                                      f"'{sentence}'?", "correct_answers": words[:2],
                              "distractors": words[2:], "rationale": "The excerpt says so."})
            else:
                k = props["distractors"]["minItems"] + 1
                base["distractors"] = [KEYS[(h + j) % len(KEYS)] for j in range(1, k)]
                items.append(base)
        return LLMResult(json.dumps({"items": items}, ensure_ascii=False), self.model, 100, 50,
                         1.0, {"load_s": 0.1, "prompt_s": 0.2, "generate_s": 0.5, "total_s": 0.8})


class TypedVerifier:
    """Answers every verifier schema (single, select-all, true/false; with the chunk or closed
    book): it finds the keys of a code-word question from the sentence in its stem, and calls
    every statement true."""

    model = "fake-verifier"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, *, schema=None, temperature=0.0, max_tokens=None, seed=None):
        self.calls += 1
        content = messages[-1]["content"]
        props = schema["properties"]
        options = dict(re.findall(r"^([A-F])\. (.+)$", content, re.MULTILINE))
        found = re.search(r"statement '(.+)'\?", content)
        keys = set()
        if found:
            h = zlib.crc32(found.group(1).encode())
            shifts = (0, 1) if "code words" in content else (0,)
            keys = {KEYS[(h + j) % len(KEYS)] for j in shifts}
        correct = [label for label, text in options.items() if text in keys]
        reply = {"reasoning": "checked"}
        if "supported" in props:
            labels = props["supported"]["properties"]
            reply["supported"] = {label: label in correct for label in labels}
        if "best_option" in props:
            reply["best_option"] = correct[0] if correct else "A"
        if "verdict" in props:
            reply["verdict"] = "true"
        if "confidence" in props:
            reply["confidence"] = "low"
        return LLMResult(json.dumps(reply), self.model, 80, 20, 0.5,
                         {"total_s": 0.4, "load_s": 0.05, "generate_s": 0.3})


def refuse_real_servers(monkeypatch):
    """
    Two chunks per lesson, the models on this machine whatever the shell's QGEN_OLLAMA_URL says,
    and any attempt to build a real model client fails the test.

    @param monkeypatch the test's monkeypatch
    """
    monkeypatch.delenv(remote.URL_ENV, raising=False)
    monkeypatch.setattr(pipeline, "CHUNK_MAX_TOKENS", 60)
    monkeypatch.setattr(pipeline, "CHUNK_MIN_TOKENS", 20)

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to build a real model client")

    for name in ("make_generator", "make_verifier", "make_embedder"):
        monkeypatch.setattr(pipeline, name, refuse)
    monkeypatch.setattr(worker_module, "Embedder", refuse)
    monkeypatch.setattr(qextract, "OllamaOcr", refuse)


# --- requests ---------------------------------------------------------------------------------


def upload(client, *files, ocr=None):
    """
    @param client a signed-in TestClient
    @param files (name, bytes[, media type]) per file
    @param ocr the OCR choice, or None for the default
    @return the UploadOutcome of each file
    """
    response = client.post("/api/lessons", files=[("files", f) for f in files],
                           data={} if ocr is None else {"ocr": ocr})
    assert response.status_code == 200, response.text
    return response.json()["items"]


def run(client):
    """
    @param client a TestClient on an app made with start_worker=False
    @return how many queued jobs and tasks the worker ran
    """
    return client.qgen.worker.run_pending()


def start_job(client, **fields):
    """
    @param client a signed-in TestClient
    @param fields composer fields over a 4-item whole-lesson job on "plants"
    @return the new job's id
    """
    body = {"mode": "lesson", "lesson_id": "plants", "n_items": 4, **fields}
    response = client.post("/api/jobs", json=body)
    assert response.status_code == 201, response.text
    assert response.headers["location"] == f"/api/jobs/{response.json()['job_id']}"
    return response.json()["job_id"]


def set_view(client, job_id, show="all"):
    """
    @param client a signed-in TestClient
    @param job_id a question set
    @param show all, passed or failed
    @return its SetView
    """
    response = client.get(f"/api/jobs/{job_id}/view", params={"show": show})
    assert response.status_code == 200, response.text
    return response.json()


def problem(response, status, code):
    """
    @param response an API response
    @param status the status it should have
    @param code the problem code it should carry
    @return its problem body
    """
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("application/problem+json")
    body = response.json()
    assert body["code"] == code and body["status"] == status, body
    return body


# --- export readers ---------------------------------------------------------------------------

SPECIAL = "Which code word: {curly} = #1 ~ tilde \\ back?"
"""A stem with every character GIFT treats specially."""


def moodle_text(element):
    """@return the plain text of a Moodle <text> holding one HTML paragraph"""
    return html.unescape(re.sub(r"<[^>]+>", "", element.find("text").text or ""))


def gift_split(text, separators):
    """
    @param text GIFT text
    @param separators the unescaped characters to split at
    @return (the pieces, escapes kept; the separator before each piece)
    """
    pieces, marks, current, mark, escaped = [], [], "", None, False
    for ch in text:
        if escaped:
            current += "\\" + ch
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch in separators:
            pieces.append(current)
            marks.append(mark)
            current, mark = "", ch
        else:
            current += ch
    assert not escaped, "a GIFT text ends with a lone backslash"
    pieces.append(current)
    marks.append(mark)
    return pieces, marks


def gift_unescape(text):
    """@return GIFT text with its escapes undone (\\n is a line break)"""
    special = set("\\~=#{}:")
    for ch in re.findall(r"\\(.)", text):
        assert ch in special or ch == "n", f"\\{ch} is no GIFT escape"
    return re.sub(r"\\(.)", lambda m: "\n" if m.group(1) == "n" else m.group(1), text)


def parse_gift(content):
    """A strict reading of the GIFT the app writes: every special character outside the syntax
    must be escaped, so splitting at the unescaped ones gives the question's parts back."""
    questions = []
    for block in content.strip().split("\n\n"):
        lines = [line for line in block.split("\n")
                 if not line.startswith("//") and not line.startswith("$CATEGORY:")]
        if not lines:
            continue
        assert len(lines) == 1, block
        parts, marks = gift_split(lines[0], "{}")
        assert marks == [None, "{", "}"] and parts[2] == "", lines[0]  # one answer block, last
        head, _ = gift_split(parts[0], ":")
        assert len(head) == 5 and head[0] == head[1] == head[3] == "", parts[0]  # ::name::
        body, feedback = gift_split(parts[1], "#")[0][0], parts[1]
        assert feedback[len(body):len(body) + 4] == "####", parts[1]
        answers, signs = gift_split(body, "~=")
        questions.append({"name": gift_unescape(head[2]), "stem": gift_unescape(head[4]).strip(),
                          "answers": [gift_unescape(answer) for answer in answers],
                          "signs": signs, "feedback": gift_unescape(feedback[len(body) + 4:])})
    return questions


def xlsx_cells(data):
    """@return sheet name -> cell reference -> value, read back from an .xlsx"""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        strings = [si.find("m:t", ns).text or "" for si in
                   ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("m:si", ns)]
        book = ET.fromstring(archive.read("xl/workbook.xml"))
        sheets = {}
        for number, sheet in enumerate(book.find("m:sheets", ns), 1):
            root = ET.fromstring(archive.read(f"xl/worksheets/sheet{number}.xml"))
            sheets[sheet.get("name")] = {
                cell.get("r"): (strings[int(cell.find("m:v", ns).text)] if cell.get("t") == "s"
                                else int(cell.find("m:v", ns).text))
                for cell in root.iter(f"{{{ns['m']}}}c")}
    return sheets
