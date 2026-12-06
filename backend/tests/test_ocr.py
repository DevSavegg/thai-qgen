"""
Tests for qgen.ocr: cleaning OCR replies and the Ollama OCR client (httpx.MockTransport, no
network, no GPU).
"""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from qgen import ocr as qocr
from qgen.llm import LLMError
from qgen.ocr import (
    DEFAULT_OCR_MODEL,
    OCR_MAX_TOKENS,
    OCR_NUM_CTX,
    PLAIN_OCR_PROMPT,
    TYPHOON_OCR_PROMPT,
    OllamaOcr,
    clean_ocr_text,
    resolve_ocr_model,
)

PNG = b"\x89PNG\r\n\x1a\nfake image"


# ---------------------------------------------------------------- clean_ocr_text


def test_figure_descriptions_and_page_numbers_are_removed():
    reply = ("# ภูมิปัญญาท้องถิ่น\n<figure>\nภาพแสดงป่าไม้เขียวชอุ่ม มีต้นไม้หนาแน่น\n</figure>\n"
             "- ความรู้ของชาวบ้าน\n<page_number>14</page_number>")
    assert clean_ocr_text(reply) == "ภูมิปัญญาท้องถิ่น\n- ความรู้ของชาวบ้าน"


def test_a_photo_described_inside_figure_gives_no_text():
    assert clean_ocr_text("<figure>\nภาพแสดงป่าไม้เขียวชอุ่มที่หนาแน่น\n</figure>") == ""
    assert clean_ocr_text("<figure>ภาพอาหารไทย") == ""  # cut off before </figure>


@pytest.mark.parametrize("reply", [
    "NO_TEXT", "  NO_TEXT.  ", "No text.", "There is no text in this image.",
    "The image does not contain any text", "ไม่มีข้อความ", "```\n```", "",
])
def test_no_text_answers_become_empty(reply):
    assert clean_ocr_text(reply) == ""


def test_a_description_of_the_picture_is_dropped():
    assert clean_ocr_text("The image shows a dense green forest under a cloudy sky.") == ""
    # Text that merely mentions an image is kept.
    assert clean_ocr_text("Image processing pipeline") == "Image processing pipeline"


def test_html_tables_become_rows():
    reply = ("Process states\n<table><tr><th>State</th><th>Meaning</th></tr>"
             "<tr><td>Ready</td><td>waiting for the CPU</td></tr></table>")
    assert clean_ocr_text(reply) == ("Process states\nState | Meaning\n"
                                     "Ready | waiting for the CPU")


def test_markdown_marks_are_removed_and_list_items_kept():
    reply = ("## **Scheduling**\n* First-Come, First-Served\n+ Round Robin\n"
             "![diagram](x.png)\n```c\nint x = 0;\n```\n$O(n)$ time")
    assert clean_ocr_text(reply) == ("Scheduling\n- First-Come, First-Served\n- Round Robin\n"
                                     "int x = 0;\n$O(n)$ time")


def test_code_on_a_slide_keeps_its_brackets_and_underscores():
    reply = "```cpp\n#include <iostream>\ndef __init__(self):\n```\n<b>Note</b>: x < y"
    assert clean_ocr_text(reply) == "#include <iostream>\ndef __init__(self):\nNote: x < y"


def test_a_looping_line_is_cut():
    reply = "Process\n" + "ready queue\n" * 30 + "end"
    assert clean_ocr_text(reply).split("\n") == ["Process", "ready queue", "ready queue", "end"]


def test_no_text_token_after_text_is_dropped():
    assert clean_ocr_text("Chapter 2\nNO_TEXT") == "Chapter 2"


# ---------------------------------------------------------------- OllamaOcr


def _client(handler, model=None) -> OllamaOcr:
    """
    @param handler the MockTransport handler
    @param model the model, or None for the default
    @return a client talking to the mock
    """
    return OllamaOcr(model, "http://ollama.test", transport=httpx.MockTransport(handler))


def test_read_sends_the_image_and_the_model_prompt_and_cleans_the_reply():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={
            "model": DEFAULT_OCR_MODEL, "message": {"content": "Hello <figure>a dog</figure>"},
            "prompt_eval_count": 3100, "eval_count": 12, "load_duration": 2_000_000_000})

    result = _client(handler).read(PNG)
    assert result.text == "Hello" and result.raw == "Hello <figure>a dog</figure>"
    assert result.model == DEFAULT_OCR_MODEL
    assert result.prompt_tokens == 3100 and result.completion_tokens == 12 and result.load_s == 2.0
    message = seen["messages"][0]
    assert seen["model"] == DEFAULT_OCR_MODEL and seen["stream"] is False
    assert message["content"] == TYPHOON_OCR_PROMPT
    assert base64.b64decode(message["images"][0]) == PNG
    assert seen["options"]["num_ctx"] == OCR_NUM_CTX
    assert seen["options"]["num_predict"] == OCR_MAX_TOKENS
    assert seen["options"]["temperature"] == 0.1  # Typhoon OCR's model card


def test_general_vision_models_get_the_plain_prompt_and_aliases_resolve():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "NO_TEXT"}})

    result = _client(handler, "gemma").read(PNG)
    assert seen["model"] == "gemma3:4b" and seen["messages"][0]["content"] == PLAIN_OCR_PROMPT
    assert result.text == ""
    _client(handler, "some-other-vlm:1b").read(PNG)
    assert seen["model"] == "some-other-vlm:1b"
    assert seen["messages"][0]["content"] == PLAIN_OCR_PROMPT and "think" not in seen


def test_the_thinking_qwen_build_thinks_with_a_larger_budget():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "text", "thinking": "..."}})

    _client(handler, "qwen-vl").read(PNG)
    assert seen["think"] is True and seen["options"]["num_predict"] > OCR_MAX_TOKENS


def test_server_errors_and_a_missing_server_raise_llm_error():
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'x' not found"})

    with pytest.raises(LLMError, match="404: model 'x' not found"):
        _client(refuse, "x").read(PNG)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMError, match="is Ollama running"):
        _client(down).read(PNG)


def test_resolve_ocr_model():
    assert resolve_ocr_model(None) == DEFAULT_OCR_MODEL
    assert resolve_ocr_model("") == DEFAULT_OCR_MODEL
    assert resolve_ocr_model("typhoon-ocr") == "scb10x/typhoon-ocr1.5-3b"
    assert resolve_ocr_model("my-model") == "my-model"


def test_every_listed_model_has_a_prompt_and_every_alias_a_model():
    assert DEFAULT_OCR_MODEL in qocr.OCR_MODELS
    assert all(spec.prompt for spec in qocr.OCR_MODELS.values())
    assert set(qocr.OCR_ALIASES.values()) <= set(qocr.OCR_MODELS)


def test_a_reply_ollama_cut_off_for_repeating_itself_is_a_page_without_text():
    def looped(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={
            "error": "prediction aborted, token repeat limit reached"})

    result = _client(looped).read(PNG)
    assert result.text == "" and result.aborted is True and result.model == DEFAULT_OCR_MODEL


def test_reset_unloads_the_model():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(path=request.url.path, body=json.loads(request.content))
        return httpx.Response(200, json={"done": True})

    _client(handler).reset()
    assert seen == {"path": "/api/generate",
                    "body": {"model": DEFAULT_OCR_MODEL, "keep_alive": 0}}
