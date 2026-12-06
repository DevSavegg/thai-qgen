"""
Tests for qgen.extract's page-wise PDF reading: Thai repairs of PowerPoint exports, bullets,
slide decks (headings, footers, page numbers), OCR on/off/auto with a fake OCR client, photo
pages, image-only PDFs and progress. PDFs are built in backend/tests/pdf_fixtures.py. No network, no GPU.
"""

from __future__ import annotations

import pytest
from pdf_fixtures import FakeOcr, image_pdf, ocr_down, text_pdf, thai_type0_pdf

from qgen import extract as qextract
from qgen.extract import (
    NoTextLayerError,
    UnsupportedFileError,
    extract_bytes,
    pdf_text_layer,
    repair_thai_splits,
)
from qgen.text import chunk_lesson, normalize

SLIDE = (960, 540)
LONG = "Processes move between the ready, running and waiting states as the scheduler decides"


# ---------------------------------------------------------------- Thai repairs


@pytest.mark.parametrize("broken, fixed, kind", [
    ("น ามา", "นำมา", "sara_am"),           # NIKHAHIT glyph mapped to a space
    ("ท าเอง", "ทำเอง", "sara_am"),
    ("น ้า", "น้ำ", "sara_am"),              # the NIKHAHIT comes before the tone mark
    ("ระดับต ่า", "ระดับต่ำ", "sara_am"),
    ("เพร าะ", "เพราะ", "aa_space"),         # เ-า: a real SARA AA
    ("เข ้าใจ", "เข้าใจ", "aa_space"),
    ("ป่ า", "ป่า", "aa_space"),             # a tall consonant's tone glyph with a gap
    ("เป็ น", "เป็น", "mark_space"),         # MAITAIKHU never ends a syllable
    ("ตั ว", "ตัว", "mark_space"),
])
def test_repair_thai_splits(broken, fixed, kind):
    text, counts = repair_thai_splits(broken)
    assert normalize(text) == fixed
    assert counts == {kind: 1}


def test_repair_keeps_real_spaces_and_other_text():
    for text in ("ข้าว ปลา อาหาร", "สระ า", "Chapter 2 Sample", "น้ำ ไหล", "ก า"[0:1]):
        assert repair_thai_splits(text) == (text, {})


def test_repair_counts_several_kinds_in_one_page():
    text, counts = repair_thai_splits("น ามา เป็ น ป่ า")
    assert normalize(text) == "นำมา เป็น ป่า"
    assert counts == {"sara_am": 1, "aa_space": 1, "mark_space": 1}


def test_split_sara_am_in_a_pdf_text_layer_is_put_back():
    pdf = thai_type0_pdf([[list("การน ามาใช้"), list("น ้าตาล")]], {})
    document = extract_bytes(pdf, "food.pdf")
    assert document.text == "การนำมาใช้\nน้ำตาล" or document.text == "การนำมาใช้น้ำตาล"
    assert document.repairs == {"sara_am": 2}
    assert any("put back 2 Thai SARA AM" in warning for warning in document.warnings)


def test_a_font_whose_sara_aa_glyph_is_mapped_to_sara_am_gets_sara_aa_back():
    # PowerPoint: the zero-width NIKHAHIT glyph maps to a space, and the only SARA AA glyph to
    # SARA AM, so "วาง" reads "วำง" and a real SARA AM ("นำมา") reads "น ำมำ".
    texts = {"ZSP": " ", "AA?": "ำ"}
    line_1 = ["ว", "AA?", "ง", "จ", "AA?", "น"]                  # วางจาน
    line_2 = ["น", "ZSP", "AA?", "ม", "AA?"]                     # นำมา
    pdf = thai_type0_pdf([[line_1, line_2]], texts, widths={"ZSP": 0})
    layer, repairs, _ = pdf_text_layer(pdf)
    assert normalize(layer[0]).split("\n") == ["วางจาน", "นำมา"]
    # All four glyphs become SARA AA; the one after the NIKHAHIT space is then SARA AM again.
    assert repairs == {"sara_aa": 4, "sara_am": 1}


def test_the_sara_aa_fix_also_overrides_a_bfrange_mapping():
    texts = {"ZSP": " ", "AA?": "ำ"}
    pdf = thai_type0_pdf([[["ว", "AA?", "ง"], ["น", "ZSP", "AA?"]]], texts, widths={"ZSP": 0},
                         ranges=True)
    layer, repairs, _ = pdf_text_layer(pdf)
    assert normalize(layer[0]).split("\n") == ["วาง", "นำ"]
    assert repairs == {"sara_aa": 2, "sara_am": 1}


def test_a_font_with_both_glyphs_or_no_zero_width_space_is_left_alone():
    both = thai_type0_pdf([[["น", "ZSP", "AM", "ม", "AA"]]], {"ZSP": " ", "AM": "ำ",
                                                              "AA": "า"}, widths={"ZSP": 0})
    assert normalize(pdf_text_layer(both)[0][0]) == "นำมา"
    plain = thai_type0_pdf([[["ท", "AM"]]], {"AM": "ำ"})
    layer, repairs, _ = pdf_text_layer(plain)
    assert normalize(layer[0]) == "ทำ" and "sara_aa" not in repairs


# ---------------------------------------------------------------- bullets and slides


def test_glued_and_symbol_bullets_become_list_items():
    lines = ["Process elements", "•Identifier", "• State", "Priority",
             "-1 is not a bullet"]
    pdf = thai_type0_pdf([[list(line) for line in lines]], {})
    document = extract_bytes(pdf, "notes.pdf", ocr="never")
    assert document.text.split("\n") == ["Process elements", "- Identifier", "- State",
                                         "- Priority", "-1 is not a bullet"]


TOPICS = ["Process states", "Threads", "Scheduling", "Memory", "Deadlock", "Files", "Security",
          "Networking"]


def deck_pages(n: int, course_line: str | None = None) -> list[list[str]]:
    """
    @param n how many slides (at most len(TOPICS))
    @param course_line a header line on every slide, or None
    @return slides with a title and bullets, the footer "Chapter 2 Sample Topic <page>"
            in different places of the text order, the page number on a line of its own, and the
            course line
    """
    pages = []
    for number, topic in enumerate(TOPICS[:n], start=1):
        footer = f"Chapter 2 Sample Topic {number}"
        body = [topic, f"•{topic} has a first point", f"•{topic} has a second point"]
        page = [*body, footer, str(number)] if number % 2 else [str(number), body[0], footer,
                                                                 *body[1:]]
        if course_line:
            page.append(course_line)
        pages.append(page)
    return pages


def test_a_slide_deck_gets_a_heading_per_slide_and_loses_footers_and_page_numbers():
    document = extract_bytes(text_pdf(deck_pages(6, "Unit 3 Lecture Notes"), size=SLIDE),
                             "Unit_Ch2+Processes.pdf")
    assert document.slides is True
    assert document.title == "Unit Ch2 Processes"  # the file name, "_" and "+" as spaces
    assert "Chapter 2 Sample Topic" not in document.text
    assert "Unit 3 Lecture Notes" not in document.text
    blocks = document.text.split("\n\n")
    assert blocks[:2] == ["## Slide 1: Process states",
                          "- Process states has a first point\n"
                          "- Process states has a second point"]
    assert blocks[2] == "## Slide 2: Threads"
    assert not any(line.strip() in {str(n) for n in range(1, 7)}
                   for line in document.text.split("\n"))
    assert any("dropped 18 header/footer lines that repeat across slides" in warning
               for warning in document.warnings)


def test_numbered_lines_that_do_not_follow_the_page_number_stay():
    pages = [[f"Exercise {n % 3 + 1}", f"Write program {n} for the lab", "Lab work"]
             for n in range(1, 7)]
    document = extract_bytes(text_pdf(pages, size=SLIDE), "labs.pdf")
    assert "Exercise 1" in document.text and "Exercise 3" in document.text
    assert "Lab work" not in document.text  # the same line on every slide: a header


def test_chunks_of_a_deck_start_at_slide_headings():
    document = extract_bytes(text_pdf(deck_pages(8), size=SLIDE), "deck.pdf")
    chunks = chunk_lesson(document.text, "deck", "en", max_tokens=60, min_tokens=20)
    assert len(chunks) > 2
    assert all(chunk.text.startswith("## Slide") for chunk in chunks)
    assert all(chunk.heading.startswith("Slide") for chunk in chunks)


def test_a_presentation_program_makes_a_landscape_pdf_a_deck_even_with_long_pages():
    long_page = [LONG] * 40
    as_slides = extract_bytes(text_pdf([long_page, long_page], size=SLIDE,
                                       producer="Microsoft PowerPoint for Microsoft 365"),
                              "a.pdf")
    as_document = extract_bytes(text_pdf([long_page, long_page], size=SLIDE), "b.pdf")
    assert as_slides.slides and as_slides.text.startswith("## Slide 1")
    assert not as_document.slides and "## Slide" not in as_document.text


def test_portrait_documents_read_as_before():
    document = extract_bytes(text_pdf([["Plain report", LONG], ["Page two: " + LONG]]),
                             "report.pdf")
    assert not document.slides and document.title == "report"
    assert "## " not in document.text and document.text.startswith("Plain report")
    assert document.text.count(LONG) == 2
    assert [page.method for page in document.page_info] == ["text", "text"]


def test_a_long_first_line_is_body_text_not_a_title():
    title_long = "x" * 120
    document = extract_bytes(text_pdf([[title_long, "second line"], ["Short title", "body"]],
                                      size=SLIDE), "deck.pdf")
    assert document.text.startswith(f"## Slide 1\n\n{title_long}")
    assert "## Slide 2: Short title" in document.text


# ---------------------------------------------------------------- OCR modes


def photo_deck() -> bytes:
    """
    @return a 4-slide deck: two text slides, a slide that is a picture with a short caption in
            the text layer, and a photo with no text layer at all
    """
    pages = [["Thai food", "- Tom yum is a sour soup", "- Curry uses coconut milk"],
             ["Ingredients", "- Lemongrass and galangal", "- Fish sauce for salt"],
             ["Market photo"],
             []]
    return text_pdf(pages, size=SLIDE,
                    images={3: (0, 0, 960, 480), 4: (0, 0, 960, 540)})


def test_auto_reads_only_picture_pages_and_keeps_the_text_layer_lines():
    ocr = FakeOcr(["Market photo\nPrices: 10 baht a bunch",
                   "<figure>ภาพตลาดน้ำ มีเรือหลายลำ</figure>"])
    document = extract_bytes(photo_deck(), "food.pdf", ocr_client=ocr)
    assert len(ocr.images) == 2 and all(image.startswith(b"\x89PNG") for image in ocr.images)
    methods = [page.method for page in document.page_info]
    assert methods == ["text", "text", "ocr", "empty"]
    assert [page.needs_ocr for page in document.page_info] == [False, False, True, True]
    # The OCR copy of the caption is left out; the new line is added under the slide.
    assert "## Slide 3: Market photo\n\nPrices: 10 baht a bunch" in document.text
    assert document.text.count("Market photo") == 1
    assert "## Slide 4" not in document.text  # a photo gives no text and no heading
    page_3, page_4 = document.page_info[2], document.page_info[3]
    assert page_3.model == "fake-ocr" and page_3.ocr_seconds > 0 and page_3.ocr_chars > 0
    assert page_4.ocr_chars == 0 and page_4.chars == 0
    assert document.ocr_pages == [3] and document.ocr_model == "fake-ocr"
    assert "OCR found no text on page 4 (photos?)" in document.warnings
    assert not ocr.closed  # the caller's client stays open


def test_an_ocr_line_longer_than_the_text_layer_is_kept_even_if_it_starts_with_the_title():
    ocr = FakeOcr(["Market photo: the floating market opens at six in the morning", "NO_TEXT"])
    document = extract_bytes(photo_deck(), "food.pdf", ocr_client=ocr)
    assert ("## Slide 3: Market photo\n\nMarket photo: the floating market opens at six in the "
            "morning") in document.text
    assert qextract._merge_ocr_lines(["Market photo"], ["Markt photo", "Prices"]) == [
        "Market photo", "Prices"]  # a misread copy of the title is left out


def test_never_reads_no_picture_and_says_which_pages_could_be_read():
    ocr = FakeOcr(["should not be called"])
    document = extract_bytes(photo_deck(), "food.pdf", ocr="never", ocr_client=ocr)
    assert ocr.images == []
    assert [page.method for page in document.page_info] == ["text", "text", "text", "empty"]
    assert document.summary()["ocr_candidates"] == [3, 4]
    assert any("could be read with OCR (--ocr auto)" in warning for warning in document.warnings)


def test_always_reads_every_page_and_uses_the_ocr_text():
    replies = ["Thai food (OCR)", "", "Market photo (OCR)", ""]
    ocr = FakeOcr(reply_for=lambda number: replies[number])
    document = extract_bytes(photo_deck(), "food.pdf", ocr="always", ocr_client=ocr)
    assert len(ocr.images) == 4
    assert [page.method for page in document.page_info] == ["ocr", "text", "ocr", "empty"]
    assert "## Slide 1\n\nThai food (OCR)" in document.text  # its only line stays text
    assert "Tom yum" not in document.text           # replaced by the OCR text
    assert "Lemongrass and galangal" in document.text  # OCR found nothing: text layer kept


def test_blank_pages_without_pictures_are_not_sent_to_ocr():
    ocr = FakeOcr(["x"])
    document = extract_bytes(text_pdf([[LONG], [], [LONG + " again"]]), "doc.pdf", ocr_client=ocr)
    assert ocr.images == [] and [p.method for p in document.page_info] == ["text", "empty",
                                                                          "text"]


def test_an_image_only_deck_is_read_with_ocr_with_progress():
    replies = ["Scheduling\n* Round Robin gives each process a time slice",
               "<figure>a photo</figure>",
               "Deadlock\n* Four conditions must hold at once"]
    ocr = FakeOcr(replies)
    progress = []
    document = extract_bytes(image_pdf(3), "scan.pdf", ocr_client=ocr,
                             on_progress=lambda done, total, message: progress.append(
                                 (done, total)))
    assert document.slides is True
    assert [page.method for page in document.page_info] == ["ocr", "empty", "ocr"]
    assert all(page.text_chars == 0 and page.image_share > 0.99 for page in document.page_info)
    assert document.text == ("## Slide 1: Scheduling\n\n- Round Robin gives each process a time "
                             "slice\n\n## Slide 3: Deadlock\n\n- Four conditions must hold at once")
    assert progress == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert document.pages_without_text == [2] and document.text_page_share == pytest.approx(2 / 3)


def test_an_image_only_pdf_without_ocr_says_ocr_would_read_it():
    with pytest.raises(NoTextLayerError, match="3 of them are pictures") as caught:
        extract_bytes(image_pdf(3), "scan.pdf", ocr="never")
    assert caught.value.ocr_pages == [1, 2, 3]
    assert isinstance(caught.value, UnsupportedFileError)


def test_ocr_that_finds_no_text_anywhere_is_an_unsupported_file():
    with pytest.raises(UnsupportedFileError, match="OCR found no text"):
        extract_bytes(image_pdf(2), "photos.pdf", ocr_client=FakeOcr(["NO_TEXT"]))


def test_a_server_that_is_down_stops_ocr_after_two_failures():
    ocr = ocr_down()
    document = extract_bytes(photo_deck(), "food.pdf", ocr_client=ocr)
    assert len(ocr.images) == 2  # pages 3 and 4: both fail, nothing left to skip
    assert [page.method for page in document.page_info] == ["text", "text", "text", "empty"]
    assert "Market photo" in document.text  # page 3 keeps its text layer
    assert all(page.error for page in document.page_info[2:])
    assert any(warning.startswith("OCR failed on pages 3-4 (LLMError") for warning in
               document.warnings)
    with pytest.raises(NoTextLayerError, match="OCR failed"):
        extract_bytes(image_pdf(4), "scan.pdf", ocr_client=ocr_down())
    many = ocr_down()
    with pytest.raises(NoTextLayerError):
        extract_bytes(image_pdf(5), "scan.pdf", ocr_client=many)
    assert len(many.images) == qextract.PDF_OCR_MAX_FAILURES  # the rest were skipped


def test_a_default_client_is_made_only_when_a_page_needs_it_and_closed(monkeypatch):
    made = []

    class Recording(FakeOcr):
        def __init__(self, model=None):
            super().__init__(["Prices: 10 baht"], model=model or "default-model")
            made.append(self)

    monkeypatch.setattr(qextract, "OllamaOcr", Recording)
    extract_bytes(text_pdf([[LONG]]), "doc.pdf")
    assert made == []
    document = extract_bytes(photo_deck(), "food.pdf", ocr_model="some-vlm")
    assert len(made) == 1 and made[0].model == "some-vlm" and made[0].closed
    assert document.ocr_model == "some-vlm"


def test_an_unknown_ocr_mode_is_refused():
    with pytest.raises(ValueError, match="ocr must be one of"):
        extract_bytes(text_pdf([[LONG]]), "doc.pdf", ocr="sometimes")


def test_summary_is_json_ready_and_counts_pages():
    import json

    ocr = FakeOcr(["Market photo\nPrices: 10 baht a bunch", "NO_TEXT"])
    summary = extract_bytes(photo_deck(), "food.pdf", ocr_client=ocr).summary()
    assert json.loads(json.dumps(summary)) == summary
    assert (summary["pages"], summary["text_pages"], summary["ocr_pages"],
            summary["empty_pages"]) == (4, 2, 1, 1)
    assert summary["slides"] is True and summary["ocr"] == "auto"
    assert summary["page_info"][2]["method"] == "ocr"
    assert summary["page_info"][2]["image_share"] == pytest.approx(0.889, abs=0.001)


def test_a_code_comment_on_a_slide_does_not_become_a_heading():
    pages = [["Feature store", "# inference path", "row = store.get(key)"],
             ["Next slide", "## also not a heading", "more text here"]]
    document = extract_bytes(text_pdf(pages, size=SLIDE), "deck.pdf")
    assert "#inference path" in document.text and "##also not a heading" in document.text
    chunks = chunk_lesson(document.text, "d", "en", max_tokens=1200, min_tokens=1)
    assert [chunk.heading for chunk in chunks] == ["Slide 1: Feature store", "Slide 2: Next slide"]


def test_a_short_page_whose_text_ocr_read_is_not_called_a_photo():
    ocr = FakeOcr(["Market photo", "NO_TEXT"])  # page 3: OCR reads only the caption again
    document = extract_bytes(photo_deck(), "food.pdf", ocr_client=ocr)
    assert "OCR found no text on page 4 (photos?)" in document.warnings
    assert not any("page 3" in warning for warning in document.warnings)
    assert document.page_info[2].method == "text" and document.page_info[2].ocr_chars > 0


def test_a_slide_with_one_line_keeps_it_as_text_and_wrapped_bullets_join():
    pages = [["Topic one"],
             ["Section heading", "- First bullet wraps onto", "the next line",
              "- Next bullet starts here", "Capitalized line stays apart"]]
    document = extract_bytes(text_pdf(pages, size=SLIDE), "deck.pdf")
    assert document.text.startswith("## Slide 1\n\nTopic one\n\n## Slide 2: Section heading")
    assert "- First bullet wraps onto the next line\n- Next bullet starts here\n" in document.text
    assert document.text.endswith("Capitalized line stays apart")


def test_cut_off_replies_in_a_row_reload_the_model_and_read_the_page_again():
    from pdf_fixtures import CUT_OFF

    replies = [CUT_OFF, CUT_OFF, "Page two text after a reload", "Page three text",
               "Page four text"]
    ocr = FakeOcr(reply_for=lambda number: replies[min(number, len(replies) - 1)])
    document = extract_bytes(image_pdf(4), "scan.pdf", ocr_client=ocr)
    assert ocr.resets == 1 and len(ocr.images) == 5
    assert [page.cut_off for page in document.page_info] == [True, False, False, False]
    assert [page.method for page in document.page_info] == ["empty", "ocr", "ocr", "ocr"]
    assert "Page two text after a reload" in document.text
    assert document.summary()["ocr_cut_off"] == 1
    assert any(w.startswith("Ollama cut off the OCR reply on page 1") for w in document.warnings)
    assert not any("photos?" in warning for warning in document.warnings)


def test_when_every_reply_is_cut_off_the_error_says_to_restart_ollama():
    from pdf_fixtures import CUT_OFF

    ocr = FakeOcr([CUT_OFF])
    with pytest.raises(UnsupportedFileError, match="cut off every OCR reply.*restart Ollama"):
        extract_bytes(image_pdf(3), "scan.pdf", ocr_client=ocr)
    assert ocr.resets == 2  # after pages 2 and 3, each read once more
    deck = extract_bytes(photo_deck(), "food.pdf", ocr_client=FakeOcr([CUT_OFF]))
    assert any("cut off the OCR reply on pages 3-4" in w for w in deck.warnings)
