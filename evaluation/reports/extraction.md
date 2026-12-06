# PDF extraction on a private slide-deck corpus

Written by `evaluation/eval_extract.py` from `runs/extract-eval/results.json`. The decks are lecture slide decks (Thai and English; private, not distributed), named here by anonymised ids; all models ran locally (pypdf, pypdfium2, Ollama on an RTX 4060 8 GB shared with other processes). No deck text is quoted here.

## OCR models

Sample: 12 Thai and 15 English text pages (at least 150 characters of text layer, no large picture, checked by eye) and 11 photo-only pages, rendered at 150 dpi. CER is the edit distance to the page's text layer (after the Thai repairs) over its length, both without whitespace and bullet marks; reading order counts, so a table or a two-column slide read in another order costs CER without losing text. Word F1 compares the two bags of words (newmm for Thai) and ignores order. Seconds are the median per text page without model loading. Photo pages: how many of the photo-only pages got any text after `clean_ocr_text` (and in the raw reply). Cut off: replies Ollama stopped for repeating themselves (text pages + photo pages); they count as pages without text.

| model | pages th / en / photo | CER th (median / mean) | CER en (median / mean) | word F1 th | word F1 en | s/page (median) | photo pages with text (raw) | cut off | VRAM loaded |
|---|---|---|---|---|---|---|---|---|---|
| scb10x/typhoon-ocr1.5-3b (default) | 12 / 15 / 11 | 0.037 / 0.140 | 0.007 / 0.061 | 0.967 | 0.964 | 6.1 | 3 of 11 (10) | 0 + 1 | 2.92 of 2.92 GB |
| gemma3:4b | 12 / 15 / 11 | 0.409 / 0.418 | 0.003 / 0.085 | 0.623 | 0.970 | 2.0 | 0 of 11 (0) | 0 + 0 | 2.88 of 2.88 GB |
| glm-ocr:q8_0 | 4 / 4 / 4 | 0.580 / 1.954 | 0.154 / 0.203 | 0.281 | 0.875 | 2.4 | 0 of 4 (0) | 0 + 0 | 1.76 of 1.76 GB |
| qwen3-vl:2b | 1 / 1 / 1 | 1.000 / 1.000 | 1.000 / 1.000 | 0.000 | 0.000 | 44.9 | 0 of 1 (0) | 0 + 0 | - |

## Rendering resolution (scb10x/typhoon-ocr1.5-3b)

| dpi | CER th (median) | CER en (median) | word F1 th | word F1 en | s/page | prompt tokens (median) |
|---|---|---|---|---|---|---|
| 100 | 0.092 | 0.021 | 0.946 | 0.909 | 2.7 | 1504 |
| 150 | 0.077 | 0.021 | 0.951 | 0.909 | 7.0 | 3016 |
| 200 | 0.066 | 0.021 | 0.951 | 0.909 | 8.9 | 4239 |

## Every deck

Read as `qgen chunk/ingest/generate` read them: `--ocr auto`, OCR model `scb10x/typhoon-ocr1.5-3b` at 150 dpi. A page goes to OCR when its text layer has fewer than 40 characters (`PDF_OCR_MAX_TEXT_CHARS`) and a picture covers at least 10% of it (`PDF_OCR_MIN_IMAGE_SHARE`). OCR pages: pages whose text came (partly) from OCR; empty: no text after OCR (photos, blank slides); OCR found nothing: OCR pages without text, of which cut off: replies Ollama stopped for repeating themselves (after one reload and second read). Thai repairs: split SARA AM put back / SARA AA from a font that maps it to SARA AM / spaces closed inside a syllable / unmapped glyphs restored. Text s: reading the text layer (pypdf, repairs, layout); OCR s: the OCR calls.

| deck | lang | pages | text | to OCR | OCR | empty | under 40 chars | OCR found nothing | Thai repairs (AM / AA / spaces / glyphs) | characters | text s | OCR s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deck-01 | en | 60 | 56 | 4 | 4 | 0 | 4 | 0 | 0 / 0 / 0 / 0 | 28,417 | 1.2 | 34.4 |
| deck-02 | th | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 2 / 0 / 0 / 0 | 1,099 | 0.0 | 0 |
| deck-03 | en | 6 | 4 | 2 | 2 | 0 | 2 | 0 | 0 / 0 / 0 / 0 | 2,318 | 0.1 | 10.6 |
| deck-04 | th | 67 | 62 | 3 | 3 | 2 | 6 | 0 | 69 / 0 / 57 / 0 | 16,053 | 0.7 | 14.2 |
| deck-05 | en | 76 | 76 | 0 | 0 | 0 | 1 | 0 | 0 / 0 / 0 / 0 | 40,500 | 1.1 | 0 |
| deck-06 | en | 44 | 38 | 6 | 6 | 0 | 6 | 0 | 0 / 0 / 0 / 0 | 27,157 | 0.9 | 53.4 |
| deck-07 | en | 58 | 54 | 4 | 4 | 0 | 4 | 0 | 0 / 0 / 0 / 0 | 25,512 | 0.8 | 20.1 |
| deck-08 | en | 82 | 78 | 5 | 4 | 0 | 5 | 0 | 0 / 0 / 0 / 0 | 22,221 | 0.9 | 36.8 |
| deck-09 | en | 54 | 50 | 5 | 4 | 0 | 5 | 0 | 0 / 0 / 0 / 0 | 19,765 | 0.8 | 25.0 |
| deck-10 | en | 92 | 87 | 5 | 5 | 0 | 5 | 0 | 0 / 0 / 1 / 0 | 47,790 | 5.3 | 71.7 |
| deck-11 | en | 47 | 46 | 1 | 1 | 0 | 1 | 0 | 0 / 0 / 0 / 0 | 17,956 | 0.7 | 6.1 |
| deck-12 | en | 93 | 93 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 1 / 0 | 42,636 | 2.7 | 0 |
| deck-13 | en | 63 | 62 | 1 | 1 | 0 | 1 | 0 | 0 / 0 / 0 / 0 | 22,766 | 3.4 | 9.9 |
| deck-14 | en | 57 | 52 | 5 | 5 | 0 | 5 | 0 | 0 / 0 / 0 / 0 | 26,342 | 2.8 | 70.4 |
| deck-15 | en | 51 | 44 | 7 | 7 | 0 | 7 | 0 | 0 / 0 / 0 / 0 | 18,839 | 1.3 | 63.3 |
| deck-16 | th | 15 | 12 | 5 | 1 | 2 | 6 | 2 | 27 / 0 / 5 / 0 | 4,182 | 1.1 | 42.6 |
| deck-17 | th | 20 | 15 | 6 | 5 | 0 | 6 | 0 | 0 / 0 / 0 / 0 | 9,332 | 1.4 | 113.9 |
| deck-18 | th | 49 | 36 | 19 | 7 | 6 | 21 | 7 (4 cut off) | 73 / 31 / 8 / 0 | 8,843 | 3.2 | 237.1 |
| deck-19 | th | 39 | 25 | 15 | 4 | 10 | 15 | 11 (7 cut off) | 59 / 51 / 6 / 0 | 8,142 | 3.1 | 196.2 |
| deck-20 | th | 42 | 24 | 20 | 7 | 11 | 20 | 11 (1 cut off) | 80 / 0 / 2 / 0 | 10,699 | 3.7 | 329.7 |
| deck-21 | th | 39 | 33 | 10 | 1 | 5 | 10 | 5 (1 cut off) | 58 / 0 / 3 / 0 | 9,850 | 1.9 | 120.5 |
| deck-22 | th | 20 | 18 | 3 | 1 | 1 | 3 | 2 (1 cut off) | 26 / 0 / 1 / 0 | 5,762 | 0.6 | 52.4 |
| **all 22 decks** | | 1082 | 973 | 126 | 72 | 37 | 133 | 38 | 394 / 82 / 84 / 0 | 416,181 | 37.7 | 1508.3 |

## Image-only decks

Copies of 3 decks with every page saved as a picture at 150 dpi (`runs/extract-eval/raster/`, not in git), read with `--ocr auto` and `scb10x/typhoon-ocr1.5-3b`. CER, word F1 and word recall compare each page's OCR text with the original deck's text layer (pages with at least 20 characters). Recall is the share of the text layer's words OCR found; OCR also reads text inside pictures that the text layer never had, which costs CER and F1 but not recall. Characters: the lesson text from the image-only copy, and from the original deck.

| deck | lang | pages | OCR pages | empty | characters (original) | CER (median) | word F1 (mean) | word recall (mean) | OCR s | s/page |
|---|---|---|---|---|---|---|---|---|---|---|
| deck-16 | th | 15 | 13 | 2 | 4,185 (3,923) | 0.007 | 0.979 | 0.977 | 121.1 | 8.1 |
| deck-22 | th | 20 | 19 | 1 | 5,705 (5,150) | 0.005 | 0.945 | 0.933 | 145.1 | 7.3 |
| deck-02 | en | 8 | 8 | 0 | 3,567 (1,099) | 2.868 | 0.593 | 0.943 | 39.7 | 5.0 |

## What the numbers mean for our defaults

- **OCR model: `scb10x/typhoon-ocr1.5-3b` is the default** (`qgen.ocr.DEFAULT_OCR_MODEL`). Median CER 0.037 on Thai pages (rank 1 of 4) and 0.007 on English pages (rank 2 of 4), word F1 0.967 / 0.964; it kept text on 3 of 11 photo-only pages: 10 raw replies only described the photo inside `<figure>` (removed by `clean_ocr_text`) and Ollama cut off 1 looping description(s). Read by eye, the kept lines are a logo present in the photo, a mark too small to read, and one invented line: web photos carry logos and watermarks that OCR reads as text, and Typhoon OCR now and then adds a short line of its own. Thai is where the models differ; on English every candidate that answers is close.
- `gemma3:4b`: median CER 0.409 Thai / 0.003 English on 12 + 15 pages, 2.0 s per page, text on 0 of 11 photo pages. Usable with `--ocr-model gemma3:4b`.
- `glm-ocr:q8_0`: median CER 0.580 Thai / 0.154 English on 4 + 4 pages, 2.4 s per page, text on 0 of 4 photo pages. Usable with `--ocr-model glm-ocr:q8_0`.
- `qwen3-vl:2b` answered no text on any of its 2 text pages (44.9 s per page): Ollama's `qwen3-vl:2b` is the thinking build, ignores `"think": false`, and thought through its whole token budget. Not usable for OCR; the instruct build would need another pull.
- **Rendering at `PDF_OCR_DPI` = 150**: 100 dpi: CER 0.092 th / 0.021 en, 2.7 s; 150 dpi: CER 0.077 th / 0.021 en, 7.0 s; 200 dpi: CER 0.066 th / 0.021 en, 8.9 s. 100 dpi loses Thai detail; 200 dpi's gain is within the noise of so few pages and costs 40% more image tokens, and 150 dpi is closest to the 1,800-pixel pages Typhoon OCR is trained on. (The 150 dpi seconds include pages read while another process held most of the GPU; the prompt tokens are the fair cost.)
- **Which pages get OCR (`auto`)**: 126 of 1082 pages (12%) on 22 decks; OCR added text on 72 of them and found nothing on 38 (photos, which stay empty). The OCR calls took 1508 s against 38 s for every text layer: OCR is where the time goes, which is why only pictures with almost no text layer go to it.
- **Thai repairs** on the text layer: 394 SARA AM put back, 82 SARA AA from fonts that map it to SARA AM, 84 gaps closed inside syllables. Without them every SARA AM in these PowerPoint exports reads as a space plus SARA AA, and two decks read SARA AM for every SARA AA on whole slides.
- **Image-only PDFs** (the worst case): deck-16: OCR recovered 0.977 of the text layer's words (median CER 0.007) at 8.1 s per page; deck-22: OCR recovered 0.933 of the text layer's words (median CER 0.005) at 7.3 s per page; deck-02: OCR recovered 0.943 of the text layer's words (median CER 2.868) at 5.0 s per page.
- Seconds depend on what else uses the GPU: it was shared with other processes during these runs (per-page times from a few seconds to several minutes for the same model). Compare models by their medians, not single pages.
