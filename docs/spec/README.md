# Thai specification

The software specification of Thai-QGen, written in Thai. Each chapter and appendix is one
Markdown file; `build/build_spec.py` joins them in the order listed in `document.json` and prints
a PDF with Microsoft Edge.

`document.json` is the document manifest: the title and version printed on the cover, the final
PDF name, the cover file, the chapter files in print order and the chapter-name prefixes whose
prose must not name configuration settings. The same script builds the Thai NLP report from
[docs/nlp-report/](../nlp-report/) with `--doc docs/nlp-report`; without `--doc` it builds this
folder.

## Build

```sh
uv run --group docs python docs/spec/build/build_spec.py --draft          # docs/spec/build/out/Thai-QGen-spec-draft.pdf
uv run --group docs python docs/spec/build/build_spec.py --draft --check  # build the draft, then check it
uv run --group docs python docs/spec/build/build_spec.py                  # docs/spec/Thai-QGen-spec.pdf
uv run --group docs python docs/spec/build/build_spec.py --check          # check the final PDF
```

- The final build refuses to run while any `{{metric:<report>#<key>}}` placeholder is unfilled.
  The draft build shows placeholders in yellow and lists them at the end of its output.
- Edge comes from `--edge`, then `QGEN_EDGE`, then the standard install path.
- Fonts come from `frontend/public/fonts/` (IBM Plex Sans Thai and IBM Plex Mono, embedded as
  data URIs). The same `@font-face` rules are written into each SVG figure, because an SVG
  embedded as an image cannot use the page's fonts. Segoe UI Symbol (a Windows font) is the
  fallback for the few characters Plex lacks: Greek letters, square roots, norm bars and check
  boxes.
- Synthetic bold is turned off (`font-synthesis-weight: none`), because Chromium prints it as a
  Type3 font that has no text layer.

## What `--check` verifies

- Page count, figure and table counts, unfilled placeholders, and that the contents titles and
  page numbers match the PDF outline.
- Every embedded font is IBM Plex Sans Thai, IBM Plex Mono or Segoe UI Symbol; any other font
  (an Arial fallback, a Type3 font) fails the check.
- The Thai text layer, read with PDFium (pypdfium2): no U+FFFD characters, the counts of mai ek,
  mai tho, mai taikhu and sara am reach at least 95% of the counts in the Markdown sources, and a
  PDFium search for a few common Thai words finds at least 95% of their source occurrences.
- Chromium writes Thai clusters whose glyphs do not map one to one to characters (sara am, Plex
  vowel and tone-mark ligatures) as ActualText spans. PDFium, Acrobat and PyMuPDF read these
  spans; pypdf and pdftotext do not, so their counts are printed for information only. PDFium's
  plain-text copy adds a space after sara am in most cases (`คำ ถาม`), so Thai text copied out of
  the PDF through PDFium has broken words. Search is not affected. Copying from Acrobat has not
  been tested.
- The cover reads `cover.local.yaml` when it exists. Copy `cover.example.yaml` to start one; the
  local file is git-ignored.

## Contents file

The final build also writes `Thai-QGen-spec.toc.json` next to the PDF: the printed contents
entries with their page numbers. `--check` reads it to compare the contents pages with the PDF
outline and fails when the file is missing, so it is committed together with the PDF.

## PDF size

`Thai-QGen-spec.pdf` is larger than the 5 MB limit that `tools/check_privacy.py` sets for files in
the repository. The script names this one file as the
recorded exception (`SPEC_PDF`) and allows it up to 15 MB.

## Source rules the build checks

- Every SVG in `figures/` parses and starts with `<title>` and `<desc>`.
- Figure and table captions are numbered in order per chapter, each label is mentioned in the
  text before its caption, and a figure file name matches its number (`fig-05-03-*.svg` is
  รูปที่ 5.3).
- The prose has no em dashes, no singular author voice and no Thai transliteration of "model"
  or "pipeline".

## Directives

- `<!-- prompt: qgen.prompts.FULL_SYSTEM_PROMPT -->` inserts the text of a prompt constant from
  `backend/qgen`.
- `<!-- endpoints -->` inserts the endpoint tables generated from `docs/api/openapi.yaml`.
- `{{cover:field}}` inserts a value from the cover file.
- `{{metric:<report>#<key>}}` marks a number that an evaluation report will supply.

Every number in the chapters is filled in; chapter 9's last table lists the report and section
each one comes from. A new placeholder makes the final build fail until it is filled.

## Screenshots

The `fig-07-*-screen-*.png` figures and `docs/images/question-set.png` come from
`frontend/e2e/spec-screenshots.spec.ts`, run against a demo library that holds only the two sample
lessons (`data/test/lessons/*-photosynthesis.json`), never a library with private material:

```sh
uv run qgen serve --library-dir runs/spec-demo --port 8011    # create the owner, add both sample
                                                              # lessons, make one set per language
cd frontend
SPEC_SCREENSHOTS=1 E2E_BASE_URL=http://127.0.0.1:8011 E2E_USERNAME=<owner> E2E_PASSWORD=<password>   npx playwright test e2e/spec-screenshots.spec.ts
```

The spec captures 1440 x 900 pixels in Edge with the Motion switch off: every page in the light
theme, and the practice page in the dark theme. Without `SPEC_SCREENSHOTS` its tests are skipped,
so the normal end-to-end run never rewrites the images. The result chart `fig-09-01-pass-rates.svg`
is hand-authored from the numbers in table 9.3.
