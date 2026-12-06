# Thai specification

The software specification of Thai-QGen, written in Thai. Each chapter and appendix is one
Markdown file; `build/build_spec.py` joins them in the order listed in `document.json` and prints
a PDF with Microsoft Edge.

`document.json` is the document manifest: the title and version printed on the cover, the final
PDF name, the cover file, the chapter files in print order and the chapter-name prefixes whose
prose must not name configuration settings. The same script builds the Thai NLP report from
[docs/nlp-report/](../nlp-report/) with `--doc docs/nlp-report`; without `--doc` it builds this
folder.

The optional `typography` key of the manifest selects the fonts and the style sheet:

| Value | Text | Layout | Style sheet |
|---|---|---|---|
| `plex` (default) | IBM Plex Sans Thai, 11 pt | Left-aligned, the screen fonts of the web app | `build/print.css` |
| `sarabun` | TH Sarabun PSK, 16 pt; chapter titles 24 pt, sections 20 pt, subsections 18 pt, tables 14 pt | Thai distributed alignment, first-line indent, margins 30 mm left, 20 mm right, 25 mm top and bottom | `build/print-sarabun.css` |

This specification uses `sarabun`. The NLP report has no `typography` key and prints with `plex`.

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
- The IBM Plex fonts come from `frontend/public/fonts/` (IBM Plex Sans Thai and IBM Plex Mono,
  embedded as data URIs). The same `@font-face` rules are written into each SVG figure, because an
  SVG embedded as an image cannot use the page's fonts. Segoe UI Symbol (a Windows font) is the
  fallback for the few characters the text font lacks: Greek letters, square roots, norm bars and
  check boxes.
- The `sarabun` typography reads TH Sarabun PSK from the fonts installed on the build machine
  (`THSarabun.ttf`, `THSarabun Bold.ttf`, `THSarabun Italic.ttf`, `THSarabun BoldItalic.ttf`, in
  the Windows font folders or in the folder named by `QGEN_SYSTEM_FONTS`). The build stops with a
  message when one is missing. Code stays in IBM Plex Mono, because TH Sarabun PSK has no
  monospaced face. The text of each SVG figure is set in TH Sarabun PSK as well, with its font
  sizes multiplied by 1.35 so that labels keep their apparent size; monospaced labels are left as
  drawn.
- Synthetic bold is turned off (`font-synthesis-weight: none` or `font-synthesis: none`), because
  Chromium prints it as a Type3 font that has no text layer.
- Page breaks: a table row is never split, and a table that continues on the next page repeats its
  header row. A paragraph that introduces a table or a list stays on the page where that table or
  list starts (the build marks it with the class `keep-next`); so do a paragraph in front of a
  code block and a paragraph of at most 220 characters in front of a figure. A figure is never
  split and is at most 140 mm tall.
- Line breaks in the `sarabun` typography: short code in a table cell (up to 20 characters, no
  spaces) stays on one line. Longer code in a table, and code of more than 8 characters in a
  paragraph or a list, gets break points after a separator inside a name (`_`, `/`, `.`, `,`,
  `-`), so a narrow column breaks a path or a setting name between its parts and a paragraph line
  in front of a long code span is not stretched. Code never breaks before a port number, after
  `=`, or inside the dashes of an option. A table cell that holds at most 16 characters of plain
  text stays on one line in a table of up to 6 columns. A list item whose letters are mostly
  Latin (an English reference) is set flush left.
- Thai words: the line breaker of Chromium splits many Thai words in the middle. The build
  segments the text with PyThaiNLP (`newmm`) and keeps each word of 5 to 12 letters on one line
  (class `nb`), so a line breaks only between words. It does the same for the compounds of
  `THAI_COMPOUNDS` in `build_spec.py`, for a reference to a numbered chapter, table, figure,
  section or appendix with its number, for a requirement ID, and for a number with the unit or
  the counted noun that follows it ("8 GB", "30 วัน").
  The text itself is unchanged, so searching and copying from the PDF work as before.
- In code, a command-line option stays on one line with its dashes, and a network address with
  its port.
- The endpoint tables of the API appendix (the tables with an `operationId` column) have fixed
  column widths, wide enough for every operationId.
- The lists of contents, figures and tables: an entry too long for one line wraps before the
  page-number column, and its leader and page number sit on its last line.
- A code block of up to four lines is not split between two pages.
- A fenced code block indented under a list item is converted to an indented code block of that
  item before Python-Markdown runs, which reads a fence only at the left margin. The numbered
  list then continues after the block.
- TH Sarabun PSK draws small for its point size. `print-sarabun.css` therefore scales the two
  fallbacks with `size-adjust`: Segoe UI Symbol in running text to 72%, and TH Sarabun PSK for
  Thai characters inside code to 145%.
- A figure that does not fit under the text before it moves to the next page and leaves the rest
  of the page empty. In the chapters, the paragraphs that discuss a figure therefore come before
  it where that fills the page, and after it where the figure fits under its one-line
  introduction; a figure always stays in the section that mentions it.

## What `--check` verifies

- Page count, figure and table counts, unfilled placeholders, and that the contents titles and
  page numbers match the PDF outline.
- Every embedded font belongs to the document's typography: IBM Plex Sans Thai, IBM Plex Mono and
  Segoe UI Symbol for `plex`; TH Sarabun PSK, IBM Plex Mono and Segoe UI Symbol for `sarabun`. Any
  other font (an Arial fallback, a Type3 font) fails the check.
- For `sarabun`, the size the body text prints at (font size times the scale of the text matrix,
  read with PDFium): at least 15% of the text must print at 16 pt. Edge prints the whole document
  smaller when one element is wider than the text area, such as a table cell with a long string
  that cannot wrap, and every size in the PDF then shrinks by the same factor. `print-sarabun.css`
  lets code in table cells break at any character as a last resort for that reason.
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
