# Thai NLP report

A short report, written in Thai, on the NLP pipeline of Thai-QGen from start to end: text
extraction, OCR and normalisation, chunking and tokenization, retrieval, planning, generation and
checking, fine-tuning of the generator, and evaluation, with the measured numbers of each stage.
The web app, the API and deployment are left to the full specification in [docs/spec/](../spec/).

Each chapter is one Markdown file; `document.json` lists them in print order, together with the
title and the PDF name. The figures are in `figures/`. The PDF is printed by the same script as the
specification, `docs/spec/build/build_spec.py`, with `--doc docs/nlp-report`.

## Build

Run from the repository root:

```sh
uv run --group docs python docs/spec/build/build_spec.py --doc docs/nlp-report --draft          # docs/spec/build/out/Thai-QGen-NLP-report-draft.pdf
uv run --group docs python docs/spec/build/build_spec.py --doc docs/nlp-report --draft --check  # build the draft, then check it
uv run --group docs python docs/spec/build/build_spec.py --doc docs/nlp-report                  # docs/nlp-report/Thai-QGen-NLP-report.pdf
uv run --group docs python docs/spec/build/build_spec.py --doc docs/nlp-report --check          # check the final PDF
```

The final build also writes `Thai-QGen-NLP-report.toc.json` next to the PDF; `--check` needs it,
so it is committed with the PDF. The source rules, the directives and what `--check` verifies are
the same as for the specification (see [docs/spec/README.md](../spec/README.md)).

## Cover

The cover reads `docs/spec/cover.local.yaml`, the same git-ignored file as the specification
(copy `docs/spec/cover.example.yaml` to start one). Without it the cover shows the system name and
the document title only.

## Checks before committing

```sh
uv run python tools/check_privacy.py
uv run python tools/check_wording.py
```

The PDF has to stay under the 5 MB limit of `tools/check_privacy.py`; only the specification PDF
has a larger allowance. The Thai chapters (`NN-*.md`) are skipped by `tools/check_wording.py`
because the build checks their Thai wording; this README, the manifest and the figures are checked.
