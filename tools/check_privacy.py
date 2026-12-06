"""
Repository privacy gate: fails when a file that git would publish leaks private data.

The files checked are every tracked or staged file plus every untracked file that git does not
ignore (`git ls-files --cached --others --exclude-standard`), so the check also works before the
first commit. A file fails when it:

- sits under a git-ignored data path (testsets/, data/library/, data/sft/, runs/, .env) or is one
  of the local files that hold private data (evaluation/decks.local.json, the deny-list itself);
- is larger than MAX_BYTES (the specification PDF may reach MAX_SPEC_PDF_BYTES);
- is a model weight or cache file by its extension (MODEL_SUFFIXES);
- contains a secret shape (an OpenAI-style `sk-` key, a RunPod `rpa_` key, a Hugging Face `hf_`
  token, a PEM block);
- contains a machine path (a folder under a Windows user profile, or a folder on a G: drive);
- is a notebook (.ipynb) with saved cell outputs: a run prints folders of the machine it ran on
  and whatever the cells displayed, so a notebook is committed cleared;
- contains a string from the local deny-list, tools/privacy_denylist.local.txt (git-ignored; one
  entry per line, lines starting with `#` are comments). It holds private deck prefixes, course
  codes and personal names, so the list itself is never published. Entries match
  case-insensitively; an entry that starts or ends with an ASCII letter or digit must not touch
  another one there, so a short code does not match inside a hash or a longer word.

The content rules read a PDF through its extracted page text and its metadata, not its raw bytes:
compressed streams decoded as text produce chance matches for short entries and drive prefixes.
Line numbers in PDF findings count lines of the extracted text.

A line that has to name such a shape on purpose (a lint rule, a test fixture) carries the marker
ALLOW_MARKER; the content rules skip that line.

Run it from anywhere inside the repository:

    uv run python tools/check_privacy.py

It prints one line per finding (path, rule, line number; never the matched text) and exits with
1 when there is any finding, 0 otherwise.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
"""The repository root (this file lives in tools/)."""

DENYLIST_PATH = "tools/privacy_denylist.local.txt"
"""Repository path of the local deny-list; git-ignored, absent on a fresh clone."""

MAX_BYTES = 5 * 1024 * 1024
"""Largest file allowed in the repository (5 MB)."""

SPEC_PDF = "docs/spec/Thai-QGen-spec.pdf"
"""The one file allowed past MAX_BYTES, by repository path. The typeset specification, with its
embedded screenshots and figures, is larger than 5 MB; this is the one recorded exception to the
5 MB rule."""

MAX_SPEC_PDF_BYTES = 15 * 1024 * 1024
"""Largest size allowed for SPEC_PDF (15 MB)."""

PRIVATE_PREFIXES = ("testsets/", "data/library/", "data/sft/", "runs/")
"""Folders whose content must never be committed (repository paths, forward slashes)."""

PRIVATE_FILES = (".env", "evaluation/decks.local.json", DENYLIST_PATH, "docs/spec/cover.local.yaml")
"""Single files that hold secrets or private names."""

MODEL_SUFFIXES = (".bin", ".pt", ".pth", ".onnx", ".safetensors", ".gguf")
"""File extensions of model weights and model caches, which are never committed."""

ALLOW_MARKER = "privacy-check: allow"
"""Marker that exempts one line from the content rules."""

SEP = r"(?:/|\\{1,2})"
"""A path separator: a slash, a backslash, or a backslash escaped in source code."""

SECRET_PATTERNS = (
    ("secret: sk- key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
    ("secret: RunPod key", re.compile(r"\brpa_[A-Za-z0-9]{16,}")),
    ("secret: Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("secret: PEM block", re.compile(r"-{5}BEGIN")),
)
"""(rule name, pattern) pairs for credential shapes. The RunPod pattern asks for 16 characters
after the prefix so that prose naming the prefix does not fail."""

MACHINE_PATH_PATTERNS = (
    ("machine path: Windows user folder",
     re.compile(rf"\b[A-Za-z]:{SEP}Users{SEP}[\w.~-]", re.IGNORECASE)),
    ("machine path: Windows user folder", re.compile(r"(?<![\w.])/[a-z]/Users/[\w.~-]")),
    ("machine path: G: drive", re.compile(rf"\bG:{SEP}[\w.~-]")),
)
"""(rule name, pattern) pairs for paths that only exist on one machine. Each needs a folder name
after the root, so a lint rule that names the bare prefix does not fail."""


@dataclass(frozen=True)
class Finding:
    """
    One reason a file must not be published.

    Fields:
    - path: the repository path, with forward slashes
    - rule: which rule failed, in words
    - line: the 1-based line of the first match, or 0 for rules about the whole file
    """

    path: str
    rule: str
    line: int = 0

    def __str__(self) -> str:
        """
        Formats the finding as `path:line: rule` (no line part for whole-file rules).

        @return the one-line description printed by the command
        """
        where = f"{self.path}:{self.line}" if self.line else self.path
        return f"{where}: {self.rule}"


def git_files(root: Path) -> list[str]:
    """
    Lists the files git would publish: tracked or staged, plus untracked files not ignored.

    @param root the repository root
    @return repository paths with forward slashes, sorted, without duplicates
    @throws RuntimeError if git fails (for example when root is not inside a repository)
    """
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root, capture_output=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {result.stderr.decode(errors='replace').strip()}")
    return sorted({name for name in result.stdout.decode("utf-8").split("\0") if name})


def load_denylist(path: Path) -> list[str]:
    """
    Reads the deny-list: one entry per line; blank lines and lines starting with `#` are skipped.

    @param path the deny-list file
    @return the entries, case-folded and stripped; empty when the file does not exist
    """
    if not path.is_file():
        return []
    lines = (line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines())
    return [line.casefold() for line in lines if line and not line.startswith("#")]


def path_findings(path: str, size: int) -> list[Finding]:
    """
    Applies the rules that depend on a file's path and size only.

    @param path the repository path, with forward slashes
    @param size the file size in bytes
    @return the findings for this file (empty when it passes)
    """
    findings = []
    if path in PRIVATE_FILES or path.startswith(PRIVATE_PREFIXES):
        findings.append(Finding(path, "private data path (git-ignored data or a local file)"))
    if path.lower().endswith(MODEL_SUFFIXES):
        findings.append(Finding(path, "model weight or cache file"))
    limit = MAX_SPEC_PDF_BYTES if path == SPEC_PDF else MAX_BYTES
    if size > limit:
        findings.append(Finding(path, f"file is {size / 2**20:.1f} MB, over {limit // 2**20} MB"))
    return findings


def _line_at(text: str, offset: int) -> tuple[int, str]:
    """
    Finds the line that holds a character offset.

    @param text the whole file
    @param offset a character offset into text
    @return the 1-based line number and the text of that line
    """
    start = text.rfind("\n", 0, offset) + 1
    end = text.find("\n", offset)
    return text.count("\n", 0, offset) + 1, text[start:end if end >= 0 else len(text)]


def _first_unmarked(text: str, offsets) -> int:
    """
    Returns the line of the first offset whose line does not carry ALLOW_MARKER.

    @param text the whole file
    @param offsets match offsets in increasing order
    @return a 1-based line number, or 0 when every match is on a marked line
    """
    for offset in offsets:
        number, line = _line_at(text, offset)
        if ALLOW_MARKER not in line:
            return number
    return 0


@functools.lru_cache(maxsize=None)
def denylist_pattern(entry: str) -> re.Pattern[str]:
    """
    Builds the pattern for one deny-list entry.

    The entry matches case-insensitively. At an end where the entry has an ASCII letter or digit,
    the neighbouring character must not be one, so "ab12" does not match inside "9fab12c" but
    does match in "ab12_week1.pdf". Thai text has no spaces between words, so an end with a Thai
    character matches anywhere.

    @param entry one deny-list entry, already case-folded
    @return the compiled pattern
    """
    head = r"(?<![A-Za-z0-9])" if entry[:1].isascii() and entry[:1].isalnum() else ""
    tail = r"(?![A-Za-z0-9])" if entry[-1:].isascii() and entry[-1:].isalnum() else ""
    return re.compile(head + re.escape(entry) + tail)


def content_findings(path: str, text: str, denylist: list[str]) -> list[Finding]:
    """
    Applies the content rules: secret shapes, machine paths and deny-listed strings.

    Each rule reports its first match in the file only, so one leaked string does not flood the
    output. Matches on a line with ALLOW_MARKER are skipped.

    @param path the repository path, used in the findings
    @param text the file content (PDF text extracted, other binary files decoded with
                undecodable bytes dropped)
    @param denylist case-folded deny-list entries
    @return the findings for this file (empty when it passes)
    """
    findings: list[Finding] = []
    for rule, pattern in SECRET_PATTERNS + MACHINE_PATH_PATTERNS:
        line = _first_unmarked(text, (match.start() for match in pattern.finditer(text)))
        if line and not any(finding.rule == rule for finding in findings):
            findings.append(Finding(path, rule, line))
    if denylist:
        folded = text.casefold()
        for entry in denylist:
            matches = denylist_pattern(entry).finditer(folded)
            line = _first_unmarked(folded, (match.start() for match in matches))
            if line:
                findings.append(Finding(path, "deny-listed string", line))
                break
    return findings


def notebook_findings(path: str, text: str) -> list[Finding]:
    """
    Applies the notebook rule: a notebook is committed without saved outputs.

    @param path the repository path of a .ipynb file
    @param text the file content
    @return one finding when a code cell holds outputs or the file cannot be read as a notebook,
            none when every code cell is cleared
    """
    try:
        cells = json.loads(text)["cells"]
        has_outputs = any(cell.get("outputs") for cell in cells if cell.get("cell_type") == "code")
    except (ValueError, KeyError, TypeError, AttributeError):
        return [Finding(path, "notebook cannot be read")]
    return [Finding(path, "notebook with saved outputs")] if has_outputs else []


def pdf_text(file: Path) -> str:
    """
    Extracts the text the content rules read from a PDF: every page's text, then its metadata.

    PDFium extracts Thai text with its tone marks and vowel signs intact, so a Thai deny-list
    entry can match inside the specification PDF (pypdf drops tone marks and splits sara am).

    @param file the PDF file
    @return the page texts joined by newlines, followed by the metadata values, one per line
    @throws pypdfium2.PdfiumError if the file is not a readable PDF
    """
    import pypdfium2

    pdf = pypdfium2.PdfDocument(file)
    try:
        pages = "\n".join(page.get_textpage().get_text_range() for page in pdf)
        metadata = "\n".join(f"{key}: {value}" for key, value in pdf.get_metadata_dict().items())
    finally:
        pdf.close()
    return f"{pages}\n{metadata}"


def file_text(file: Path) -> str:
    """
    Reads the text the content rules check: extracted text for a PDF, decoded bytes otherwise.

    A PDF that cannot be parsed falls back to its decoded bytes, so a broken file is still checked.

    @param file the file
    @return the text (undecodable bytes of non-PDF files are dropped)
    """
    if file.suffix.lower() == ".pdf":
        try:
            return pdf_text(file)
        except Exception:  # noqa: BLE001 - any parse failure falls back to the raw bytes
            pass
    return file.read_bytes().decode("utf-8", errors="ignore")


def check(root: Path, denylist: list[str]) -> list[Finding]:
    """
    Runs every rule over every file git would publish.

    A listed file that no longer exists on disk (deleted but not yet staged) is skipped.

    @param root the repository root
    @param denylist case-folded deny-list entries
    @return all findings, in path order
    @throws RuntimeError if git fails
    """
    findings: list[Finding] = []
    for path in git_files(root):
        file = root / path
        if not file.is_file():
            continue
        size = file.stat().st_size
        findings.extend(path_findings(path, size))
        if size <= MAX_SPEC_PDF_BYTES:
            text = file_text(file)
            findings.extend(content_findings(path, text, denylist))
            if path.lower().endswith(".ipynb"):
                findings.extend(notebook_findings(path, text))
    return findings


def main(argv: list[str] | None = None) -> int:
    """
    Runs the check from the command line and prints the findings.

    @param argv command-line arguments without the program name; None reads sys.argv
    @return 0 when nothing was found, 1 when there are findings, 2 when git failed
    """
    parser = argparse.ArgumentParser(
        description="Fail when a file git would publish holds private data, secrets, machine "
                    "paths or deny-listed strings, or is too large.")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="repository root (default: the repository this script is in)")
    parser.add_argument("--denylist", type=Path, default=None,
                        help=f"deny-list file (default: {DENYLIST_PATH} under the root)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    denylist_path = args.denylist or root / DENYLIST_PATH
    denylist = load_denylist(denylist_path)
    if not denylist:
        print(f"note: no deny-list entries ({denylist_path.name} missing or empty); "
              "that rule is skipped", file=sys.stderr)
    try:
        findings = check(root, denylist)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for finding in findings:
        print(finding)
    if findings:
        print(f"{len(findings)} finding(s); fix them before committing.", file=sys.stderr)
        return 1
    print("privacy check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
