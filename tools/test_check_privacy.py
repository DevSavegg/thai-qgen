"""
Tests for tools/check_privacy.py on throwaway git repositories in a temporary folder.

The secret and path fixtures are built by concatenation, so this file does not trip the check
it tests when the repository itself is scanned.
"""

import json
import subprocess
from pathlib import Path

import pytest

import check_privacy as cp

SK_KEY = "sk" + "-" + "Ab1" * 8
HF_TOKEN = "hf" + "_" + "x" * 34
RUNPOD_KEY = "rpa" + "_" + "Q" * 40
PEM = "-" * 5 + "BEGIN PRIVATE KEY" + "-" * 5
USER_PATH = "C:" + "\\Users\\someone\\Desktop\\notes.txt"
USER_PATH_ESCAPED = "C:" + "\\\\Users\\\\someone\\\\notes.txt"
USER_PATH_SLASHES = "c:" + "/Users/someone/notes.txt"
GIT_BASH_PATH = "/c" + "/Users/someone/notes.txt"
G_PATH = "G:" + "/hf-cache"
G_PATH_BACKSLASH = "G:" + "\\Ollama\\ollama.exe"


def git_repo(tmp_path: Path) -> Path:
    """
    Creates an empty git repository that ignores the same data folders as the real one.

    @param tmp_path pytest's temporary folder
    @return the repository root
    """
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("testsets/\nruns/\n.env\n", encoding="utf-8")
    return tmp_path


def write(root: Path, path: str, text: str) -> Path:
    """
    Writes a UTF-8 text file inside the repository, creating folders as needed.

    @param root the repository root
    @param path the repository path
    @param text the content
    @return the file
    """
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8", newline="\n")
    return file


def sized(root: Path, path: str, size: int) -> None:
    """
    Writes a file of exactly size bytes inside the repository.

    @param root the repository root
    @param path the repository path
    @param size the size in bytes
    """
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("wb") as out:
        out.truncate(size)


def rules(root: Path, denylist: list[str] | None = None) -> set[tuple[str, str]]:
    """
    Runs the check and returns (path, rule) pairs.

    @param root the repository root
    @param denylist deny-list entries (case-folded by this helper)
    @return the findings without line numbers
    """
    entries = [entry.casefold() for entry in denylist or []]
    return {(finding.path, finding.rule) for finding in cp.check(root, entries)}


def notebook(outputs: list) -> str:
    """
    Builds the text of a notebook with one markdown cell and one code cell.

    @param outputs the saved outputs of the code cell
    @return the notebook as JSON text
    """
    cells = [{"cell_type": "markdown", "metadata": {}, "source": ["# Title"]},
             {"cell_type": "code", "metadata": {}, "source": ["print(1)"], "execution_count": None,
              "outputs": outputs}]
    return json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


def test_a_cleared_notebook_passes(tmp_path):
    root = git_repo(tmp_path)
    write(root, "notebooks/demo.ipynb", notebook([]))
    assert rules(root) == set()


def test_a_notebook_with_saved_outputs_fails(tmp_path):
    root = git_repo(tmp_path)
    write(root, "notebooks/demo.ipynb",
          notebook([{"output_type": "stream", "name": "stdout", "text": ["1\n"]}]))
    assert rules(root) == {("notebooks/demo.ipynb", "notebook with saved outputs")}


def test_a_broken_notebook_fails(tmp_path):
    root = git_repo(tmp_path)
    write(root, "notebooks/demo.ipynb", "{not a notebook")
    assert rules(root) == {("notebooks/demo.ipynb", "notebook cannot be read")}


def test_a_clean_repository_passes(tmp_path, capsys):
    root = git_repo(tmp_path)
    write(root, "README.md", "# Project\n\nRun `uv sync`.\n")
    assert cp.main(["--root", str(root), "--denylist", str(root / "missing.txt")]) == 0
    assert "privacy check passed" in capsys.readouterr().out


@pytest.mark.parametrize("secret, rule", [
    (SK_KEY, "secret: sk- key"),
    (HF_TOKEN, "secret: Hugging Face token"),
    (RUNPOD_KEY, "secret: RunPod key"),
    (PEM, "secret: PEM block"),
])
def test_secret_shapes_fail_with_their_line_but_never_print_the_secret(tmp_path, capsys, secret,
                                                                       rule):
    root = git_repo(tmp_path)
    write(root, "config.py", f'"""Settings."""\n\nKEY = "{secret}"\n')
    assert cp.main(["--root", str(root), "--denylist", str(root / "missing.txt")]) == 1
    out = capsys.readouterr().out
    assert f"config.py:3: {rule}" in out
    assert secret not in out


def test_prose_that_names_a_key_prefix_passes(tmp_path):
    root = git_repo(tmp_path)
    write(root, "README.md", "RunPod keys start with `rpa_`; DeepSeek keys with `sk-`.\n")
    assert rules(root) == set()


@pytest.mark.parametrize("path", [USER_PATH, USER_PATH_ESCAPED, USER_PATH_SLASHES, GIT_BASH_PATH])
def test_windows_user_folders_fail(tmp_path, path):
    root = git_repo(tmp_path)
    write(root, "notes.md", f"Saved to {path}\n")
    assert rules(root) == {("notes.md", "machine path: Windows user folder")}


@pytest.mark.parametrize("path", [G_PATH, G_PATH_BACKSLASH])
def test_g_drive_paths_fail(tmp_path, path):
    root = git_repo(tmp_path)
    write(root, "notes.md", f"Cache in {path}\n")
    assert rules(root) == {("notes.md", "machine path: G: drive")}


def test_lint_rules_that_name_a_bare_drive_prefix_pass(tmp_path):
    root = git_repo(tmp_path)
    bare_g = '"G:' + '/"'
    bare_users = '"C:' + '\\\\Users"'
    write(root, "lint.py", f'PATTERNS = ({bare_g}, {bare_users})\nIMAGE = "PNG:/x"\n')
    assert rules(root) == set()


def test_a_marked_line_is_skipped_and_an_unmarked_one_is_not(tmp_path):
    root = git_repo(tmp_path)
    marker = "# privacy" + "-check: allow"
    write(root, "fixtures.py", f'EXAMPLE = "{G_PATH}"  {marker}\n')
    assert rules(root) == set()
    write(root, "fixtures.py", f'EXAMPLE = "{G_PATH}"  {marker}\nOTHER = "{G_PATH}"\n')
    assert [finding.line for finding in cp.check(root, [])] == [2]


def test_ignored_data_is_not_listed_until_it_is_force_added(tmp_path):
    root = git_repo(tmp_path)
    write(root, "testsets/deck.txt", "private\n")
    write(root, ".env", "KEY=value\n")
    assert rules(root) == set()
    subprocess.run(["git", "add", "-f", "testsets/deck.txt", ".env"], cwd=root, check=True)
    assert rules(root) == {
        ("testsets/deck.txt", "private data path (git-ignored data or a local file)"),
        (".env", "private data path (git-ignored data or a local file)"),
    }


@pytest.mark.parametrize("path", ["data/library/library.sqlite", "data/sft/train.jsonl",
                                  "runs/x/result.json", "evaluation/decks.local.json"])
def test_private_paths_fail_by_name(path):
    assert [finding.rule for finding in cp.path_findings(path, 10)] == [
        "private data path (git-ignored data or a local file)"]


def test_files_over_five_megabytes_fail(tmp_path):
    root = git_repo(tmp_path)
    sized(root, "data/big.dat", cp.MAX_BYTES + 1)
    sized(root, "data/ok.dat", cp.MAX_BYTES)
    assert rules(root) == {("data/big.dat", "file is 5.0 MB, over 5 MB")}


@pytest.mark.parametrize("path", ["models/adapter.bin", "x.pt", "x.PTH", "m.onnx",
                                  "w.safetensors", "q.gguf"])
def test_model_weight_files_fail_by_extension(path):
    assert [finding.rule for finding in cp.path_findings(path, 10)] == [
        "model weight or cache file"]


def test_the_spec_pdf_may_reach_fifteen_megabytes(tmp_path):
    root = git_repo(tmp_path)
    sized(root, cp.SPEC_PDF, 6 * 1024 * 1024)
    assert rules(root) == set()
    sized(root, cp.SPEC_PDF, cp.MAX_SPEC_PDF_BYTES + 1)
    assert rules(root) == {(cp.SPEC_PDF, "file is 15.0 MB, over 15 MB")}


def pdf_bytes(page_text: str, stream: bytes) -> bytes:
    """
    Builds a one-page PDF with a line of Helvetica text and one extra unreferenced stream.

    @param page_text the text shown on the page (ASCII, no parentheses or backslashes)
    @param stream the raw bytes of the extra stream, which no page draws
    @return the PDF file content
    """
    content = f"BT /F1 12 Tf 72 720 Td ({page_text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1, xref)
    return bytes(out)


def test_a_pdf_is_checked_by_its_text_not_its_stream_bytes(tmp_path):
    root = git_repo(tmp_path)
    file = root / "docs" / "report.pdf"
    file.parent.mkdir(parents=True)
    file.write_bytes(pdf_bytes("A clean page", b"\x9c\xff" + G_PATH.encode() + b"\x00zq9\x01"))
    assert G_PATH.encode() in file.read_bytes()
    assert rules(root, ["zq9"]) == set()


def test_a_machine_path_in_pdf_page_text_fails(tmp_path):
    root = git_repo(tmp_path)
    file = root / "report.pdf"
    file.write_bytes(pdf_bytes(f"Cache in {G_PATH}", b"\x00"))
    assert rules(root) == {("report.pdf", "machine path: G: drive")}


def test_an_unreadable_pdf_is_checked_by_its_bytes(tmp_path):
    root = git_repo(tmp_path)
    write(root, "broken.pdf", f"not a pdf {G_PATH}\n")
    assert rules(root) == {("broken.pdf", "machine path: G: drive")}


def test_deny_listed_strings_fail_case_insensitively(tmp_path):
    root = git_repo(tmp_path)
    write(root, "report.md", "Deck: Zq900_Week3 slides\n")
    assert rules(root, ["zq900"]) == {("report.md", "deny-listed string")}


def test_a_short_entry_does_not_match_inside_a_hash_or_a_longer_word(tmp_path):
    root = git_repo(tmp_path)
    write(root, "uv.lock", 'url = "https://example.org/packages/9fab12c/pkg.whl"\nlab12x\n')
    assert rules(root, ["ab12"]) == set()


def test_a_thai_entry_matches_inside_thai_text(tmp_path):
    root = git_repo(tmp_path)
    write(root, "notes.md", "บทที่สามเรื่องเซลล์\n")
    assert rules(root, ["เรื่องเซลล์"]) == {("notes.md", "deny-listed string")}


def test_the_denylist_file_skips_comments_and_blank_lines(tmp_path):
    file = write(tmp_path, "deny.txt", "# private names\n\n  Zq900  \nSomeone\n")
    assert cp.load_denylist(file) == ["zq900", "someone"]
    assert cp.load_denylist(tmp_path / "absent.txt") == []


def test_without_a_work_tree_the_command_reports_the_git_error(tmp_path, capsys):
    bare = tmp_path / "bare.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    assert cp.main(["--root", str(bare), "--denylist", str(tmp_path / "absent.txt")]) == 2
    assert "git ls-files failed" in capsys.readouterr().err
