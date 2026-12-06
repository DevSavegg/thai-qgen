"""
Repository wording gate: fails when English prose in the repository breaks the house wording rules.

The rules are the twelve recurring wording problems of the documentation style guide (P1 to P12)
plus two general ones (PX1, PX2). Each rule is a set of regular expressions matched line by line:

- P1 day-month-year dates in prose (provenance dates are written in ISO 8601 form, which the rule
  does not match);
- P2 a group or a teacher named as the source of a choice;
- P3 anecdotes about one particular user;
- P4 facts about one local machine: drive-letter paths, the machine itself, its free disk space;
- P5 a hard-coded machine path as a code default (a drive-letter path passed to
  `os.environ.setdefault`);
- P6 GPU contention described through other desktop applications;
- P7 private class material: course codes and slide decks of a class;
- P8 budget and balance talk;
- P9 schedule language: day codes, weekday dates, deadline pressure;
- P10 informal names for a configuration;
- P11 stale status lines;
- P12 tool or assistant provenance and co-author trailers;
- PX1 single-author framing;
- PX2 references to internal planning notes and work cards.

The patterns that are generic shapes (dates, paths, codes, file names) are defined here. Phrase
patterns that only make sense for this repository's drafting history live in the git-ignored local
file tools/wording_denylist.local.txt, one `<rule> | <regular expression>` per line (`#` starts a
comment line; matching is case-insensitive). The gate prints a note and checks the generic rules
only when that file is missing.

The files checked are every tracked file plus every untracked file that git does not ignore
(`git ls-files --cached --others --exclude-standard`), limited to text files (SVG figures
included). The Thai chapters of the specification (`docs/spec/*.md`) and of the NLP report
(`docs/nlp-report/NN-*.md`) are checked by the document build's own Thai wording rules and are
always skipped, as are this script, its allow-list and its local deny-list. The documents'
figures, manifests, build script, cover template and the NLP report's README are English text
and are checked here.

The allow-list file (tools/wording_allowlist.txt) has one entry per line; `#` starts a comment.
An entry is `<glob>` (skip the whole file), `<glob> | <rule>` (skip one rule in the file) or
`<glob> | <rule> | <text>` (skip lines of the file that contain the text). Globs use `fnmatch`
syntax on forward-slash paths relative to the repository root; `*` also matches `/`.

Run it from anywhere inside the repository:

    uv run python tools/check_wording.py

It prints one line per finding (path, line number, rule, matched text) and exits with 1 when
there is any finding, 0 otherwise.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
"""The repository root."""

DEFAULT_ALLOWLIST = ROOT / "tools" / "wording_allowlist.txt"
"""The allow-list read when --allowlist is not given."""

DEFAULT_DENYLIST = ROOT / "tools" / "wording_denylist.local.txt"
"""The local phrase patterns read when --denylist is not given (git-ignored)."""

ALWAYS_SKIPPED = ("docs/spec/*.md", "docs/nlp-report/[0-9][0-9]-*.md", "tools/check_wording.py",
                  "tools/wording_allowlist.txt", "tools/wording_denylist.local.txt",
                  "frontend/node_modules/*")
"""Paths never checked: the Thai chapters of the specification and of the NLP report (checked by
the document build's own Thai rules), the gate itself, dependencies. The documents' figures,
manifests, build script and cover template are English text and are checked."""

TEXT_SUFFIXES = frozenset({
    ".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".sh", ".ps1", ".ts", ".tsx", ".js",
    ".jsx", ".mjs", ".cjs", ".css", ".html", ".gotmpl", ".cfg", ".ini", ".example", ".svg",
    ".ipynb",
})
"""File suffixes read as text; other files are skipped."""

TEXT_NAMES = frozenset({".gitignore", ".gitattributes", "LICENSE", "Modelfile", "Dockerfile"})
"""File names without a text suffix that are still read as text."""

GENERATED_NAMES = frozenset({"uv.lock", "package-lock.json"})
"""Generated files that hold no prose."""

Rules = dict[str, tuple[re.Pattern[str], ...]]
"""Rule id to the patterns that break it."""

_MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
_DAYS = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\.?"

RULES: Rules = {
    "P1": (
        re.compile(rf"\b\d{{1,2}} {_MONTHS} \d{{4}}\b"),
        re.compile(rf"\({_MONTHS} \d{{1,2}}\b"),
        re.compile(rf"\b{_MONTHS} \d{{1,2}}, \d{{4}}\b"),
        re.compile(r"\b\d{1,2} (?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\b"),
        re.compile(r"\blocal checks? of\b", re.IGNORECASE),
    ),
    "P2": (
        re.compile(r"\bthe team\b|\bteam's\b|\bprofessor\b", re.IGNORECASE),
    ),
    "P3": (),
    "P4": (
        re.compile(r"(?<![A-Za-z0-9])[A-Z]:[/\\](?![/\\])"),
        re.compile(r"\bthis PC\b|\bthe PC\b|\bsingle[ -]PC\b"),
        re.compile(r"\bnearly full\b|\bfree disk space\b", re.IGNORECASE),
    ),
    "P5": (
        re.compile(r"setdefault\(\s*[\"'][A-Z_]+[\"']\s*,\s*[\"'][A-Z]:"),
    ),
    "P6": (
        re.compile(r"\bheld the GPU\b|\bother desktop apps\b", re.IGNORECASE),
    ),
    "P7": (
        re.compile(r"\bCSS? ?\d{3}\b"),
        re.compile(r"\bclass decks?\b", re.IGNORECASE),
    ),
    "P8": (
        re.compile(r"\bbalance \$", re.IGNORECASE),
    ),
    "P9": (
        re.compile(r"(?<![\w/.-])D(?:10|[1-9])(?![\w-])"),
        re.compile(rf"\b{_DAYS} \d{{1,2}} {_MONTHS}"),
    ),
    "P10": (),
    "P11": (
        re.compile(r"\bnot built yet\b|\bnot ready to train\b", re.IGNORECASE),
        re.compile(r"\bStatus \("),
    ),
    "P12": (
        re.compile(r"Co-Authored-By", re.IGNORECASE),
    ),
    "PX1": (
        re.compile(r"\bsingle developer\b", re.IGNORECASE),
    ),
    "PX2": (
        re.compile(r"\b(?:ui|language|standards|layout|backend)\.md\b"),
        re.compile(r"\bdesign\.md (?:\d|section)"),
        re.compile(r"\b(?:agent|card) (?:[A-G]\d?|R)\b"),
    ),
}
"""Rule id to the generic patterns that break it; a line breaks a rule when any pattern matches.
The local phrase patterns are added to these at run time (see load_denylist)."""


def load_denylist(path: Path) -> Rules:
    """
    Reads the local phrase patterns.

    @param path the deny-list file; a missing file means no extra patterns
    @return rule id to its extra patterns, compiled case-insensitively
    @throws ValueError if a line names a rule that does not exist or is not `<rule> | <pattern>`
    @throws re.error if a pattern is not a valid regular expression
    """
    extra: dict[str, list[re.Pattern[str]]] = {}
    if not path.is_file():
        return {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        rule, sep, pattern = (part.strip() for part in raw.partition("|"))
        if not sep or not pattern or rule not in RULES:
            raise ValueError(f"bad deny-list line (want '<rule> | <pattern>'): {raw.strip()}")
        extra.setdefault(rule, []).append(re.compile(pattern, re.IGNORECASE))
    return {rule: tuple(patterns) for rule, patterns in extra.items()}


def merged_rules(extra: Rules) -> Rules:
    """
    Adds the local phrase patterns to the generic rules.

    @param extra rule id to extra patterns, as load_denylist returns them
    @return rule id to every pattern of that rule, generic ones first
    """
    return {rule: patterns + extra.get(rule, ()) for rule, patterns in RULES.items()}


@dataclass(frozen=True)
class AllowEntry:
    """
    One allow-list entry.

    Fields:
    - glob: path pattern relative to the repository root, forward slashes
    - rule: rule id the entry skips, or None for every rule
    - text: substring a line must contain to be skipped, or None for every line
    """

    glob: str
    rule: str | None
    text: str | None

    def allows(self, path: str, rule: str, line: str) -> bool:
        """
        Tells whether this entry skips a finding.

        @param path the file path, relative to the repository root
        @param rule the rule id of the finding
        @param line the full text of the line that matched
        @return true if the path matches and the rule and text conditions hold
        """
        if not fnmatch.fnmatchcase(path, self.glob):
            return False
        if self.rule is not None and self.rule != rule:
            return False
        return self.text is None or self.text in line


@dataclass(frozen=True)
class Finding:
    """
    One rule match on one line.

    Fields:
    - path: file path relative to the repository root
    - line_no: 1-based line number
    - rule: rule id (P1 ... P12, PX1, PX2)
    - match: the matched text
    """

    path: str
    line_no: int
    rule: str
    match: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line_no}: {self.rule} {self.match!r}"


def load_allowlist(path: Path) -> list[AllowEntry]:
    """
    Reads the allow-list file.

    @param path the allow-list file; a missing file means an empty list
    @return the entries in file order
    @throws ValueError if an entry names a rule that does not exist
    """
    if not path.exists():
        return []
    entries = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split(" #", 1)[0] if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|", 2)]
        rule = parts[1] if len(parts) > 1 and parts[1] else None
        if rule is not None and rule not in RULES:
            raise ValueError(f"unknown rule {rule!r} in allow-list entry: {raw.strip()}")
        text = parts[2] if len(parts) > 2 and parts[2] else None
        entries.append(AllowEntry(parts[0], rule, text))
    return entries


def git_files(root: Path) -> list[str]:
    """
    Lists the files git would publish: tracked files plus untracked files that are not ignored.

    @param root the repository root
    @return forward-slash paths relative to root, sorted
    @throws subprocess.CalledProcessError if git fails
    """
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         cwd=root, check=True, capture_output=True).stdout
    return sorted({name for name in out.decode("utf-8").split("\0") if name})


def is_text(path: str) -> bool:
    """
    Tells whether a path is a prose-bearing text file the gate reads.

    @param path forward-slash path relative to the repository root
    @return true for known text suffixes and names, false for generated and binary files
    """
    name = path.rsplit("/", 1)[-1]
    if name in GENERATED_NAMES:
        return False
    return name in TEXT_NAMES or Path(name).suffix.lower() in TEXT_SUFFIXES


def line_findings(path: str, text: str, allowlist: list[AllowEntry],
                  rules: Rules | None = None) -> list[Finding]:
    """
    Matches every rule against every line of one file.

    @param path the file path, relative to the repository root
    @param text the file content
    @param allowlist the allow-list entries
    @param rules rule id to patterns; None uses the generic RULES only
    @return the findings the allow-list does not skip, in line order
    """
    found = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule, patterns in (rules if rules is not None else RULES).items():
            for pattern in patterns:
                match = pattern.search(line)
                if match is None:
                    continue
                if not any(entry.allows(path, rule, line) for entry in allowlist):
                    found.append(Finding(path, line_no, rule, match.group(0)))
                break
    return found


def check(root: Path, allowlist: list[AllowEntry], paths: list[str] | None = None,
          rules: Rules | None = None) -> list[Finding]:
    """
    Runs the gate over the repository.

    @param root the repository root
    @param allowlist the allow-list entries
    @param paths the files to check, relative to root; None checks every file git would publish
    @param rules rule id to patterns; None uses the generic RULES only
    @return every finding, ordered by path and line
    """
    found = []
    for path in paths if paths is not None else git_files(root):
        if any(fnmatch.fnmatchcase(path, glob) for glob in ALWAYS_SKIPPED) or not is_text(path):
            continue
        if any(entry.rule is None and entry.text is None and fnmatch.fnmatchcase(path, entry.glob)
               for entry in allowlist):
            continue
        file = root / path
        if not file.is_file():
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        found.extend(line_findings(path, text, allowlist, rules))
    return found


def main(argv: list[str] | None = None) -> int:
    """
    Runs the gate from the command line.

    @param argv the arguments, or None for sys.argv
    @return 1 if there is any finding, else 0
    """
    parser = argparse.ArgumentParser(
        description="Check English wording rules P1-P12 over the repository.")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument("--allowlist", type=Path, default=None,
                        help="allow-list file (default tools/wording_allowlist.txt)")
    parser.add_argument("--denylist", type=Path, default=None,
                        help="local phrase patterns (default tools/wording_denylist.local.txt)")
    parser.add_argument("paths", nargs="*", help="files to check instead of the whole repository")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    allowlist = load_allowlist(args.allowlist or root / "tools" / "wording_allowlist.txt")
    denylist_path = args.denylist or root / "tools" / "wording_denylist.local.txt"
    extra = load_denylist(denylist_path)
    if not extra:
        print(f"note: no local phrase patterns ({denylist_path.name} missing or empty); "
              "the generic rules still run", file=sys.stderr)
    findings = check(root, allowlist, [p.replace("\\", "/") for p in args.paths] or None,
                     merged_rules(extra))
    for finding in findings:
        print(finding)
    print(f"{len(findings)} finding(s)", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
