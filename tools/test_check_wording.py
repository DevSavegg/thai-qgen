"""
Tests for tools/check_wording.py: allow-list parsing, the local deny-list loader, the generic
rules and the file walk.

The sample lines that break a rule are built by concatenation, so this file does not trip the
gate it tests when the repository itself is scanned.
"""

from pathlib import Path

import pytest

import check_wording as cw

RULE_SAMPLES = {
    "P1": "Measured on " + "5 " + "Nov" + "ember 2026 with the default settings.",
    "P2": "The default was chosen by " + "the " + "team.",
    "P4": "The cache lives on " + "this " + "PC.",
    "P5": 'os.environ.setdefault("HF_HOME", "' + "E:" + '/cache")',
    "P6": "The run was slow while another program " + "held " + "the GPU.",
    "P7": "The questions follow the " + "class " + "decks.",
    "P8": "Remaining " + "balance " + "$3 after the run.",
    "P9": "Finish the export on " + "D" + "3.",
    "P11": "The exporter is " + "not built " + "yet.",
    "P12": "Co-" + "Authored-By: someone",
    "PX1": "Written by a " + "single " + "developer.",
    "PX2": "See " + "design" + ".md 5 for the plan.",
}
"""One line per generic rule that breaks that rule (the P5 line also breaks P4)."""


def write(root: Path, path: str, text: str) -> None:
    """
    Writes a UTF-8 text file under root, creating folders as needed.

    @param root the folder that stands in for the repository root
    @param path the forward-slash path relative to root
    @param text the content
    """
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8", newline="\n")


def rules_hit(line: str, rules: cw.Rules | None = None) -> list[str]:
    """
    Lists the rules one line breaks, with no allow-list.

    @param line the line to check
    @param rules rule id to patterns; None uses the generic rules
    @return the rule ids, in rule order
    """
    return [finding.rule for finding in cw.line_findings("docs/x.md", line, [], rules)]


def test_every_rule_with_generic_patterns_has_a_sample():
    assert set(RULE_SAMPLES) == {rule for rule, patterns in cw.RULES.items() if patterns}


@pytest.mark.parametrize("rule", sorted(RULE_SAMPLES))
def test_each_generic_rule_matches_its_sample(rule):
    # A hard-coded drive-letter default (P5) is also a drive-letter path (P4).
    expected = ["P4", "P5"] if rule == "P5" else [rule]
    assert rules_hit(RULE_SAMPLES[rule]) == expected


@pytest.mark.parametrize("line", [
    "The data store " + "backend" + ".md describes the API.",
    "Read " + "design" + ".md section 5.4 first.",
    "As " + "design" + ".md 4.3 says.",
    "Work " + "card " + "G" + "1 covers it.",
])
def test_references_to_planning_notes_break_px2(line):
    assert rules_hit(line) == ["PX2"]


@pytest.mark.parametrize("line", [
    "Data fetched 2026-04-29 from the source page.",
    "The design notes live in docs/design/accounts.md.",
    "Runs on one workstation or a GPU pod.",
    "Ollama listens on port 11434 on the same host.",
])
def test_neutral_lines_break_no_rule(line):
    assert rules_hit(line) == []


def test_one_finding_per_rule_per_line():
    line = RULE_SAMPLES["P4"] + " " + RULE_SAMPLES["PX2"] + " " + "this " + "PC"
    assert rules_hit(line) == ["P4", "PX2"]


def test_allowlist_parses_the_three_entry_forms_and_comments(tmp_path):
    allow = tmp_path / "allow.txt"
    allow.write_text(
        "# a comment line\n"
        "\n"
        "data/*.json\n"
        "docs/a.md | P1   # an inline comment\n"
        "docs/b.md | P4 | the cache path\n",
        encoding="utf-8")
    assert cw.load_allowlist(allow) == [
        cw.AllowEntry("data/*.json", None, None),
        cw.AllowEntry("docs/a.md", "P1", None),
        cw.AllowEntry("docs/b.md", "P4", "the cache path"),
    ]


def test_a_missing_allowlist_is_empty(tmp_path):
    assert cw.load_allowlist(tmp_path / "missing.txt") == []


def test_an_allowlist_entry_with_an_unknown_rule_is_rejected(tmp_path):
    allow = tmp_path / "allow.txt"
    allow.write_text("docs/a.md | P99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown rule"):
        cw.load_allowlist(allow)


def test_allow_entry_matches_path_rule_and_text():
    entry = cw.AllowEntry("docs/*.md", "P4", "cache")
    assert entry.allows("docs/sub/a.md", "P4", "the cache dir")
    assert not entry.allows("docs/a.md", "P1", "the cache dir")
    assert not entry.allows("docs/a.md", "P4", "another line")
    assert not entry.allows("src/a.md", "P4", "the cache dir")
    assert cw.AllowEntry("docs/a.md", None, None).allows("docs/a.md", "P9", "anything")


def test_allowlist_text_entry_skips_only_matching_lines():
    allow = [cw.AllowEntry("docs/x.md", "P4", "cache")]
    text = "The cache lives on " + "this " + "PC.\nThe model lives on " + "this " + "PC.\n"
    found = cw.line_findings("docs/x.md", text, allow)
    assert [(f.line_no, f.rule) for f in found] == [(2, "P4")]


def test_denylist_loads_patterns_case_insensitively(tmp_path):
    deny = tmp_path / "deny.txt"
    deny.write_text(
        "# local phrases\n"
        "\n"
        "P8 | \\bzebra phrase\\b\n"
        "P8 | \\bokapi\\b|\\bquokka\\b\n"
        "PX1 | \\bnarwhal\\b\n",
        encoding="utf-8")
    extra = cw.load_denylist(deny)
    assert sorted(extra) == ["P8", "PX1"]
    assert len(extra["P8"]) == 2
    rules = cw.merged_rules(extra)
    assert rules["P8"][:len(cw.RULES["P8"])] == cw.RULES["P8"]
    assert rules_hit("A ZEBRA Phrase here.", rules) == ["P8"]
    assert rules_hit("A quokka here.", rules) == ["P8"]
    assert rules_hit("A narwhal here.", rules) == ["PX1"]
    assert rules_hit("A zebra phrase here.") == []


def test_a_missing_denylist_adds_nothing(tmp_path):
    assert cw.load_denylist(tmp_path / "missing.txt") == {}
    assert cw.merged_rules({}) == cw.RULES


@pytest.mark.parametrize("line", ["P99 | \\bword\\b", "P8 \\bword\\b", "P8 |  "])
def test_a_bad_denylist_line_is_rejected(tmp_path, line):
    deny = tmp_path / "deny.txt"
    deny.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad deny-list line"):
        cw.load_denylist(deny)


def test_check_skips_thai_spec_chapters_but_reads_spec_figures(tmp_path):
    bad = RULE_SAMPLES["P4"]
    write(tmp_path, "docs/spec/01-intro.md", bad)
    write(tmp_path, "docs/spec/figures/fig-01-01-context.svg", f"<text>{bad}</text>\n")
    write(tmp_path, "docs/spec/build/build_spec.py", f"# {bad}\n")
    write(tmp_path, "docs/guide.md", bad)
    write(tmp_path, "docs/photo.png", bad)
    paths = ["docs/spec/01-intro.md", "docs/spec/figures/fig-01-01-context.svg",
             "docs/spec/build/build_spec.py", "docs/guide.md", "docs/photo.png", "missing.md"]
    found = cw.check(tmp_path, [], paths)
    assert sorted(f.path for f in found) == ["docs/guide.md", "docs/spec/build/build_spec.py",
                                             "docs/spec/figures/fig-01-01-context.svg"]


def test_check_skips_nlp_report_chapters_but_reads_its_readme_and_figures(tmp_path):
    bad = RULE_SAMPLES["P4"]
    paths = ["docs/nlp-report/01-overview.md", "docs/nlp-report/README.md",
             "docs/nlp-report/document.json", "docs/nlp-report/figures/fig-01-01-pipeline.svg"]
    for path in paths:
        write(tmp_path, path, bad)
    found = cw.check(tmp_path, [], paths)
    assert sorted(f.path for f in found) == sorted(paths[1:])


def test_check_honours_a_whole_file_allowlist_entry(tmp_path):
    write(tmp_path, "data/lesson.json", RULE_SAMPLES["P1"])
    assert cw.check(tmp_path, [cw.AllowEntry("data/*.json", None, None)],
                    ["data/lesson.json"]) == []


def test_main_exits_with_one_on_a_finding_and_zero_when_clean(tmp_path, capsys):
    write(tmp_path, "bad.md", RULE_SAMPLES["PX2"] + "\n")
    write(tmp_path, "good.md", "A plain sentence.\n")
    write(tmp_path, "deny.txt", "P8 | \\bzebra phrase\\b\n")
    common = ["--root", str(tmp_path), "--allowlist", str(tmp_path / "none.txt"),
              "--denylist", str(tmp_path / "deny.txt")]
    assert cw.main(common + ["bad.md"]) == 1
    assert "bad.md:1: PX2" in capsys.readouterr().out
    assert cw.main(common + ["good.md"]) == 0
