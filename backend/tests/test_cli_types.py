"""Tests for the CLI's question-type options: --types parsing and how each type is printed."""

from __future__ import annotations

import argparse

import pytest

from qgen import cli
from qgen.checks import CheckResult, ItemReport
from qgen.schema import MCQItem, QuestionType


def test_types_take_a_list_or_a_mix():
    assert cli.parse_types("single,true_false") == ["single", "true_false"]
    assert cli.parse_types("single=0.6, multi=0.4") == {"single": 0.6, "multi": 0.4}


@pytest.mark.parametrize("text, message", [
    ("", "at least one"),
    ("single,essay", "unknown type"),
    ("single=0.5,multi", "every type a share"),
    ("single=lots", "no number"),
])
def test_bad_types_say_what_is_wrong(text, message):
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        cli.parse_types(text)


class _Chunk:
    id = "plants#0"


class _Result:
    chunks = [_Chunk()]


def report(item):
    return ItemReport(item, 0, [CheckResult("evidence", True, "reject")], None)


def test_each_type_prints_its_kind_keys_and_letters():
    multi = MCQItem(type=QuestionType.MULTI, bloom="remember", difficulty="easy", evidence="e",
                    stem="Which are gases? (Select all that apply.)",
                    options=["oxygen", "salt", "nitrogen", "iron", "sand"], answer_indices=[0, 2],
                    rationale="r")
    text = cli.format_item(1, 0, 0, report(multi), _Result())
    assert "select all, 5 options" in text and "E) sand" in text
    assert text.count("<- key") == 2
    statement = MCQItem(type=QuestionType.TRUE_FALSE, bloom="remember", difficulty="easy",
                        evidence="e", stem="Oxygen is a gas.", options=["True", "False"],
                        answer_indices=[0], rationale="r")
    text = cli.format_item(2, 1, 1, report(statement), _Result())
    assert "true/false" in text and "  S: Oxygen is a gas." in text and "repair 1" in text
