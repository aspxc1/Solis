from __future__ import annotations

import pytest

from csv_parser import parse_csv


def test_quoted_commas_and_escaped_quotes() -> None:
    raw = 'id,note\n1,"hello, ""world"""\n2,"plain"\n'
    assert parse_csv(raw) == [
        ["id", "note"],
        ["1", 'hello, "world"'],
        ["2", "plain"],
    ]


def test_embedded_newline_inside_quotes() -> None:
    raw = 'name,bio\nAlice,"line 1\nline 2"\nBob,ok\n'
    assert parse_csv(raw) == [
        ["name", "bio"],
        ["Alice", "line 1\nline 2"],
        ["Bob", "ok"],
    ]


def test_unclosed_quote_raises() -> None:
    with pytest.raises(ValueError):
        parse_csv('a,"unterminated\n')
