from __future__ import annotations

import pytest

from csv_parser import parse_csv


def test_empty_input_and_empty_fields() -> None:
    assert parse_csv("") == []
    assert parse_csv('"",,\r\n,,""\r\n') == [
        ["", "", ""],
        ["", "", ""],
    ]


def test_crlf_and_embedded_crlf_and_quotes_only() -> None:
    raw = 'a,b\r\n"""" ,"line1\r\nline2"\r\n'
    # Test strict whitespace after closing quote raises ValueError!
    with pytest.raises(ValueError):
        parse_csv(raw)

    valid = 'a,b\r\n"""","line1\r\nline2"\r\n'
    assert parse_csv(valid) == [
        ["a", "b"],
        ['"', "line1\r\nline2"],
    ]


def test_quote_in_unquoted_field_raises() -> None:
    with pytest.raises(ValueError):
        parse_csv('a,b"c,d\n')
    with pytest.raises(ValueError):
        parse_csv('a,"bc"d,e\n')
