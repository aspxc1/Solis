"""RFC-4180 CSV parser."""

from __future__ import annotations


def parse_csv(text: str) -> list[list[str]]:
    """Parse RFC-4180 CSV text into rows of field strings.

    Supports quoted fields containing commas, embedded newlines, and escaped
    double quotes (""). Raises ValueError on malformed quoting.
    """
    if text == "":
        return []

    # BUG: splits lines and commas naively, breaking quoted commas, "" escapes,
    # embedded newlines, and malformed quote detection.
    rows: list[list[str]] = []
    for line in text.splitlines():
        fields = [field.strip('"') for field in line.split(",")]
        rows.append(fields)
    return rows
