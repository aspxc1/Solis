"""RFC-4180 CSV parser."""

from __future__ import annotations


def parse_csv(text: str) -> list[list[str]]:
    """Parse RFC-4180 CSV text into rows of field strings.

    Supports quoted fields containing commas, embedded newlines, and escaped
    double quotes (""). Raises ValueError on malformed quoting.
    """
    if text == "":
        return []

    rows: list[list[str]] = []
    row: list[str] = []
    field: list[str] = []
    in_quotes = False
    at_field_start = True
    after_closing_quote = False

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    field.append('"')
                    i += 2
                    continue
                in_quotes = False
                after_closing_quote = True
                i += 1
                continue
            field.append(ch)
            i += 1
            continue

        if after_closing_quote:
            if ch == ",":
                row.append("".join(field))
                field.clear()
                at_field_start = True
                after_closing_quote = False
                i += 1
                continue
            if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
                row.append("".join(field))
                field.clear()
                rows.append(row)
                row = []
                at_field_start = True
                after_closing_quote = False
                i += 2
                continue
            if ch == "\n":
                row.append("".join(field))
                field.clear()
                rows.append(row)
                row = []
                at_field_start = True
                after_closing_quote = False
                i += 1
                continue
            raise ValueError(f"Unexpected character {ch!r} after closing quote at index {i}")

        if ch == '"':
            if not at_field_start:
                raise ValueError(f"Unexpected quote inside unquoted field at index {i}")
            in_quotes = True
            at_field_start = False
            i += 1
            continue

        if ch == ",":
            row.append("".join(field))
            field.clear()
            at_field_start = True
            i += 1
            continue

        if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
            row.append("".join(field))
            field.clear()
            rows.append(row)
            row = []
            at_field_start = True
            i += 2
            continue

        if ch == "\n":
            row.append("".join(field))
            field.clear()
            rows.append(row)
            row = []
            at_field_start = True
            i += 1
            continue

        field.append(ch)
        at_field_start = False
        i += 1

    if in_quotes:
        raise ValueError("Unterminated quoted field in CSV input")

    if not at_field_start or row:
        row.append("".join(field))
        rows.append(row)

    return rows
