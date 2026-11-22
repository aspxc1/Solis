from __future__ import annotations

import pytest

from template_engine import TemplateError, render_template


def test_nested_if_and_for_blocks() -> None:
    tpl = (
        "{% for group in groups %}"
        "[{{ group.name }}:"
        "{% if group.items %}"
        "{% for item in group.items %}"
        "{% if item.ok %}{{ item.label }}{% else %}SKIP{% endif %}"
        "{% endfor %}"
        "{% else %}EMPTY{% endif %}]"
        "{% endfor %}"
    )
    ctx = {
        "groups": [
            {"name": "A", "items": [{"ok": True, "label": "x"}, {"ok": False, "label": "y"}]},
            {"name": "B", "items": []},
        ]
    }
    assert render_template(tpl, ctx) == "[A:xSKIP][B:EMPTY]"


def test_autoescape_and_missing_key() -> None:
    assert render_template("Hello {{ name }}", {"name": "<script>"}) == "Hello &lt;script&gt;"
    assert render_template("Raw {{ name }}", {"name": "<b>"}, autoescape=False) == "Raw <b>"

    with pytest.raises(TemplateError):
        render_template("Hello {{ missing }}", {})
