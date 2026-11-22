from __future__ import annotations

import pytest

from template_engine import TemplateError, render_template


def test_loop_variable_scoping_restored_after_endfor() -> None:
    tpl = "{% for x in xs %}{{ x }}{% endfor %}-{{ x }}"
    assert render_template(tpl, {"x": "outer", "xs": ["1", "2"]}) == "12-outer"

    with pytest.raises(TemplateError):
        render_template("{% for y in ys %}{{ y }}{% endfor %}{{ y }}", {"ys": ["a"]})


def test_nested_if_inside_if() -> None:
    tpl = "{% if a %}{% if b %}AB{% else %}A!B{% endif %}{% else %}!A{% endif %}"
    assert render_template(tpl, {"a": True, "b": True}) == "AB"
    assert render_template(tpl, {"a": True, "b": False}) == "A!B"
    assert render_template(tpl, {"a": False, "b": True}) == "!A"


@pytest.mark.parametrize(
    "bad_tpl",
    [
        "{% if ok %}hello",
        "{% for x in xs %}hello",
        "{% endif %}",
        "{% else %}x{% endif %}",
        "{% if a %}{% for x in xs %}{% endif %}{% endfor %}",
        "{{ unclosed",
        "{% unknown %}",
    ],
)
def test_syntax_errors_raise_template_error(bad_tpl: str) -> None:
    with pytest.raises(TemplateError):
        render_template(bad_tpl, {"ok": True, "a": True, "xs": [1]})
