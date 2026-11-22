"""Minimal template engine supporting {{ var }}, {% if %}/{% else %}, and {% for %}."""

from __future__ import annotations

import re
from typing import Any


class TemplateError(ValueError):
    """Raised when template syntax is invalid or a variable cannot be resolved."""


def _resolve(expr: str, context: dict[str, Any]) -> Any:
    parts = [part.strip() for part in expr.split(".")]
    curr: Any = context
    for part in parts:
        if isinstance(curr, dict) and part in curr:
            curr = curr[part]
        elif hasattr(curr, part):
            curr = getattr(curr, part)
        else:
            return ""
    return curr


def render_template(template: str, context: dict[str, Any], *, autoescape: bool = True) -> str:
    """Render template text with {{ expr }}, {% if %}/{% else %}/{% endif %}, and {% for %}.

    Raises TemplateError on syntax errors (unclosed/unmatched tags) or undefined variables in
    {{ expr }} / {% for x in iterable %}. Escapes HTML characters in {{ expr }} when autoescape=True.
    """
    # BUG 1: non-greedy regex fails completely on nested {% if %} / {% for %} blocks.
    def _eval_if(match: re.Match[str]) -> str:
        cond_expr = match.group(1).strip()
        body = match.group(2)
        return body if bool(_resolve(cond_expr, context)) else ""

    rendered = re.sub(r"\{%\s*if\s+(.*?)\s*%\}(.*?)\{%\s*endif\s*%\}", _eval_if, template, flags=re.S)

    # BUG 2: ignores HTML autoescaping and swallows undefined {{ var }} as empty string.
    rendered = re.sub(
        r"\{\{\s*(.*?)\s*\}\}",
        lambda m: str(_resolve(m.group(1), context)),
        rendered,
    )
    return rendered
