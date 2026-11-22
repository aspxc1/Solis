"""Minimal template engine supporting {{ var }}, {% if %}/{% else %}, and {% for %}."""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from typing import Any

_TOKEN_RE = re.compile(r"(\{\{.*?\}\}|\{%.*?%\})", re.DOTALL)
_MISSING = object()


class TemplateError(ValueError):
    """Raised when template syntax is invalid or a variable cannot be resolved."""


@dataclass(frozen=True, slots=True)
class _TextNode:
    text: str


@dataclass(frozen=True, slots=True)
class _VarNode:
    expr: str


@dataclass(frozen=True, slots=True)
class _IfNode:
    cond_expr: str
    true_branch: list[_Node]
    false_branch: list[_Node]


@dataclass(frozen=True, slots=True)
class _ForNode:
    var_name: str
    iter_expr: str
    body: list[_Node]


_Node = _TextNode | _VarNode | _IfNode | _ForNode


def _resolve(expr: str, context: dict[str, Any]) -> Any:
    parts = [part.strip() for part in expr.split(".")]
    if not parts or any(not p for p in parts):
        raise TemplateError(f"Invalid expression: {expr!r}")
    curr: Any = context
    for part in parts:
        if isinstance(curr, dict) and part in curr:
            curr = curr[part]
        elif hasattr(curr, part) and not part.startswith("_"):
            curr = getattr(curr, part)
        else:
            return _MISSING
    return curr


def _tokenize(template: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    for match in _TOKEN_RE.finditer(template):
        if match.start() > pos:
            chunk = template[pos : match.start()]
            if "{{" in chunk or "{%" in chunk:
                raise TemplateError("Unclosed template tag")
            tokens.append(chunk)
        tokens.append(match.group(0))
        pos = match.end()
    tail = template[pos:]
    if "{{" in tail or "{%" in tail:
        raise TemplateError("Unclosed template tag")
    if tail:
        tokens.append(tail)
    return tokens


def _parse_block(
    tokens: list[str],
    index: int,
    stop_tags: set[str],
) -> tuple[list[_Node], int, str | None]:
    nodes: list[_Node] = []
    while index < len(tokens):
        tok = tokens[index]
        if tok.startswith("{{"):
            expr = tok[2:-2].strip()
            if not expr:
                raise TemplateError("Empty variable expression {{}}")
            nodes.append(_VarNode(expr=expr))
            index += 1
            continue

        if tok.startswith("{%"):
            tag = tok[2:-2].strip()
            if tag in stop_tags:
                return nodes, index + 1, tag

            if tag.startswith("if "):
                cond_expr = tag[3:].strip()
                if not cond_expr:
                    raise TemplateError("Empty {% if %} condition")
                true_branch, index, end_tag = _parse_block(tokens, index + 1, {"else", "endif"})
                false_branch: list[_Node] = []
                if end_tag == "else":
                    false_branch, index, end_tag = _parse_block(tokens, index, {"endif"})
                if end_tag != "endif":
                    raise TemplateError("Unclosed {% if %} block")
                nodes.append(_IfNode(cond_expr=cond_expr, true_branch=true_branch, false_branch=false_branch))
                continue

            if tag.startswith("for "):
                match = re.fullmatch(r"for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(.+)", tag)
                if match is None:
                    raise TemplateError(f"Malformed {{% for %}} tag: {tag!r}")
                var_name, iter_expr = match.group(1), match.group(2).strip()
                body, index, end_tag = _parse_block(tokens, index + 1, {"endfor"})
                if end_tag != "endfor":
                    raise TemplateError("Unclosed {% for %} block")
                nodes.append(_ForNode(var_name=var_name, iter_expr=iter_expr, body=body))
                continue

            raise TemplateError(f"Unexpected or unmatched tag: {{% {tag} %}}")

        nodes.append(_TextNode(text=tok))
        index += 1

    if stop_tags:
        expected = ", ".join(sorted(stop_tags))
        raise TemplateError(f"Unexpected end of template; expected one of: {expected}")
    return nodes, index, None


def _render_nodes(nodes: list[_Node], context: dict[str, Any], *, autoescape: bool) -> str:
    out: list[str] = []
    for node in nodes:
        if isinstance(node, _TextNode):
            out.append(node.text)
        elif isinstance(node, _VarNode):
            val = _resolve(node.expr, context)
            if val is _MISSING:
                raise TemplateError(f"Undefined template variable: {node.expr!r}")
            text = str(val)
            out.append(html.escape(text, quote=True) if autoescape else text)
        elif isinstance(node, _IfNode):
            cond_val = _resolve(node.cond_expr, context)
            branch = node.true_branch if (cond_val is not _MISSING and bool(cond_val)) else node.false_branch
            out.append(_render_nodes(branch, context, autoescape=autoescape))
        elif isinstance(node, _ForNode):
            iterable = _resolve(node.iter_expr, context)
            if iterable is _MISSING:
                raise TemplateError(f"Undefined iterable in {{% for %}}: {node.iter_expr!r}")
            had_prev = node.var_name in context
            prev_val = context.get(node.var_name)
            try:
                for item in iterable:
                    context[node.var_name] = item
                    out.append(_render_nodes(node.body, context, autoescape=autoescape))
            finally:
                if had_prev:
                    context[node.var_name] = prev_val
                else:
                    context.pop(node.var_name, None)
    return "".join(out)


def render_template(template: str, context: dict[str, Any], *, autoescape: bool = True) -> str:
    """Render template text with {{ expr }}, {% if %}/{% else %}/{% endif %}, and {% for %}.

    Raises TemplateError on syntax errors (unclosed/unmatched tags) or undefined variables in
    {{ expr }} / {% for x in iterable %}. Escapes HTML characters in {{ expr }} when autoescape=True.
    """
    tokens = _tokenize(template)
    ast, _, _ = _parse_block(tokens, 0, set())
    return _render_nodes(ast, dict(context), autoescape=autoescape)
