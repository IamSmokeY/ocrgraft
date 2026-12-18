"""Turn OCR model output (Markdown, HTML tables, LaTeX) into the words printed on the page."""

import html
import re
from typing import Literal

from pydantic import BaseModel


class Token(BaseModel):
    text: str
    line_start: bool = False  # A single newline is a hint, not a paragraph break.
    formula: Literal["inline", "display"] | None = None
    """Formulas are placed as one unit, since their parts do not sit on a line like words do."""


Block = list[Token]
"""A paragraph, heading or table cell: text that a single printed line should not run past."""

_BREAK = "\n\n"
_DISPLAY = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.S)
# A dollar sign opens a formula only when it hugs the text and the closing one is not followed by a digit (prices).
_INLINE = re.compile(r"\\\((.+?)\\\)|(?<![\\$])\$(?=[^\s$])([^$\n]*?[^\s$\\])\$(?![\d$])", re.S)
_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"<\|det\|>.*?<\|/det\|>", re.S), " "),  # DeepSeek-OCR coordinates
    (re.compile(r"<\|ref\|>.*?<\|/ref\|>", re.S), " "),  # DeepSeek-OCR region labels
    (re.compile(r"<\|[^|>]*\|>"), " "),
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),
    (re.compile(r"\[([^\]]+)\]\([^)\s]+\)"), r"\1"),
    (re.compile(r"</?(?:table|thead|tbody|tr|td|th|p|div|center|h[1-6])\b[^>]*>", re.I), _BREAK),
    (re.compile(r"</?(?:br|span|b|i|u|em|strong|sup|sub|img)\b[^>]*>", re.I), " "),
    (re.compile(r"^\s*```.*$", re.M), " "),
    (re.compile(r"^\s{0,3}#{1,6}\s+(.*)$", re.M), rf"{_BREAK}\1{_BREAK}"),
    (re.compile(r"^(?=.*---)(?:[|:-]|[^\S\n])+$", re.M), " "),  # the line under a table's head
    (re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1"), r"\2"),
    (re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=\S)\*(?![\w*])"), r"\1"),
]
_SUPERSCRIPT = str.maketrans("0123456789+-n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")
_SUBSCRIPT = str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉₊₋")
_HOLE = 0xE000  # private-use characters stand in for formulas while the markup is stripped
# Longest repeated part, fewest repeats and shortest loop, in characters.
_LOOP_UNIT, _LOOP_TIMES, _LOOP_LENGTH = 300, 20, 200
_MAX_FORMULAS = 0xF8FF - _HOLE


def readable(latex: str) -> str:
    """LaTeX as text someone might search for: E = mc², Q/ε₀."""
    from pylatexenc.latex2text import LatexNodes2Text

    try:
        text = LatexNodes2Text(math_mode="text", strict_latex_spaces=False).latex_to_text(latex)
    except Exception:  # models do emit broken LaTeX; the source is still better than losing the formula
        text = latex
    text = re.sub(r"\^\(?([0-9+\-n]+)\)?", lambda m: m[1].translate(_SUPERSCRIPT), text)
    text = re.sub(r"_\(?([0-9+\-]+)\)?", lambda m: m[1].translate(_SUBSCRIPT), text)
    return " ".join(text.split())


def drop_loop(text: str) -> str:
    """Cut the end off a text whose model got stuck repeating itself, keeping the repeated part once."""
    best = len(text)
    for period in range(1, min(_LOOP_UNIT, len(text) // _LOOP_TIMES) + 1):
        if text[-period:] != text[-2 * period : -period]:
            continue
        start = len(text) - period
        while start and text[start - 1] == text[start - 1 + period]:
            start -= 1
        if len(text) - start >= max(_LOOP_TIMES * period, _LOOP_LENGTH):
            best = min(best, start + period)
    return text[:best]


def parse(text: str) -> list[Block]:
    text = drop_loop(text)
    formulas: list[Token] = []

    def hole(kind: Literal["inline", "display"]):
        def replace(match: re.Match[str]) -> str:
            body = readable(next(g for g in match.groups() if g is not None))
            if not body or len(formulas) >= _MAX_FORMULAS:
                return f" {body} "
            formulas.append(Token(text=body, formula=kind))
            mark = chr(_HOLE + len(formulas) - 1)
            return f"{_BREAK}{mark}{_BREAK}" if kind == "display" else mark

        return replace

    text = _DISPLAY.sub(hole("display"), text)
    text = _INLINE.sub(hole("inline"), text)
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    # Table rows only: a lone "|" in ordinary prose is kept.
    text = re.sub(r"^\s*\|.*\|\s*$", lambda m: m.group().replace("|", _BREAK), text, flags=re.M)
    text = html.unescape(text)

    holes = re.compile(f"([{chr(_HOLE)}-{chr(_HOLE + _MAX_FORMULAS)}])")
    blocks = []
    for part in re.split(r"\n\s*\n", text):
        block = []
        previous = 0
        for match in re.finditer(r"\S+", part):
            new_line = "\n" in part[previous : match.start()]
            previous = match.end()
            word = match.group()
            for piece in holes.split(word):
                index = ord(piece) - _HOLE if len(piece) == 1 else -1
                if 0 <= index < len(formulas):
                    block.append(formulas[index].model_copy(update={"line_start": new_line}))
                elif piece:
                    block.append(Token(text=piece, line_start=new_line))
                else:
                    continue
                new_line = False
        if block:
            blocks.append(block)
    return blocks
