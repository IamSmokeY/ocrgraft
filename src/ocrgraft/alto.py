"""Write the placed words as ALTO XML, the format libraries and archives use for OCR text with positions."""

import math
import re
from collections.abc import Callable
from importlib.metadata import version
from xml.etree import ElementTree as ET

from .models import Box, PageReport, Word

NAMESPACE = "http://www.loc.gov/standards/alto/ns-v4#"
SCHEMA = "http://www.loc.gov/standards/alto/v4/alto-4-2.xsd"
NOT_XML = re.compile("[^\\t\\n\\r\\x20-\\ud7ff\\ue000-\\ufffd\\U00010000-\\U0010ffff]")
"""Characters that XML 1.0 does not allow, such as control codes an OCR model may let through."""


def to_alto(reports: list[PageReport], source: str = "") -> str:
    """The pages of a `graft` run as one ALTO 4 document. Positions are pixels of the page as it was rendered.

    Words are grouped into text lines, and lines into blocks, by simple rules of place and size: a block is a run of
    lines of one size under each other in one column. It is not a layout analysis, so a block need not be an article.
    Words that found no place on the page (`Page.unplaced`) are not in the file. A space (`SP`) is written only where
    there is room for one between two words of a level line. A page that was skipped or failed is kept as an empty
    page, so that page numbers match the document. `source` is the name of the scan, if you want it recorded.
    """
    if not reports:
        raise ValueError("There are no pages to write: ALTO needs at least one.")
    if len({report.index for report in reports}) < len(reports):
        raise ValueError("Two pages have the same number.")
    # The namespace is written as plain attributes: registering it would change ElementTree for the whole program.
    spaces = {"xmlns": NAMESPACE, "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance"}
    root = ET.Element("alto", {**spaces, "xsi:schemaLocation": f"{NAMESPACE} {SCHEMA}"})
    description = _add(root, "Description")
    _add(description, "MeasurementUnit").text = "pixel"
    if source:
        _add(_add(description, "sourceImageInformation"), "fileName").text = NOT_XML.sub("", source)
    software = _add(_add(description, "Processing", ID="ocrgraft"), "processingSoftware")
    _add(software, "softwareName").text = "ocrgraft"
    _add(software, "softwareVersion").text = NOT_XML.sub("", version("ocrgraft"))
    layout = _add(root, "Layout")
    for report in reports:
        number = report.index + 1
        if report.page is None:
            _add(layout, "Page", ID=f"page_{number}", PHYSICAL_IMG_NR=str(number))
            continue
        size = {"WIDTH": str(report.page.width), "HEIGHT": str(report.page.height)}
        page = _add(layout, "Page", ID=f"page_{number}", PHYSICAL_IMG_NR=str(number), **size)
        space = _add(page, "PrintSpace", HPOS="0", VPOS="0", **size)
        # Left out: a word with nothing left to write, or whose box is not a real one. A bad line strip is only dropped.
        clean = [
            word.model_copy(
                update={"text": NOT_XML.sub("", word.text), "strip": word.strip if _real(word.strip) else None}
            )
            for word in report.page.words
        ]
        for b, block in enumerate(
            _blocks(_lines([word for word in clean if word.text.strip() and _real(word.box)])), 1
        ):
            name = f"page_{number}_block_{b}"
            around = Box.around([word.box for line in block for word in line])
            # ALTO counts a block's rotation counterclockwise, as `Word.angle` does.
            turned = {"ROTATION": str(block[0][0].angle)} if block[0][0].angle else {}
            element = _add(space, "TextBlock", ID=name, **_place(around), **turned)
            for n, line in enumerate(block, 1):
                row = _add(element, "TextLine", ID=f"{name}_line_{n}", **_place(Box.around([w.box for w in line])))
                for w, word in enumerate(line, 1):
                    gap = word.box.x0 - line[w - 2].box.x1
                    if w > 1 and gap >= 0.05 and not word.angle:
                        _add(row, "SP", HPOS=_number(word.box.x0 - gap), VPOS=_number(word.box.y0), WIDTH=_number(gap))
                    _add(row, "String", ID=f"{name}_line_{n}_word_{w}", CONTENT=word.text, **_place(word.box))
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _add(parent: ET.Element, name: str, **attributes: str) -> ET.Element:
    return ET.SubElement(parent, name, attributes)


def _real(box: Box | None) -> bool:
    """Whether this is a real box of ordinary numbers, which is all that ALTO can hold."""
    sizes = (box.x1 - box.x0, box.y1 - box.y0) if box else ()
    return bool(box) and all(map(math.isfinite, (box.x0, box.y0))) and all(0 < size < math.inf for size in sizes)


def _number(value: float) -> str:
    """To a tenth of a pixel. A size smaller than that keeps one digit, so that it is not written as 0."""
    return f"{value:.1f}".removesuffix(".0") if abs(value) >= 0.05 or not value else f"{value:.1g}"


def _place(box: Box) -> dict[str, str]:
    return {
        "HPOS": _number(box.x0),
        "VPOS": _number(box.y0),
        "WIDTH": _number(box.x1 - box.x0),
        "HEIGHT": _number(box.y1 - box.y0),
    }


OPEN = 8
"""How many unfinished lines or blocks a new word or line may still join. Columns and stray words interleave."""
LOGO = 4
"""How many times taller than the word beside it a word must be to count as another kind of writing."""
RECENT = 20
"""How many of a block's last lines say where its column is. Enough to know it, and it keeps long pages quick."""
Frame = tuple[float, float, float, float]
"""A box as its text reads it: start, top, end and bottom, whatever way the writing is turned."""


def _frame(box: Box, angle: int) -> Frame:
    x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    return {0: (x0, y0, x1, y1), 90: (-y1, x0, -y0, x1), 180: (-x1, -y1, -x0, -y0), 270: (y0, -x1, y1, -x0)}[angle]


def _join(items: list, cost: Callable) -> list[list]:
    """Put each item in the open group it fits best, or start a group. Groups stay in the order they began."""
    groups: list[list] = []
    open_: list[list] = []
    for item in items:
        costs = [(price, n) for n, group in enumerate(open_) if (price := cost(group, item)) is not None]
        group = open_.pop(min(costs)[1]) if costs else []
        if not group:
            groups.append(group)
        group.append(item)
        open_[:] = [group, *open_][:OPEN]
    return groups


def _lines(words: list[Word]) -> list[list[Word]]:
    return _join(words, _along)


def _along(line: list[Word], word: Word) -> float | None:
    """How far `word` is from carrying on `line`, or None if it does not: level with it, the same size, just after."""
    last = line[-1]
    if word.angle != last.angle:
        return None
    a, b = _frame(last.selection().box, last.angle), _frame(word.selection().box, word.angle)
    heights = a[3] - a[1], b[3] - b[1]
    height = min(heights)
    start, gap = _frame(word.box, word.angle)[0], _frame(word.box, word.angle)[0] - _frame(last.box, last.angle)[2]
    if min(a[3], b[3]) - max(a[1], b[1]) < 0.5 * height or max(heights) > 2.5 * height:
        return None
    # A word several times the size of its neighbour is another kind of writing, such as a logo beside the text.
    own = [_frame(w.box, w.angle) for w in (last, word)]
    sizes = [frame[3] - frame[1] for frame in own]
    if all(any(c.isalnum() for c in w.text) for w in (last, word)) and max(sizes) > LOGO * min(sizes):
        return None
    # Not back before the last word, and not across a gap as wide as the space between columns.
    if start < _frame(last.box, last.angle)[0] - 0.5 * height or gap > 2 * height:
        return None
    return (abs(a[1] + a[3] - b[1] - b[3]) + max(gap, 0)) / height


def _blocks(lines: list[list[Word]]) -> list[list[list[Word]]]:
    return [[line for line, _ in block] for block in _join([(line, _span(line)) for line in lines], _under)]


def _span(line: list[Word]) -> Frame:
    """The line as its text reads it. Words whose place was only estimated do not stretch it, if others are sure."""
    sure = [word for word in line if not word.estimated] or line
    frames = [_frame(word.selection().box, word.angle) for word in sure]
    return min(f[0] for f in frames), min(f[1] for f in frames), max(f[2] for f in frames), max(f[3] for f in frames)


def _under(block: list[tuple[list[Word], Frame]], item: tuple[list[Word], Frame]) -> float | None:
    """How far the line is from being the next line of `block`, or None if it is not: just below, in its column."""
    (above, a), (line, b) = block[-1], item
    recent = block[-RECENT:]
    left, right = min(frame[0] for _, frame in recent), max(frame[2] for _, frame in recent)
    heights = a[3] - a[1], b[3] - b[1]
    height = min(heights)
    if line[0].angle != above[0].angle or max(heights) > 2 * height:
        return None
    # Below the last line, or level with it: a line whose middle words found no place arrives in two parts.
    if b[1] < a[1] - 0.5 * height or b[1] - a[3] > 1.5 * height:
        return None
    # Most of the line must lie in the block's column, and a line much wider than the column starts its own block.
    if min(right, b[2]) - max(left, b[0]) < 0.5 * (b[2] - b[0]) or b[2] - b[0] > 1.5 * (right - left):
        return None
    return (max(b[1] - a[3], 0) + abs(b[0] - left)) / height
