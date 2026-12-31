"""Write words into a PDF as invisible, selectable text."""

import math
from importlib.resources import files
from itertools import groupby
from statistics import fmean, median
from unicodedata import bidirectional

import pikepdf
from pikepdf import Array, Dictionary, Name

from .models import Page, Word

_GLYPH_WIDTH = 0.5  # em, for every character of the blank font
_DESCENT = 0.2  # ascent is 0.8, so one em is exactly the height of a word's box
_MAX_SLOPE = 0.2  # steeper than this is a bad fit, not a skewed scan

_TO_UNICODE = b"""/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
%d beginbfrange
%s
endbfrange
endcmap
CMapName currentdict /CMap defineresource pop
end
end"""


def make_font(pdf: pikepdf.Pdf) -> pikepdf.Object:
    """A font that covers all of Unicode with one empty glyph, so any script works and no real font is embedded."""
    data = files("ocrgraft").joinpath("assets/blank.ttf").read_bytes()
    descriptor = Dictionary(
        Type=Name.FontDescriptor,
        FontName=Name.OcrGraftBlank,
        Flags=4,
        FontBBox=Array([0, -200, 500, 800]),
        ItalicAngle=0,
        Ascent=800,
        Descent=-200,
        CapHeight=800,
        StemV=80,
        FontFile2=pdf.make_stream(data, Length1=len(data)),
    )
    cid_font = Dictionary(
        Type=Name.Font,
        Subtype=Name.CIDFontType2,
        BaseFont=Name.OcrGraftBlank,
        CIDSystemInfo=Dictionary(Registry=pikepdf.String("Adobe"), Ordering=pikepdf.String("Identity"), Supplement=0),
        FontDescriptor=pdf.make_indirect(descriptor),
        DW=int(_GLYPH_WIDTH * 1000),
        CIDToGIDMap=pdf.make_stream(b"\x00\x01" * 65536),
    )
    # A bfrange may only vary the last byte, hence one range per high byte (at most 100 per block).
    rows = [b"<%02X00> <%02XFF> <%02X00>" % (h, h, h) for h in range(256)]
    blocks = [rows[i : i + 100] for i in range(0, 256, 100)]
    body = b"\nendbfrange\n".join(b"%d beginbfrange\n%s" % (len(b), b"\n".join(b)) for b in blocks)
    cmap = _TO_UNICODE.replace(b"%d beginbfrange\n%s", body)
    return pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.Type0,
            BaseFont=Name.OcrGraftBlank,
            Encoding=Name("/Identity-H"),
            DescendantFonts=Array([pdf.make_indirect(cid_font)]),
            ToUnicode=pdf.make_stream(cmap),
        )
    )


def _codes(text: str) -> bytes:
    """The characters from left to right, as PDF expects them: Arabic and Hebrew are stored from their last letter to
    their first.
    """
    if any(bidirectional(ch) in ("R", "AL") for ch in text):
        # Numbers and Latin letters inside the word still run left to right.
        runs = [
            (forward, "".join(part))
            for forward, part in groupby(text, key=lambda ch: bidirectional(ch) in ("L", "EN", "AN"))
        ]
        text = "".join(run if forward else run[::-1] for forward, run in reversed(runs))
    return text.encode("utf-16-be", "replace")


def _balance(page: pikepdf.Page) -> tuple[int, int]:
    """How many q to put before the page's content and how many Q after it, so that its graphics state cannot leak into
    ours.
    """
    depth = lowest = 0
    try:
        for step in pikepdf.parse_content_stream(page, "q Q"):
            depth += 1 if str(step.operator) == "q" else -1
            lowest = min(lowest, depth)
    except pikepdf.PdfError:
        return 1, 1
    return 1 - lowest, 1 - lowest + depth


def _matrix(box: list[float], rotate: int, width: int, height: int) -> tuple[float, ...]:
    """Map image pixels, flipped to y-up, onto the visible page area, undoing the page's /Rotate."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    match rotate % 360:
        case 90:
            return (0, h / width, -w / height, 0, x1, y0)
        case 180:
            return (-w / width, 0, 0, -h / height, x1, y1)
        case 270:
            return (0, -h / width, w / height, 0, x0, y1)
        case _:
            return (w / width, 0, 0, h / height, x0, y0)


def _visible_box(page: pikepdf.Page) -> list[float]:
    def normal(raw) -> list[float]:
        a, b, c, d = (float(v) for v in raw)
        return [min(a, c), min(b, d), max(a, c), max(b, d)]

    media, crop = normal(page.mediabox), normal(page.cropbox)
    both = [max(media[0], crop[0]), max(media[1], crop[1]), min(media[2], crop[2]), min(media[3], crop[3])]
    return both if both[0] < both[2] and both[1] < both[3] else media


def _lines(words: list[Word]) -> list[list[Word]]:
    """Group consecutive words that continue to the right at the same height."""
    lines: list[list[Word]] = []
    for word in words:
        if lines and word.angle == 0 == lines[-1][-1].angle:
            last = lines[-1][-1].box
            middle = (word.box.y0 + word.box.y1) / 2
            if last.y0 < middle < last.y1 and word.box.x0 > last.x0:
                lines[-1].append(word)
                continue
        lines.append([word])
    return lines


def _baseline(line: list[Word], height: int) -> tuple[float, float, float]:
    """One font size and one straight, possibly tilted, bottom edge for the line: (size, angle, y at x=0).

    Giving each word its own baseline makes some viewers copy a skewed line in scrambled order.
    """
    size = max(median(w.box.y1 - w.box.y0 for w in line), 1.0)
    xs = [(w.box.x0 + w.box.x1) / 2 for w in line]
    ys = [height - (w.box.y0 + w.box.y1) / 2 for w in line]
    mean_x, mean_y = fmean(xs), fmean(ys)
    spread = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=False)) / spread if spread else 0.0
    if abs(slope) > _MAX_SLOPE:
        slope = 0.0
    return size, math.atan(slope), mean_y - size / 2 - slope * mean_x


def _tilted(word: Word, height: int) -> str:
    """Operators for one word of a tilted page, whose box is the upright box around it."""
    box, codes = word.box, _codes(word.text)
    cos, sin = math.cos(math.radians(word.tilt)), math.sin(math.radians(word.tilt))
    length, size = word.extent()
    stretch = 100 * length / (len(codes) // 2 * _GLYPH_WIDTH * size)
    drop = size / 2 - _DESCENT * size
    x = (box.x0 + box.x1) / 2 - length / 2 * cos + drop * sin
    y = height - (box.y0 + box.y1) / 2 - length / 2 * sin - drop * cos
    place = f"{cos:.5f} {sin:.5f} {-sin:.5f} {cos:.5f} {x:.3f} {y:.3f}"
    return f"{size:.3f} Tf {stretch:.3f} Tz {place} Tm <{codes.hex()}0020> Tj"


def _turned(word: Word, height: int) -> str:
    """Operators for one word that runs up (90), upside down (180) or down (270) the page."""
    box, codes = word.box, _codes(word.text)
    across, down = box.x1 - box.x0, box.y1 - box.y0
    size, length = (max(down, 1.0), across) if word.angle == 180 else (max(across, 1.0), down)
    stretch = 100 * max(length, 1.0) / (len(codes) // 2 * _GLYPH_WIDTH * size)
    match word.angle:
        case 90:
            place = f"0 1 -1 0 {box.x1 - _DESCENT * size:.3f} {height - box.y1:.3f}"
        case 180:
            place = f"-1 0 0 -1 {box.x1:.3f} {height - box.y0 - _DESCENT * size:.3f}"
        case _:
            place = f"0 -1 1 0 {box.x0 + _DESCENT * size:.3f} {height - box.y0:.3f}"
    return f"{size:.3f} Tf {stretch:.3f} Tz {place} Tm <{codes.hex()}0020> Tj"


def add_text_layer(page: pikepdf.Page, content: Page, font: pikepdf.Object, rotate: int = 0) -> None:
    if not content.words:
        return
    resource = page.add_resource(font, Name.Font, prefix="OcrGraft")
    matrix = _matrix(_visible_box(page), rotate, content.width, content.height)
    ops = ["q", " ".join(f"{v:.6f}" for v in matrix) + " cm", "BT", "3 Tr"]
    for line in _lines([word.selection() for word in content.words]):
        if line[0].angle:
            ops.append(f"{resource} {_turned(line[0], content.height)}")
            continue
        if any(word.tilt for word in line):
            ops += [f"{resource} {_tilted(word, content.height)}" for word in line]
            continue
        size, slope, start = _baseline(line, content.height)
        cos, sin = math.cos(slope), math.sin(slope)
        for word in line:
            codes = _codes(word.text)
            natural = len(codes) // 2 * _GLYPH_WIDTH * size
            stretch = 100 * max(word.box.x1 - word.box.x0, 1.0) / cos / natural
            y = start + math.tan(slope) * word.box.x0 + _DESCENT * size
            # The trailing space is what keeps words apart when the text is searched or copied.
            ops.append(
                f"{resource} {size:.3f} Tf {stretch:.3f} Tz {cos:.5f} {sin:.5f} {-sin:.5f} {cos:.5f} "
                f"{word.box.x0:.3f} {y:.3f} Tm <{codes.hex()}0020> Tj"
            )
    ops += ["ET", "Q"]
    # Wrapping the old content keeps its graphics state from leaking into ours.
    before, after = _balance(page)
    page.contents_add(b"q\n" * before, prepend=True)
    page.contents_add(b"\n" + b"Q\n" * after + "\n".join(ops).encode("ascii"))
