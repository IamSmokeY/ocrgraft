"""Make a fake two-column scan (slightly skewed and noisy) plus the clean text an AI OCR model would return."""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
TITLE = "Quarterly Report on River Levels"
LEFT = [
    "The survey team measured the",
    "river at 14 stations between",
    "March and June 2026. Levels",
    "rose by 3.75 metres near the",
    "old bridge, which was closed",
    "to traffic for nine days.",
]
RIGHT = [
    "Repairs cost $48,200 in total.",
    "Dr. Amélie Novák led the",
    "inspection and found no",
    "structural damage. A second",
    "visit is planned for October,",
    "subject to funding.",
]


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size) if Path(FONT).exists() else ImageFont.load_default(size)


def true_boxes() -> list[tuple[str, float, float, float, float]]:
    """Where every word really is on the unskewed page, in reading order: (text, x0, y0, x1, y1)."""
    rows = [(300, 110, 64, TITLE)]
    rows += [(x, 300 + i * 72, 42, line) for x, lines in ((130, LEFT), (880, RIGHT)) for i, line in enumerate(lines)]
    out = []
    for x, y, size, line in rows:
        font, done = _font(size), ""
        for word in line.split():
            left = x + font.getlength(done)
            out.append((word, left, y, left + font.getlength(word), y + size))
            done += word + " "
    return out


def make(skew: float = 0.4) -> tuple[Image.Image, str]:
    img = Image.new("L", (1654, 1100), 246)
    d = ImageDraw.Draw(img)
    d.text((300, 110), TITLE, font=_font(64), fill=25)
    body = _font(42)
    for x, lines in ((130, LEFT), (880, RIGHT)):
        for i, line in enumerate(lines):
            d.text((x, 300 + i * 72), line, font=body, fill=35)
    img = img.rotate(skew, fillcolor=246, resample=Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(0.8))
    rnd = random.Random(0)
    px = img.load()
    for _ in range(9000):
        px[rnd.randrange(img.width), rnd.randrange(img.height)] = rnd.randrange(90, 220)
    return img.convert("RGB"), f"# {TITLE}\n\n{' '.join(LEFT)}\n\n{' '.join(RIGHT)}\n"
