"""Built-in locators."""

import math
import os
from statistics import fmean

from PIL import ImageDraw
from PIL.Image import Image

from .ink import even_out, find_ink
from .models import Box, Line, Word

THREADS = 4  # more do not help
MIN_SCORE = 0.5  # the engine's confidence in a line
CLEAR = 0.8
PROBES = 10  # lines read both ways to see which way up the page is
MARGIN = 0.05
UPRIGHT = 0.9  # average confidence that needs no second look
UPSIDE_DOWN = 0.6  # average confidence below which the page may be upside down
MAX_REGIONS = 10000  # the engine's default of 1000 cuts the top off a dense page


def _bounds(quad) -> Box:
    xs, ys = [float(p[0]) for p in quad], [float(p[1]) for p in quad]
    return Box(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))


def _tilt(quad) -> float:
    (x0, y0), (x1, y1) = quad[0], quad[1]
    return math.degrees(math.atan2(float(y0 - y1), float(x1 - x0))) if x1 > x0 else 0.0


def _is_tall(box: Box) -> bool:
    return box.y1 - box.y0 >= 1.5 * (box.x1 - box.x0)


def _direction(words: list[Word], box: Box, text: str) -> int:
    if len(text.strip()) < 3 or not _is_tall(box):
        return 0
    # A single word does not show its direction; upward is the usual one for margins and chart axes.
    return 270 if words[-1].box.y0 > words[0].box.y0 else 90


def _follows(line: Line, other: Line) -> bool:
    """Whether `line` comes after `other` in reading order: row by row, each row from the left."""
    a, b = line.box, other.box
    shared = min(a.y1, b.y1) - max(a.y0, b.y0)
    if shared >= 0.5 * min(a.y1 - a.y0, b.y1 - b.y0):
        return a.x0 > b.x0
    return a.y0 + a.y1 > b.y0 + b.y1


def _put(lines: list[Line], extra: Line) -> None:
    """Add a line that was found later at its place on the page. A vertical line belongs to no row and goes last."""
    spot = len(lines)
    if not extra.angle:
        rows = [i for i, line in enumerate(lines) if not line.angle and _follows(extra, line)]
        spot = rows[-1] + 1 if rows else 0
    lines.insert(spot, extra)


def _covered(a: Box, b: Box) -> float:
    """How much of the smaller box the two share."""
    shared = max(min(a.x1, b.x1) - max(a.x0, b.x0), 0) * max(min(a.y1, b.y1) - max(a.y0, b.y0), 0)
    smaller = min((r.x1 - r.x0) * (r.y1 - r.y0) for r in (a, b))
    return shared / smaller if smaller else 0.0


class RapidLocator:
    """Line and word boxes from RapidOCR. Runs on CPU."""

    def __init__(self, threads: int | None = None) -> None:
        """`threads` is the number of cores for one page. Use 1 if you run several pages at once."""
        from rapidocr import RapidOCR

        threads = threads or min(THREADS, os.cpu_count() or 1)
        self._engine = RapidOCR(
            params={
                "Global.log_level": "error",
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                "Det.max_candidates": MAX_REGIONS,
            }
        )

    def __call__(self, image: Image) -> list[Line]:
        return self.finish(image, self.look(image))

    def look(self, image: Image) -> list[Line]:
        """One quick reading, enough to see whether the page is turned or tilted. It keeps badly read lines too."""
        return self._lines(image.convert("RGB"), turn=False)

    def finish(self, image: Image, seen: list[Line]) -> list[Line]:
        """The final lines of a page that needs no turning or levelling, given what `look` found on it."""
        lines = self._read(image, seen)
        ink = find_ink(image)
        left = ink.copy()
        for line in lines:
            left[max(int(line.box.y0), 0) : int(line.box.y1) + 1, max(int(line.box.x0), 0) : int(line.box.x1) + 1] = (
                False
            )
        if left.sum() > 0.03 * ink.sum():
            # Some writing was missed, usually because it is faint: look again at an evenly lit copy,
            # with the lines we already have painted over so that they are not read twice.
            rest = even_out(image)
            paint = ImageDraw.Draw(rest)
            for line in lines:
                paint.rectangle((line.box.x0, line.box.y0, line.box.x1, line.box.y1), fill=255)
            for extra in self._read(rest, whole=False):
                if all(_covered(extra.box, line.box) < 0.3 for line in lines):
                    _put(lines, extra)
        return lines

    def turn(self, image: Image, lines: list[Line]) -> int:
        """How far the page is turned: 0, 90 (it reads bottom to top), 180 (upside down) or 270 (top to bottom)."""
        if not lines:
            return 0
        long = [max(line.box.x1 - line.box.x0, line.box.y1 - line.box.y0) for line in lines]
        sideways = sum(size for size, line in zip(long, lines, strict=False) if _is_tall(line.box)) > 0.5 * sum(long)
        if not sideways and fmean(line.score for line in lines) >= UPRIGHT:
            return 0
        ways = (90, 270) if sideways else (0, 180)
        longest = sorted(zip(long, lines, strict=False), key=lambda pair: -pair[0])
        tries = [line.box for _, line in longest if _is_tall(line.box) == sideways][:PROBES]
        sure = {way: fmean(self._sureness(image, box, way) for box in tries) for way in ways}
        best = max(ways, key=sure.get)
        return best if sideways or sure[best] > sure[0] + MARGIN else 0

    def _sureness(self, image: Image, box: Box, way: int) -> float:
        piece = (
            image.convert("RGB")
            .crop((int(box.x0), int(box.y0), math.ceil(box.x1), math.ceil(box.y1)))
            .rotate(-way, expand=True)
        )
        result = self._engine(piece, use_det=False, use_cls=False, use_rec=True, return_word_box=False, text_score=0.0)
        return float(result.scores[0]) if result.scores else 0.0

    def _read(self, image: Image, found: list[Line] | None = None, whole: bool = True) -> list[Line]:
        # The engine can turn single lines by 180 degrees, but often does so to handwriting that is the right way up,
        # which ruins the reading. So ask for that only for badly read vertical lines, or if the whole page reads badly.
        page = image.convert("RGB")
        found = self._lines(page, turn=False) if found is None else found
        if not found:
            return []
        badly = whole and fmean(line.score for line in found) < UPSIDE_DOWN
        if badly or any(_is_tall(line.box) and line.score < CLEAR for line in found):
            turned = self._lines(page, turn=True)
            if badly and turned and fmean(line.score for line in turned) > fmean(line.score for line in found):
                # Only so sure: the whole page may be upside down, which `turn` finds out.
                found = [line.model_copy(update={"score": min(line.score, UPSIDE_DOWN)}) for line in turned]
            else:
                found = [line for line in found if not _is_tall(line.box)] + [
                    line for line in turned if _is_tall(line.box)
                ]
        return [line for line in found if line.score >= MIN_SCORE]

    def _lines(self, page: Image, turn: bool) -> list[Line]:
        # The engine remembers the options of its last call, so each call names them all.
        result = self._engine(page, use_det=True, use_cls=turn, use_rec=True, return_word_box=True, text_score=0.0)
        if result.boxes is None:
            return []
        lines = []
        for quad, text, score, words in zip(
            result.boxes, result.txts, result.scores, result.word_results, strict=False
        ):
            box = _bounds(quad)
            found = [Word(text=w[0], box=_bounds(w[2])) for w in words if w[0].strip() and w[2] is not None]
            found = found or [Word(text=text, box=box)]
            angle = _direction(found, box, text)
            words = [w.model_copy(update={"angle": angle}) for w in found]
            lines.append(
                Line(words=words, box=box, angle=angle, tilt=0.0 if angle else _tilt(quad), score=float(score))
            )
        return lines
