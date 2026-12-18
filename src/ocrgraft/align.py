"""Give every word of accurate, position-less text a box, using rough text that has boxes.

1. Anchor: detected lines that clearly match a stretch of the text are tied to it, whatever the reading order.
2. Spread: the remaining lines are matched outward from placed neighbours. What follows the line above, or the
   cell to the left, is a strong hint even when the detector misread most letters.
3. Cut: each line is divided into its words, at the gaps in the ink when the page image is available.
"""

import itertools
import math
import unicodedata
from statistics import fmean, median

import numpy as np
from PIL.Image import Image
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .assign import assign
from .ink import (
    advance,
    find_blobs,
    find_ink,
    find_patches,
    fit_height,
    split_line,
    trim_ends,
)
from .markup import Block, parse
from .models import Box, Line, Word

Span = tuple[int, int]
ANCHOR_SCORE = 80.0
ANCHOR_LENGTH = 8
SPREAD_SCORE = 0.6
SUPPORT = 0.06
CROSSING = 0.15
BLOCK_END = 0.04
WEAK_SCORE = 0.43
UNREADABLE = 0.35
TRUSTED = 0.4
LETTER_WIDTH = 0.4  # of the line height, when the page offers nothing to measure
ALIKE = 0.75  # for tying a short line to the one place in the unused text that reads the same
REACH = 4  # words
TOUCH = 0.12  # of the line height: pieces this close belong to one line
SIDE = 0.05  # of the line height, added left and right of a word's ink
LOOSE = 0.6  # cost of leaving a letter between two lines unused, against 1 for a wrong letter
ROOMY = 0.8  # a line this full has no space for words that were not read in it
HEMMED = 0.2  # allowance for a line boxed in between two placed ones, or right beside one
BESIDE = 4.0  # line heights
ROWS = 1.6  # line heights: more than this is not one row
BRIDGE_SCORE = 0.6  # least likeness for text placed between two sure lines
BLIND = 0.35  # likeness assumed for ink that was never read
SLACK = 0.7  # letters; without it a lone 1 never fits, being so narrow
HOLE_MIN, HOLE_MAX = 0.5, 1.8  # share of the words' own width a gap in a line must offer
HOLE_WORDS = 3  # detectors skip a word or two inside a line, not more
FAINT = 0.35  # likeness below which a reading speaks against a match, whatever its length
CROWD = 0.15  # cost per letter of giving one of two lines more text than its share of their width
STRAY = 1.5  # line heights a short line may lie outside the stretch between its sure neighbours
MISFIT = 0.45  # log ratio: up to about 1.6 times too wide or too narrow


SHAPES = {
    ord(ch): shape
    for shape, group in {
        "1": "li|!][/\\j",
        "0": "oqd",
        "5": "$s",
        "2": "z",
        "8": "b&",
        "9": "g",
        "-": "~_—–・·•",
    }.items()
    for ch in group
}
"""Letters and signs that short readings mix up."""


def _fold(ch: str) -> str:
    """Normalise one character to exactly one character, so indexes stay valid."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFKC", ch).casefold() or ch)[0]


def _upright(box: Box, angle: int, width: int, height: int) -> Box:
    if angle == 90:
        return Box(x0=height - box.y1, y0=box.x0, x1=height - box.y0, y1=box.x1)
    if angle == 270:
        return Box(x0=box.y0, y0=width - box.x1, x1=box.y1, y1=width - box.x0)
    return box


def _turn_back(box: Box, angle: int, width: int, height: int) -> Box:
    if angle == 90:
        return Box(x0=box.y0, y0=height - box.x1, x1=box.y1, y1=height - box.x0)
    if angle == 270:
        return Box(x0=width - box.y1, y0=box.x0, x1=width - box.y0, y1=box.x1)
    return box


def _join(lines: list[Line]) -> list[Line]:
    """Put together the pieces of a line that the detector cut without a gap, such as 64. and 500."""
    out: list[Line] = []
    for line in sorted(lines, key=lambda line: line.box.x0):
        box = line.box
        for k, other in enumerate(out):
            gap, height = box.x0 - other.box.x1, min(box.y1 - box.y0, other.box.y1 - other.box.y0)
            shared = min(box.y1, other.box.y1) - max(box.y0, other.box.y0)
            tall = max(box.y1 - box.y0, other.box.y1 - other.box.y0)
            if line.angle == other.angle == 0 and -TOUCH * height <= gap <= TOUCH * height and shared > 0.7 * tall:
                out[k] = other.model_copy(
                    update={"words": other.words + line.words, "box": Box.around([other.box, box])}
                )
                break
        else:
            out.append(line)
    return sorted(out, key=lambda line: (line.box.y0, line.box.x0)) if len(out) < len(lines) else lines


class _Text:
    """The accurate text as one string of folded characters, with word and block boundaries."""

    def __init__(self, blocks: list[Block]) -> None:
        self.tokens = [token for block in blocks for token in block]
        self.block = [b for b, block in enumerate(blocks) for _ in block]
        self.shown = ["".join(token.text.split()) for token in self.tokens]
        self.chars = "".join(_fold(ch) for word in self.shown for ch in word)
        self.owner = [w for w, word in enumerate(self.shown) for _ in word]
        self.starts = [0]
        for word in self.shown:
            self.starts.append(self.starts[-1] + len(word))
        self.breaks = {
            self.starts[w]
            for w, token in enumerate(self.tokens)
            if w and token.line_start and self.block[w - 1] == self.block[w]
        }
        self.line_of: list[int | None] = [None] * len(self.chars)

    def claim(self, line: int, span: Span) -> None:
        self.line_of[span[0] : span[1]] = [line] * (span[1] - span[0])

    def is_block(self, lo: int, hi: int) -> bool:
        """Whether the span is exactly one block, such as a table cell."""
        first, last = self.owner[lo], self.owner[hi - 1]
        opens = lo == self.starts[first] and (first == 0 or self.block[first - 1] != self.block[first])
        closes = hi == self.starts[last + 1] and (
            last + 1 == len(self.block) or self.block[last + 1] != self.block[last]
        )
        return opens and closes and self.block[first] == self.block[last]

    def is_free(self, lo: int, hi: int) -> bool:
        return all(line is None for line in self.line_of[lo:hi])


def _anchor(strings: list[str], text: _Text) -> list[Span | None]:
    free = list(text.chars)
    spans: list[Span | None] = [None] * len(strings)
    # Longest first: the most distinctive. The sort is stable, so repeated lines stay in page order.
    for i in sorted(range(len(strings)), key=lambda i: -len(strings[i])):
        line = strings[i]
        if len(line) < ANCHOR_LENGTH or len(text.chars) < len(line) * 0.6:
            continue
        hit = fuzz.partial_ratio_alignment(line, "".join(free), score_cutoff=ANCHOR_SCORE)
        if not hit:
            continue
        start, end = _to_words(text, hit.dest_start, hit.dest_end)
        if start < end and "\0" not in free[start:end]:
            spans[i] = (start, end)
            free[start:end] = "\0" * (end - start)
            text.claim(i, (start, end))
    for i, span in enumerate(spans):
        if span:
            lo, hi = _widen(strings[i], span, text)
            # Wait for other anchors before completing a truncated word. A
            # hyphen or an occupied suffix can mean it continues on another line.
            end = text.starts[text.owner[hi - 1] + 1]
            if (
                hi < end
                and end in text.breaks
                and end - lo <= len(strings[i])
                and not strings[i].endswith(("-", "‐", "‑"))
                and text.is_free(hi, end)
            ):
                hi = end
            spans[i] = (lo, hi)
            text.claim(i, spans[i])
    return spans


def _to_words(text: _Text, start: int, end: int, slack: int = 3) -> Span:
    """Round a span to whole words, unless it ends well inside one (a word hyphenated across lines)."""

    def nearest(at: int) -> int:
        if at >= len(text.chars):
            return at
        low, high = text.starts[text.owner[at]], text.starts[text.owner[at] + 1]
        near = low if at - low <= high - at else high
        return near if abs(near - at) <= slack else at

    return nearest(start), nearest(end)


def _widen(line: str, span: Span, text: _Text) -> Span:
    """Stretch a span over free neighbouring text when that matches more of the line (the detector skipped a word)."""

    def blocks(lo: int, hi: int):
        return [b for b in Levenshtein.editops(line, text.chars[lo:hi]).as_matching_blocks() if b.size]

    start, end = span
    reach = max(len(line) // 2, 4)
    low, high = start, end
    while low > 0 and start - low < reach and text.line_of[low - 1] is None:
        low -= 1
    while high < len(text.chars) and high - end < reach and text.line_of[high] is None:
        high += 1
    best = sum(b.size for b in blocks(start, end))
    for lo, hi in ((start, high), (low, end)):
        found = blocks(lo, hi)
        solid = [b for b in found if b.size >= 2]
        if solid and sum(b.size for b in found) >= best + 3:
            best = sum(b.size for b in found)
            span = (min(start, lo + solid[0].b), max(end, lo + solid[-1].b + solid[-1].size))
            span = _to_words(text, *span)
            if not all(text.line_of[k] is None for k in (*range(span[0], start), *range(end, span[1]))):
                span = (start, end)
    return span


def _neighbours(boxes: list[Box]) -> list[dict[str, int | None]]:
    """For every line, the closest line above and below in its column, and left and right in its row."""

    def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
        return (min(a1, b1) - max(a0, b0)) / max(min(a1 - a0, b1 - b0), 1.0)

    out = []
    for i, box in enumerate(boxes):
        near: dict[str, tuple[float, int] | None] = dict.fromkeys(("above", "below", "left", "right"))

        def offer(side: str, distance: float, j: int) -> None:
            if near[side] is None or distance < near[side][0]:
                near[side] = (distance, j)

        for j, other in enumerate(boxes):
            if i == j:
                continue
            if overlap(box.y0, box.y1, other.y0, other.y1) > 0.5:
                if other.x0 < box.x0:
                    offer("left", box.x0 - other.x1, j)
                else:
                    offer("right", other.x0 - box.x1, j)
            elif overlap(box.x0, box.x1, other.x0, other.x1) > 0.3:
                if other.y0 < box.y0:
                    offer("above", box.y0 - other.y1, j)
                else:
                    offer("below", other.y0 - box.y1, j)
        out.append({side: hit[1] if hit else None for side, hit in near.items()})
    return out


def _spread(strings: list[str], boxes: list[Box], spans: list[Span | None], text: _Text) -> None:
    near = _neighbours(boxes)
    total = len(text.chars)
    cache: dict[tuple[int, int, int], float] = {}
    shape = [(b.x1 - b.x0) / (b.y1 - b.y0) if b.y1 > b.y0 else 0.0 for b in boxes]
    pitch = [shape[i] / len(s) for i, s in enumerate(strings) if len(s) >= ANCHOR_LENGTH and shape[i] > 2]
    expected = [a / median(pitch) if pitch and a > 4 else 0.0 for a in shape]

    # Where most lines were read well, a line that reads differently is a different line. Elsewhere it says nothing.
    long = [i for i, string in enumerate(strings) if len(string) >= ANCHOR_LENGTH]
    floor = FAINT if 2 * sum(spans[i] is not None for i in long) >= len(long) else 0.0

    def fit(i: int, lo: int, hi: int) -> float:
        if (i, lo, hi) not in cache:
            line, run = strings[i], text.chars[lo:hi]
            size = min(len(line), len(run)) / max(len(line), len(run))
            alike = Levenshtein.normalized_similarity(line, run)
            if len(line) < 0.5 * expected[i]:
                # The detector saw a long line but read next to nothing: go by the line's width instead.
                size, alike = min(expected[i], len(run)) / max(expected[i], len(run)), UNREADABLE
            elif alike < floor:
                return -1.0
            score = 0.6 * alike + 0.4 * size
            crossed = text.block[text.owner[hi - 1]] - text.block[text.owner[lo]]
            closes = hi == total or text.block[text.owner[hi]] != text.block[text.owner[hi - 1]]
            cache[i, lo, hi] = score - CROSSING * crossed + BLOCK_END * closes
        return cache[i, lo, hi]

    # The text right next to a neighbour may already be taken, e.g. by the second line of the same cell.
    def next_free(at: int) -> int:
        while at < total and text.line_of[at] is not None:
            at += 1
        return at

    def last_free(at: int) -> int:
        while at > 0 and text.line_of[at - 1] is not None:
            at -= 1
        return at

    def options(i: int, starts: set[int], ends: set[int]):
        limit = int(1.6 * max(len(strings[i]), expected[i] if len(strings[i]) < 0.5 * expected[i] else 0)) + 4
        for lo in starts:
            if lo >= total or text.line_of[lo] is not None:
                continue
            for w in range(text.owner[lo], len(text.shown)):
                hi = text.starts[w + 1]
                if (
                    text.line_of[hi - 1] is not None
                    or not text.is_free(max(lo, text.starts[w]), hi)
                    or (hi - lo > limit and w > text.owner[lo])
                ):
                    break
                yield fit(i, lo, hi) + SUPPORT * (hi in ends), lo, hi
        for hi in ends:
            if hi <= 0 or text.line_of[hi - 1] is not None:
                continue
            for w in range(text.owner[hi - 1], -1, -1):
                lo = text.starts[w]
                if not text.is_free(lo, min(hi, text.starts[w + 1])) or (hi - lo > limit and w < text.owner[hi - 1]):
                    break
                yield fit(i, lo, hi) + SUPPORT * (lo in starts), lo, hi

    waiting = [i for i, span in enumerate(spans) if span is None and strings[i]]
    while waiting:
        best = weak = None
        for i in waiting:
            sides = near[i]
            starts = {next_free(spans[j][1]) for j in (sides["above"], sides["left"]) if j is not None and spans[j]}
            ends = {last_free(spans[j][0]) for j in (sides["below"], sides["right"]) if j is not None and spans[j]}
            if sides["above"] is None and sides["left"] is None:
                starts.add(0)
            if sides["below"] is None and sides["right"] is None:
                ends.add(total)
            for score, lo, hi in options(i, starts, ends):
                if best is None or score > best[0]:
                    best = (score, i, lo, hi)
            if sides["left"] is not None and spans[sides["left"]]:
                # A misread table cell: too little text to compare,
                # but it follows its left neighbour and is a whole cell.
                after = next_free(spans[sides["left"]][1])
                for score, lo, hi in options(i, {after}, ends):
                    if text.is_block(lo, hi) and (weak is None or score > weak[0]):
                        weak = (score, i, lo, hi)
        if best is None or best[0] < SPREAD_SCORE:
            best = weak if weak and weak[0] >= WEAK_SCORE else None
        if best is None:
            # Nothing hangs off a placed neighbour any more: look at the edges of every free stretch.
            free = [k for k in range(total) if text.line_of[k] is None]
            heads = {k for k in free if k == 0 or text.line_of[k - 1] is not None}
            tails = {k + 1 for k in free if k + 1 == total or text.line_of[k + 1] is not None}
            best = max(
                ((s, i, lo, hi) for i in waiting if len(strings[i]) > 1 for s, lo, hi in options(i, heads, tails)),
                default=None,
            )
            if best is None or best[0] < SPREAD_SCORE + SUPPORT:
                break
        _, i, lo, hi = best
        spans[i] = (lo, hi)
        text.claim(i, (lo, hi))
        waiting.remove(i)


def _settle(strings: list[str], boxes: list[Box], spans: list[Span | None], text: _Text) -> None:
    """Move words across the border between lines that follow each other in the text, if they read better there."""
    order = sorted((span, i) for i, span in enumerate(spans) if span)
    edges = {at: w for w, at in enumerate(text.starts)}
    for (_, i), (_, j) in itertools.pairwise(order):
        (lo, end), (start, hi) = spans[i], spans[j]
        if end not in edges or start not in edges or not text.is_free(end, start) or edges[start] - edges[end] > REACH:
            continue
        near = range(max(edges[end] - REACH, text.owner[lo] + 1), min(edges[start] + REACH, text.owner[hi - 1]) + 1)

        heights = [boxes[k].y1 - boxes[k].y0 for k in (i, j)]
        widths = [boxes[k].x1 - boxes[k].x0 for k in (i, j)]
        # Written at about the same size, in the same block.
        alike = max(heights) < 1.5 * min(heights) and text.block[text.owner[end - 1]] == text.block[text.owner[start]]

        def crowding(a: int, b: int) -> float:
            """Letters that sit in the wrong line if both are written equally wide."""
            first, second = (sum(map(advance, text.chars[x:y])) for x, y in ((lo, a), (b, hi)))
            return abs(first - (first + second) * widths[0] / sum(widths))

        def cost(a: int, b: int) -> float:
            first = Levenshtein.distance(strings[i], text.chars[lo:a])
            letters = first + Levenshtein.distance(strings[j], text.chars[b:hi]) + LOOSE * (b - a)
            # A source line break can resolve a disputed edge. A missing single
            # glyph alone is too easy to force onto an unrelated line.
            if a == b and a in text.breaks and start - end != 1:
                letters -= 1.5
            return letters + (CROWD * crowding(a, b) if alike else 0.0)

        spots = [text.starts[w] for w in near]
        # Only change what is clearly better: a tie says nothing.
        best = min(((cost(a, b), a, b) for a in spots for b in spots if a <= b), default=None)
        if best and best[0] < cost(end, start) - 0.5:
            text.line_of[lo:hi] = [None] * (hi - lo)
            spans[i], spans[j] = (lo, best[1]), (best[2], hi)
            text.claim(i, spans[i])
            text.claim(j, spans[j])


def _trim(strings: list[str], boxes: list[Box], spans: list[Span | None], text: _Text, pitch: float) -> None:
    """Free words at the ends of a line that were not read there, if the line is also too short to hold them."""
    for i, span in enumerate(spans):
        if not span:
            continue
        lo, hi = span
        room = (boxes[i].x1 - boxes[i].x0) / (boxes[i].y1 - boxes[i].y0) / pitch
        while text.owner[lo] < text.owner[hi - 1]:
            whole = Levenshtein.distance(strings[i], text.chars[lo:hi])
            first, last = text.starts[text.owner[lo] + 1], text.starts[text.owner[hi - 1]]
            for a, b in ((first, hi), (lo, last)):
                lost = hi - lo - (b - a)
                if (
                    whole - Levenshtein.distance(strings[i], text.chars[a:b]) >= lost
                    and _need(text.shown[text.owner[a] : text.owner[b - 1] + 1]) > room * ROOMY
                ):
                    break
            else:
                break
            lo, hi = a, b
        if (lo, hi) != span:
            text.line_of[span[0] : span[1]] = [None] * (span[1] - span[0])
            spans[i] = (lo, hi)
            text.claim(i, spans[i])


def _drop_strays(strings: list[str], boxes: list[Box], spans: list[Span | None], text: _Text, size: float) -> None:
    """Free short lines that lie away from the text around them: they matched a lookalike elsewhere on the page.

    The text around them is judged by the nearest lines on either side that are long and were read well.
    """
    order = [i for _, i in sorted((span, i) for i, span in enumerate(spans) if span)]

    def is_sure(i: int) -> bool:
        lo, hi = spans[i]
        return (
            min(hi - lo, len(strings[i])) >= ANCHOR_LENGTH
            and Levenshtein.normalized_similarity(strings[i], text.chars[lo:hi]) > 0.6
        )

    def belongs(i: int, j: int) -> bool:
        """Whether two lines that follow each other in the text also do on the page."""
        a, b = boxes[i], boxes[j]
        if spans[i][1] != spans[j][0] or not _follows(a, b):
            return False
        if _same_row(a, b):
            return b.x0 - a.x1 < BESIDE * size
        return b.y0 - a.y1 < size and min(a.x1, b.x1) > max(a.x0, b.x0)

    def is_unique(i: int) -> bool:
        """Whether a line reads exactly like its text, and nothing else in the text does."""
        run = text.chars[slice(*spans[i])]
        if len(run) < 4 or strings[i] != run:
            return False
        edges, at, seen = set(text.starts), -1, 0
        while (at := text.chars.find(run, at + 1)) >= 0:
            seen += at in edges and at + len(run) in edges
        return seen == 1

    sure = [is_sure(i) for i in order]
    company = [False] * len(order)
    for n, (i, j) in enumerate(itertools.pairwise(order)):
        if belongs(i, j):
            company[n] = company[n + 1] = True
    strays = []
    for n, i in enumerate(order):
        if sure[n] or company[n] or is_unique(i):
            continue
        before = next((order[k] for k in range(n - 1, -1, -1) if sure[k]), None)
        after = next((order[k] for k in range(n + 1, len(order)) if sure[k]), None)
        if before is None or after is None:
            continue
        if text.block[text.owner[spans[before][1] - 1]] != text.block[text.owner[spans[after][0]]]:
            continue  # the order of separate fields or cells says little about where they are
        if _is_stray(boxes[i], boxes[before], boxes[after], STRAY * size):
            strays.append(i)
    for i in strays:
        text.line_of[spans[i][0] : spans[i][1]] = [None] * (spans[i][1] - spans[i][0])
        spans[i] = None


def _is_stray(box: Box, before: Box, after: Box, slack: float) -> bool:
    if not _follows(before, after):
        return False  # a new column or a side note: no telling where the text between them went
    middle = (box.y0 + box.y1) / 2
    if not min(before.y0, after.y0) - slack <= middle <= max(before.y1, after.y1) + slack:
        return True
    early = _same_row(before, box) and box.x1 < before.x0 - slack
    late = _same_row(after, box) and box.x0 > after.x1 + slack
    if _same_row(before, after):
        return early or late
    return (early and not _same_row(after, box)) or (late and not _same_row(before, box))


def _find_leftovers(strings: list[str], boxes: list[Box], spans: list[Span | None], text: _Text) -> bool:
    """Tie short lines to the one place in the unused text that reads the same. Returns whether any were found.

    If there are several such places, there must be as many such lines; they are then paired in reading order.
    """
    places: dict[str, list[Span]] = {}
    for w in range(len(text.shown)):
        for end in range(w + 1, min(w + 5, len(text.shown)) + 1):
            lo, hi = text.starts[w], text.starts[end]
            if not text.is_free(lo, hi) or text.block[w] != text.block[end - 1]:
                break
            places.setdefault(text.chars[lo:hi], []).append((lo, hi))
    waiting: dict[str, list[int]] = {}
    for i, span in enumerate(spans):
        if span is None and len(strings[i]) >= 2:
            near = [run for run in places if Levenshtein.normalized_similarity(strings[i], run, score_cutoff=ALIKE)]
            if near:
                waiting.setdefault(
                    max(near, key=lambda run: Levenshtein.normalized_similarity(strings[i], run)), []
                ).append(i)
    found = False
    for run in sorted(waiting, key=len, reverse=True):
        spots = [span for span in places[run] if text.is_free(*span)]
        if len(spots) == len(waiting[run]):
            for i, span in zip(sorted(waiting[run], key=_reading_order(boxes)), spots, strict=False):
                if not text.is_free(*span):
                    continue
                spans[i] = span
                text.claim(i, span)
                found = True
    return found


def _reading_order(boxes: list[Box]):
    """Sort key for line numbers: rows from top to bottom, and left to right within a row."""
    rows: dict[int, int] = {}
    last, row = None, -1
    for i in sorted(range(len(boxes)), key=lambda i: boxes[i].y0 + boxes[i].y1):
        if last is None or not _same_row(last, boxes[i]):
            last, row = boxes[i], row + 1
        rows[i] = row
    return lambda i: (rows[i], boxes[i].x0)


def _same_row(a: Box, b: Box) -> bool:
    return min(a.y1, b.y1) - max(a.y0, b.y0) > 0.5 * min(a.y1 - a.y0, b.y1 - b.y0)


def _follows(a: Box, b: Box) -> bool:
    """Whether b can come after a when reading."""
    if _same_row(a, b):
        return a.x0 + a.x1 < b.x0 + b.x1
    return a.y0 + a.y1 < b.y0 + b.y1


def _is_beside(i: int, other: Box | None, lines: list[Line]) -> bool:
    """Whether line i is the next thing to the left or right of a box, in the same row."""
    box = lines[i].box
    if other is None or not _same_row(box, other):
        return False
    left, right = sorted((box, other), key=lambda b: b.x0)
    if right.x0 - left.x1 > BESIDE * (other.y1 - other.y0):
        return False
    return not any(
        _same_row(line.box, other) and left.x1 <= (line.box.x0 + line.box.x1) / 2 <= right.x0
        for k, line in enumerate(lines)
        if k != i
    )


def _bridge(
    strings: list[str], lines: list[Line], spans: list[Span | None], text: _Text, pitch: float, size: float
) -> None:
    """Match text left between two placed lines to the unused lines between them, by order, width and likeness."""
    order = _reading_order([line.box for line in lines])
    w = 0
    while w < len(text.shown):
        if not text.is_free(text.starts[w], text.starts[w + 1]):
            w += 1
            continue
        end = w + 1
        while end < len(text.shown) and text.is_free(text.starts[end], text.starts[end + 1]):
            end += 1
        before = next((lines[i].box for i in reversed(text.line_of[: text.starts[w]]) if i is not None), None)
        after = next((lines[i].box for i in text.line_of[text.starts[end] :] if i is not None), None)
        spare = [
            i
            for i, line in enumerate(lines)
            if spans[i] is None
            and line.angle == 0
            and (before is None or _follows(before, line.box))
            and (after is None or _follows(line.box, after))
            and any(
                b and (_same_row(b, line.box) or min(b.x1, line.box.x1) > max(b.x0, line.box.x0))
                for b in (before, after)
            )
        ]
        row = _whole_row(spare, range(w, end), strings, lines, text, pitch, size)
        if row:
            lines.append(Line(words=[Word(text="", box=row)], box=row))
            strings.append("")
            spans.append((text.starts[w], text.starts[end]))
            text.claim(len(lines) - 1, spans[-1])
            w = end
            continue
        for i, first, last in _pair_up(
            sorted(spare, key=order), range(w, end), strings, lines, text, pitch, size, (before, after)
        ):
            spans[i] = (text.starts[first], text.starts[last])
            text.claim(i, spans[i])
        w = end


def _whole_row(
    spare: list[int], words: range, strings: list[str], lines: list[Line], text: _Text, pitch: float, size: float
) -> Box | None:
    """The one row of writing that was never read, if it is all that is unused here and has room for all the words."""
    if len(spare) < 2 or len(words) < 2 or any(strings[i] for i in spare):
        return None
    boxes = [lines[i].box for i in spare]
    row = Box.around(boxes)
    if not all(_same_row(a, b) for a in boxes for b in boxes) or row.y1 - row.y0 > ROWS * size:
        return None
    misfit = abs(
        math.log(_need(text.shown[words.start : words.stop]) * pitch * max(size, row.y1 - row.y0) / (row.x1 - row.x0))
    )
    return row if misfit <= MISFIT else None


def _pair_up(
    spare: list[int],
    words: range,
    strings: list[str],
    lines: list[Line],
    text: _Text,
    pitch: float,
    size: float,
    around: tuple[Box | None, Box | None],
) -> list[tuple[int, int, int]]:
    """Best way to lay the words over the lines, both in order; either may be skipped. (line, first word, end) each."""
    sizes = [0.0]
    for w in words:
        sizes.append(sizes[-1] + sum(map(advance, text.shown[w])) + 0.6)
    count = len(words)
    best = [0.0] * (count + 1)
    trail: list[list[int]] = []
    for i in spare:
        box = lines[i].box
        # Bare ink is as tall as its letters, not as its line: a word without tall letters would seem too wide.
        room = (box.x1 - box.x0) / (box.y1 - box.y0 if strings[i] else max(size, box.y1 - box.y0)) / pitch
        hemmed = all(b is not None and _same_row(b, box) for b in around)
        opens, closes = (_is_beside(i, b, lines) for b in around)
        # For one missing word right beside its neighbour an exact reading
        # is stronger evidence than a width inferred from the page median.
        adjacent = (
            count == 1
            and (opens or closes)
            and strings[i] == text.chars[text.starts[words.start] : text.starts[words.stop]]
        )
        row, back = best[:], [-1] * (count + 1)
        for end in range(1, count + 1):
            if row[end - 1] > row[end]:
                row[end], back[end] = row[end - 1], -2
            for start in range(end - 1, -1, -1):
                need = sizes[end] - sizes[start] - 0.6
                misfit = abs(math.log((max(need, 0.1) + SLACK) / (room + SLACK)))
                if misfit > MISFIT and not adjacent:
                    if need > room:
                        break
                    continue
                run = text.chars[text.starts[words[start]] : text.starts[words[end - 1] + 1]]
                alike = Levenshtein.normalized_similarity(strings[i], run) if strings[i] else BLIND
                if len(run) <= 2 and len(strings[i]) == len(run):
                    alike = max(
                        alike,
                        Levenshtein.normalized_similarity(strings[i].translate(SHAPES), run.translate(SHAPES)) * 0.8,
                    )
                # Between two placed neighbours in the same row, or right beside one when nothing else is missing,
                # there is little else it could be.
                sure = hemmed or ((opens or closes) and end - start == count)
                least = BRIDGE_SCORE - (HEMMED if sure else 0)
                gain = best[start] + (0.6 * alike + 0.4 * math.exp(-misfit) - least) * need
                if gain > row[end]:
                    row[end], back[end] = gain, start
        best = row
        trail.append(back)
    pairs, end = [], count
    for i, back in zip(reversed(spare), reversed(trail), strict=False):
        while back[end] == -2:
            end -= 1
        if back[end] >= 0:
            pairs.append((i, words[back[end]], words[end - 1] + 1))
            end = back[end]
    return pairs


class _Geometry:
    """Where a detected line runs: its middle, tilt and height, in upright coordinates."""

    def __init__(self, words: list[Word], box: Box, page_slope: float) -> None:
        self.height = median(w.box.y1 - w.box.y0 for w in words)
        self.x = (box.x0 + box.x1) / 2
        self.slope = _slope(words) if box.x1 - box.x0 > 6 * self.height else page_slope
        self.y = fmean((w.box.y0 + w.box.y1) / 2 - self.slope * ((w.box.x0 + w.box.x1) / 2 - self.x) for w in words)

    def at(self, x0: float, x1: float) -> Box:
        middle = self.y + self.slope * ((x0 + x1) / 2 - self.x)
        return Box(x0=x0, y0=middle - self.height / 2, x1=x1, y1=middle + self.height / 2)


def _slope(words: list[Word]) -> float:
    if len(words) < 2:
        return 0.0
    xs = np.array([(w.box.x0 + w.box.x1) / 2 for w in words])
    ys = np.array([(w.box.y0 + w.box.y1) / 2 for w in words])
    spread = ((xs - xs.mean()) ** 2).sum()
    slope = float(((xs - xs.mean()) * (ys - ys.mean())).sum() / spread) if spread else 0.0
    return slope if abs(slope) < 0.2 else 0.0


def _cut(words: list[Word], geometry: _Geometry, pieces: list[str], ink: np.ndarray | None) -> list[Word]:
    """Divide one detected line between the words known to be on it."""
    seen, spots = "", []
    for word in words:
        chars = "".join(word.text.split())
        sizes = [advance(ch) for ch in chars]
        unit, x = (word.box.x1 - word.box.x0) / max(sum(sizes), 0.1), word.box.x0
        for ch, size in zip(chars, sizes, strict=False):
            seen += _fold(ch)
            spots.append((x, x + size * unit))
            x += size * unit

    wanted = "".join(_fold(ch) for piece in pieces for ch in piece)
    found: list[tuple[float, float] | None] = [None] * len(wanted)
    # Keep the exact runs even when a different part of the line is unreadable.
    exact = [0] * len(wanted)
    for op in Levenshtein.opcodes(seen, wanted):
        width, count = op.src_end - op.src_start, op.dest_end - op.dest_start
        if op.tag == "equal" and count >= 4:
            exact[op.dest_start : op.dest_end] = [op.dest_end] * count
        if op.tag in ("equal", "replace") and width:
            for k in range(count):
                found[op.dest_start + k] = spots[op.src_start + k * width // count]
    trust = Levenshtein.normalized_similarity(seen, wanted)

    guess: list[tuple[float, float] | None] = []
    solid = []
    at = 0
    for piece in pieces:
        # Rough readings often lack the punctuation, as in "know" for "know:", so only the letters have to be there.
        inner = [k for k, ch in enumerate(piece) if ch.isalnum()] or range(len(piece))
        solid.append(bool(piece) and exact[at + inner[0]] > at + inner[-1])
        hits = [spot for spot in found[at : at + len(piece)] if spot]
        guess.append((min(h[0] for h in hits), max(h[1] for h in hits)) if hits else None)
        at += len(piece)
    if trust < TRUSTED:
        # Only exact runs provide useful positions in an otherwise poor reading.
        guess = [g if ok else None for g, ok in zip(guess, solid, strict=False)]
    estimated = [g is None for g in guess]
    left, right = min(w.box.x0 for w in words), max(w.box.x1 for w in words)
    _fill_holes(guess, pieces, left, right)
    extents = guess
    if ink is not None:
        _seek_ink(guess, estimated, pieces, ink, geometry)
        extents = split_line(
            ink, pieces, guess, geometry.y, geometry.slope, geometry.height, max(0.0, 2 * trust - 1), solid
        )
    out = []
    for piece, extent, guessed in zip(pieces, extents, estimated, strict=False):
        strip = box = geometry.at(*extent)
        if ink is not None:
            strip = geometry.at(*trim_ends(ink, *extent, (strip.y0 + strip.y1) / 2, geometry.height, piece))
            top, bottom = fit_height(ink, strip.x0, strip.x1, (strip.y0 + strip.y1) / 2, geometry.height, piece)
            box = Box(x0=strip.x0 - SIDE * geometry.height, y0=top, x1=strip.x1 + SIDE * geometry.height, y1=bottom)
        out.append(Word(text=piece, box=box, strip=strip, estimated=guessed))
    return out


def _seek_ink(guess: list, estimated: list[bool], pieces: list[str], ink: np.ndarray, geometry: _Geometry) -> None:
    """Move a word that was not read, between two that were, onto the writing in the gap between them."""
    for k in range(1, len(guess) - 1):
        if not estimated[k] or estimated[k - 1] or estimated[k + 1]:
            continue
        lo, hi = guess[k - 1][1], guess[k + 1][0]
        if hi - lo < geometry.height * 0.5:
            continue
        need = guess[k][1] - guess[k][0]
        patches = [
            p
            for p in find_patches(ink, lo, hi, geometry.at(lo, hi), geometry.slope, geometry.height)
            if p[0] > lo and p[1] < hi
        ]
        if patches:
            middle = (lo + hi) / 2
            guess[k] = min(
                patches,
                key=lambda p: abs((p[0] + p[1]) / 2 - middle) / geometry.height - min(p[1] - p[0], need) / max(need, 1),
            )


def _fill_holes(guess: list, pieces: list[str], left: float, right: float) -> None:
    """Give words without any matched letter a share of the room between their neighbours."""
    i = 0
    while i < len(guess):
        if guess[i] is not None:
            i += 1
            continue
        end = i
        while end < len(guess) and guess[end] is None:
            end += 1
        lo = guess[i - 1][1] if i else left
        hi = max(guess[end][0] if end < len(guess) else right, lo + 1)
        sizes = [sum(map(advance, p)) for p in pieces[i:end]]
        unit, x = (hi - lo) / (sum(sizes) + 0.6 * (len(sizes) + 1)), lo
        for k, size in enumerate(sizes):
            x += 0.6 * unit
            guess[i + k] = (x, x + size * unit)
            x += size * unit
        i = end


def align(
    text: str | list[Block], lines: list[Line], image: Image | None = None, whole_page: bool = True
) -> tuple[list[Word], list[str]]:
    """Return (placed words in reading order, words that could not be placed).

    Boxes here are measured along each line; `tilt` tells how far the line itself slopes.
    `whole_page=False` leaves out the page-wide matcher of assign.py.
    """
    source = _Text(parse(text) if isinstance(text, str) else text)
    if not source.tokens:
        return [], []
    lines = _join([line for line in lines if line.words and line.box.x1 > line.box.x0 and line.box.y1 > line.box.y0])
    if image is not None:
        width, height = image.size
    else:
        width = int(max((line.box.x1 for line in lines), default=0)) + 1
        height = int(max((line.box.y1 for line in lines), default=0)) + 1

    strings = ["".join(_fold(ch) for word in line.words for ch in "".join(word.text.split())) for line in lines]
    boxes = [line.box for line in lines]
    spans = _anchor(strings, source)
    _spread(strings, boxes, spans, source)
    while _find_leftovers(strings, boxes, spans, source):
        _spread(strings, boxes, spans, source)
    _settle(strings, boxes, spans, source)
    base = find_ink(image) if image is not None else None
    pitch = _letter_width(source, strings, lines, spans)
    _trim(strings, boxes, spans, source, pitch)
    size = median(min(box.y1 - box.y0, box.x1 - box.x0) for box in boxes) if boxes else 0.0
    _drop_strays(strings, boxes, spans, source, size)
    if base is not None and lines and None in source.line_of:
        # A column of digits can be read as one vertical line. If it matched nothing, look at its ink piece by piece.
        known = [line.box for line, span in zip(lines, spans, strict=False) if span or not line.angle]
        for box in find_blobs(base, known, size):
            lines.append(Line(words=[Word(text="", box=box)], box=box))
            strings.append("")
            spans.append(None)
    _bridge(strings, lines, spans, source, pitch, size)
    if whole_page:
        assign(strings, lines, spans, source, pitch, size)
    placed: list[list[Word]] = [[] for _ in source.tokens]
    cuts: list[list[tuple[int, int]]] = [[] for _ in source.tokens]  # which letters of a word each placed part has
    _place_display(source, placed, lines, spans)

    views = {0: base, 90: None, 270: None}
    if base is not None:
        views[90], views[270] = np.rot90(base, -1), np.rot90(base, 1)
    flat = [line for line in lines if line.angle == 0]
    tilts = [_slope(line.words) for line in flat if line.box.x1 - line.box.x0 > 6 * (line.box.y1 - line.box.y0)]
    page_slope = median(tilts) if tilts else 0.0

    # In the order of the text, so that the halves of a word split over two lines come out the right way round.
    for i in sorted((j for j, s in enumerate(spans) if s), key=lambda j: spans[j][0]):
        line, span = lines[i], spans[i]
        parts: list[tuple[int, int, str]] = []
        k = span[0]
        while k < span[1]:
            w = source.owner[k]
            stop = min(span[1], source.starts[w + 1])
            if source.tokens[w].formula != "display":
                parts.append((w, k - source.starts[w], source.shown[w][k - source.starts[w] : stop - source.starts[w]]))
            k = stop
        if not parts:
            continue
        words = [w.model_copy(update={"box": _upright(w.box, line.angle, width, height)}) for w in line.words]
        frame = _upright(line.box, line.angle, width, height)
        # Some OCR word coordinates overshoot the entire detected line.
        left, right = min(w.box.x0 for w in words), max(w.box.x1 for w in words)
        if right - left > 1.3 * (frame.x1 - frame.x0) > 0:
            scale = (frame.x1 - frame.x0) / (right - left)
            for token in words:
                token.box = token.box.model_copy(
                    update={
                        "x0": frame.x0 + (token.box.x0 - left) * scale,
                        "x1": frame.x0 + (token.box.x1 - left) * scale,
                    }
                )
        geometry = _Geometry(words, frame, 0.0 if line.angle else page_slope)
        for (w, at, piece), word in zip(
            parts, _cut(words, geometry, [p for *_, p in parts], views[line.angle]), strict=False
        ):
            whole = piece == source.shown[w]
            word.text = source.tokens[w].text if whole else piece
            word.box = _turn_back(word.box, line.angle, width, height)
            word.strip = _turn_back(word.strip, line.angle, width, height)
            word.angle = line.angle
            word.tilt = 0.0 if line.angle else -math.degrees(math.atan(geometry.slope))
            placed[w].append(word)
            cuts[w].append((at, at + len(piece)))
    for w, parts_of in enumerate(cuts):
        _complete(source, w, placed[w], parts_of)

    unplaced = _fill_gaps(source, placed, pitch, base)
    return [word for group in placed for word in group], unplaced


def _complete(source: _Text, w: int, words: list[Word], cuts: list[tuple[int, int]]) -> None:
    """Give letters that matched no line to the placed part of the word next to them, so that no letter is lost."""
    shown = source.shown[w]
    if (
        not cuts
        or sum(end - start for start, end in cuts) >= len(shown)
        or any(a[1] > b[0] for a, b in itertools.pairwise(cuts))
    ):
        return
    starts = [0] + [start for start, _ in cuts[1:]] + [len(shown)]
    for word, start, end in zip(words, starts, starts[1:], strict=False):
        word.text = source.tokens[w].text if len(words) == 1 else shown[start:end]


def _place_display(source: _Text, placed: list[list[Word]], lines: list[Line], spans: list[Span | None]) -> None:
    """Give each standalone formula the area of all detected fragments lying between its neighbours."""

    def lines_of(w: int) -> list[int]:
        return sorted({i for i in source.line_of[source.starts[w] : source.starts[w + 1]] if i is not None})

    w = 0
    while w < len(source.tokens):
        if source.tokens[w].formula != "display":
            w += 1
            continue
        end = w
        while end < len(source.tokens) and source.tokens[end].formula == "display":
            end += 1
        matched = {
            f: [i for i in lines_of(f) if source.owner[spans[i][0]] >= w and source.owner[spans[i][1] - 1] < end]
            for f in range(w, end)
        }
        before = lines_of(w - 1)[-1:] if w else []
        after = lines_of(end)[:1] if end < len(source.tokens) else []
        top = (lines[before[0]].box.y0 + lines[before[0]].box.y1) / 2 if before else None
        bottom = (lines[after[0]].box.y0 + lines[after[0]].box.y1) / 2 if after else None
        loose = []
        for i, line in enumerate(lines):
            middle = (line.box.y0 + line.box.y1) / 2
            if (
                spans[i] is None
                and (top is None or middle > top)
                and (bottom is None or middle < bottom)
                and (before or after)
            ):
                loose.append((middle, i))
        loose.sort()
        seeds = {f: ids for f, ids in matched.items() if ids}
        for n, (middle, i) in enumerate(loose):
            if seeds:
                f = min(
                    seeds, key=lambda f: abs(fmean((lines[k].box.y0 + lines[k].box.y1) / 2 for k in seeds[f]) - middle)
                )
            else:
                f = w + n * (end - w) // len(loose)
            matched[f] = matched[f] + [i]
        for f, ids in matched.items():
            if ids:
                placed[f].append(Word(text=source.tokens[f].text, box=Box.around([lines[i].box for i in ids])))
                for i in ids:
                    spans[i] = spans[i] or (source.starts[f], source.starts[f])  # used up, owns no letters
        w = end


def _share(words: list[str], box: Box) -> list[Word]:
    """Spread words over a box in proportion to their length."""
    unit, x, out = (box.x1 - box.x0) / _need(words), box.x0, []
    for word in words:
        size = sum(map(advance, word)) * unit
        out.append(Word(text=word, box=Box(x0=x, y0=box.y0, x1=x + size, y1=box.y1), estimated=True))
        x += size + 0.6 * unit
    return out


def _need(words: list[str]) -> float:
    """Expected width of some words, in lowercase letters, including the spaces between them."""
    return sum(sum(map(advance, word)) for word in words) + 0.6 * (len(words) - 1)


def _letter_width(source: _Text, strings: list[str], lines: list[Line], spans: list[Span | None]) -> float:
    """Width of a lowercase letter relative to the line height, measured on lines that were clearly read."""
    seen = []
    for line, string, span in zip(lines, strings, spans, strict=False):
        if not span or line.angle or span[1] - span[0] < ANCHOR_LENGTH:
            continue
        if Levenshtein.normalized_similarity(string, source.chars[span[0] : span[1]]) > 0.6:
            words = source.shown[source.owner[span[0]] : source.owner[span[1] - 1] + 1]
            seen.append((line.box.x1 - line.box.x0) / (line.box.y1 - line.box.y0) / _need(words))
    return median(seen) if seen else LETTER_WIDTH


def _same_spot(a: Box, b: Box) -> bool:
    wide, high = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
    return wide > 0 and high > 0 and 3 * wide * high > (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0)


def _fill_gaps(source: _Text, placed: list[list[Word]], pitch: float, ink: np.ndarray | None) -> list[str]:
    """Estimate positions for runs of unmatched words; return the ones with nowhere to go.

    Words only go into a hole in their own line that they would fill at the size of the rest of the page, and only if
    no other word of the text is already there.
    """
    unplaced: list[str] = []
    sure = [word.box for parts in placed for word in parts]
    w = 0
    while w < len(placed):
        if placed[w]:
            w += 1
            continue
        end = w
        while end < len(placed) and not placed[end]:
            end += 1
        run = [token.text for token in source.tokens[w:end]]
        left = placed[w - 1][-1].selection().box if w else None
        right = placed[end][0].selection().box if end < len(placed) else None
        words: list[Word] = []
        if left and right and left.y0 < (right.y0 + right.y1) / 2 < left.y1:
            hole = Box(x0=left.x1, y0=left.y0, x1=right.x0, y1=left.y1)
            fill = (hole.x1 - hole.x0) / (pitch * (hole.y1 - hole.y0) * (_need(run) + 1.2))
            if len(run) <= HOLE_WORDS and HOLE_MIN <= fill <= HOLE_MAX:
                words = _share(run, hole)
                for word in words if ink is not None else []:
                    top, bottom = fit_height(ink, word.box.x0, word.box.x1, (hole.y0 + hole.y1) / 2, hole.y1 - hole.y0)
                    word.strip, word.box = word.box, word.box.model_copy(update={"y0": top, "y1": bottom})
        if words and not any(_same_spot(word.box, box) for word in words for box in sure):
            for offset, word in enumerate(words):
                placed[w + offset].append(word)
        else:
            unplaced.extend(run)
        w = end
    return unplaced
