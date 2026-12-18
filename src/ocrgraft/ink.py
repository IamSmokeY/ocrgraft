"""Find the true edges of words by looking at the ink, instead of trusting a detector's boxes."""

import itertools
import math

import cv2
import numpy as np
from PIL import Image, ImageFilter

from .models import Box

_NARROW = set("iljtfrI1.,;:!|'`()[]{}/\\-")
_WIDE = set("mwMW@%—&")


MAX_GROW = 0.4  # all as a share of the line's height
CORE = 0.25
JUMP = 0.1
PAD = 0.04
THIN = 0.05  # of a word's width: less ink than this in a row is noise
HEAD = 0.55  # how far above the middle a stroke of the word may reach
TAIL = 0.6  # the same below
TAILED = set("gjpqyQ")

STRAY = 0.1  # flat or separate ink longer than this at the end of a word is looked at
NEAR = 0.35
FLAT = 0.35  # of the height of most letters in the word: lower ink is a dash, a speck or a line
RULE = 0.3  # a line down the page is thinner than this
ROOM = 0.35  # of a letter's height: the least width of a letter
FLAT_SIGNS = set("-–—_~=.…·•:")

EDGE = 0.2  # how far the ink may go beyond the first and last word as they were read


def advance(ch: str) -> float:
    """Rough printed width of a character, relative to a lowercase letter."""
    if ch in _NARROW:
        return 0.6
    if ch in _WIDE:
        return 1.5
    if ord(ch) >= 0x2E80:
        return 2.0
    return 1.25 if ch.isupper() else 1.0


def _depth(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """How much darker each pixel is than the paper around it, and how dark writing is in that part of the page."""
    gray = image.convert("L").filter(ImageFilter.MedianFilter(3))
    small = gray.resize((max(gray.width // 8, 1), max(gray.height // 8, 1)), Image.Resampling.BOX)
    paper = small.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(4)).resize(gray.size)
    depth = np.asarray(paper, dtype=np.int16) - np.asarray(gray, dtype=np.int16)
    # Judge contrast locally: in a photo, a dark table or a shadow must not hide faint print elsewhere.
    tile = 48
    rows, cols = -(-depth.shape[0] // tile), -(-depth.shape[1] // tile)
    padded = np.pad(depth, ((0, rows * tile - depth.shape[0]), (0, cols * tile - depth.shape[1])))
    tiles = padded.reshape(rows, tile, cols, tile).swapaxes(1, 2).reshape(rows, cols, -1)
    strong = Image.fromarray(np.percentile(tiles, 97, axis=2).clip(0, 255).astype(np.uint8))
    strong = strong.filter(ImageFilter.MaxFilter(3)).resize((cols * tile, rows * tile), Image.Resampling.BILINEAR)
    return depth, np.asarray(strong, dtype=np.float32)[: depth.shape[0], : depth.shape[1]]


def find_ink(image: Image.Image) -> np.ndarray:
    """True where there is writing: clearly darker than the local paper, with specks removed."""
    depth, contrast = _depth(image)
    return _without_rules(depth > np.maximum(contrast * 0.33, 10))


def even_out(image: Image.Image) -> Image.Image:
    """The page on white paper under even light, with faint writing as dark as the rest."""
    depth, contrast = _depth(image)
    return Image.fromarray((255 - 255 * (depth / np.maximum(contrast, 12)).clip(0, 1)).astype(np.uint8))


def _without_rules(ink: np.ndarray) -> np.ndarray:
    """Drop notebook lines and other long, thin horizontal strokes, which would join all words together."""
    mask = ink.astype(np.uint8)
    length = max(ink.shape[1] // 18, 60)
    # Thickened first, so a rule that drifts up or down by a pixel still counts as one long stroke.
    thick = cv2.dilate(mask, np.ones((3, 1), np.uint8))
    rules = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    tall = cv2.morphologyEx(rules, cv2.MORPH_OPEN, np.ones((max(ink.shape[0] // 120, 9), 1), np.uint8))
    return ink & ~((rules > 0) & (tall == 0))


def _profile(ink: np.ndarray, x0: int, x1: int, middle: float, slope: float, height: float) -> np.ndarray:
    """Whether each column of a (tilted) line holds ink. Table rulings are not counted."""
    xs = np.arange(x0, x1)
    centre = middle + slope * (xs - (x0 + x1) / 2)

    def band(half: float) -> np.ndarray:
        rows = np.rint(centre + np.arange(-int(half), int(half) + 1)[:, None]).astype(int)
        return ink[rows.clip(0, ink.shape[0] - 1), xs]

    inner = band(height * 0.38)
    ruling = band(height * 0.75).mean(axis=0) > 0.93
    inner = inner[inner.mean(axis=1) < 0.9] if x1 - x0 > 3 * height else inner
    return (inner.sum(axis=0) >= 2) & ~ruling


def split_line(
    ink: np.ndarray,
    words: list[str],
    guess: list[tuple[float, float]],
    middle: float,
    slope: float,
    height: float,
    trust: float,
    solid: list[bool] | None = None,
) -> list[tuple[float, float]]:
    """Move guessed word extents onto the gaps in the ink.

    `trust` (0 to 1) says how far the guesses can be relied on against the words' expected widths.
    `solid` marks whole words contained in long exact character matches.
    """
    solid = solid or [False] * len(words)
    pad = int(height * 0.6)
    left = max(int(guess[0][0]) - pad, 0)
    right = min(int(guess[-1][1]) + pad, ink.shape[1])
    if right - left < 3:
        return guess
    centre = (guess[0][0] + guess[-1][1]) / 2
    dark = _profile(ink, left, right, middle + slope * ((left + right) / 2 - centre), slope, height)
    if not dark.any():
        return guess

    edges = np.flatnonzero(np.diff(np.concatenate(([0], dark.astype(np.int8), [0]))))
    runs = [(left + int(a), left + int(b)) for a, b in zip(edges[::2], edges[1::2], strict=False)]
    # Ink beyond a word-sized gap outside the line belongs to something else, such as the next column.
    while len(runs) > 1 and runs[0][1] < guess[0][0] and runs[1][0] - runs[0][1] > height * 0.15:
        runs.pop(0)
    while len(runs) > 1 and runs[-1][0] > guess[-1][1] and runs[-1][0] - runs[-2][1] > height * 0.15:
        runs.pop()
    start, end = runs[0][0], runs[-1][1]
    if len(words) == 1:
        return [(start, end)]

    # A faint end can vanish from the profile, or the padding can include unrelated ink.
    if trust > 0:
        first, last = guess[0], guess[-1]
        if (trust > 0.5 and start > first[1]) or (
            first[0] - start > EDGE * height and first[1] - first[0] > 0.25 * height
        ):
            start = first[0]
        if (trust > 0.5 and end < last[0]) or (end - last[1] > EDGE * height and last[1] - last[0] > 0.25 * height):
            end = last[1]
        if start >= end:
            return guess

    gaps = [(a[1], b[0]) for a, b in itertools.pairwise(runs) if b[0] - a[1] >= max(height * 0.04, 2)]
    sizes = [sum(map(advance, word)) for word in words]
    unit = (end - start) / (sum(sizes) + 0.6 * (len(words) - 1))

    # A surely read word fixes the boundary on either side of it, whatever its neighbours look like.
    fixed: list[float | None] = []
    for j in range(len(words) - 1):
        if solid[j] and solid[j + 1]:
            fixed.append((guess[j][1] + guess[j + 1][0]) / 2)
        elif trust <= 0.3 and (solid[j] or solid[j + 1]):
            fixed.append(guess[j][1] + 0.3 * unit if solid[j] else guess[j + 1][0] - 0.3 * unit)
        else:
            fixed.append(None)
    marks = [start, *(f for f in fixed if f is not None), end]
    if any(after - before < 0.2 * height for before, after in itertools.pairwise(marks)):
        fixed = [f if solid[j] and solid[j + 1] else None for j, f in enumerate(fixed)]

    # Expected boundary between word j and j+1: by detected position, or when that is unreliable by proportional width,
    # shared out between the fixed boundaries around it.
    expected, units = [], []
    first, before = 0, start - 0.3 * unit
    for last in [j for j, f in enumerate(fixed) if f is not None] + [len(words) - 1]:
        after = end + 0.3 * unit if last == len(words) - 1 else fixed[last]
        own = max((after - before) / (sum(sizes[first : last + 1]) + 0.6 * (last + 1 - first)), 0.1 * unit)
        x = before
        for j in range(first, last):
            x += (sizes[j] + 0.6) * own
            expected.append(trust * (guess[j][1] + guess[j + 1][0]) / 2 + (1 - trust) * x)
        if last < len(words) - 1:
            expected.append(after)
        units += [own] * (last + 1 - first)
        first, before = last + 1, after

    reach = height * (1.0 + 2.5 * (1 - trust))
    layers: list[list[tuple[float, int, tuple[float, float]]]] = []  # (cost, index in previous layer, gap)
    previous: list[tuple[float, int, tuple[float, float]]] = [(0.0, -1, (start, start))]
    for j, target in enumerate(expected):
        options = [g for g in gaps if abs((g[0] + g[1]) / 2 - target) <= reach] or []
        options.append((target - 0.3 * unit, target + 0.3 * unit))  # touching words: cut where expected
        layer = []
        for n, gap in enumerate(options):
            real = n < len(options) - 1
            off = ((gap[0] + gap[1]) / 2 - target) / height
            local = (0.3 + 1.7 * trust) * off * off + (
                1.5 * (1 - min((gap[1] - gap[0]) / (0.22 * height), 1)) if real else 2.2
            )
            if fixed[j] is not None:
                local += 4 * off * off
            best = (float("inf"), -1)
            for k, (cost, _, before) in enumerate(previous):
                width = gap[0] - before[1]
                if width <= 0:
                    continue
                want = sizes[j] * units[j]
                total = cost + local + 1.5 * ((width - want) / max(want, height * 0.7)) ** 2
                if total < best[0]:
                    best = (total, k)
            layer.append((*best, gap))
        layer = [entry for entry in layer if entry[1] >= 0]
        if not layer:
            return guess
        layers.append(layer)
        previous = layer

    def finish(entry: tuple[float, int, tuple[float, float]]) -> float:
        want = sizes[-1] * unit
        return (
            entry[0]
            + 1.5 * ((end - entry[2][1] - want) / max(want, height * 0.7)) ** 2
            + (100 if entry[2][1] >= end else 0)
        )

    chosen = []
    k = min(range(len(previous)), key=lambda n: finish(previous[n]))
    for layer in reversed(layers):
        chosen.append(layer[k][2])
        k = layer[k][1]
    chosen.reverse()
    starts = [float(start)] + [g[1] for g in chosen]
    ends = [g[0] for g in chosen] + [float(end)]
    if any(b <= a for a, b in zip(starts, ends, strict=False)):
        return guess
    return [(float(a), float(b)) for a, b in zip(starts, ends, strict=False)]


def find_patches(
    ink: np.ndarray, x0: float, x1: float, box: Box, slope: float, height: float
) -> list[tuple[float, float]]:
    """Word-sized stretches of ink along a line between x0 and x1."""
    left, right = max(int(x0), 0), min(int(x1) + 1, ink.shape[1])
    if right - left < 3:
        return []
    dark = _profile(ink, left, right, (box.y0 + box.y1) / 2, slope, height)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], dark.astype(np.int8), [0]))))
    patches: list[tuple[float, float]] = []
    for a, b in zip(edges[::2], edges[1::2], strict=False):
        if patches and left + a - patches[-1][1] < height * 0.25:
            patches[-1] = (patches[-1][0], float(left + b))
        else:
            patches.append((float(left + a), float(left + b)))
    return patches


def fit_height(
    ink: np.ndarray, x0: float, x1: float, middle: float, height: float, text: str = ""
) -> tuple[float, float]:
    """Top and bottom of the writing between x0 and x1, on a line of the given middle and height.

    Starts at the middle of the line and grows while there is ink, then follows the word's own strokes to their
    ends. Strokes reaching in from the lines above and below stay out. Returns the full height if there is no ink.
    """
    full = (middle - height / 2, middle + height / 2)
    left, right = max(int(x0), 0), min(math.ceil(x1), ink.shape[1])
    top, bottom = max(int(middle - height), 0), min(int(middle + height) + 1, ink.shape[0])
    if right <= left or bottom - top < 5:
        return full

    def band(share: float) -> slice:
        return slice(max(int(middle - height * share) - top, 0), max(int(middle + height * share) - top + 1, 0))

    window = ink[top:bottom, left:right]
    rows = window.sum(axis=1) >= max((right - left) * THIN, 1)
    inside = np.flatnonzero(rows[band(0.5)]) + band(0.5).start
    rows[: band(MAX_GROW).start] = rows[band(MAX_GROW).stop :] = False
    core = band(CORE)
    found = np.flatnonzero(rows[core]) + core.start
    if not len(found):
        return (
            (float(top + inside[0] - PAD * height), float(top + inside[-1] + 1 + PAD * height)) if len(inside) else full
        )
    jump = max(int(height * JUMP), 1)  # over the gap under the dot of an i
    first, last = found[0], found[-1]
    while (above := np.flatnonzero(rows[max(first - jump, 0) : first])).size:
        first = max(first - jump, 0) + above[0]
    while (below := np.flatnonzero(rows[last + 1 : last + 1 + jump])).size:
        last += 1 + below[-1]

    count, labels, stats, _ = cv2.connectedComponentsWithStats(window.astype(np.uint8), connectivity=8)
    crossing = np.flatnonzero(np.bincount(labels[core].ravel(), minlength=count)[1:]) + 1
    starts = stats[crossing, cv2.CC_STAT_TOP]
    ends = starts + stats[crossing, cv2.CC_STAT_HEIGHT]
    high, low = int(middle - height * HEAD) - top, int(middle + height * TAIL) - top
    if any(ch in TAILED for ch in text):
        ends = np.minimum(ends, low)  # a tail that touches the line below is cut off where tails usually end
    start = min([first, *starts[starts > high]])
    end = max([last + 1, *ends[ends <= low]])
    return float(top + start - PAD * height), float(top + end + PAD * height)


def trim_ends(ink: np.ndarray, x0: float, x1: float, middle: float, height: float, text: str) -> tuple[float, float]:
    """Cut ruling, margin lines and specks off the ends of a stretch of writing.

    Letters have some height, and end above and below. An end where the text has a sign, such as a dash, is left alone.
    """
    left, right = max(int(x0), 0), min(math.ceil(x1), ink.shape[1])
    reach = max(int(height * STRAY), 2)
    near = ink[max(int(middle - height * NEAR), 0) : max(int(middle + height * NEAR) + 1, 0), left:right]
    if right - left <= reach or near.shape[0] < 5 or not text or not near.any():
        return x0, x1
    used = near.any(axis=0)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], used.astype(np.int8), [0]))))
    ruled = [False, False]
    if len(edges) > 2:
        far = ink[max(int(middle - height * 0.8), 0) : int(middle + height * 0.8) + 1, left:right]
        for side, (a, b) in enumerate(((edges[0], edges[1]), (edges[-2], edges[-1]))):
            if b - a < height * RULE and far[:, a:b].any(axis=1).mean() > 0.95:
                used[a:b] = False
                ruled[side] = True
        if not used.any():
            return x0, x1

    # How tall the ink is in each stretch of `reach` columns, named by its first column.
    rows = near.shape[0]
    highest = np.where(used, near.argmax(axis=0), rows)
    lowest = np.where(used, rows - 1 - near[::-1].argmax(axis=0), -1)
    tops = np.lib.stride_tricks.sliding_window_view(highest, reach).min(axis=1)
    bottoms = np.lib.stride_tricks.sliding_window_view(lowest, reach).max(axis=1)
    spans = np.maximum(bottoms - tops, 0)
    size = np.sort(spans)[int(len(spans) * 0.8)]
    tall = np.flatnonzero(spans >= max(size * FLAT, height * 0.08))
    if not len(tall):
        return x0, x1
    columns = np.flatnonzero(used)
    start, end = columns[columns >= tall[0]][0], columns[columns < tall[-1] + reach][-1] + 1
    # Flat ink that joins the letters is the foot of an L or a long last stroke.
    if _is_flat(text[0], text) or (not ruled[0] and (start <= reach or used[:start].all())):
        start = 0
    if _is_flat(text[-1], text) or (not ruled[1] and (len(used) - end <= reach or used[end:].all())):
        end = len(used)
    if end - start < max(size, height * 0.2) * ROOM * sum(map(advance, text)):
        return x0, x1
    return float(left + start) if start else x0, float(left + end) if end < len(used) else x1


def _is_flat(ch: str, text: str) -> bool:
    """Whether a sign at the end of a word may look like a speck or a line."""
    return ch in FLAT_SIGNS or (len(text) > 1 and not ch.isalnum())


def find_blobs(ink: np.ndarray, boxes: list[Box], height: float) -> list[Box]:
    """Word-sized patches of ink outside the given boxes: writing that a detector passed over."""
    left = ink.astype(np.uint8)
    for box in boxes:
        left[max(int(box.y0), 0) : int(box.y1) + 1, max(int(box.x0), 0) : int(box.x1) + 1] = 0
    reach = max(int(height * 0.6), 1) | 1
    joined = cv2.dilate(left, np.ones((max(reach // 6, 1), reach), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    blobs = []
    for n, (x, y, w, h, _) in enumerate(stats[1:count], 1):
        own = (labels[y : y + h, x : x + w] == n) & (left[y : y + h, x : x + w] > 0)
        rows, cols = np.flatnonzero(own.any(axis=1)), np.flatnonzero(own.any(axis=0))
        box = Box(x0=x + cols[0], y0=y + rows[0], x1=x + cols[-1] + 1, y1=y + rows[-1] + 1)
        if 0.4 * height <= box.y1 - box.y0 <= 1.6 * height and own.sum() > 0.08 * (box.x1 - box.x0) * (box.y1 - box.y0):
            blobs.append(box)
    return blobs
