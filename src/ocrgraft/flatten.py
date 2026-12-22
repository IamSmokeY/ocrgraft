"""Flatten a curled page, such as a book that does not lie flat, so that its lines of writing run straight.

The box of a curved line is as tall as the curve, so it overlaps the lines above and below, and those lines are then
taken for one row. So the page is flattened before its lines are found, and the words are moved back afterwards.
"""

import math

import cv2
import numpy as np
from PIL import Image

from .ink import find_ink

STRIPS = 24  # upright strips across the page, each compared with the next
BANDS = 6  # the curl may differ down the page
MAX_SLOPE = 0.08  # of a line, about 4.5 degrees: a longer search would mistake one line for the next
MIN_ALIKE = 0.3  # how alike two strips must look, 0 to 1, to say how far one has slid
MIN_KNOWN = 0.4  # of all pairs of strips
MIN_CURL = 0.5  # of a letter's height: less is not worth a second look at the page
MIN_LETTERS = 50


class Curl:
    """How far the writing has slid down at each place of a page, in pixels."""

    def __init__(self, xs: np.ndarray, ys: np.ndarray, down: np.ndarray) -> None:
        self.xs, self.ys, self.down = xs, ys, down

    def at(self, x: float, y: float) -> float:
        column = [float(np.interp(x, self.xs, row)) for row in self.down]
        return float(np.interp(y, self.ys, column))

    def slope(self, x: float, y: float) -> float:
        reach = (self.xs[1] - self.xs[0]) / 2
        return (self.at(x + reach, y) - self.at(x - reach, y)) / (2 * reach)

    def flatten(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        across = np.stack([np.interp(np.arange(width), self.xs, row) for row in self.down])
        rows = np.arange(height)
        down = np.stack([np.interp(rows, self.ys, across[:, x]) for x in range(width)], axis=1)
        to_y = (rows[:, None] + down).astype(np.float32)
        to_x = np.broadcast_to(np.arange(width, dtype=np.float32), to_y.shape).copy()
        flat = cv2.remap(
            np.asarray(image.convert("RGB")), to_x, to_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return Image.fromarray(flat)


def find_curl(image: Image.Image) -> Curl | None:
    """The curl of a page of straight writing, or None if it lies flat enough or its writing does not show."""
    ink = find_ink(image)
    height, width = ink.shape
    letter = _letter_height(ink)
    if letter is None or width < 4 * STRIPS:
        return None
    bands = max(min(BANDS, height // 200), 1)
    xs, ys = np.linspace(0, width, STRIPS + 1).astype(int), np.linspace(0, height, bands + 1).astype(int)
    reach = math.ceil(MAX_SLOPE * width / STRIPS) + 1
    slid, sure = np.zeros((bands, STRIPS - 1), np.float32), np.zeros((bands, STRIPS - 1), np.float32)
    for b in range(bands):
        rows = ink[ys[b] : ys[b + 1]]
        strips = [_profile(rows[:, xs[k] : xs[k + 1]]) for k in range(STRIPS)]
        for k in range(STRIPS - 1):
            if strips[k] is not None and strips[k + 1] is not None:
                slid[b, k], sure[b, k] = _slide(strips[k], strips[k + 1], reach)
    if (sure > 0).mean() < MIN_KNOWN:
        return None
    # A tilt of the whole page is not a curl, and is levelled elsewhere.
    slid -= float((slid * sure).sum() / sure.sum())
    weight = cv2.GaussianBlur(sure, (5, 3), 1.2, sigmaY=0.8, borderType=cv2.BORDER_REPLICATE)
    smooth = cv2.GaussianBlur(slid * sure, (5, 3), 1.2, sigmaY=0.8, borderType=cv2.BORDER_REPLICATE)
    smooth = np.where(weight > 0.05, smooth / np.maximum(weight, 0.05), 0.0)
    down = np.concatenate([np.zeros((bands, 1)), np.cumsum(smooth, axis=1)], axis=1)
    down -= down.mean(axis=1, keepdims=True)
    if np.abs(down).max() < max(MIN_CURL * letter, 3.0):
        return None
    return Curl((xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2, down)


def _letter_height(ink: np.ndarray) -> float | None:
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    heights = stats[1:, cv2.CC_STAT_HEIGHT][stats[1:, cv2.CC_STAT_AREA] >= 8]
    return float(np.median(heights)) if len(heights) >= MIN_LETTERS else None


def _profile(strip: np.ndarray) -> np.ndarray | None:
    """How much writing each row of a strip holds, or None for a strip with too little to go by."""
    rows = strip.sum(axis=1).astype(np.float32)
    if (rows > 0).mean() < 0.05:
        return None
    rows = np.convolve(rows, [0.25, 0.5, 0.25], mode="same")
    return rows - rows.mean()


def _slide(a: np.ndarray, b: np.ndarray, reach: int) -> tuple[float, float]:
    """How many rows further down the writing of strip `b` is than that of `a`, and how sure that is."""
    alike = []
    for lag in range(-reach, reach + 1):
        x, y = (a[: len(a) - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[: len(b) + lag])
        norm = float(np.linalg.norm(x) * np.linalg.norm(y))
        alike.append(float(x @ y) / norm if norm else 0.0)
    best = int(np.argmax(alike))
    if best in (0, 2 * reach) or alike[best] < MIN_ALIKE:
        return 0.0, 0.0
    before, peak, after = alike[best - 1], alike[best], alike[best + 1]
    bend = before - 2 * peak + after
    part = 0.5 * (before - after) / bend if bend else 0.0
    return best - reach + part, peak - MIN_ALIKE
