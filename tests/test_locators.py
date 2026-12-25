from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ocrgraft.locators import RapidLocator


def result(text: str, score: float, width: int = 100, height: int = 20):
    quad = np.array([[10, 10], [10 + width, 10], [10 + width, 10 + height], [10, 10 + height]], dtype=float)
    return SimpleNamespace(boxes=[quad], txts=[text], scores=[score], word_results=[[(text, score, quad)]])


@pytest.mark.parametrize(
    ("upright", "turned", "expected"), [(0.8, 0.9, "upright"), (0.4, 0.9, "turned"), (0.55, 0.3, "upright")]
)
def test_lines_are_only_turned_when_the_page_reads_badly(upright, turned, expected):
    locator = RapidLocator.__new__(RapidLocator)
    locator._engine = lambda image, use_cls, **_: result("turned", turned) if use_cls else result("upright", upright)
    assert locator(Image.new("RGB", (200, 60), "white"))[0].words[0].text == expected


def test_badly_read_vertical_line_is_turned():
    locator = RapidLocator.__new__(RapidLocator)
    locator._engine = lambda image, use_cls, **_: (
        result("COPY", 0.95, 20, 100) if use_cls else result("AdOO", 0.7, 20, 100)
    )
    assert locator(Image.new("RGB", (200, 160), "white"))[0].words[0].text == "COPY"


def test_missed_writing_is_looked_for_on_a_smaller_copy():
    seen = []

    def engine(image, **_):
        seen.append(image.size)
        if len(seen) == 1:
            return result("first", 0.9)
        quad = np.array([[100, 500], [300, 500], [300, 520], [100, 520]], dtype=float)
        return SimpleNamespace(boxes=[quad], txts=["faint"], scores=[0.9], word_results=[[("faint", 0.9, quad)]])

    locator = RapidLocator.__new__(RapidLocator)
    locator._engine = engine
    page = Image.new("RGB", (1600, 2000), "white")
    page.paste("black", (200, 1000, 600, 1040))
    lines = locator(page)
    assert seen == [(1600, 2000), (800, 1000)]
    assert (lines[1].box.x0, lines[1].box.y0, lines[1].words[0].box.x1) == (200, 1000, 600)
