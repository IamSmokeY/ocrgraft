from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rapidocr
from PIL import Image, ImageDraw

from ocrgraft import Box, Line, Word
from ocrgraft.locators import RapidLocator, _follows, _put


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


def test_lines_found_at_the_second_look_are_put_in_their_place():
    page = Image.new("RGB", (300, 240), "white")
    draw = ImageDraw.Draw(page)
    rows = {"top": 20, "missed": 100, "bottom": 180}
    for top in rows.values():
        for left in range(20, 200, 20):
            draw.rectangle((left, top, left + 10, top + 16), fill="black")

    def line(name: str):
        quad = np.array([[20, rows[name]], [210, rows[name]], [210, rows[name] + 16], [20, rows[name] + 16]], float)
        return SimpleNamespace(boxes=[quad], txts=[name], scores=[0.95], word_results=[[(name, 0.95, quad)]])

    def both(*found):
        return SimpleNamespace(**{key: [item for f in found for item in getattr(f, key)] for key in vars(found[0])})

    looks = iter([both(line("top"), line("bottom")), line("missed")])
    locator = RapidLocator.__new__(RapidLocator)
    locator._engine = lambda image, **_: next(looks)
    assert [found.words[0].text for found in locator(page)] == ["top", "missed", "bottom"]


def at(x0: float, y0: float, width: float = 80, height: float = 20) -> Line:
    box = Box(x0=x0, y0=y0, x1=x0 + width, y1=y0 + height)
    return Line(words=[Word(text="a", box=box)], box=box)


def test_lines_in_one_row_go_by_their_left_edge_whatever_their_height():
    left, right, below = at(10, 10), at(210, 12), at(10, 60)
    assert [_follows(line, at(110, 11)) for line in (left, right, below)] == [False, True, True]
    big, small = at(10, 100, 200, 40), at(300, 100, 80, 12)
    assert _follows(small, big) and not _follows(big, small)


def put(first: list[Line], missed: Line) -> int:
    lines = list(first)
    _put(lines, missed)
    return lines.index(missed)


def test_a_line_found_later_goes_to_its_row():
    rows = [at(10, 50), at(10, 120), at(10, 300), at(10, 480), at(10, 600)]
    margin = at(1000, 100, 30, 800).model_copy(update={"angle": 90})
    assert put(rows, at(10, 5)) == 0
    assert put(rows, at(300, 305, 10, 16)) == 3  # a scrap as small as one digit
    assert put([rows[0], margin, *rows[1:]], at(300, 505, 200)) == 5
    assert put([*rows, margin], at(10, 200)) == 2  # after a second reading the vertical lines are last
    digits = [at(10, 100), at(120, 102, 10, 16), at(10, 150)]
    assert put(digits, at(160, 102, 10, 16)) == 2  # two scraps in one row keep their order
    headline = at(600, 100, 400, 100)
    assert put([at(50, 100), headline, at(50, 130), at(50, 190)], at(50, 160)) == 3
    assert put(rows, margin) == 5


def test_a_dense_page_is_not_cut_off_at_the_engines_default_limit(monkeypatch):
    from rapidocr.utils.parse_parameters import ParseParams

    asked = {}
    monkeypatch.setattr("rapidocr.RapidOCR", lambda params: asked.update(params))
    RapidLocator()
    # The engine takes a misspelt option without complaint, so check the name against its own settings.
    default = ParseParams.load(Path(rapidocr.__file__).parent / "config.yaml").Det.max_candidates
    assert asked["Det.max_candidates"] > default
