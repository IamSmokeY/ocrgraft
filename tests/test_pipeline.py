"""The box finder works beside the reader, and the result is the same as one after the other."""

import threading

import pytest
from PIL import Image

from ocrgraft import Box, Line, Word, graft_image

IMAGE = Image.new("RGB", (400, 100), "white")
LINE = Line(words=[Word(text="hello", box=Box(x0=10, y0=10, x1=90, y1=40))], box=Box(x0=10, y0=10, x1=90, y1=40))


def test_boxes_are_found_while_the_reader_works():
    both = threading.Barrier(2, timeout=5)  # passes only if the two run at the same time

    def reader(image):
        both.wait()
        return "hello"

    def locator(image):
        both.wait()
        return [LINE]

    page = graft_image(IMAGE, reader, locator)
    assert [w.text for w in page.words] == ["hello"]
    assert page == graft_image(IMAGE, "hello", lambda image: [LINE])


def test_errors_from_either_side_reach_the_caller():
    def broken(image):
        raise RuntimeError("no")

    for reader, locator in ((broken, lambda image: [LINE]), (lambda image: "hello", broken)):
        with pytest.raises(RuntimeError, match="no"):
            graft_image(IMAGE, reader, locator)


def test_no_box_finder_for_a_reader_that_gives_boxes():
    def reader(image):
        return [LINE]

    def locator(image):
        raise AssertionError("not needed")

    reader.gives_boxes = True
    assert [w.text for w in graft_image(IMAGE, reader, locator).words] == ["hello"]


def tilts(*lines: Line) -> list[float]:
    def reader(image):
        return list(lines)

    reader.gives_boxes = True
    return [word.tilt for word in graft_image(IMAGE, reader, lambda image: []).words]


def test_words_of_a_tilted_line_from_a_reader_slope_with_it():
    box = Box(x0=10, y0=10, x1=90, y1=40)
    own, up = Word(text="own", box=box, tilt=-2.0), Word(text="up", box=box, angle=90)
    line = Line(words=[Word(text="hello", box=box), own, up], box=box, tilt=4.0)
    assert tilts(line) == [4.0, -2.0, 0.0]
    assert line.words[0].tilt == 0.0  # the reader's own lines are left as they were
    assert tilts(line.model_copy(update={"tilt": -4.0})) == [-4.0, -2.0, 0.0]
    # A whole line given as one word, 1300 x 18 at 4 degrees, fills a box of about 1298 x 109.
    whole = Box(x0=0, y0=0, x1=1298.1, y1=108.6)
    assert tilts(Line(words=[Word(text="a whole line", box=whole)], box=whole, tilt=4.0)) == [4.0]


@pytest.mark.parametrize(("tilt", "angle"), [(0.4, 0), (60.0, 0), (4.0, 90)])
def test_a_line_that_is_level_too_steep_or_vertical_gives_its_words_no_tilt(tilt, angle):
    box = Box(x0=10, y0=10, x1=90, y1=40)
    assert tilts(Line(words=[Word(text="hello", box=box)], box=box, angle=angle, tilt=tilt)) == [0.0]


@pytest.mark.parametrize(("width", "height", "tilt"), [(380, 20, 4.0), (5, 30, 20.0)])
def test_a_box_that_cannot_hold_a_tilted_word_keeps_the_whole_line_level(width, height, tilt):
    fine, wrong = Box(x0=10, y0=10, x1=90, y1=40), Box(x0=100, y0=10, x1=100 + width, y1=10 + height)
    line = Line(words=[Word(text="fine", box=fine), Word(text="wrong", box=wrong)], box=fine, tilt=tilt)
    assert tilts(line) == [0.0, 0.0]
