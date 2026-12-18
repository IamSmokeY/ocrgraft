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
