"""A curled page is flattened before its lines are found, and the words are put back where they really are."""

import math

import numpy as np
from make_scan import _font
from PIL import Image, ImageDraw

from ocrgraft import Box, Line, Word, graft_image
from ocrgraft.flatten import find_curl

TEXT = "the river rose over the stone bridge again and fell by the morning when the rain had stopped at last"
SAG = 16  # pixels the middle of the page sits lower than its edges


def printed_page() -> Image.Image:
    page = Image.new("RGB", (900, 700), "white")
    draw = ImageDraw.Draw(page)
    for row in range(22):
        draw.text((40, 30 + 29 * row), TEXT, "black", _font(22))
    return page


def curled(page: Image.Image) -> Image.Image:
    pixels = np.asarray(page)
    out = np.full_like(pixels, 255)
    for x in range(page.width):
        down = round(SAG * math.sin(math.pi * x / page.width))
        out[down:, x] = pixels[: page.height - down, x]
    return Image.fromarray(out)


def test_a_flat_page_has_no_curl():
    assert find_curl(printed_page()) is None
    assert find_curl(Image.new("RGB", (900, 700), "white")) is None


def test_the_curl_is_measured_and_taken_out():
    page = curled(printed_page())
    curl = find_curl(page)
    assert curl is not None
    # Only the shape counts: the whole page may sit a little higher or lower.
    sag = curl.at(450, 350) - (curl.at(60, 350) + curl.at(840, 350)) / 2
    assert abs(sag - SAG * (1 - math.sin(math.pi * 60 / 900))) < 3
    assert find_curl(curl.flatten(page)) is None


def first_row(image: Image.Image, left: int) -> tuple[int, int]:
    """The top and bottom of the first line of writing, in the 60 columns from `left`."""
    dark = (np.asarray(image.convert("L"))[:, left : left + 60] < 128).any(axis=1)
    top = int(np.argmax(dark))
    return top, top + int(np.argmin(dark[top:]))


def place(page: Image.Image, left: int) -> tuple[Word, Image.Image]:
    """One word, found where the first line's ink is, and the copy of the page it was looked for on."""
    seen = []

    def locator(image):
        seen.append(image)
        top, bottom = first_row(image, left)
        box = Box(x0=left, y0=top, x1=left + 60, y1=bottom)
        return [Line(words=[Word(text="rose", box=box)], box=box)]

    (word,) = graft_image(page, "rose", locator, fill=False).words
    return word, seen[-1]


def test_words_found_on_the_flat_copy_go_back_to_the_curled_page():
    page = curled(printed_page())
    for left in (120, 420, 720):
        word, looked_at = place(page, left)
        assert find_curl(looked_at) is None
        assert abs((word.box.y0 + word.box.y1) / 2 - sum(first_row(page, left)) / 2) < 3
        # The line falls to the right on the left of the page, lies level in the middle and rises on the right.
        assert (word.tilt > 0) - (word.tilt < 0) == {120: -1, 420: 0, 720: 1}[left]


def test_a_black_and_white_scan_is_flattened_too():
    page = curled(printed_page()).convert("1")
    word, looked_at = place(page, 420)
    assert find_curl(looked_at) is None
    assert abs((word.box.y0 + word.box.y1) / 2 - sum(first_row(page, 420)) / 2) < 3
