import numpy as np
import pytest

from ocrgraft.ink import fit_height, split_line, trim_ends

MIDDLE, HEIGHT = 100, 60


def page(*rects) -> np.ndarray:
    """Letters 20 high in the middle of a line, every 12 pixels between 100 and 192, and other marks (x0, y0, x1, y1)."""
    ink = np.zeros((200, 400), dtype=bool)
    for x in range(100, 190, 12):
        ink[90:110, x : x + 8] = True
    ink[108:110, 100:192] = True
    for x0, y0, x1, y1 in rects:
        ink[y0:y1, x0:x1] = True
    return ink


def rows(ink: np.ndarray, text: str = "") -> tuple[float, float]:
    return fit_height(ink, 100, 200, MIDDLE, HEIGHT, text)


def test_height_follows_a_thin_tail():
    top, bottom = rows(page((180, 100, 182, 132)))
    assert 85 < top < 90 and 132 <= bottom < 136


def test_tail_that_touches_the_next_line_is_cut_only_for_words_with_tails():
    ink = page((180, 100, 182, 170))
    assert rows(ink, "name")[1] < 115
    assert 130 < rows(ink, "many")[1] < 145


def test_height_ignores_a_stroke_from_the_line_above():
    assert rows(page((180, 30, 182, 80)))[0] > 85


def test_dash_at_the_top_of_its_line_keeps_a_tight_box():
    ink = np.zeros((200, 400), dtype=bool)
    ink[74:78, 100:130] = True
    top, bottom = fit_height(ink, 100, 130, MIDDLE, HEIGHT, "-")
    assert 70 < top <= 74 and 78 <= bottom < 82


@pytest.mark.parametrize(
    "mark",
    [(220, 104, 260, 106), (215, 98, 218, 101), (206, 20, 209, 180)],
    ids=["ruling", "speck", "margin line"],
)
def test_marks_beside_a_word_are_left_out(mark):
    ink = page(mark)
    assert trim_ends(ink, 100, mark[2], MIDDLE, HEIGHT, "anemones") == (100, 192)
    mirrored = ink[:, ::-1]
    assert trim_ends(mirrored, 400 - mark[2], 300, MIDDLE, HEIGHT, "anemones") == (208, 300)


def test_a_dash_in_the_text_is_kept():
    assert trim_ends(page((215, 98, 230, 101)), 100, 230, MIDDLE, HEIGHT, "anemone-") == (100, 230)


def test_the_foot_of_the_last_letter_is_kept():
    assert trim_ends(page((190, 107, 215, 110)), 100, 215, MIDDLE, HEIGHT, "TOTAL") == (100, 215)


def test_a_faint_word_is_not_cut_down_to_one_letter():
    ink = np.zeros((200, 400), dtype=bool)
    ink[92:94, 100:102] = ink[100:102, 140:142] = ink[90:110, 180:186] = True
    assert trim_ends(ink, 100, 186, MIDDLE, HEIGHT, "10.000") == (100, 186)


def test_no_ink():
    ink = np.zeros((200, 400), dtype=bool)
    assert trim_ends(ink, 100, 200, MIDDLE, HEIGHT, "word") == (100, 200)
    assert fit_height(ink, 100, 200, MIDDLE, HEIGHT, "word") == (70, 130)


def test_a_last_word_without_ink_keeps_its_end():
    ink = np.zeros((50, 150), dtype=bool)
    ink[15:30, 10:60] = True
    parts = split_line(ink, ["first", "last"], [(10, 60), (70, 110)], 22, 0, 20, 1.0, [True, True])
    assert parts[-1][1] == 110
