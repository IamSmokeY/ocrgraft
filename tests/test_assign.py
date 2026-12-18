"""Matching the page as a whole."""

import pytest

from ocrgraft import Box, Line, Word, align


def line(text, x, y):
    """A detected line with one box per word, ten pixels a letter."""
    words, at = [], x
    for word in text.split():
        words.append(Word(text=word, box=Box(x0=at, y0=y, x1=at + 10 * len(word), y1=y + 20)))
        at += 10 * len(word) + 10
    return Line(words=words, box=Box.around([w.box for w in words]))


def spots(words, text):
    return [(round(w.box.x0), round(w.box.y0)) for w in words if w.text == text]


def test_misread_amounts_keep_their_own_lines():
    text = "XXL Crispy\n\n40,000\n\nTotal\n\n40,000\n\nCash\n\n100,000\n\nChange :\n\n60,000"
    found = [
        line("XXL Crispy", 0, 0),
        line("40:000", 300, 0),
        line("Total", 0, 80),
        line("40:000", 300, 80),
        line("Cash", 0, 120),
        line("100.000", 300, 120),
        line("Change :", 0, 160),
        line("60.000", 300, 160),
    ]
    words, unplaced = align(text, found, whole_page=True)
    assert not unplaced
    assert spots(words, "40,000") == [(300, 0), (300, 80)] and spots(words, "100,000") == [(300, 120)]


def test_copies_of_a_label_go_where_their_neighbours_are():
    text = "Application\n\nName\n\nJane\n\nID\n\n17\n\nName\n\nID\n\n71\n\nAddress\n\nOak Road"
    found = [
        line("Application", 0, 0),
        line("Name", 0, 40),
        line("Jarie", 100, 40),
        line("ID", 250, 40),
        line("17", 330, 40),
        line("Name", 0, 80),
        line("ID", 250, 80),
        line("71", 330, 80),
        line("Address", 0, 120),
        line("Oak Road", 100, 120),
    ]
    words, unplaced = align(text, found, whole_page=True)
    assert not unplaced
    assert spots(words, "Name") == [(0, 40), (0, 80)] and spots(words, "ID") == [(250, 40), (250, 80)]
    assert spots(words, "Jane") == [(100, 40)]


def test_line_is_cut_into_pieces_from_separate_fields_in_any_order():
    text = "Cash\n\n100,000\n\nChange :\n\n60,000\n\nPay\n\nThank you for coming"
    found = [
        line("Pay Cash 100.000", 0, 0),
        line("Change :", 50, 40),
        line("60,000", 200, 40),
        line("Thank you for coming", 0, 80),
    ]
    words, unplaced = align(text, found, whole_page=True)
    assert not unplaced
    assert (
        spots(words, "Pay") == [(0, 0)] and spots(words, "Cash") == [(40, 0)] and spots(words, "100,000") == [(90, 0)]
    )


RIGHT = {
    "prose": (
        "the quick brown fox jumps\nover the lazy dog and the cat",
        [("the quick brovn fox jumps", 0, 0), ("over the lazy dog and the cat", 0, 30)],
    ),
    "table": (
        "1901\n\n120\n\n17\n\n0\n\n1902\n\n120\n\n12\n\n0",
        [
            (t, x * 120, y * 40)
            for y, row in enumerate(("1901 120 17 0", "1902 120 12 0"))
            for x, t in enumerate(row.split())
        ],
    ),
    "columns": (
        "left column starts here\nand it goes on\nright column starts there\nand it goes on",
        [
            ("left column starts here", 0, 0),
            ("and it goes on", 0, 30),
            ("right column starts there", 400, 0),
            ("and it goes on", 400, 30),
        ],
    ),
}


@pytest.mark.parametrize("case", RIGHT)
def test_right_answer_is_left_alone(case):
    text, found = RIGHT[case]
    before, after = (align(text, [line(*f) for f in found], whole_page=on) for on in (False, True))
    assert before == after and not after[1]


def test_early_wrong_match_is_undone():
    """Once 17 is misread, the 170 below first takes the two cells 17 and 0; it has to give them back."""
    text = "1901 120 17 0\n1902 170 12 0\n1903 120 17 0"
    cells = [(t, x * 120, y * 40) for y, row in enumerate(text.splitlines()) for x, t in enumerate(row.split())]
    found = [line("I7" if (t, y) == ("17", 0) else t, x, y) for t, x, y in cells]
    words, unplaced = align(text, found, whole_page=True)
    assert not unplaced
    assert [(round(w.box.x0), round(w.box.y0)) for w in words] == [(x, y) for _, x, y in cells]


def test_a_detected_word_is_used_once():
    text = "Total\n\n123\n\nAmount\n\n456"
    words, unplaced = align(text, [line("Total 456 Amount", 0, 0)], whole_page=True)
    boxes = [(w.box.x0, w.box.x1) for w in words]
    assert len(boxes) == len(set(boxes)) and len(unplaced) == 1


def test_equal_letters_in_different_words_do_not_change_places_for_order_alone():
    text = "123 4\n\nTotal\n\n1234"
    words, _ = align(text, [line("1234", 0, 0), line("123X", 0, 40), line("Total", 0, 60)], whole_page=True)
    assert spots(words, "123") == [(0, 0)] and spots(words, "1234") == [(0, 40)]
