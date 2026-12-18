import itertools

from PIL import Image, ImageDraw

from ocrgraft import Box, Line, Word, align


def line(text: str, x: float, y: float, char: float = 10) -> Line:
    words, at = [], x
    for part in text.split():
        words.append(Word(text=part, box=Box(x0=at, y0=y, x1=at + char * len(part), y1=y + 20)))
        at += char * (len(part) + 1)
    return Line(words=words, box=Box.around([w.box for w in words]))


def test_columns_read_in_a_different_order():
    lines = [line("alpha beta gamma", 0, 0), line("delta epsilon zeta", 500, 0), line("more left text", 0, 40)]
    words, unplaced = align("alpha beta gamma more left text delta epsilon zeta", lines)
    assert not unplaced
    assert [w.text for w in words][3:7] == ["more", "left", "text", "delta"]
    assert [w.box.x0 for w in words][6] == 500


def test_corrects_misreads_splits_and_merges():
    words, unplaced = align("The modern river survey", [line("Tbe rnodern riversur vey", 0, 0)])
    assert [w.text for w in words] == ["The", "modern", "river", "survey"]
    assert not unplaced
    assert all(a.box.x1 <= b.box.x0 + 11 for a, b in itertools.pairwise(words))


def test_repeated_lines_keep_page_order():
    words, _ = align("Total amount due Total amount due", [line("Total amount due", 0, y) for y in (0, 40)])
    assert [w.box.y0 for w in words] == [0, 0, 0, 40, 40, 40]


def test_word_hyphenated_across_lines_gets_two_pieces():
    words, _ = align(
        "some useful information about it", [line("some useful infor-", 0, 0), line("mation about it", 0, 40)]
    )
    assert [w.text for w in words] == ["some", "useful", "infor", "mation", "about", "it"]


def test_invented_text_is_reported_not_placed():
    words, unplaced = align("real words here completely hallucinated", [line("real words here", 0, 0)])
    assert [w.text for w in words] == ["real", "words", "here"]
    assert unplaced == ["completely", "hallucinated"]


def test_missed_word_fills_the_hole_on_its_line():
    left, right = line("the first part", 0, 0), line("then the final part", 250, 0)
    gap = Line(words=left.words + right.words, box=Box(x0=0, y0=0, x1=440, y1=20))
    words, unplaced = align("the first part missing then the final part", [gap])
    assert not unplaced
    assert [w.text for w in words if w.estimated] == ["missing"]
    assert 140 <= words[3].box.x0 < words[3].box.x1 <= 250
    assert words[-1].box.x1 == 440


def test_empty_sides():
    assert align("", [line("abc", 0, 0)]) == ([], [])
    assert align("abc def", []) == ([], ["abc", "def"])


def test_misread_lines_are_placed_by_their_neighbours():
    lines = [
        line("A clear opening line", 0, 0),
        line("Xhw qvlgk bzown fqj", 0, 40),
        line("A clear closing line", 0, 80),
    ]
    words, unplaced = align("A clear opening line The quick brown fox A clear closing line", lines)
    assert not unplaced
    assert [(w.text, w.box.y0) for w in words[4:8]] == [(t, 40) for t in ("The", "quick", "brown", "fox")]


def test_table_cells_with_repeated_values_stay_in_their_rows():
    rows = [["Bolts", "12", "12", "0"], ["Nuts", "0", "", "12"], ["Screws", "12", "0", "0"]]
    table = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    lines = [line(c, x * 200, y * 40) for y, row in enumerate(rows) for x, c in enumerate(row) if c]
    words, unplaced = align(f"<table>{table}</table>", lines)
    assert not unplaced
    assert [(w.text, w.box.x0, w.box.y0) for w in words] == [
        (one.words[0].text, one.box.x0, one.box.y0) for one in lines
    ]


def test_vertical_line_is_divided_along_its_own_direction():
    up = Line(
        words=[Word(text="SIDE NOTE", angle=90, box=Box(x0=10, y0=100, x1=30, y1=280))],
        box=Box(x0=10, y0=100, x1=30, y1=280),
        angle=90,
    )
    words, _ = align("SIDE NOTE", [up])
    assert [w.angle for w in words] == [90, 90]
    assert words[0].box.y0 > words[1].box.y1 - 1 and words[0].box.x0 == 10


def test_standalone_formula_covers_all_its_fragments():
    lines = [
        line("the first relation is", 0, 0),
        line("x b ac", 100, 60),
        line("2a", 120, 85),
        line("where it holds true", 0, 140),
    ]
    words, _ = align(r"the first relation is $$x = \frac{b - ac}{2a}$$ where it holds true", lines)
    (formula,) = [w for w in words if "=" in w.text]
    assert "\\" not in formula.text
    assert (formula.box.x0, formula.box.y0, formula.box.y1) == (100, 60, 105)


def test_border_word_goes_to_the_line_that_shows_it():
    lines = [line("exactly what you wanted.", 0, 0), line("+ What could the agent", 0, 40)]
    words, unplaced = align("exactly what you wanted. + What could the agent", lines)
    assert not unplaced
    assert next(w for w in words if w.text == "+").box.y0 == 40


def test_cell_does_not_swallow_a_small_neighbour():
    lines = [line("Chocolate croquette", 0, 0), line("25,000", 600, 0)]
    words, unplaced = align("Chocolate croquette\n\n1\n\n25,000", lines)
    assert unplaced == ["1"]
    assert words[-1].box.x0 == 600


def test_short_lines_inside_unused_text_are_found_by_their_content():
    lines = [line("A clear opening line", 0, 0), line("MODULE", 700, 300), line("A clear closing line", 0, 600)]
    words, _ = align("A clear opening line zzzz qqqq MODULE vvvv kkkk A clear closing line", lines)
    assert next(w for w in words if w.text == "MODULE").box.x0 == 700


def test_badly_read_lines_are_filled_in_order():
    lines = [
        line("A clear opening line", 0, 0),
        line("qraan bxxwn fqxaz", 0, 40),
        line("jvwp qvar faxciwq", 0, 80),
        line("A clear closing line", 0, 120),
    ]
    words, unplaced = align("A clear opening line green brown foxes jump over fencing A clear closing line", lines)
    assert not unplaced
    assert {w.text: w.box.y0 for w in words[4:10]} == {
        "green": 40,
        "brown": 40,
        "foxes": 40,
        "jump": 80,
        "over": 80,
        "fencing": 80,
    }


def test_a_paragraph_is_not_squeezed_into_one_leftover_line():
    lines = [line("A clear opening line", 0, 0), line("xqz", 0, 40), line("A clear closing line", 0, 80)]
    lost = "many more words than could ever fit in such a tiny box on this page"
    _, unplaced = align(f"A clear opening line {lost} A clear closing line", lines)
    assert len(unplaced) >= len(lost.split()) - 1


def page_with(*rects) -> Image.Image:
    image = Image.new("RGB", (600, 200), "white")
    for rect in rects:
        ImageDraw.Draw(image).rectangle(rect, fill="black")
    return image


def test_box_hugs_the_ink_and_strip_keeps_the_line_height():
    image = page_with((10, 60, 90, 75), (120, 50, 200, 75))
    found = Line(
        words=[
            Word(text="mmmm", box=Box(x0=8, y0=40, x1=92, y1=90)),
            Word(text="hhhh", box=Box(x0=118, y0=40, x1=202, y1=90)),
        ],
        box=Box(x0=8, y0=40, x1=202, y1=90),
    )
    (low, high), _ = align("mmmm hhhh", [found], image)
    assert abs(low.box.y0 - 60) < 4 and abs(low.box.y1 - 76) < 4
    assert abs(high.box.y0 - 50) < 4
    assert low.strip.y0 == high.strip.y0 == 40


def test_ink_without_a_detected_line_is_used():
    image = page_with((10, 50, 200, 68), (300, 50, 340, 68), (450, 50, 590, 68))
    lines = [line("chocolate croquette", 10, 50), line("25,000 rupiah", 450, 50)]
    words, unplaced = align("chocolate croquette\n\nwafer\n\n25,000 rupiah", lines, image)
    assert not unplaced
    wafer = next(w for w in words if w.text == "wafer").box
    assert 290 < wafer.x0 < 310 and 330 < wafer.x1 < 350


def receipt_with(*marks) -> Image.Image:
    """Two item rows; each mark is extra ink."""
    return page_with((60, 50, 250, 68), (450, 50, 510, 68), (60, 100, 250, 118), (450, 100, 510, 118), *marks)


RECEIPT = "1\n\njasmine rice large\n\n24,000\n\n1\n\ncoconut jelly cup\n\n14,000"
ROWS = [("jasmine rice large", 60, 50), ("24,000", 450, 50), ("coconut jelly cup", 60, 100), ("14,000", 450, 100)]


def test_lone_digit_is_found_in_the_ink_beside_its_row():
    words, unplaced = align(RECEIPT, [line(*row) for row in ROWS], receipt_with((30, 50, 33, 68), (30, 100, 33, 118)))
    assert not unplaced
    assert [(round(w.box.x0, -1), round(w.box.y0, -1)) for w in words if w.text == "1"] == [(30, 50), (30, 100)]


def test_lone_digit_without_ink_is_left_out():
    words, unplaced = align(RECEIPT, [line(*row) for row in ROWS], receipt_with())
    assert unplaced == ["1", "1"]
    assert "1" not in [w.text for w in words]


def test_column_of_digits_read_as_one_vertical_line_is_taken_apart():
    digits = Line(
        words=[Word(text="11x", angle=90, box=Box(x0=26, y0=48, x1=38, y1=120))],
        box=Box(x0=26, y0=48, x1=38, y1=120),
        angle=90,
    )
    words, unplaced = align(
        RECEIPT, [digits, *(line(*row) for row in ROWS)], receipt_with((30, 50, 33, 68), (30, 100, 33, 118))
    )
    assert not unplaced
    assert [round(w.box.y0, -1) for w in words if w.text == "1"] == [50, 100]


def test_number_cut_in_two_by_the_detector_is_joined():
    lines = [
        line("garlic pepper beef", 60, 50),
        line("6", 450, 50),
        line("9500", 461, 50),
        line("coconut jelly cup", 60, 100),
        line("14,000", 450, 100),
    ]
    words, unplaced = align("garlic pepper beef\n\n1\n\n69,500\n\ncoconut jelly cup\n\n14,000", lines)
    assert unplaced == ["1"]
    price = next(w for w in words if w.text == "69,500")
    assert (price.box.x0, price.box.x1) == (450, 501)


def test_a_table_is_not_squeezed_into_a_gap():
    found = [line("solving for", 0, 0), line("putting equations", 250, 0)]
    _, unplaced = align("solving for x y 0 1 2 3 putting equations", found)
    assert unplaced == ["x", "y", "0", "1", "2", "3"]


def test_reading_that_contradicts_the_text_is_not_accepted_for_its_length():
    _, unplaced = align("Subtotal amount\n\n1", [line("Subtotal amount", 0, 0), line("9", 400, 0)])
    assert unplaced == ["1"]


def test_whole_row_nobody_read_takes_the_only_missing_text():
    image = page_with((10, 10, 40, 28), (60, 10, 110, 28), (130, 10, 200, 28), (10, 60, 190, 78))
    words, unplaced = align("the green meadow plants need oxygen", [line("plants need oxygen", 10, 60)], image)
    assert not unplaced
    assert [round(w.box.x0, -1) for w in words[:3]] == [10, 60, 130]
    assert all(w.estimated for w in words[:3])


def test_short_word_is_not_matched_to_a_lookalike_far_from_its_neighbours():
    found = [line("read every long question", 10, 10), line("carefully before answering", 10, 40), line("or", 10, 400)]
    words, _unplaced = align("read every long question or carefully before answering", found)
    assert "or" not in [w.text for w in words] or next(w for w in words if w.text == "or").box.y0 < 100


def test_short_word_beside_its_neighbour_is_kept():
    found = [line("read every long question", 10, 10), line("or", 260, 10), line("carefully before answering", 10, 40)]
    _, unplaced = align("read every long question or carefully before answering", found)
    assert not unplaced


def test_field_is_kept_when_the_one_before_it_runs_further_down():
    found = [
        line("first field long words", 10, 0),
        line("second line of field", 10, 100),
        line("1", 450, 5),
        line("third field long words", 10, 130),
    ]
    _, unplaced = align("first field long words\nsecond line of field\n\n1\n\nthird field long words", found)
    assert not unplaced


def test_unread_digit_between_two_words_goes_to_its_ink():
    left, right = line("abcdefgh", 0, 50), line("ijklmnop", 300, 50)
    both = Line(words=left.words + right.words, box=Box.around([left.box, right.box]))
    image = page_with((0, 50, 80, 68), (100, 50, 104, 68), (300, 50, 380, 68))
    words, _ = align("abcdefgh 1 ijklmnop", [both], image)
    assert 95 < next(w for w in words if w.text == "1").box.x0 < 105


def test_misread_digit_beside_its_neighbour_is_used():
    found = [line("jasmine rice large", 60, 50), line("l", 350, 50), line("24,000", 450, 50)]
    _, unplaced = align("jasmine rice large\n\n1\n\n24,000", found)
    assert not unplaced


def test_letters_the_box_finder_missed_stay_in_the_word():
    box = Box(x0=100, y0=100, x1=300, y1=130)
    words, unplaced = align("international", [Line(words=[Word(text="internat", box=box)], box=box)])
    assert [w.text for w in words] == ["international"] and not unplaced


def test_a_missing_colon_does_not_lose_the_position():
    rough = Line(
        words=[
            Word(text="zzqx", box=Box(x0=20, y0=20, x1=200, y1=40)),
            Word(text="know", box=Box(x0=220, y0=20, x1=268, y1=40)),
            Word(text="qqjjvvww", box=Box(x0=300, y0=20, x1=560, y1=40)),
        ],
        box=Box(x0=20, y0=20, x1=560, y1=40),
    )
    words, _ = align("to know: abcdefghi", [rough])
    placed = next(w for w in words if w.text == "know:")
    assert abs(placed.box.x0 - 220) < 25


def test_a_word_box_wider_than_its_line_is_brought_back():
    found = line("garden path", 0, 0)
    found.box = Box(x0=0, y0=0, x1=70, y1=20)
    words, unplaced = align("garden path", [found])
    assert not unplaced and words[-1].box.x1 <= 71
    assert found.words[-1].box.x1 == 110
