from ocrgraft.markup import drop_loop, parse


def test_markup_is_dropped_but_printed_symbols_are_kept():
    text = (
        "## Head\n<|ref|>title<|/ref|><|det|>[[1,2,3,4]]<|/det|>\n"
        "| a | **b** |\n|---|---|\n5 * 3 < 20 & #1 [x](http://y) &amp;"
    )
    words = [token.text for block in parse(text) for token in block]
    assert words == ["Head", "a", "b", "5", "*", "3", "<", "20", "&", "#1", "x", "&"]


def test_formulas_become_one_readable_token_and_prices_are_left_alone():
    tokens = [t for block in parse(r"Given $E = mc^2$, see \[ \frac{Q}{\epsilon_0} \] costs $5 and $6.") for t in block]
    formulas = [(t.text, t.formula) for t in tokens if t.formula]
    assert formulas[0] == ("E = mc²", "inline")
    assert formulas[1][1] == "display" and "Q/" in formulas[1][0] and "\\" not in formulas[1][0]
    assert [t.text for t in tokens][-4:] == ["costs", "$5", "and", "$6."]


def test_a_long_dashed_line_is_read_at_once():
    assert [t.text for block in parse("-" * 5000 + " Total") for t in block][-1] == "Total"
    assert [t.text for block in parse("| a | b |\n|:--|---:|\n| c | d |") for t in block] == list("abcd")


def test_single_newline_is_soft():
    blocks = parse("one two\nthree four\n\nfive")
    assert [len(block) for block in blocks] == [4, 1]
    assert [token.line_start for token in blocks[0]] == [False, False, True, False]


def test_a_loop_at_the_end_is_dropped_but_repeats_in_a_table_stay():
    assert drop_loop("Title\n" + "ab cd " * 200) == "Title\nab cd "
    table = "1880 " + "(1) " * 13 + "\n1890 5 6"
    assert drop_loop(table) == table
    assert drop_loop("Name" + "." * 60) == "Name" + "." * 60
