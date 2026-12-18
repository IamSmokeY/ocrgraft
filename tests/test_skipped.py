"""What happens when the OCR model leaves writing out."""

from PIL import Image, ImageDraw

from ocrgraft import Box, Line, Word, graft_image


def line(text, y, score=0.99):
    words, x = [], 20
    for part in text.split():
        words.append(Word(text=part, box=Box(x0=x, y0=y, x1=x + 12 * len(part), y1=y + 20)))
        x += 12 * len(part) + 12
    return Line(words=words, box=Box.around([w.box for w in words]), score=score)


def page(lines):
    image = Image.new("RGB", (600, 300), "white")
    draw = ImageDraw.Draw(image)
    for one in lines:
        for word in one.words:
            for n in range(len(word.text)):  # a block of ink for each letter
                x = word.box.x0 + 12 * n
                draw.rectangle((x + 2, word.box.y0 + 3, x + 9, word.box.y1 - 3), fill="black")
    return image


def test_skipped_line_is_filled_in_and_marked():
    lines = [line("COVINGTON BURLING", 20), line("Date December", 100)]
    result = graft_image(page(lines), "Date December", lambda image: lines)
    assert [(w.text, w.filled) for w in result.words] == [
        ("Date", False),
        ("December", False),
        ("COVINGTON", True),
        ("BURLING", True),
    ]
    assert abs(result.words[2].box.y0 - 20) < 8
    assert not any(w.filled for w in graft_image(page(lines), "Date December", lambda image: lines, fill=False).words)


def test_doubtful_readings_and_specks_are_not_filled_in():
    lines = [line("Date December", 100), line("smudge", 20, score=0.6), line("x", 200), line("plain", 240, score=0.0)]
    assert not any(w.filled for w in graft_image(page(lines), "Date December", lambda image: lines).words)
