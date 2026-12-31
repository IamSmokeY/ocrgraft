import math

import make_scan
import pikepdf
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageChops

from ocrgraft import Box, Line, Word, graft

SIZE = (800, 400)
MARK = Box(x0=200, y0=100, x1=440, y1=140)


def knows_boxes(_image) -> list[Line]:
    return [Line(words=[Word(text="héllo漢", box=MARK)], box=MARK)]


def no_locator(_image) -> list[Line]:
    raise AssertionError("not needed when the reader returns boxes")


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_text_lands_on_its_box_for_every_page_rotation(tmp_path, rotate):
    source, target = tmp_path / "in.pdf", tmp_path / "out.pdf"
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(500, 700))
        page.obj.MediaBox = pikepdf.Array([10, 20, 510, 720])
        page.obj.Rotate = rotate
        pdf.save(source)
    graft(source, target, knows_boxes, no_locator, dpi=144)

    page = pdfium.PdfDocument(target)[0]
    width, height = (500, 700) if rotate % 180 == 0 else (700, 500)
    # What the viewer sees at the middle of the box, 72 dpi from the top left.
    seen_x, seen_y = 160, 60
    x, y = {
        0: (seen_x, height - seen_y),
        90: (seen_y, seen_x),
        180: (width - seen_x, seen_y),
        270: (height - seen_y, width - seen_x),
    }[rotate]
    text = page.get_textpage()
    assert text.get_text_range().strip() == "héllo漢"
    assert text.get_index(x + 10, y + 20, 3, 3) is not None


def test_real_scan_words_land_on_the_ink(tmp_path):
    image, text = make_scan.make(skew=0)
    source, target = tmp_path / "scan.png", tmp_path / "out.pdf"
    image.save(source)
    (report,) = graft(source, target, [text])
    truth = make_scan.true_boxes()
    assert report.page.unplaced == []
    assert [w.text for w in report.page.words] == [t[0] for t in truth]
    for word, (_, x0, y0, x1, y1) in zip(report.page.words, truth, strict=False):
        assert abs(word.box.x0 - x0) < 25 and abs(word.box.x1 - x1) < 25, word
        assert word.box.y0 < (y0 + y1) / 2 < word.box.y1, word


def test_page_looks_identical_and_existing_text_is_skipped(tmp_path):
    source, once, twice = tmp_path / "in.png", tmp_path / "once.pdf", tmp_path / "twice.pdf"
    Image.linear_gradient("L").resize(SIZE).save(source)
    graft(source, once, knows_boxes, no_locator)
    (report,) = graft(once, twice, knows_boxes, no_locator)
    assert report.skipped

    with pikepdf.open(once) as pdf:
        pdf.pages[0].contents_coalesce()
        raw = pdf.pages[0].Contents.read_bytes()
        pdf.pages[0].Contents = pdf.make_stream(raw[: raw.index(b"3 Tr")] + b"ET Q")
        pdf.save(tmp_path / "bare.pdf")
    a, b = (pdfium.PdfDocument(p)[0].render(scale=2).to_pil() for p in (once, tmp_path / "bare.pdf"))
    assert ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox() is None


@pytest.mark.parametrize("degrees", [18, -18])
def test_slanted_writing_gets_slanted_boxes(tmp_path, degrees):
    from ocrgraft import graft_image
    from ocrgraft.locators import RapidLocator

    image, text = make_scan.make(skew=0)
    turned = image.rotate(degrees, expand=True, fillcolor=(246, 246, 246), resample=Image.Resampling.BICUBIC)
    page = graft_image(turned, text, RapidLocator())
    assert page.unplaced == []
    angle = math.radians(degrees)
    for word, (_, x0, y0, x1, y1) in zip(page.words, make_scan.true_boxes(), strict=False):
        dx, dy = (x0 + x1 - image.width) / 2, (y0 + y1 - image.height) / 2
        x = dx * math.cos(angle) + dy * math.sin(angle) + turned.width / 2
        y = -dx * math.sin(angle) + dy * math.cos(angle) + turned.height / 2
        assert abs(word.tilt - degrees) < 2
        assert abs((word.box.x0 + word.box.x1) / 2 - x) < 15 and abs((word.box.y0 + word.box.y1) / 2 - y) < 20, word


def test_a_tilted_word_beside_a_level_one_is_still_written_tilted(tmp_path):
    def reader(_image) -> list[Line]:
        level, tilted = Box(x0=10, y0=40, x1=295, y1=60), Box(x0=320, y0=35, x1=400, y1=65)
        return [
            Line(words=[Word(text="level", box=level)], box=level),
            Line(words=[Word(text="tilted", box=tilted, tilt=4.0)], box=tilted),
        ]

    reader.gives_boxes = True
    Image.new("RGB", SIZE, "white").save(tmp_path / "in.png")
    graft(tmp_path / "in.png", tmp_path / "out.pdf", reader, no_locator)
    with pikepdf.open(tmp_path / "out.pdf") as pdf:
        layer = b"".join(part.read_bytes() for part in pdf.pages[0].Contents).decode("latin-1")
    assert "0.99756 0.06976 -0.06976 0.99756" in layer
