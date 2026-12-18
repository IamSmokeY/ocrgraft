"""Whole documents: odd files, pages that already have text, and failures halfway."""

import re

import httpx
import make_scan
import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest
from PIL import Image

from ocrgraft import Box, Line, Word, graft
from ocrgraft.readers import OpenAIReader

MARK = Box(x0=200, y0=100, x1=440, y1=140)


def says(text):
    def read(_image):
        return [Line(words=[Word(text=text, box=MARK)], box=MARK)]

    read.gives_boxes = True
    return read


def nothing(_image):
    return []


def text_of(path, page=0):
    return pdfium.PdfDocument(path)[page].get_textpage().get_text_range().strip()


def blank(path, pages=1, content=b"", **save):
    with pikepdf.new() as pdf:
        for _ in range(pages):
            page = pdf.add_blank_page(page_size=(500, 700))
            page.Contents = pdf.make_stream(content)
            page.Resources = pikepdf.Dictionary(
                Font=pikepdf.Dictionary(
                    F=pikepdf.Dictionary(
                        Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
                    )
                )
            )
        pdf.save(path, **save)
    return path


def test_every_page_of_a_tiff_is_kept(tmp_path):
    pages = [Image.new("RGB", (600, 400), shade) for shade in ("white", "silver", "gray")]
    pages[0].save(tmp_path / "in.tif", save_all=True, append_images=pages[1:])
    assert len(graft(tmp_path / "in.tif", tmp_path / "out.pdf", says("hi"), nothing)) == 3


def test_transparent_and_16_bit_images_keep_their_look(tmp_path):
    Image.new("RGBA", (600, 400), (0, 0, 0, 0)).save(tmp_path / "clear.png")
    Image.fromarray(np.full((400, 600), 32768, np.uint16)).save(tmp_path / "deep.png")
    for name, shade in (("clear", 255), ("deep", 128)):
        graft(tmp_path / f"{name}.png", tmp_path / "out.pdf", says("hi"), nothing)
        seen = np.asarray(pdfium.PdfDocument(tmp_path / "out.pdf")[0].render().to_pil().convert("L"))
        assert abs(seen.mean() - shade) < 3


@pytest.mark.parametrize("word", ["שלום", "مرحبا", "בשנת2024", "(שלום)"])
def test_right_to_left_words_come_out_in_reading_order(tmp_path, word):
    graft(blank(tmp_path / "in.pdf"), tmp_path / "out.pdf", says(word), nothing)
    found = text_of(tmp_path / "out.pdf")
    assert found == word if word[0] != "(" else "שלום" in found


@pytest.mark.parametrize("content", [b"q 2 0 0 2 0 0 cm q", b"Q 0.24 0 0 0.24 0 0 cm", b"0.5 0 0 0.5 9 9 cm Q Q"])
def test_unbalanced_page_content_does_not_move_the_text(tmp_path, content):
    graft(blank(tmp_path / "in.pdf", content=content), tmp_path / "out.pdf", says("hello"), nothing, dpi=144)
    page = pdfium.PdfDocument(tmp_path / "out.pdf")[0].get_textpage()
    assert page.get_index(110, 640, 4, 4) is not None


def test_a_scan_with_a_typed_stamp_is_still_read(tmp_path):
    graft_me = tmp_path / "in.pdf"
    Image.new("RGB", (1000, 1400), "white").save(graft_me, resolution=144)
    with pikepdf.open(graft_me, allow_overwriting_input=True) as pdf:
        page = pdf.pages[0]
        page.add_resource(
            pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica),
            pikepdf.Name.Font,
            pikepdf.Name.F,
        )
        page.contents_add(b"\nBT /F 12 Tf 200 30 Td (Page 3) Tj ET")
        pdf.save(graft_me)
    (report,) = graft(graft_me, tmp_path / "out.pdf", says("hello"), nothing)
    assert not report.skipped and "hello" in text_of(tmp_path / "out.pdf")


def test_force_replaces_the_old_layer_and_does_not_repeat_visible_text(tmp_path):
    graft(blank(tmp_path / "in.pdf"), tmp_path / "once.pdf", says("old"), nothing)
    graft(tmp_path / "once.pdf", tmp_path / "twice.pdf", says("new"), nothing, force=True)
    assert text_of(tmp_path / "twice.pdf") == "new"

    blank(tmp_path / "typed.pdf", content=b"BT /F 20 Tf 100 637 Td (Invoice number) Tj ET")
    graft(tmp_path / "typed.pdf", tmp_path / "out.pdf", says("Invoice"), nothing, dpi=144, force=True)
    assert text_of(tmp_path / "out.pdf") == "Invoice number"


def test_one_failed_page_keeps_the_others_and_can_be_done_later(tmp_path):
    calls = []

    def moody(image):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("server hiccup")
        return says("hello")(image)

    moody.gives_boxes = True
    done = []
    with pytest.warns(UserWarning, match="Page 2 failed: server hiccup"):
        reports = graft(blank(tmp_path / "in.pdf", 3), tmp_path / "out.pdf", moody, nothing, on_page=done.append)
    assert [r.error for r in reports] == ["", "server hiccup", ""] and done == reports
    reports = graft(tmp_path / "out.pdf", tmp_path / "out.pdf", moody, nothing)
    assert [r.skipped for r in reports] == [True, False, True] and len(calls) == 4


def test_nothing_is_saved_when_no_page_works_and_a_dead_server_is_left_alone(tmp_path):
    calls = []

    def dead(_image):
        calls.append(1)
        raise RuntimeError("down")

    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="down"):
        graft(blank(tmp_path / "in.pdf", 9), tmp_path / "out.pdf", dead, nothing)
    assert len(calls) == 3 and not (tmp_path / "out.pdf").exists()


def test_a_bad_output_place_is_noticed_before_any_work(tmp_path):
    def unused(_image):
        raise AssertionError

    with pytest.raises(FileNotFoundError, match="does not exist"):
        graft(blank(tmp_path / "in.pdf"), tmp_path / "no" / "out.pdf", unused)
    with pytest.raises(TypeError, match="not a single text"):
        graft(tmp_path / "in.pdf", tmp_path / "out.pdf", "some text")


def test_locked_files_open_with_the_password_and_stay_locked(tmp_path):
    blank(tmp_path / "in.pdf", encryption=pikepdf.Encryption(user="u", owner="o"))
    with pytest.raises(pikepdf.PasswordError):
        graft(tmp_path / "in.pdf", tmp_path / "out.pdf", says("hi"), nothing)
    graft(tmp_path / "in.pdf", tmp_path / "out.pdf", says("hi"), nothing, password="u")
    with pytest.raises(pikepdf.PasswordError):
        pikepdf.open(tmp_path / "out.pdf")


def served(*replies):
    left = list(replies)
    reader = OpenAIReader("m", "http://test/v1")
    reader._client = httpx.Client(
        base_url="http://test/v1/", transport=httpx.MockTransport(lambda _request: left.pop(0))
    )
    return reader


def test_the_model_server_is_asked_again_when_busy_and_errors_are_readable():
    good = httpx.Response(200, json={"choices": [{"message": {"content": "<think>hmm</think>Hello"}}]})
    image = Image.new("RGB", (10, 10))
    assert served(httpx.Response(429, headers={"retry-after": "0"}), good)(image) == "Hello"
    with pytest.raises(RuntimeError, match="404: no such model"):
        served(httpx.Response(404, text="no such model"))(image)
    with pytest.raises(RuntimeError, match="unexpected reply"):
        served(httpx.Response(200, json={"error": "x"}))(image)


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_a_turned_scan_gets_its_words_on_the_writing(tmp_path, turn):
    image, text = make_scan.make(skew=0)
    image.convert("RGB").rotate(turn, expand=True).save(tmp_path / "in.png")
    shown = []

    def read(page):
        shown.append(page.size)
        return text

    (report,) = graft(tmp_path / "in.png", tmp_path / "out.pdf", read)
    assert not report.page.unplaced and abs(shown[-1][0] - image.width) < 3  # the model saw the page upright in the end
    page = pdfium.PdfDocument(tmp_path / "out.pdf")[0]
    scale, (width, height) = page.get_width() / report.page.width, image.size
    for wanted, x0, y0, x1, y1 in make_scan.true_boxes():
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        x, y = {90: (y, width - x), 180: (width - x, height - y), 270: (height - y, x)}[turn]
        assert page.get_textpage().get_index(x * scale, page.get_height() - y * scale, 3, 3) is not None, wanted


def test_a_picture_is_never_replaced_by_its_own_pdf(tmp_path):
    Image.new("RGB", (60, 40)).save(tmp_path / "scan.png")
    before = (tmp_path / "scan.png").read_bytes()
    with pytest.raises(ValueError, match="input picture"):
        graft(tmp_path / "scan.png", tmp_path / "scan.png", says("hi"), nothing)
    assert (tmp_path / "scan.png").read_bytes() == before


def test_force_keeps_the_old_text_when_nothing_is_read(tmp_path):
    graft(blank(tmp_path / "in.pdf"), tmp_path / "once.pdf", says("old"), nothing)
    for reader in (says(""), lambda _image: ""):
        graft(tmp_path / "once.pdf", tmp_path / "twice.pdf", reader, nothing, force=True)
        assert text_of(tmp_path / "twice.pdf") == "old"


def test_force_does_not_move_visible_text(tmp_path):
    def visible(path):
        items = pdfium.PdfDocument(path)[0].get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_TEXT])
        return [
            edge for item in items if pdfium.raw.FPDFTextObj_GetTextRenderMode(item) == 0 for edge in item.get_bounds()
        ]

    content = b"BT /F 20 Tf 30 TL 100 400 Td 3 Tr (one) Tj 0 Tr (Seen) Tj 3 Tr (two) ' 0 Tr (Also) ' 3 Tr (gone) Tj ET"
    graft(blank(tmp_path / "in.pdf", content=content), tmp_path / "out.pdf", says("new"), nothing, force=True)
    assert (
        visible(tmp_path / "out.pdf") == pytest.approx(visible(tmp_path / "in.pdf"))
        and len(visible(tmp_path / "in.pdf")) == 8
    )
    assert "gone" not in text_of(tmp_path / "out.pdf") and "two" not in text_of(tmp_path / "out.pdf")


def test_force_replaces_an_old_layer_inside_a_form_on_that_page_only(tmp_path):
    with pikepdf.open(blank(tmp_path / "in.pdf", 2), allow_overwriting_input=True) as pdf:
        form = pdf.make_stream(
            b"BT /F 20 Tf 3 Tr 100 300 Td (old) Tj ET",
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Form,
            BBox=[0, 0, 500, 700],
        )
        form.Resources = pdf.pages[0].Resources
        for page in pdf.pages:
            page.add_resource(form, pikepdf.Name.XObject, pikepdf.Name.X)
            page.contents_add(b"q /X Do Q")
        pdf.save(tmp_path / "in.pdf")
    replies = [says("new"), says("")]

    def read(image):
        return replies.pop(0)(image)

    read.gives_boxes = True
    graft(tmp_path / "in.pdf", tmp_path / "out.pdf", read, nothing, force=True)
    assert [text_of(tmp_path / "out.pdf", n) for n in (0, 1)] == ["new", "old"]


@pytest.mark.parametrize("count", [b"2", b"4"])
def test_a_wrong_page_count_in_the_file_loses_no_page(tmp_path, count):
    blank(tmp_path / "in.pdf", 3, object_stream_mode=pikepdf.ObjectStreamMode.disable)
    data = (tmp_path / "in.pdf").read_bytes()
    (tmp_path / "in.pdf").write_bytes(re.sub(rb"/Count 3", b"/Count " + count, data))
    assert len(graft(tmp_path / "in.pdf", tmp_path / "out.pdf", says("hi"), nothing)) == 3
    assert text_of(tmp_path / "out.pdf", 2) == "hi"


@pytest.mark.parametrize(
    ("name", "content", "says"),
    [("note.docx", b"hello", "not a PDF or an image"), ("cut.png", None, "damaged"), ("empty.pdf", b"", "is empty")],
)
def test_a_file_that_cannot_be_read_says_why(tmp_path, name, content, says):
    if content is None:
        Image.new("RGB", (300, 300), "white").save(tmp_path / name)
        content = (tmp_path / name).read_bytes()[:200]
    (tmp_path / name).write_bytes(content)
    with pytest.raises(ValueError, match=says):
        graft(tmp_path / name, tmp_path / "out.pdf", ["hello"])
    assert not (tmp_path / "out.pdf").exists()
