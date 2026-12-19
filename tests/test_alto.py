import os
import sys
from xml.etree import ElementTree as ET

import make_scan
import pytest

from ocrgraft import Box, Page, PageReport, Word, cli, graft, to_alto

NS = {"a": "http://www.loc.gov/standards/alto/ns-v4#"}


def test_alto_keeps_every_word_in_lines_and_columns(tmp_path):
    image, text = make_scan.make(skew=0)
    source = tmp_path / "scan.png"
    image.save(source)
    reports = graft(source, tmp_path / "out.pdf", [text])
    root = ET.fromstring(to_alto(reports, "scan.png"))  # noqa: S314 - our own output

    page = root.find("a:Layout/a:Page", NS)
    assert (page.get("WIDTH"), page.get("HEIGHT")) == (str(reports[0].page.width), str(reports[0].page.height))
    lines = [
        " ".join(s.get("CONTENT") for s in line.findall("a:String", NS)) for line in page.iter(f"{{{NS['a']}}}TextLine")
    ]
    assert lines == [make_scan.TITLE, *make_scan.LEFT, *make_scan.RIGHT]
    blocks = [len(block.findall("a:TextLine", NS)) for block in page.iter(f"{{{NS['a']}}}TextBlock")]
    assert blocks == [1, 6, 6]
    once = [t for t in make_scan.true_boxes() if text.split().count(t[0]) == 1]
    found = {s.get("CONTENT"): s for s in page.iter(f"{{{NS['a']}}}String")}
    for word, x0, y0, _x1, y1 in once:
        left, top, height = (float(found[word].get(k)) for k in ("HPOS", "VPOS", "HEIGHT"))
        assert abs(left - x0) < 25 and top < (y0 + y1) / 2 < top + height, word
    assert root.findtext("a:Description/a:sourceImageInformation/a:fileName", namespaces=NS) == "scan.png"


def test_alto_escapes_text_and_keeps_empty_and_turned_pages():
    side = Word(text="up", box=Box(x0=10, y0=20, x1=30, y1=90), angle=90)
    odd = Word(text='<a & "b">\x0b', box=Box(x0=40, y0=20, x1=140, y1=40))
    gone = Word(text="\x00", box=Box(x0=150, y0=20, x1=190, y1=40))
    nowhere = Word(text="lost", box=Box(x0=float("nan"), y0=20, x1=float("inf"), y1=40))
    reports = [
        PageReport(index=0, skipped=True),
        PageReport(index=1, page=Page(width=200, height=100, words=[side, odd, gone, nowhere])),
        PageReport(index=2, error="no reply"),
    ]
    root = ET.fromstring(to_alto(reports, "sc\x00an\ud800.png"))  # noqa: S314 - our own output

    pages = root.findall("a:Layout/a:Page", NS)
    assert [p.get("PHYSICAL_IMG_NR") for p in pages] == ["1", "2", "3"]
    assert [len(list(p)) for p in pages] == [0, 1, 0]
    turned, level = pages[1].iter(f"{{{NS['a']}}}TextBlock")
    assert turned.get("ROTATION") == "90" and level.get("ROTATION") is None
    assert [s.get("CONTENT") for s in level.iter(f"{{{NS['a']}}}String")] == ['<a & "b">']
    assert root.findtext("a:Description/a:sourceImageInformation/a:fileName", namespaces=NS) == "scan.png"


def test_alto_needs_a_page():
    with pytest.raises(ValueError, match="no pages"):
        to_alto([])
    page = PageReport(index=0, page=Page(width=10, height=10, words=[]))
    with pytest.raises(ValueError, match="same number"):
        to_alto([page, page])


def word(text, x, y, wide=60, tall=20, **more):
    return Word(text=text, box=Box(x0=x, y0=y, x1=x + wide, y1=y + tall), **more)


def blocks_of(words, source=""):
    root = ET.fromstring(to_alto([PageReport(index=0, page=Page(width=2000, height=600, words=words))], source))  # noqa: S314 - our own output
    return [
        [" ".join(s.get("CONTENT") for s in line.findall("a:String", NS)) for line in block.findall("a:TextLine", NS)]
        for block in root.iter(f"{{{NS['a']}}}TextBlock")
    ]


def test_alto_keeps_columns_headlines_and_broken_lines_apart():
    headline = [word("BIG", 100, 10, 300, 70), word("NEWS", 420, 10, 300, 70)]
    # The two columns arrive row by row, as a model that reads across the page would give them.
    rows = [
        [word(f"l{n}", 100, 100 + 26 * n), word("a", 170, 100 + 26 * n, 300), word(f"r{n}", 1500, 100 + 26 * n)]
        for n in range(3)
    ]
    # A line whose middle words found no place still belongs to its column.
    broken = [word("left", 100, 178), word("end", 400, 178)]
    assert blocks_of(headline + [w for row in rows for w in row] + broken) == [
        ["BIG NEWS"],
        ["l0 a", "l1 a", "l2 a", "left", "end"],
        ["r0", "r1", "r2"],
    ]
    # A logo beside the text is not part of its line, even where both have the same line strip.
    strip = Box(x0=100, y0=10, x1=500, y1=100)
    logo = [word("LOGO", 100, 10, 200, 90, strip=strip), word("small", 310, 70, 60, 20, strip=strip)]
    assert blocks_of(logo) == [["LOGO", "small"]]


def test_alto_groups_sideways_lines_in_their_reading_direction():
    up = [word("b", 100, 100, 20, 60, angle=90), word("a", 100, 170, 20, 60, angle=90)]  # read bottom to top
    assert blocks_of([up[1], up[0], word("c", 126, 170, 20, 60, angle=90), word("d", 126, 100, 20, 60, angle=90)]) == [
        ["a b", "c d"]
    ]


def test_alto_file_must_not_be_another_file_of_the_run(tmp_path):
    scan, pdf, text = tmp_path / "scan.png", tmp_path / "café.pdf", tmp_path / "page.txt"
    for path in (scan, text):
        path.write_text("x")
    os.link(scan, tmp_path / "hard.xml")
    os.mkfifo(tmp_path / "pipe.xml")
    for folder in ("folder", "sub", "locked"):
        (tmp_path / folder).mkdir()
    (tmp_path / "locked").chmod(0o500)
    others = [scan, pdf, pdf.with_name(pdf.name + ".part"), text]
    # On many disks a name is the same file in other letter case, or with its accent typed as a letter and a mark.
    refused = [
        "scan.png",
        "SCAN.PNG",
        "café.pdf",
        "Café.PDF",
        "cafe\u0301.pdf",
        "café.pdf.part",
        "page.txt",
        "hard.xml",
        "sub/../scan.png",
    ]
    for name in [*refused, "pipe.xml"]:
        with pytest.raises(ValueError):
            cli._check_alto(tmp_path / name, others)
    for name in ("folder", "missing/out.xml", *(["locked/out.xml"] if os.geteuid() else [])):
        with pytest.raises(OSError):
            cli._check_alto(tmp_path / name, others)
    cli._check_alto(tmp_path / "out.xml", others)
    assert scan.read_text() == "x"


def test_alto_is_saved_through_a_file_of_its_own_and_keeps_its_access(tmp_path):
    scan, pdf, alto = tmp_path / "scan.png", tmp_path / "out.pdf", tmp_path / "out.xml"
    old = tmp_path / "out.xml.part"  # a file that happens to have the name of an unfinished save
    for path in (scan, pdf, old):
        path.write_text("keep me")
    cli._save_alto(alto, "<alto/>", pdf, [scan, pdf, old], private=True)
    assert alto.read_text() == "<alto/>" and alto.stat().st_mode & 0o777 == 0o600
    assert [path.read_text() for path in (scan, pdf, old)] == ["keep me"] * 3

    alto.chmod(0o640)
    cli._save_alto(alto, "<alto>2</alto>", pdf, [scan, pdf, old], private=False)
    assert alto.read_text() == "<alto>2</alto>" and alto.stat().st_mode & 0o777 == 0o640
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out.pdf", "out.xml", "out.xml.part", "scan.png"]

    # A name that only now turns out to be the PDF is refused, and the PDF is left as it was.
    os.link(pdf, tmp_path / "late.xml")
    with pytest.raises(OSError, match="The PDF is saved as"):
        cli._save_alto(tmp_path / "late.xml", "<alto/>", pdf, [scan, pdf], private=False)
    assert pdf.read_text() == "keep me"

    (tmp_path / "taken.xml").mkdir()  # a folder appeared where the file should go
    with pytest.raises(OSError, match="The PDF is saved as"):
        cli._save_alto(tmp_path / "taken.xml", "<alto/>", pdf, [scan, pdf], private=False)
    assert not list(tmp_path.glob("alto.*"))


def test_alto_from_the_command_line_replaces_a_link_and_not_its_file(tmp_path, monkeypatch):
    image, text = make_scan.make(skew=0)
    scan, page, pdf = tmp_path / "scan.png", tmp_path / "page.txt", tmp_path / "out.pdf"
    image.save(scan)
    page.write_text(text, encoding="utf-8")
    other, link = tmp_path / "other.txt", tmp_path / "out.xml"
    other.write_text("keep me")
    link.symlink_to(other)
    monkeypatch.setattr(sys, "argv", ["ocrgraft", str(scan), str(pdf), "--text", str(page), "--alto", str(link)])
    cli.main()

    assert other.read_text() == "keep me" and not link.is_symlink()
    root = ET.fromstring(link.read_text(encoding="utf-8"))  # noqa: S314 - our own output
    assert len(list(root.iter(f"{{{NS['a']}}}String"))) == len(make_scan.true_boxes())
    assert pdf.read_bytes().startswith(b"%PDF-") and not list(tmp_path.glob("*.part"))
