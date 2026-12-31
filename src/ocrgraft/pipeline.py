"""Scan in, searchable PDF out."""

import io
import math
import os
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pikepdf
import pypdfium2 as pdfium
from PIL import Image

from .align import align
from .document import covered, drop_hidden_text, load, needs_text, typed_boxes
from .flatten import Curl, find_curl
from .markup import Block, parse
from .models import Box, Line, Page, PageReport, Word
from .plugins import Locator, Reader
from .skipped import fill_skipped
from .writer import add_text_layer, make_font

MAX_SIDE = 2200
MIN_TILT, MAX_TILT = 1.0, 35.0  # degrees
MAX_SLANT = 40.0
LONGEST = 150  # a word, or a line given as one word, is at most this many times as long as it is high
GIVE_UP = 3  # failed pages in a row, so a dead server is not asked about every page


def graft_image(image: Image.Image, reader: Reader | str, locator: Locator, fill: bool = True) -> Page:
    """Place the text of one page image. `reader` may also be the page's text itself.

    With `fill`, clear writing that the text leaves out gets the box finder's own rough reading; such words are marked
    `filled`.
    """
    if isinstance(reader, str):
        result, found = reader, _find(image, locator)
    elif getattr(reader, "gives_boxes", False):
        result, found = _checked(reader(image)), None
    else:
        # Finding the boxes does not need the text, so it is done while the reader works.
        image.load()
        with ThreadPoolExecutor(1) as pool:
            finding = pool.submit(_find, image, locator)
            result = _checked(reader(image))
            found = finding.result() if isinstance(result, str) else None
        if found and found[-1]:
            # OCR models read a turned page badly, so show it the right way up.
            result = _checked(reader(_upright(image, found[-1])))
    if isinstance(result, str):
        *rest, turn = found or _find(image, locator)
        words, unplaced = _place(parse(result), *rest, fill)
        if turn:
            for word in words:
                _turn_word(word, turn, image.width, image.height)
    else:
        words, unplaced = [word for line in result for word in _sloped(line)], []
    return Page(width=image.width, height=image.height, words=words, unplaced=unplaced)


def _sloped(line: Line) -> list[Word]:
    """The words of a line from a reader that gives boxes. If only the line has a tilt, its words slope the same way."""
    if line.angle or not MIN_TILT <= abs(line.tilt) <= MAX_SLANT:
        return line.words
    cos, sin = math.cos(math.radians(line.tilt)), abs(math.sin(math.radians(line.tilt)))

    def holds(box: Box) -> bool:
        # A box too flat for its tilt was not measured as the upright box around the word.
        across, down = box.x1 - box.x0, box.y1 - box.y0
        length, height = across * cos - down * sin, down * cos - across * sin
        return length > 0 and height > length / LONGEST

    free = [not word.tilt and not word.angle for word in line.words]
    if not all(holds(word.box) for word, is_free in zip(line.words, free, strict=True) if is_free):
        return line.words  # the boxes were measured some other way
    return [
        word.model_copy(update={"tilt": line.tilt}) if is_free else word
        for word, is_free in zip(line.words, free, strict=True)
    ]


def _upright(image: Image.Image, turn: int) -> Image.Image:
    return image.transpose(
        {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_90}[turn]
    )


def _turn_word(word: Word, turn: int, width: int, height: int) -> None:
    """Put a word found on the upright page back on the turned one, which is `width` x `height`."""

    def back(box: Box) -> Box:
        match turn:
            case 90:
                return Box(x0=box.y0, y0=height - box.x1, x1=box.y1, y1=height - box.x0)
            case 180:
                return Box(x0=width - box.x1, y0=height - box.y1, x1=width - box.x0, y1=height - box.y0)
            case _:
                return Box(x0=width - box.y1, y0=box.x0, x1=width - box.y0, y1=box.x1)

    word.box, word.strip = back(word.box), back(word.strip) if word.strip else None
    word.angle, word.tilt = (word.angle + turn) % 360, 0.0


def _find(
    image: Image.Image, locator: Locator
) -> tuple[list[Line], Image.Image, Image.Image, Curl | None, float, float, int]:
    """The lines on a copy of the page that is upright, level, flat and a manageable size.

    Also that copy, the one before levelling, and the curl, tilt, scale and turn that lead back to the page.
    """
    scale = min(MAX_SIDE / max(image.size), 1.0)
    work = (
        image
        if scale == 1
        else image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    )
    # The built-in locator can take a quick look first,
    # so that the careful reading is done only once, on the upright, level page.
    quick = hasattr(locator, "look")
    look = locator.look if quick else locator
    lines = look(work)
    turn = locator.turn(work, lines) if hasattr(locator, "turn") else 0
    if turn:
        work = _upright(work, turn)
        lines = look(work)
    # Long lines show the tilt best; weighting by width keeps short scraps from deciding it.
    tilts = sorted((line.tilt, line.box.x1 - line.box.x0) for line in lines if line.angle == 0 and line.score >= 0.5)
    tilt, half = 0.0, sum(width for _, width in tilts) / 2
    for value, width in tilts:
        half -= width
        if half <= 0:
            tilt = value
            break
    level = work
    if MIN_TILT <= abs(tilt) <= MAX_TILT:
        level = work.rotate(-tilt, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=_paper(work))
    else:
        tilt = 0.0
    curl = find_curl(level)
    if curl:
        level = curl.flatten(level)
    elif level is work:
        return locator.finish(work, lines) if quick else lines, work, work, None, 0.0, scale, turn
    return locator(level), level, work, curl, tilt, scale, turn


def _place(
    blocks: list[Block],
    lines: list[Line],
    level: Image.Image,
    work: Image.Image,
    curl: Curl | None,
    tilt: float,
    scale: float,
    fill: bool,
) -> tuple[list[Word], list[str]]:
    """Align on the level, flat copy of the page, then map the words back."""
    words, unplaced = align(blocks, lines, level)
    if fill:
        words += fill_skipped(lines, words, level)
    cos, sin = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))

    def back(box: Box, slant: float) -> Box:
        x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        dx, dy = x - level.width / 2, y + (curl.at(x, y) if curl else 0.0) - level.height / 2
        x = (dx * cos + dy * sin + work.width / 2) / scale
        y = (-dx * sin + dy * cos + work.height / 2) / scale
        c, s = math.cos(math.radians(slant)), abs(math.sin(math.radians(slant)))
        w, h = (box.x1 - box.x0) / scale, (box.y1 - box.y0) / scale
        half_w, half_h = (w * c + h * s) / 2, (h * c + w * s) / 2
        return Box(x0=x - half_w, y0=y - half_h, x1=x + half_w, y1=y + half_h)

    for word in words:
        if curl and not word.angle:
            # On a curled page the lines rise and fall along their length.
            slope = curl.slope((word.box.x0 + word.box.x1) / 2, (word.box.y0 + word.box.y1) / 2)
            word.tilt -= math.degrees(math.atan(slope))
        # Each line may slope a little differently from the page as a whole, as in photos.
        total = max(-MAX_SLANT, min(tilt + word.tilt, MAX_SLANT))
        word.tilt = total if abs(total) >= MIN_TILT else 0.0
        word.box = back(word.box, word.tilt)
        word.strip = back(word.strip, word.tilt) if word.strip else None
    return words, unplaced


def _paper(image: Image.Image) -> tuple[int, ...]:
    """A typical background colour, so rotating adds no false edges."""
    return tuple(int(v) for v in np.median(np.asarray(image.convert("RGB").resize((64, 64))).reshape(-1, 3), axis=0))


def _checked(result: object) -> str | list[Line]:
    if isinstance(result, str) or (
        isinstance(result, (list, tuple)) and all(isinstance(line, Line) for line in result)
    ):
        return result
    kind = (
        f"a list with {type(result[0]).__name__}"
        if isinstance(result, (list, tuple)) and result
        else type(result).__name__
    )
    raise TypeError(f"The reader must return text or a list of Line, but returned {kind}.")


def _check_target(source: Path, target: Path) -> None:
    """Fail before the slow work if the result could not be saved, or would replace the original picture."""
    if target.is_dir():
        raise IsADirectoryError(f"The output {target} is a folder.")
    if not target.parent.is_dir():
        raise FileNotFoundError(f"The output folder {target.parent} does not exist.")
    if not os.access(target if target.exists() else target.parent, os.W_OK):
        raise PermissionError(f"No permission to write {target}.")
    if source.is_file() and target.exists() and target.samefile(source):
        with source.open("rb") as file:
            if b"%PDF-" not in file.read(1024):
                raise ValueError(f"{target} is the input picture. Give the PDF another name.")


def graft(
    source: str | Path,
    target: str | Path,
    reader: Reader | Sequence[str],
    locator: Locator | None = None,
    dpi: int = 200,
    force: bool = False,
    fill: bool = True,
    password: str = "",
    on_page: Callable[[PageReport], None] | None = None,
) -> list[PageReport]:
    """Add an invisible text layer to a PDF or image and save it as `target`.

    `reader` is an OCR plugin, or a list with the text of each page if you already have it.
    Pages that already contain text are left alone, except scans with only a short typed stamp. With `force` they are
    read too: an older invisible layer is replaced, and visible text is not repeated.
    `fill` adds the box finder's rough reading where the text leaves out clear writing.
    `on_page` is called with each page's report as soon as that page is done.

    A page that fails does not stop the others: its report has `error` set and a warning is given. Running again on the
    result only does the missing pages; with `force`, pages that already had text keep it if they fail or if nothing is
    read. If no page works, the error is raised and nothing is saved.
    """
    source, target = Path(source), Path(target)
    if isinstance(reader, str):
        raise TypeError("`reader` must be a function or a list with one text per page, not a single text.")
    if dpi <= 0:
        raise ValueError("dpi must be above 0.")
    _check_target(source, target)
    data = load(source, dpi, password)
    if locator is None:
        from .locators import RapidLocator

        locator = RapidLocator()
    reports: list[PageReport] = []
    failed: Exception | None = None
    in_a_row = 0
    with (
        pikepdf.open(io.BytesIO(data), password=password) as pdf,
        pdfium.PdfDocument(data, password=password or None) as rendered,
    ):
        if not callable(reader) and len(reader) != len(rendered):
            raise ValueError(f"Got text for {len(reader)} pages, but the document has {len(rendered)}.")
        font = None
        for index in range(len(rendered)):
            view, sheet = rendered[index], pdf.pages[index]
            if not force and not needs_text(view):
                report = PageReport(index=index, skipped=True)
            elif in_a_row >= GIVE_UP:
                report = PageReport(index=index, error=f"not tried, after {GIVE_UP} failed pages in a row")
            else:
                contents, resources = sheet.obj.get("/Contents"), sheet.obj.get("/Resources")
                try:
                    image = view.render(scale=dpi / 72 * float(sheet.obj.get("/UserUnit", 1))).to_pil().convert("RGB")
                    typed = typed_boxes(view, image.width, image.height)
                    page = graft_image(image, reader if callable(reader) else reader[index], locator, fill)
                    page.words = [word for word in page.words if word.text.strip() and not covered(word.box, typed)]
                    font = font or make_font(pdf)
                    if force and page.words:
                        drop_hidden_text(pdf, sheet)
                    add_text_layer(sheet, page, font, view.get_rotation())
                    report, in_a_row = PageReport(index=index, page=page), 0
                except Exception as error:
                    for key, old in (("/Contents", contents), ("/Resources", resources)):
                        if old is not None:
                            sheet.obj[key] = old
                    failed, in_a_row = error, in_a_row + 1
                    report = PageReport(index=index, error=str(error) or type(error).__name__)
                    warnings.warn(f"Page {index + 1} failed: {report.error}", stacklevel=2)
            reports.append(report)
            if on_page:
                on_page(report)
        if failed and not any(report.page for report in reports):
            raise failed
        # Save to a side file first, so that a save that dies cannot damage a source it is replacing.
        unfinished = Path(target).with_name(Path(target).name + ".part")
        pdf.save(unfinished, encryption=pdf.is_encrypted)
        os.replace(unfinished, target)
    return reports
