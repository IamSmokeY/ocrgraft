"""Opening files, and dealing with text that is already in them."""

import ctypes
import io
from pathlib import Path

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pypdfium2.raw as raw
from pikepdf import Name
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

from .models import Box

_NEXT_LINE = ("'", '"')
_SHOWS = ("Tj", "TJ", *_NEXT_LINE)
_MOVES = ("BT", "ET", "Td", "TD", "Tm", "T*", *_NEXT_LINE)
STAMP_WORDS = 25  # a scan with no more typed words than this still needs its text


def load(source: Path, dpi: int, password: str = "") -> bytes:
    """The file as an unlocked PDF in memory. Images become one page each."""
    data = source.read_bytes()
    if not data:
        raise ValueError(f"{source} is empty.")
    if b"%PDF-" not in data[:1024]:
        return _from_image(source, dpi)
    try:
        with pdfium.PdfDocument(data, password=password or None) as seen:
            count = len(seen)
    except pdfium.PdfiumError:
        count = 0
    # pikepdf can open some damaged files that pdfium cannot, and says clearly when a password is needed.
    try:
        opened = pikepdf.open(io.BytesIO(data), password=password)
    except pikepdf.PasswordError:
        raise pikepdf.PasswordError(f"{source.name} is locked. Give its password with password=.") from None
    with opened as pdf:
        if not len(pdf.pages):
            raise ValueError(f"{source} has no pages.")
        if len(pdf.pages) == count:
            return data
        pdf.Root.Pages.Count = len(pdf.pages)
        buffer = io.BytesIO()
        pdf.save(buffer, encryption=pdf.is_encrypted)
    return buffer.getvalue()


def _from_image(source: Path, dpi: int) -> bytes:
    try:
        with Image.open(source) as image:
            # Only TIFF uses extra frames for pages; in other formats they are animation or a phone's depth picture.
            frames = ImageSequence.Iterator(image) if image.format == "TIFF" else [image]
            first, *rest = [_flat(ImageOps.exif_transpose(frame)) for frame in frames]
    except UnidentifiedImageError:
        raise ValueError(
            f"{source.name} is not a PDF or an image that can be read. "
            "Save HEIC photos, Word files and SVGs as PDF, JPG or PNG first."
        ) from None
    except OSError as error:
        raise ValueError(f"{source.name} is damaged and could not be read: {error}") from None
    buffer = io.BytesIO()
    first.save(buffer, "PDF", resolution=dpi, quality=95, save_all=True, append_images=rest)
    return buffer.getvalue()


def _flat(image: Image.Image) -> Image.Image:
    """Plain 8-bit colour: transparent parts become white, and deeper greys are scaled instead of cut off."""
    if image.mode.startswith("I") or image.mode == "F":
        values = np.asarray(image, dtype=np.float64)
        top = values.max(initial=0)
        full = (
            1
            if top <= 1 and image.mode == "F"
            else 255
            if top <= 255 and not image.mode.startswith("I;16")
            else 65535
            if top <= 65535
            else top
        )
        return Image.fromarray(np.clip(values * 255 / full, 0, 255).astype(np.uint8)).convert("RGB")
    if image.has_transparency_data:
        image = image.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")
    return image.convert("RGB")


def _texts(view: pdfium.PdfPage) -> list[tuple[pdfium.PdfObject, bool]]:
    """The page's text objects, each with whether it is invisible."""
    found = view.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], max_depth=8)
    return [(item, raw.FPDFTextObj_GetTextRenderMode(item) == raw.FPDF_TEXTRENDERMODE_INVISIBLE) for item in found]


def needs_text(view: pdfium.PdfPage) -> bool:
    """True for a page without text, and for a scan that only has a stamp or page number typed on it."""
    words = view.get_textpage().get_text_range().split()
    if not words:
        return True
    if len(words) > STAMP_WORDS or any(hidden for _, hidden in _texts(view)):
        return False
    width, height = view.get_size()
    for item in view.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=8):
        x0, y0, x1, y1 = item.get_bounds()
        if (x1 - x0) * (y1 - y0) > 0.5 * width * height:
            return True
    return False


def typed_boxes(view: pdfium.PdfPage, width: int, height: int) -> list[Box]:
    """Where the page already has visible text, in pixels of its `width` x `height` image."""
    boxes = []
    for item, hidden in _texts(view):
        if hidden or item.level:  # text inside a form has its own coordinates
            continue
        x0, y0, x1, y1 = item.get_bounds()
        corners = []
        for x, y in ((x0, y0), (x1, y1)):
            across, down = ctypes.c_int(), ctypes.c_int()
            raw.FPDF_PageToDevice(view, 0, 0, width, height, 0, x, y, across, down)
            corners.append((across.value, down.value))
        (a, b), (c, d) = corners
        boxes.append(Box(x0=min(a, c), y0=min(b, d), x1=max(a, c), y1=max(b, d)))
    return boxes


def covered(box: Box, others: list[Box]) -> bool:
    """True when the middle of `box` lies on one of the others."""
    x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
    return any(o.x0 <= x <= o.x1 and o.y0 <= y <= o.y1 for o in others)


def drop_hidden_text(pdf: pikepdf.Pdf, page: pikepdf.Page) -> None:
    """Remove an older invisible text layer from the page, ours or another tool's."""
    resources = page.obj.Resources = _own_resources(page.resources)
    content = _without_hidden(pdf, page, resources, 0, 8)
    if content is not None:
        page.Contents = pdf.make_stream(content)


def _own_resources(shared: pikepdf.Object) -> pikepdf.Dictionary:
    """A copy to change, since pages often share one."""
    own = pikepdf.Dictionary(dict(shared.items()))
    if Name.XObject in own:
        own.XObject = pikepdf.Dictionary(dict(own.XObject.items()))
    return own


def _without_hidden(
    pdf: pikepdf.Pdf, source: pikepdf.Page | pikepdf.Object, resources: pikepdf.Object, mode: int, depth: int
) -> bytes | None:
    """The content of a page or form without its invisible text, or None if it has none. Cleaned forms are replaced in
    `resources`.
    """
    kept: list = []
    stack: list[int] = []
    pending: list[int] = []  # invisible text that visible text may still follow directly
    drop: set[int] = set()
    changed = False
    for step in pikepdf.parse_content_stream(source):
        name = str(step.operator)
        if name == "q":
            stack.append(mode)
        elif name == "Q" and stack:
            mode = stack.pop()
        elif name == "Tr":
            mode = int(step.operands[0])
        elif name == "Do" and depth and _clean_form(pdf, resources, step.operands[0], mode, depth - 1):
            changed = True
        if name in _MOVES:
            drop.update(pending)
            pending = []
        if name in _SHOWS:
            if mode == 3:
                if name in _NEXT_LINE:  # these also move to the next line, which later text relies on
                    if name == '"':
                        kept += [_step("Tw", step.operands[0]), _step("Tc", step.operands[1])]
                    kept.append(_step("T*"))
                    step = _step("Tj", step.operands[-1])
                pending.append(len(kept))
            else:
                pending = []  # the visible text starts where the invisible text ends, so that has to stay
        kept.append(step)
    drop.update(pending)
    if not drop and not changed:
        return None
    return pikepdf.unparse_content_stream([step for n, step in enumerate(kept) if n not in drop])


def _step(name: str, *operands: pikepdf.Object) -> pikepdf.ContentStreamInstruction:
    return pikepdf.ContentStreamInstruction(list(operands), pikepdf.Operator(name))


def _clean_form(pdf: pikepdf.Pdf, resources: pikepdf.Object, name: pikepdf.Object, mode: int, depth: int) -> bool:
    """Replace a form that holds invisible text by a cleaned copy; other pages may use the original."""
    form = resources.get(Name.XObject, pikepdf.Dictionary()).get(name)
    if form is None or form.get(Name.Subtype) != Name.Form:
        return False
    own = _own_resources(form.Resources) if Name.Resources in form else None
    content = _without_hidden(pdf, form, resources if own is None else own, mode, depth)
    if content is None:
        return False
    extra = {key: value for key, value in form.items() if key not in ("/Length", "/Filter", "/DecodeParms")}
    copy = pdf.make_stream(content, extra)
    if own is not None:
        copy.Resources = own
    resources.XObject[name] = copy
    return True
