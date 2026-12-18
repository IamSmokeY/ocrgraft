"""Google Vision's word boxes against ours on article pages: python bench/articles.py OUT_FOLDER [PAGES]

Google's results are from PubMed-OCR (huggingface.co/datasets/bevaya/pubmed-ocr). The PDF's own text says where each
word really is. Our code gets Google's text without its boxes, so both have the same reading and only the positions
differ.
Needs pyarrow, fsspec and aiohttp on top of the project: uv run --with pyarrow --with fsspec --with aiohttp
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import fsspec
import pyarrow.parquet as pq
import pypdfium2 as pdfium
import pypdfium2.raw as raw
from score import at_spot, letters, plain

from ocrgraft import graft_image
from ocrgraft.locators import RapidLocator

FILES = "https://huggingface.co/datasets/bevaya/pubmed-ocr/resolve/d03682f1b9e4d1c2a4d48657063cc467a464363d/train-%05d.parquet"
DPI = 200


def pdf_words(page, scale):
    text, (_, height) = page.get_textpage(), page.get_size()
    words, chars, boxes = [], "", []
    for i in range(text.count_chars() + 1):
        c = text.get_text_range(i, 1) if i < text.count_chars() else " "
        if not c or c.isspace() or not c.isprintable():
            if chars and boxes:
                x0, y0, x1, y1 = (
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                )
                words.append((chars, (x0 * scale, (height - y1) * scale, x1 * scale, (height - y0) * scale)))
            chars, boxes = "", []
            continue
        chars += c
        boxes.append(text.get_charbox(i))
    return [w for w in words if plain(w[0])]


def usable(data, info):
    """The open page with its size in pixels, or the reason to leave it out."""
    if not data:
        return None, "no PDF"
    page = pdfium.PdfDocument(data)[0]
    width, height = page.get_size()
    scale = DPI / 72
    if page.get_rotation() or abs(width * scale - info["width"]) > 3 or abs(height * scale - info["height"]) > 3:
        return None, "page size differs from Google's image"
    for item in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE]):
        x0, y0, x1, y1 = item.get_bounds()
        if (x1 - x0) * (y1 - y0) > 0.5 * width * height:
            return None, "scan, so its text is OCR too"
    return page, ""


def edges(words, truth):
    """For words both have in the same place: how far the left and right ends are off, as a share of the text height."""
    off = []
    for text, (x0, y0, x1, y1) in truth:
        same = [
            b
            for t, b in words
            if plain(t) == plain(text) and min(b[2], x1) > max(b[0], x0) and min(b[3], y1) > max(b[1], y0)
        ]
        if same:
            off.append(min(abs(b[0] - x0) + abs(b[2] - x1) for b in same) / 2 / max(y1 - y0, 1))
    return off


def main():
    folder, wanted = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 100
    folder.mkdir(parents=True, exist_ok=True)
    pick, locator, out, left_out = random.Random(1), RapidLocator(), [], Counter()
    for shard in pick.sample(range(453), 453):
        if len(out) >= wanted:
            break
        try:
            with fsspec.open(FILES % shard).open() as source:
                rows = next(pq.ParquetFile(source, buffer_size=1 << 20).iter_batches(batch_size=20)).to_pylist()
        except Exception as error:
            left_out[f"download: {type(error).__name__}"] += 1
            continue
        row = pick.choice(rows)
        result = json.loads(row["ocr_json"])
        page, why = usable(row["pdf_bytes"], result["image"])
        truth = pdf_words(page, DPI / 72) if page else []
        if page and len(truth) < 50:
            why = "under 50 words in the PDF"
        if why:
            left_out[why] += 1
            continue
        image = page.render(scale=DPI / 72).to_pil().convert("RGB")
        google = [(w["text"], w["box"]) for w in result["text"]["words"] if w["text"].strip()]
        made = graft_image(image, "\n".join(line["text"] for line in result["text"]["lines"]), locator, fill=False)
        ours = [(w.text, (w.box.x0, w.box.y0, w.box.x1, w.box.y1)) for w in made.words]
        name = row["basename"].replace("/", "_") + f"_{row['page']}"
        image.save(folder / f"{name}.jpg", quality=85)
        tools = {}
        for tool, words in {"google": google, "ours": ours}.items():
            placed = list(letters(words))
            tools[tool] = {
                "hits": [plain(t) in at_spot(placed, b) for t, b in truth],
                "edges": edges(words, truth),
                "boxes": words,
            }
        out.append(
            {
                "page": name,
                "license": row["license"],
                "citation": row["article_citation"],
                "labels": truth,
                "tools": tools,
                "unplaced": len(made.unplaced),
            }
        )
        (folder / "positions.json").write_text(json.dumps(out))
        print(
            len(out), name, len(truth), {t: round(sum(v["hits"]) / len(truth), 3) for t, v in tools.items()}, flush=True
        )
    total = sum(len(r["labels"]) for r in out)
    print(f"{len(out)} pages, {total} words | left out: {dict(left_out)}")
    for tool in ("google", "ours"):
        rows = [r["tools"][tool] for r in out]
        print(
            f"{tool}: right word at its spot {sum(sum(r['hits']) for r in rows) / total:.2%} | "
            f"ends off by {median(e for r in rows for e in r['edges']):.3f} of the text height (median)"
        )


if __name__ == "__main__":
    main()
