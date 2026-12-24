"""Exact localized word recall on all 172 GNHK test pages, with the scorer Pulse published for its OCR benchmarks.

Usage: uv run --with scipy python bench/localized.py [bench/gnhk/glm-ocr.json ...]

A labelled word counts when a placed word has exactly the same text, capitals and punctuation included, and overlaps
its outline: IoU of at least 0.30, or 0.20 with 70% of the smaller one covered. Each placed word can match one label.

The scorer is not copied here. It is downloaded once from Pulse's repository, at a fixed commit.
"""

import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path

import httpx
from data import DATA, picture
from score import Remembering

from ocrgraft import graft_image

HERE = Path(__file__).parent
COMMIT = "3ac352a1d54fb1a0b4ff6dbf80114ac009997015"
SCORER = f"https://raw.githubusercontent.com/Pulse-Software-Corp/caspian-ocr-mini/{COMMIT}/benchmarks/metrics.py"


def scorer():
    kept = DATA / f"pulse_metrics_{COMMIT[:7]}.py"
    if not kept.exists():
        kept.write_bytes(httpx.get(SCORER, follow_redirects=True, timeout=60).raise_for_status().content)
    spec = importlib.util.spec_from_file_location("pulse_metrics", kept)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def labels(items: list[dict]) -> tuple[list[dict], list[list[list[float]]]]:
    """The labelled words, and the outlines of writing without a plain transcription (%math%, %SC% and similar)."""
    words, unread = [], []
    for item in items:
        text, ring = item["text"].strip(), item["polygon"]
        quad = [[ring[f"x{i}"], ring[f"y{i}"]] for i in range(4)]
        if re.fullmatch(r"%.*%", text):
            unread.append(quad)
        elif text:
            words.append({"text": text, "quad": quad})
    return words, unread


def main() -> None:
    names = sys.argv[1:] or sorted(str(path) for path in (HERE / "gnhk").glob("*.json"))
    results = {Path(name).stem: json.loads(Path(name).read_text(encoding="utf-8")) for name in names}
    archive = zipfile.ZipFile(DATA / "gnhk_test.zip")
    files = {Path(n).name: n for n in archive.namelist() if "__MACOSX" not in n}
    metrics, locator = scorer(), Remembering()
    totals = {tool: [0] * 7 for tool in results}
    pages = sorted(name[:-4] for name in files if name.endswith(".jpg"))
    for page in pages:
        image = picture(archive.open(files[f"{page}.jpg"]))
        words, unread = labels(json.loads(archive.read(files[f"{page}.json"])))
        for tool, read in results.items():
            placed = graft_image(image, read[page]["text"] or "", locator, fill=True)
            boxes = [(w.text, w.box) for w in placed.words if w.box.x1 > w.box.x0 and w.box.y1 > w.box.y0]
            found = [
                {"text": text, "quad": [[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]]} for text, b in boxes
            ]
            totals[tool] = [a + b for a, b in zip(totals[tool], metrics.word_counts(words, found, unread), strict=True)]
    for tool, (labelled, _, exact, _, exact50, exact75, _) in totals.items():
        print(
            f"{tool:14} {exact / labelled:7.2%} of {labelled} words on {len(pages)} pages   "
            f"at IoU 0.50 {exact50 / labelled:.2%}   at IoU 0.75 {exact75 / labelled:.2%}"
        )


if __name__ == "__main__":
    main()
