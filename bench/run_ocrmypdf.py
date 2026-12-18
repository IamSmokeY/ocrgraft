"""Run OCRmyPDF on the benchmark pages and keep its words with their boxes: uv run python bench/run_ocrmypdf.py OUT.json

Needs the ocrmypdf program. It is told that a page is 11 inches tall and to work at 300 dpi or more,
which helps it with small photos.
"""

import html
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import DATA, picture

WORD = re.compile(r"<span class=['\"]ocrx_word['\"][^>]*?bbox (\d+) (\d+) (\d+) (\d+)[^>]*>(.*?)</span>", re.S)
SIZE = re.compile(r"<div class=['\"]ocr_page['\"][^>]*?bbox 0 0 (\d+) (\d+)")


def words_of(path: Path) -> list[tuple[str, list[float]]]:
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder, "page.png")
        image = picture(path)
        image.save(source)
        dpi = max(round(max(image.size) / 11), 40)
        options = [
            "--image-dpi",
            str(dpi),
            "--oversample",
            "300",
            "--output-type",
            "pdf",
            "--jobs",
            "1",
            "--keep-temporary-files",
        ]
        done = subprocess.run(
            ["ocrmypdf", *options, source, Path(folder, "page.pdf")],
            capture_output=True,
            text=True,
            env={**os.environ, "TMPDIR": folder, "OMP_THREAD_LIMIT": "1"},
        )
        found = list(Path(folder).glob("ocrmypdf.io.*/000001_ocr_hocr.hocr"))
        if done.returncode or not found:
            print(f"{path.stem}: {done.stderr[-300:]}", file=sys.stderr)
            return []
        page = found[0].read_text(encoding="utf-8")
    width, height = map(int, SIZE.search(page).groups())
    across, down = image.width / width, image.height / height
    words = []
    for match in WORD.finditer(page):
        x0, y0, x1, y1 = map(float, match.groups()[:4])
        words.append(
            (html.unescape(re.sub(r"<[^>]+>", "", match[5])).strip(), [x0 * across, y0 * down, x1 * across, y1 * down])
        )
    return [word for word in words if word[0]]


def main() -> None:
    paths = sorted(DATA.glob("*/*.jpg"))
    with ThreadPoolExecutor() as pool:
        results = {
            f"{path.parent.name}/{path.stem}": {"words": words}
            for path, words in zip(paths, pool.map(words_of, paths), strict=False)
        }
    Path(sys.argv[1]).write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    print(len(results), "pages")


if __name__ == "__main__":
    main()
