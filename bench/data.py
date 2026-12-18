"""Download the benchmark pages into bench/data: uv run python bench/data.py [handwriting receipts tables]

Every page becomes NAME.jpg and NAME.json, which holds the page's text in reading order and each labelled word with
its box: {"text": "...", "words": [["word", [x0, y0, x1, y1]], ...]}
"""

import html
import io
import json
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

import httpx
from PIL import Image, ImageOps

HERE = Path(__file__).parent
DATA = HERE / "data"
PAGES = json.loads((HERE / "pages.json").read_text())

GNHK = "https://huggingface.co/datasets/staghado/GNHK-Dataset/resolve/main/GNHK-dataset.zip"
CORD = "https://datasets-server.huggingface.co/rows?dataset=naver-clova-ix/cord-v2&config=default&split=test&offset=40&length=40"
TABRECSET = "https://ndownloader.figshare.com/files/40332520"
TABRECSET_LINES = "https://ndownloader.figshare.com/files/39445096"

Labelled = tuple[str, tuple[float, float, float, float]]


class Remote(io.RawIOBase):
    """A web file read in pieces, so that a few pages can be taken out of a large archive."""

    def __init__(self, client: httpx.Client, url: str) -> None:
        self.client, self.url, self.at = client, url, 0
        with client.stream("GET", url, headers={"Range": "bytes=0-0"}) as reply:
            self.size = int(reply.headers["content-range"].split("/")[1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer) -> int:
        end = min(self.at + len(buffer), self.size)
        if end <= self.at:
            return 0
        reply = self.client.get(self.url, headers={"Range": f"bytes={self.at}-{end - 1}"}).raise_for_status()
        buffer[: len(reply.content)] = reply.content
        self.at += len(reply.content)
        return len(reply.content)


def remote_zip(client: httpx.Client, url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(Remote(client, url), 1 << 20))


def bounds(points) -> tuple[float, float, float, float]:
    xs, ys = zip(*points, strict=False)
    return min(xs), min(ys), max(xs), max(ys)


def save(name: str, page: str, image: bytes, text: str, words: list[Labelled]) -> None:
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{page}.json").write_text(
        json.dumps({"text": text, "words": words}, ensure_ascii=False), encoding="utf-8"
    )
    (folder / f"{page}.jpg").write_bytes(image)


def picture(path: Path) -> Image.Image:
    """A page as it is meant to be seen: phones store turned photos with a note to turn them back."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def handwriting(client: httpx.Client) -> None:
    """GNHK: photographed handwriting (CC BY 4.0)."""
    kept = DATA / "gnhk_test.zip"
    if not kept.exists():
        part = kept.with_suffix(".part")
        with remote_zip(client, GNHK).open("test_data.zip") as source, part.open("wb") as out:
            shutil.copyfileobj(source, out, 1 << 22)
        part.rename(kept)
    archive = zipfile.ZipFile(kept)
    files = {Path(n).name: n for n in archive.namelist() if "__MACOSX" not in n}
    for page in PAGES["handwriting"]:
        lines = defaultdict(list)
        for item in json.loads(archive.read(files[f"{page}.json"])):
            # %math%, %SC% and similar mark writing without a plain transcription.
            if item["text"].strip() and not re.fullmatch(r"%.*%", item["text"]):
                ring = item["polygon"]
                lines[item["line_idx"]].append(
                    (item["text"], bounds([(ring[f"x{i}"], ring[f"y{i}"]) for i in range(4)]))
                )
        rows = [row for _, words in sorted(lines.items()) for row in written_lines(words)]
        text = "\n".join(" ".join(t for t, _ in row) for row in rows)
        save("handwriting", page, archive.read(files[f"{page}.jpg"]), text, [w for row in rows for w in row])


def written_lines(words: list[Labelled]) -> list[list[Labelled]]:
    """The written lines within one labelled line, since some labels join two of them."""
    rows: list[list[Labelled]] = []
    for word in sorted(words, key=lambda w: w[1][0]):
        x0, y0, x1, y1 = word[1]
        free = []
        for row in rows:
            a0, b0, a1, b1 = row[-1][1]
            drop = abs((b0 + b1) / 2 - (y0 + y1) / 2)
            stacked = min(a1, x1) - x0 > 0.5 * min(a1 - a0, x1 - x0) and drop > 0.5 * min(b1 - b0, y1 - y0)
            if not stacked:
                free.append((drop, row))
        if free:
            min(free, key=lambda f: f[0])[1].append(word)
        else:
            rows.append([word])
    return sorted(rows, key=lambda row: median(b[1] for _, b in row))


def receipts(client: httpx.Client) -> None:
    """CORD: photographed receipts (CC BY 4.0). Only the item and total lines are labelled."""
    for item in client.get(CORD).raise_for_status().json()["rows"]:
        rows = defaultdict(list)
        for group in json.loads(item["row"]["ground_truth"])["valid_line"]:
            for word in group["words"]:
                quad = word["quad"]
                rows[word["row_id"]].append(
                    (word["text"], bounds([(quad[f"x{i}"], quad[f"y{i}"]) for i in range(1, 5)]))
                )
        ordered = sorted(rows.values(), key=lambda row: median(b[1] for _, b in row))
        words = [word for row in ordered for word in sorted(row, key=lambda w: w[1][0])]
        image = client.get(item["row"]["image"]["src"]).raise_for_status().content
        save("receipts", f"cord_{item['row_idx']:03d}", image, "\n\n".join(t for t, _ in words), words)


def tables(client: httpx.Client) -> None:
    """TabRecSet: photographed tables (CC BY-SA 4.0). People typed the cells; a machine boxed their printed lines."""
    pages, boxes = remote_zip(client, TABRECSET), remote_zip(client, TABRECSET_LINES)
    top = "TabRecSet (CurveTabSet)/"
    for page in PAGES["tables"]:
        cells = json.loads(pages.read(f"{top}TSR_TCR_annotation/english/{page}.json"))["shapes"]
        lines = [
            (cell_label(s)[4], bounds(s["points"])) for s in json.loads(boxes.read(f"english/{page}.json"))["shapes"]
        ]
        text, words = labelled_tables(cells, lines)
        save("tables", page, pages.read(f"{top}image/english_all-line/{page}.jpg"), text, words)


def cell_label(shape: dict) -> tuple[int, int, int, int, str]:
    """Row, column, rowspan, colspan and text, stored as "1-2-1-1-text"."""
    row, column, down, across, text = re.match(r"(\d+)-(\d+)-(\d+)-(\d+)-?(.*)", shape["label"], re.S).groups()
    return int(row), int(column), int(down), int(across), re.sub(r"</?su[bp]>", "", text).strip()


def labelled_tables(cells: list[dict], lines: list[Labelled]) -> tuple[str, list[Labelled]]:
    """The page's tables as HTML, and the text of each printed line in a cell with its box."""
    groups = defaultdict(list)
    for shape in cells:
        groups[shape["group_id"]].append(shape)
    parts, words = [], []
    for shapes in sorted(groups.values(), key=lambda g: min(y for s in g for _, y in s["points"])):
        rows = defaultdict(list)
        for shape in shapes:
            rows[cell_label(shape)[0]].append(shape)
        parts.append("<table>")
        for row in range(1, max(rows) + 1):
            parts.append("<tr>")
            for shape in sorted(rows[row], key=lambda s: cell_label(s)[1]):
                _, _, down, across, text = cell_label(shape)
                held = [
                    line
                    for line in lines
                    if inside(((line[1][0] + line[1][2]) / 2, (line[1][1] + line[1][3]) / 2), shape["points"])
                ]
                # "##" marks letters the annotator could not read.
                shared = [line for line in share_text(text, reading_order(held)) if "##" not in line[0]]
                span = "".join(f' {name}="{n}"' for name, n in (("rowspan", down), ("colspan", across)) if n > 1)
                parts.append(f"<td{span}>{html.escape(' '.join(t for t, _ in shared), quote=False)}</td>")
                words += shared
            parts.append("</tr>")
        parts.append("</table>")
    return "\n".join(parts), words


def inside(point: tuple[float, float], ring: list[list[float]]) -> bool:
    x, y = point
    hit = False
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1], strict=False):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            hit = not hit
    return hit


def reading_order(lines: list[Labelled]) -> list[Labelled]:
    rows: list[tuple[float, list[Labelled]]] = []
    for line in sorted(lines, key=lambda v: v[1][1] + v[1][3]):
        _, y0, _, y1 = line[1]
        if rows and abs((y0 + y1) / 2 - rows[-1][0]) < (y1 - y0) * 0.5:
            rows[-1][1].append(line)
        else:
            rows.append(((y0 + y1) / 2, [line]))
    return [line for _, row in rows for line in sorted(row, key=lambda v: v[1][0])]


def share_text(text: str, lines: list[Labelled]) -> list[Labelled]:
    """Divide the typed words of a cell among its printed lines.

    Nothing if the machine's reading differs too much to tell.
    """

    def letters(word: str) -> list[str]:
        return [c.casefold() for c in word if c.isalnum()]

    typed = [(c, n) for n, word in enumerate(text.split()) for c in letters(word)]
    seen = [(c, n) for n, (read, _) in enumerate(lines) for c in letters(read)]
    match = SequenceMatcher(None, [c for c, _ in typed], [c for c, _ in seen], autojunk=False)
    if not typed or not seen or match.ratio() < 0.8:
        return []
    votes = defaultdict(lambda: [0] * len(lines))
    for a, b, size in match.get_matching_blocks():
        for k in range(size):
            votes[typed[a + k][1]][seen[b + k][1]] += 1
    shares: list[list[str]] = [[] for _ in lines]
    at = 0
    for n, word in enumerate(text.split()):
        if n in votes:
            at = max(at, votes[n].index(max(votes[n])))
        shares[at].append(word)
    return [(" ".join(words), box) for words, (_, box) in zip(shares, lines, strict=False) if words]


SETS = {"handwriting": handwriting, "receipts": receipts, "tables": tables}


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as web:
        for chosen in sys.argv[1:] or SETS:
            SETS[chosen](web)
            print(chosen, len(list((DATA / chosen).glob("*.json"))), "pages")
