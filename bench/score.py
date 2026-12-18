"""Select the spot of a labelled word: do you get that word? uv run python bench/score.py [RESULTS.json ...]

RESULTS.json holds {"set/page": {"text": ...}} for an OCR model, whose words ocrgraft then places, or
{"set/page": {"words": [[text, box], ...]}} for a tool with boxes of its own. Without a file the labels' own text is
placed, which needs no model and measures the placing alone.

Letters and digits must match exactly; spaces, capitals and punctuation are ignored, and so is how a tool splits its
words. A neighbour's letters at the edges are allowed, since a letter's place inside a word box is an estimate.
"""

import copy
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data import DATA, picture

from ocrgraft import graft_image
from ocrgraft.locators import RapidLocator

Box = tuple[float, float, float, float]


def plain(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def letters(words: Iterable[tuple[str, Box]]) -> Iterator[tuple[str, float, float, float]]:
    """Every letter with the middle of its estimated place and its width."""
    for text, (x0, y0, x1, y1) in words:
        vertical = y1 - y0 > 2 * (x1 - x0) and len(text) > 2
        for n, letter in enumerate(text):
            part = (n + 0.5) / len(text)
            if not letter.isalnum():
                continue
            if vertical:
                yield letter.lower(), (x0 + x1) / 2, y0 + part * (y1 - y0), 0.0
            else:
                yield letter.lower(), x0 + part * (x1 - x0), (y0 + y1) / 2, (x1 - x0) / len(text)


def at_spot(placed: list[tuple[str, float, float, float]], box: Box) -> str:
    x0, y0, x1, y1 = box
    return "".join(c for c, x, y, wide in placed if x0 - 0.6 * wide <= x <= x1 + 0.6 * wide and y0 <= y <= y1)


def hits(words: Iterable[tuple[str, Box]], truth: list[tuple[str, Box]]) -> int:
    placed = list(letters(words))
    return sum(plain(text) in at_spot(placed, box) for text, box in truth)


class Remembering:
    """The built-in box finder, looking at each page once however many texts are placed on it."""

    def __init__(self) -> None:
        self.finder, self.known = RapidLocator(threads=1), {}

    def __call__(self, image):
        return self._once("all", image, self.finder, image)

    def look(self, image):
        return self._once("look", image, self.finder.look, image)

    def turn(self, image, lines):
        return self.finder.turn(image, lines)

    def finish(self, image, seen):
        return self._once("finish", image, self.finder.finish, image, seen)

    def _once(self, step, image, find, *given):
        key = step, image.size, hash(image.tobytes())
        if key not in self.known:
            self.known[key] = find(*given)
        return copy.deepcopy(self.known[key])


def score(page: str, results: dict[str, dict]) -> tuple[str, int, dict[str, int]]:
    """The page's set, its number of labelled words, and how many each tool got right."""
    path = DATA / f"{page}.json"
    image = picture(path.with_suffix(".jpg"))
    labels = json.loads(path.read_text(encoding="utf-8"))
    truth = [(text, box) for text, box in labels["words"] if plain(text)]
    locator, right = Remembering(), {}
    for tool, result in (results or {"labels": {"text": labels["text"]}}).items():
        words = result.get("words")
        if words is None:
            placed = graft_image(image, result["text"] or "", locator, fill=bool(results))
            words = [(w.text, (w.box.x0, w.box.y0, w.box.x1, w.box.y1)) for w in placed.words]
        right[tool] = hits(words, truth)
    return page.split("/")[0], len(truth), right


def main() -> None:
    results = {Path(name).stem: json.loads(Path(name).read_text(encoding="utf-8")) for name in sys.argv[1:]}
    total, right, pages = defaultdict(int), defaultdict(int), defaultdict(int)
    wanted = sorted(f"{path.parent.name}/{path.stem}" for path in DATA.glob("*/*.json"))
    jobs = [(page, {tool: read[page] for tool, read in results.items() if page in read}) for page in wanted]
    jobs = [job for job in jobs if job[1] or not results]
    with ProcessPoolExecutor() as pool:
        for name, count, found in pool.map(score, *zip(*jobs, strict=False)):
            for tool, n in found.items():
                pages[name, tool] += 1
                total[name, tool] += count
                right[name, tool] += n
    for name, tool in sorted(total):
        print(
            f"{name:12} {tool:16} {right[name, tool] / total[name, tool]:6.1%} "
            f"of {total[name, tool]} words on {pages[name, tool]} pages"
        )


if __name__ == "__main__":
    main()
