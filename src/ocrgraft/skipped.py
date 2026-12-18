"""Writing the OCR model skipped: the box finder saw it and read it roughly, but none of the model's text is on it."""

from PIL.Image import Image

from .align import align
from .markup import Token
from .models import Box, Line, Word

SURE = 0.9  # the box finder's confidence in a line
COVERED = 0.2  # share of a word that placed words may cover
LETTERS = 2  # shorter finds are too often specks


def _share(box: Box, others: list[Box]) -> float:
    """The largest part of `box` that one of the others covers, or the part of that other one that lies in `box`."""
    best = 0.0
    for o in others:
        shared = max(min(box.x1, o.x1) - max(box.x0, o.x0), 0) * max(min(box.y1, o.y1) - max(box.y0, o.y0), 0)
        if shared:
            smaller = min((b.x1 - b.x0) * (b.y1 - b.y0) for b in (box, o))
            best = max(best, shared / max(smaller, 1e-6))
    return best


def skipped_lines(lines: list[Line], placed: list[Word], sure: float = SURE, letters: int = LETTERS) -> list[Line]:
    """The stretches of surely read lines where nothing was placed."""
    taken, out = [word.box for word in placed], []
    for line in lines:
        if line.score < sure:
            continue
        runs: list[list[Word]] = [[]]
        for word in line.words:
            if word.text.strip() and _share(word.box, taken) < COVERED:
                runs[-1].append(word)
            elif runs[-1]:
                runs.append([])
        for run in runs:
            if sum(c.isalnum() for word in run for c in word.text) >= letters:
                whole = len(run) == len(line.words)
                out.append(
                    line.model_copy(
                        update={"words": run, "box": line.box if whole else Box.around([w.box for w in run])}
                    )
                )
    return out


def fill_skipped(lines: list[Line], placed: list[Word], image: Image) -> list[Word]:
    """Words for the skipped writing, boxed like all others and marked `filled`."""
    missed = skipped_lines(lines, placed)
    if not missed:
        return []
    words, _ = align([[Token(text=word.text) for word in line.words] for line in missed], missed, image)
    for word in words:
        word.filled = True
    return words
