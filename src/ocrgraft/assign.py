"""Decide which text every detected line gets by looking at the page as a whole.

The line-by-line matcher in align.py never takes back a match. Here its answer is only the starting point. Every
answer gets one score, counted in letters:

  + for each piece of a line: how well its letters and its width fit the text it is given
  - for each step from one piece to the next in the text: how far that step departs from reading onward

Doubtful lines are then taken out and placed again. A line may take text from others, which are placed again in turn,
and it may be cut into pieces that get separate stretches of text. A change is kept only if the page scores better.
"""

import itertools
import math
from bisect import bisect_left, bisect_right
from collections import deque
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from .models import Box, Line

if TYPE_CHECKING:
    from .align import _Text

Span = tuple[int, int]
Piece = tuple[int, int, int, int, int]
"""Line, first word, word after the last, first letter of the text, letter after the last."""


class Weights(BaseModel):
    letters: float = 0.6
    width: float = 0.4
    least: float = 0.6  # a piece that fits worse than this counts against the page
    order: float = 1.0  # steps within a block
    blocks: float = 0.5  # steps between blocks: fields and cells may be listed in another order than they are printed
    # letters, for a word put where something else was clearly read; double if that is another word of the text
    taken: float = 0.6
    crossing: float = 0.5  # letters, for each block border inside one piece
    broken: float = 0.3  # letters, for each line break of the text inside one piece
    cut: float = 0.5  # letters, for cutting a line in two
    word: float = 0.6  # letters, for each word that was read where it is placed
    margin: float = 1.0  # letters a change must gain if it leaves out text that was placed
    sure: float = 0.02  # the same if all text stays placed


ALIKE = 0.7  # reading against text, for a match to be considered
BLANK = 0.6  # likeness assumed for ink that was never read
SHORT = 3  # letters: readings this short are compared by shape too
SHAPES = {
    ord(ch): shape
    for shape, group in {
        "1": "li|!][/\\j",
        "0": "oqd",
        "5": "$s",
        "2": "z",
        "8": "b&",
        "9": "g",
        "-": "~_—–・·•",
    }.items()
    for ch in group
}
"""Letters and signs that short readings mix up."""
FILL = 0.4  # likeness that will do for text missing right where a line is
RUN = 6  # words in a stretch of text looked up for a piece
COPIES = 24  # places considered for one piece
POOR = 0.8  # likeness below which a line's match is questioned
DETOUR = 0.5  # letters a match may lead away from its surroundings before it is questioned
PIECES = 12  # words: longer lines are not cut up
EFFORT = 12_000  # places weighed on one page: keeps a page of 1000 words under about 0.3 s
SWAPS = 10_000  # changes of place weighed between copies of a word
LOOKUPS = 4_000_000  # comparisons of a reading with a stretch of text


class _Score:
    def __init__(
        self, strings: list[str], lines: list[Line], text: "_Text", pitch: float, size: float, weights: Weights
    ) -> None:
        self.strings, self.lines, self.text, self.pitch, self.size, self.weights = (
            strings,
            lines,
            text,
            pitch,
            max(size, 1.0),
            weights,
        )
        self.gains: dict[Piece, float] = {}
        self.on_others: dict[Piece, int] = {}
        self.steps: dict[tuple[Piece, Piece], float] = {}
        self.boxes: dict[tuple[int, int, int], tuple[float, float, float, float]] = {}
        self.parts: dict[int, list[str]] = {}
        self.breaks = sorted(text.breaks)
        self.vocabulary = {text.chars[lo:hi] for lo, hi in zip(text.starts, text.starts[1:], strict=False)}

    def words(self, i: int) -> list[str]:
        """The reading of a line, word by word, folded like the text."""
        if i not in self.parts:
            at, parts = 0, []
            for word in self.lines[i].words:
                count = len("".join(word.text.split()))
                parts.append(self.strings[i][at : at + count])
                at += count
            self.parts[i] = parts
        return self.parts[i]

    def whole(self, i: int, span: Span) -> Piece:
        return (i, 0, len(self.lines[i].words), *span)

    def box(self, piece: tuple[int, ...]) -> tuple[float, float, float, float]:
        key = (piece[0], piece[1], piece[2])
        if key not in self.boxes:
            i, a, b = key
            line = self.lines[i]
            box = line.box if b - a == len(line.words) else Box.around([word.box for word in line.words[a:b]])
            self.boxes[key] = (box.x0, box.y0, box.x1, box.y1)
        return self.boxes[key]

    def gain(self, piece: Piece) -> float:
        if piece not in self.gains:
            i, a, b, lo, hi = piece
            w, text = self.weights, self.text
            read, run = "".join(self.words(i)[a:b]), text.chars[lo:hi]
            x0, y0, x1, y1 = self.box(piece)
            room = (x1 - x0) / max(y1 - y0, 1.0) / self.pitch
            misfit = abs(math.log((len(run) + 1) / (room + 1)))
            alike = self.alike(read, run) if read else BLANK
            known, taken = self._read_words(read, run, piece) if read else (0.5, 0)
            crossed = text.block[text.owner[hi - 1]] - text.block[text.owner[lo]]
            self.gains[piece] = (
                len(run) * (w.letters * alike + w.width * math.exp(-misfit) - w.least)
                + w.word * known
                - w.crossing * crossed
            )
            self.on_others[piece] = taken
            self.gains[piece] -= w.broken * (bisect_left(self.breaks, hi) - bisect_right(self.breaks, lo))
            self.gains[piece] -= w.cut / 2 * ((a > 0) + (b < len(self.lines[i].words)))
        return self.gains[piece]

    @staticmethod
    def alike(read: str, run: str) -> float:
        alike = Levenshtein.normalized_similarity(read, run)
        if alike < 1 and len(read) == len(run) <= SHORT:
            alike = max(alike, 0.8 * Levenshtein.normalized_similarity(read.translate(SHAPES), run.translate(SHAPES)))
        return alike

    def _read_words(self, read: str, run: str, piece: Piece) -> tuple[int, int]:
        """How many words of the text were, for the better half, read, and how many lie on something else read."""
        i, a, b, lo, _ = piece
        text = self.text
        seen: dict[int, int] = {}
        under: dict[int, list[int]] = {}
        for op in Levenshtein.opcodes(read, run):
            width, count = op.src_end - op.src_start, op.dest_end - op.dest_start
            for k in range(count):
                w = text.owner[lo + op.dest_start + k]
                if op.tag == "equal":
                    seen[w] = seen.get(w, 0) + 1
                if width:
                    under.setdefault(w, []).append(op.src_start + k * width // count)
        taken = 0
        if self.weights.taken:
            owner: list[str] = []
            for part in self.words(i)[a:b]:
                owner += [part] * len(part)
            for w, spots in under.items():
                word, found = text.chars[text.starts[w] : text.starts[w + 1]], read[min(spots) : max(spots) + 1]
                if (
                    seen.get(w)
                    or len(found) < 2
                    or Levenshtein.normalized_similarity(word.translate(SHAPES), found.translate(SHAPES)) > 0.2
                ):
                    continue
                whole = owner[min(spots)]
                taken += 2 if len(whole) > 1 and whole in self.vocabulary and whole not in run else 1
        return sum(2 * count >= len(text.shown[w]) for w, count in seen.items()), taken

    def step(self, p: Piece, q: Piece) -> float:
        """How unlike reading onward it is to go from one piece to the next."""
        if (p, q) not in self.steps:
            self.steps[p, q] = self._step(p, q)
        return self.steps[p, q]

    def _step(self, p: Piece, q: Piece) -> float:
        if self.lines[p[0]].angle or self.lines[q[0]].angle:
            return 0.0
        # In writing that slopes, only the parts nearest to each other tell which row they are in.
        first = self.box((q[0], q[1], q[1] + 1))
        near = min(range(p[1], p[2]), key=lambda k: abs(sum(self.box((p[0], k, k + 1))[::2]) - sum(first[::2])))
        (_, ay0, _, ay1), (bx0, by0, _, by1), ax1 = self.box((p[0], near, near + 1)), first, self.box(p)[2]
        text, size = self.text, self.size
        if min(ay1, by1) - max(ay0, by0) > 0.5 * min(ay1 - ay0, by1 - by0):
            gap = (bx0 - ax1) / size
            cost = min(gap / 40, 0.5) if gap > -0.5 else 1 + min(-gap / 20, 1)
        else:
            down = ((by0 + by1) - (ay0 + ay1)) / 2 / size
            if down > 0:
                # Text left out in between accounts for some of the distance.
                missing = (q[3] - p[4]) / 20
                cost = min(0.3 * math.log2(max(down / 2 - missing, 1)), 1.5)
            else:
                cost = (1.0 if bx0 > ax1 else 1.5) + min(-down / 20, 1)  # a new column, or going back
        same = text.block[text.owner[p[4] - 1]] == text.block[text.owner[q[3]]]
        return cost * (self.weights.order if same else self.weights.blocks)

    def total(self, pieces: list[Piece]) -> float:
        return sum(map(self.gain, pieces)) - sum(self.step(p, q) for p, q in itertools.pairwise(pieces))

    def charge(self, pieces: list[Piece]) -> float:
        """For words on top of other writing. Readings are often wrong, so this only picks between places for a word."""
        for p in pieces:
            self.gain(p)
        return self.weights.taken * sum(self.on_others[p] for p in pieces)

    def detour(self, before: Piece | None, piece: Piece, after: Piece | None) -> float:
        """What a piece adds to the way from the one before it to the one after it."""
        cost = (self.step(before, piece) if before else 0.0) + (self.step(piece, after) if after else 0.0)
        return cost - (self.step(before, after) if before and after else 0.0)


def _merge(pieces: list[Piece]) -> list[Piece]:
    """Put pieces of a line back together that follow each other both in the line and in the text."""
    out: list[Piece] = []
    for p in pieces:
        if out and out[-1][2] == p[1] and out[-1][4] == p[3]:
            p = (p[0], out[-1][1], p[2], out[-1][3], p[4])
            out.pop()
        out.append(p)
    return out


def _start(piece: Piece) -> int:
    return piece[3]


def _look_up(score: _Score, asked: list[int]) -> dict[int, list[Piece]]:
    """For each line, the places in the text that read like it or like a part of it."""
    text = score.text
    count = len(text.shown)
    runs: dict[str, list[Span]] = {}
    for u in range(count):
        for v in range(u + 1, min(u + RUN, count) + 1):
            runs.setdefault(text.chars[text.starts[u] : text.starts[v]], []).append((text.starts[u], text.starts[v]))
    spots = list(runs)
    sizes = np.array([len(run) for run in spots])
    order = np.argsort(sizes, kind="stable")
    spots, sizes = [spots[k] for k in order], sizes[order]

    wanted: dict[str, list[tuple[int, int, int]]] = {}
    for i in asked:
        parts = score.words(i)
        m = len(parts)
        wanted.setdefault("".join(parts), []).append((i, 0, m))
        if 1 < m <= PIECES:
            for a in range(m):
                for b in range(a + 1, min(a + RUN, m) + 1):
                    if b - a < m:
                        wanted.setdefault("".join(parts[a:b]), []).append((i, a, b))
    found: dict[int, list[Piece]] = {i: [] for i in asked}
    left = LOOKUPS
    for read, users in sorted(
        wanted.items(), key=lambda item: -max(b - a == len(score.lines[i].words) for i, a, b in item[1])
    ):
        if not read:
            continue
        first, last = np.searchsorted(sizes, [ALIKE * len(read), len(read) / ALIKE + 1e-9])
        near = spots[first:last]
        left -= len(near)
        if left < 0:
            break
        places = []
        if near:
            alike = cdist([read], near, scorer=Levenshtein.normalized_similarity, score_cutoff=ALIKE, dtype=np.float32)[
                0
            ]
            for k in np.argsort(-alike, kind="stable"):
                if alike[k] < ALIKE or len(places) >= COPIES:
                    break
                places += runs[near[k]]
        for i, a, b in users:
            found[i] += [(i, a, b, lo, hi) for lo, hi in places[: 2 * COPIES]]
            if a == 0 and b == len(score.lines[i].words) and len(read) > 12:
                found[i] += _long_runs(score, i, read)
    return found


def _long_runs(score: _Score, i: int, read: str) -> list[Piece]:
    """Stretches of more words than are looked up in general, for a whole line."""
    text, spans = score.text, []
    ends = np.array(text.starts[1:])
    stops = np.searchsorted(ends, np.asarray(text.starts[:-1]) + len(read))
    for u in np.flatnonzero(stops >= np.arange(len(stops)) + RUN):
        v = int(stops[u])
        spans += [(text.starts[u], int(ends[k])) for k in (v - 1, v) if u + RUN <= k < len(ends)]
    if not spans:
        return []
    alike = cdist(
        [read],
        [text.chars[lo:hi] for lo, hi in spans],
        scorer=Levenshtein.normalized_similarity,
        score_cutoff=ALIKE,
        dtype=np.float32,
    )[0]
    return [
        (i, 0, len(score.lines[i].words), *spans[k]) for k in np.argsort(-alike, kind="stable")[:4] if alike[k] >= ALIKE
    ]


class _Page:
    """An answer being worked on: pieces in text order."""

    def __init__(self, score: _Score, pieces: list[Piece], places: dict[int, list[Piece]]) -> None:
        self.score, self.pieces, self.places = score, sorted(pieces, key=_start), places
        self.effort = 0
        self.edges = {at: w for w, at in enumerate(score.text.starts)}

    def _clashes(self, pieces: list[Piece], lo: int, hi: int) -> list[Piece]:
        k = bisect_left(pieces, lo, key=_start)
        k -= k > 0 and pieces[k - 1][4] > lo
        out = []
        while k < len(pieces) and pieces[k][3] < hi:
            out.append(pieces[k])
            k += 1
        return out

    def _place(
        self, i: int, pieces: list[Piece], more: list[Piece], locked: list[Span] | None, only: bool = False
    ) -> tuple[list[Piece], list[Piece]]:
        """The best pieces for line i next to the given ones, and which of those must go. `locked` is text not to be
        taken, `only` limits the choice to `more`.
        """
        score = self.score
        count = len(score.lines[i].words)
        best: list[tuple[float, list[Piece], list[Piece]]] = [(0.0, [], []) for _ in range(count + 1)]
        by_end: dict[int, list[tuple[float, Piece, list[Piece]]]] = {}
        for place in dict.fromkeys(more if only else self.places.get(i, []) + more):
            self.effort += 1
            _, _a, b, lo, hi = place
            gone = self._clashes(pieces, lo, hi)
            if gone and (locked is None or any(lo < end and start < hi for start, end in locked)):
                continue
            k = bisect_left(pieces, lo, key=_start)
            before = next((p for p in reversed(pieces[max(k - 4, 0) : k]) if p not in gone), None)
            after = next((p for p in pieces[k : k + len(gone) + 1] if p not in gone), None)
            # What is taken from others is not all lost: they may find another place.
            value = (
                score.gain(place) - score.detour(before, place, after) - 0.5 * sum(max(score.gain(p), 0) for p in gone)
            )
            if value > 0:
                value = max(value - score.charge([place]), 0.01)
                by_end.setdefault(b, []).append((value, place, gone))
        for b in range(1, count + 1):
            best[b] = best[b - 1]
            for value, place, gone in by_end.get(b, []):
                base, taken, out = best[place[1]]
                if any(place[3] < p[4] and p[3] < place[4] for p in taken):
                    base, taken, out = 0.0, [], []
                total = base + value
                if total > best[b][0]:
                    best[b] = (total, [*taken, place], out + [p for p in gone if p not in out])
        return _merge(best[count][1]), best[count][2]

    def _holes(self, pieces: list[Piece], freed: list[Span] | None = None) -> list[tuple[Piece, Piece]]:
        """Neighbours with a few words left out between them, or only those where text was set free."""
        self.effort += len(pieces) // 20
        out = []
        for p, q in itertools.pairwise(pieces):
            near = (
                p[4] < q[3] and p[4] in self.edges and q[3] in self.edges and self.edges[q[3]] - self.edges[p[4]] <= RUN
            )
            if near and (freed is None or any(p[4] < hi and lo < q[3] for lo, hi in freed)):
                out.append((p, q))
        return out

    def _missing_here(self, i: int, holes: list[tuple[Piece, Piece]]) -> list[Piece]:
        """Text left out between two pieces that line i lies between, however badly the line was read."""
        score, text = self.score, self.score.text
        read = "".join(score.words(i))
        out = []
        for p, q in holes:
            first, last = self.edges[p[4]], self.edges[q[3]]
            self.effort += 1
            if score.detour(p, score.whole(i, (p[4], q[3])), q) > DETOUR / 2:
                continue
            for u in range(first, last):
                for v in range(u + 1, last + 1):
                    lo, hi = text.starts[u], text.starts[v]
                    if score.alike(read, text.chars[lo:hi]) >= FILL:
                        out.append(score.whole(i, (lo, hi)))
        return out

    def retry(self, i: int, fixed: set[int]) -> list[Piece] | None:
        """Take line i out and place it again, then every line that lost text to it. Returns a better answer, if any."""
        now = self.score.total(self.pieces)
        outcomes = []
        for greedy in (False, True):
            pieces = [p for p in self.pieces if p[0] != i]
            own = [p for p in self.pieces if p[0] == i]
            own += [] if own else self._missing_here(i, self._holes(self.pieces))
            queue, locked, seen = deque([(i, own)]), [], set()
            while queue:
                line, more = queue.popleft()
                if line in seen or len(seen) > 4:
                    continue
                seen.add(line)
                pieces = [p for p in pieces if p[0] != line]
                mine, gone = self._place(line, pieces, more, locked if greedy and len(seen) < 3 else None)
                if any(p[0] in fixed for p in gone):
                    break
                pieces = sorted([p for p in pieces if p not in gone] + mine, key=_start)
                locked += [(p[3], p[4]) for p in mine]
                for p in gone:
                    queue.append(
                        (p[0], [q for q in self.pieces if q[0] == p[0] and q not in gone] + self._trimmed(p, locked))
                    )
            else:
                pieces = self._refill(self._rejoin(pieces, seen), seen, fixed)
                outcomes.append((self.score.total(pieces), pieces))
        weights = self.score.weights
        best = (0.0, None)
        for value, pieces in outcomes:
            if self._covers(pieces, self.pieces):
                won = value - now - weights.sure - self.score.charge(pieces) + self.score.charge(self.pieces)
            else:
                won = value - now - weights.margin
            best = max(best, (won, pieces), key=lambda o: o[0])
        return best[1]

    def swap_copies(self, fixed: set[int]) -> None:
        """Let pieces with the same text change places where that makes reading on more natural."""
        score, text = self.score, self.score.text
        groups: dict[str, list[int]] = {}
        layouts: dict[int, tuple[int, ...]] = {}
        for k, p in enumerate(self.pieces):
            if p[0] not in fixed:
                lo, hi = p[3:]
                first, last = text.owner[lo], text.owner[hi - 1]
                layouts[k] = tuple(edge - lo for edge in text.starts[first : last + 2])
                groups.setdefault(text.chars[lo:hi], []).append(k)

        def detour(k: int, piece: Piece) -> float:
            before = self.pieces[k - 1] if k else None
            return score.detour(before, piece, self.pieces[k + 1] if k + 1 < len(self.pieces) else None)

        left = SWAPS
        for group in groups.values():
            for k in group if len(group) > 1 else ():
                original = detour(k, self.pieces[k])
                if original <= score.weights.sure:
                    continue
                best = (score.weights.sure, None)
                for j in group:
                    p, q = self.pieces[k], self.pieces[j]
                    # Pieces next to each other would need the steps between them too; order alone settles those.
                    if abs(j - k) < 2:
                        continue
                    if left <= 0:
                        break
                    left -= 1
                    won = original + detour(j, q) - detour(k, (*q[:3], *p[3:])) - detour(j, (*p[:3], *q[3:]))
                    # Equal letters may have different word boundaries, e.g. 12 0 and 120.
                    if layouts[k] != layouts[j]:
                        trial = [(*q[:3], *p[3:]), (*p[:3], *q[3:])]
                        won += sum(map(score.gain, trial)) - score.gain(p) - score.gain(q)
                        won += score.charge([p, q]) - score.charge(trial)
                    if won > best[0]:
                        best = (won, j)
                if best[1] is not None:
                    p, q = self.pieces[k], self.pieces[best[1]]
                    self.pieces[k], self.pieces[best[1]] = (*q[:3], *p[3:]), (*p[:3], *q[3:])
                if left <= 0:
                    return

    @staticmethod
    def _covers(pieces: list[Piece], others: list[Piece]) -> bool:
        """Whether all text placed by the others is placed by these too."""
        spans = {p[3:] for p in pieces}
        gone = [p for p in others if p[3:] not in spans]
        letters = {k for p in pieces for k in range(p[3], p[4])} if gone else set()
        return all(k in letters for p in gone for k in range(p[3], p[4]))

    def _rejoin(self, pieces: list[Piece], lines: set[int]) -> list[Piece]:
        """Close holes inside a line where as much was read as is missing from the text: those words were misread, not
        absent.
        """
        out: list[Piece] = []
        occupied = {(i, j) for i, a, b, _, _ in pieces if i in lines for j in range(a, b)}
        for q in pieces:
            p = out[-1] if out else None
            if p and p[0] == q[0] and q[0] in lines and p[2] <= q[1] and p[4] < q[3]:
                read, missing = sum(map(len, self.score.words(q[0])[p[2] : q[1]])), q[3] - p[4]
                if read and 0.5 <= missing / read <= 2 and not any((q[0], j) in occupied for j in range(p[2], q[1])):
                    out[-1] = (p[0], p[1], q[2], p[3], q[4])
                    continue
            out.append(q)
        return out

    def _refill(self, pieces: list[Piece], moved: set[int], fixed: set[int]) -> list[Piece]:
        """Offer text that the change set free to the unused lines."""
        taken = [(p[3], p[4]) for p in self.pieces if p[0] in moved]
        freed = [
            span
            for span in taken
            if sum(min(p[4], span[1]) - max(p[3], span[0]) for p in self._clashes(pieces, *span)) < span[1] - span[0]
        ]
        if not freed:
            return pieces
        used, holes = {p[0] for p in pieces}, self._holes(pieces, freed)
        for i, reading in enumerate(self.score.strings):
            if i in used or i in fixed or i in moved or not reading:
                continue
            near = [p for p in self.places.get(i, []) if any(p[3] < hi and lo < p[4] for lo, hi in freed)]
            near += self._missing_here(i, holes)
            if near:
                mine, _ = self._place(i, pieces, near, None, only=True)
                if mine:
                    pieces = sorted(pieces + mine, key=_start)
                    holes = self._holes(pieces, freed)
        return pieces

    def _trimmed(self, piece: Piece, locked: list[Span]) -> list[Piece]:
        """What is left of a piece next to the text that was taken from it."""
        i, a, b, lo, hi = piece
        out = []
        for start, end in locked:
            if lo < start < hi:
                out.append((i, a, b, lo, start))
            if lo < end < hi:
                out.append((i, a, b, end, hi))
        return out


def assign(
    strings: list[str],
    lines: list[Line],
    spans: list[Span | None],
    text: "_Text",
    pitch: float,
    size: float,
    weights: Weights | None = None,
) -> None:
    """Improve the match between lines and text in place. A line that is cut up is replaced by its pieces."""
    score = _Score(strings, lines, text, pitch, size, weights or Weights())
    # Formulas standing alone and lines running up or down are left as they are.
    fixed = {
        i
        for i, span in enumerate(spans)
        if lines[i].angle
        or (
            span
            and (
                span[0] >= span[1]
                or any(
                    text.tokens[w].formula == "display" for w in range(text.owner[span[0]], text.owner[span[1] - 1] + 1)
                )
            )
        )
    }
    start = sorted((score.whole(i, span) for i, span in enumerate(spans) if span and span[0] < span[1]), key=_start)

    def doubtful(pieces: list[Piece]) -> list[int]:
        out = []
        for k, p in enumerate(pieces):
            if p[0] in fixed or not strings[p[0]]:
                continue
            read = "".join(score.words(p[0])[p[1] : p[2]])
            detour = score.detour(pieces[k - 1] if k else None, p, pieces[k + 1] if k + 1 < len(pieces) else None)
            if detour > DETOUR or Levenshtein.normalized_similarity(read, text.chars[p[3] : p[4]]) < POOR:
                out.append(p[0])
        return out

    page = _Page(score, start, {})
    page.swap_copies(fixed)
    start = page.pieces
    used = {p[0] for p in start}
    loose = [i for i in range(len(lines)) if i not in used and i not in fixed and strings[i]]
    asked = list(dict.fromkeys(loose + doubtful(start)))
    places = page.places = _look_up(score, asked) if asked else {}
    queue, tries = deque(asked), dict.fromkeys(asked, 0)
    while queue and page.effort < EFFORT:
        i = queue.popleft()
        better = page.retry(i, fixed)
        if better is None:
            continue
        changed = {p[0] for p in set(page.pieces) ^ set(better)}
        page.pieces = better
        for j in (*changed, *doubtful(better)):
            if j in fixed or not strings[j] or tries.get(j, 0) >= 3 or j in queue:
                continue
            if j not in places:
                places.update(_look_up(score, [j]))
            tries[j] = tries.get(j, 0) + 1
            queue.append(j)
    page.swap_copies(fixed)
    used = {p[0] for p in page.pieces}
    for i in range(len(lines)):
        if i not in used and i not in fixed and strings[i] and page.effort < EFFORT:
            page.pieces = page.retry(i, fixed) or page.pieces
    _write_back(page.pieces, score, strings, lines, spans, text)


def _write_back(
    pieces: list[Piece], score: _Score, strings: list[str], lines: list[Line], spans: list, text: "_Text"
) -> None:
    kept = {i for i, span in enumerate(spans) if span and span[0] >= span[1]}
    by_line: dict[int, list[Piece]] = {}
    for piece in pieces:
        by_line.setdefault(piece[0], []).append(piece)
    for i in range(len(lines)):
        if i not in kept:
            spans[i] = None
    text.line_of[:] = [None] * len(text.line_of)
    for i, mine in by_line.items():
        line, parts = lines[i], score.words(i)
        whole = len(mine) == 1 and mine[0][2] - mine[0][1] == len(line.words)
        for n, (_, a, b, lo, hi) in enumerate(mine):
            at = i
            if not whole:
                part = Line(
                    words=line.words[a:b],
                    box=Box.around([w.box for w in line.words[a:b]]),
                    angle=line.angle,
                    tilt=line.tilt,
                )
                if n:
                    at = len(lines)
                    lines.append(part), strings.append("".join(parts[a:b])), spans.append(None)
                else:
                    lines[i], strings[i] = part, "".join(parts[a:b])
            spans[at] = (lo, hi)
            text.claim(at, (lo, hi))
        rest = _unused(mine, len(line.words)) if not whole else []
        for a, b in rest:
            lines.append(
                Line(
                    words=line.words[a:b],
                    box=Box.around([w.box for w in line.words[a:b]]),
                    angle=line.angle,
                    tilt=line.tilt,
                )
            )
            strings.append("".join(parts[a:b])), spans.append(None)


def _unused(mine: list[Piece], count: int) -> list[tuple[int, int]]:
    out, at = [], 0
    for _, a, b, *_ in sorted(mine, key=lambda p: p[1]):
        if a > at:
            out.append((at, a))
        at = max(at, b)
    return out + ([(at, count)] if at < count else [])
