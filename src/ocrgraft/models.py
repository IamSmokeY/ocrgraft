"""Shared data models. All coordinates are page-image pixels, origin top-left."""

import math
from typing import Literal

from pydantic import BaseModel, Field


class Box(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float

    @classmethod
    def around(cls, boxes: list["Box"]) -> "Box":
        return cls(
            x0=min(b.x0 for b in boxes),
            y0=min(b.y0 for b in boxes),
            x1=max(b.x1 for b in boxes),
            y1=max(b.y1 for b in boxes),
        )


class Word(BaseModel):
    text: str
    box: Box
    angle: Literal[0, 90, 180, 270] = 0
    """Reading direction: 0 is left to right, 90 is bottom to top, 180 is upside down, 270 is top to bottom."""
    tilt: float = 0.0
    """Degrees the writing rises to the right. `box` is the upright box around the tilted word."""
    strip: Box | None = None
    """The word's part of its text line: as `box`, but with the height of the whole line. Used for text selection."""
    estimated: bool = False
    """True when the position was inferred rather than matched to detected ink."""
    filled: bool = False
    """True when the OCR model skipped this writing and the text is the box finder's own rough reading."""

    def selection(self) -> "Word":
        """This word with the height of its line, so that the words of a line are selected evenly."""
        return self.model_copy(update={"box": self.strip}) if self.strip else self

    def extent(self) -> tuple[float, float]:
        """The word's own length and height, measured along its tilt."""
        cos, sin = math.cos(math.radians(self.tilt)), abs(math.sin(math.radians(self.tilt)))
        across, down = self.box.x1 - self.box.x0, self.box.y1 - self.box.y0
        spread = cos * cos - sin * sin
        return max((across * cos - down * sin) / spread, 1.0), max((down * cos - across * sin) / spread, 1.0)


class Line(BaseModel):
    words: list[Word]
    box: Box
    angle: Literal[0, 90, 270] = 0
    tilt: float = 0.0
    """Degrees the line rises to the right. Its words' boxes are then the upright boxes around the tilted words."""
    score: float = 0.0
    """How sure the box finder is of its own reading, 0 to 1. Leave it at 0 if unknown."""


class Page(BaseModel):
    width: int
    height: int
    words: list[Word] = Field(default_factory=list)
    unplaced: list[str] = Field(default_factory=list)
    """Words the OCR model returned that could not be tied to any place on the page."""


class PageReport(BaseModel):
    index: int
    skipped: bool = False
    """True when the page already had a text layer and was left untouched."""
    page: Page | None = None
    error: str = ""
    """Why the page could not be done, if it failed."""
