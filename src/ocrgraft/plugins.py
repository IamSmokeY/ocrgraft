"""The two swappable parts. Any plain function with the right shape is a plugin."""

from collections.abc import Callable

from PIL.Image import Image

from .models import Line

Reader = Callable[[Image], str | list[Line]]
"""Reads a page. Return plain text/Markdown to have it aligned, or Lines if the engine already knows word boxes.

The Locator runs in a second thread while the Reader works. A Reader that always returns Lines needs no Locator:
give it the attribute `gives_boxes = True` and the Locator is not run."""

Locator = Callable[[Image], list[Line]]
"""Finds lines and words with boxes. Its text may be rough: it is only used to match against the Reader's text.

It may also have a method `turn(image, lines)` that says how far the page is turned (0, 90, 180 or 270), for sideways
scans.
"""
