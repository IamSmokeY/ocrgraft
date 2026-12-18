"""Regenerate the blank font used for the invisible text layer: uv run --with fonttools python tools/make_font.py"""

from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib.tables._g_l_y_f import Glyph

# A flat, zero-area outline: no ink, but viewers get a full-height box to highlight.
pen = TTGlyphPen(None)
pen.moveTo((0, -200))
pen.lineTo((500, 800))
pen.closePath()

fb = FontBuilder(1000, isTTF=True)
fb.setupGlyphOrder([".notdef", "blank"])
fb.setupCharacterMap({32: "blank"})
fb.setupGlyf({".notdef": Glyph(), "blank": pen.glyph()})
fb.setupHorizontalMetrics({".notdef": (500, 0), "blank": (500, 0)})
fb.setupHorizontalHeader(ascent=800, descent=-200)
fb.setupNameTable({"familyName": "OcrGraftBlank", "styleName": "Regular", "psName": "OcrGraftBlank"})
fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
fb.setupPost()
fb.save(Path(__file__).parent.parent / "src/ocrgraft/assets/blank.ttf")
