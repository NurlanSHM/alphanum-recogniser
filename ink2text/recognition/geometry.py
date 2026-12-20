"""Line-relative glyph geometry cues for soft case disambiguation.

InkNet classifies each character cluster after it has been cropped and
max-fitted into a 64x64 square, so the classifier never sees how tall a glyph
was compared with its neighbours.  In real handwriting that relative height is
one of the strongest cues separating case pairs such as ``c/C``, ``o/O``,
``s/S``, ``u/U``, ``v/V`` and ``m/M``.

This module derives a small, soft score adjustment per candidate from the
cluster boxes of one line.  It never hard-rewrites a candidate, confidence, or
lock: uppercase and digit candidates are mildly penalised on clearly short
x-height glyphs, x-height lowercase candidates are mildly penalised on clearly
full-height glyphs, and lines without a clear short/full contrast receive no
adjustment at all.  The same constants and rules are mirrored in Swift
(``InkGeometryPrior.swift``) so both engines stay in parity.
"""

from __future__ import annotations

from collections.abc import Sequence

from .strokes import BBox

# Thresholds are fractions of the tallest cluster in the line.  Local font
# x-height glyphs measure about 0.72-0.78 of cap/ascender height, so the short
# band reaches 0.82; the middle gap stays deliberately wide so tall x-height
# or short ascender handwriting stays neutral instead of being pushed toward
# one case.  Very short clusters (at most 0.60 of the line's tallest glyph)
# get a stronger nudge because the classifier is confidently biased toward
# uppercase on tiny x-height shapes.
SHORT_RATIO = 0.82
STRONG_SHORT_RATIO = 0.60
TALL_RATIO = 0.90
TINY_RATIO = 0.22

# Soft log-score adjustments.  The model's raw probability remains the primary
# signal; context and geometry only swing ambiguous case/digit ties.  The
# moderate band (0.60..0.82) is a mild prior; the strong band (<= 0.60) is sized
# to override an overconfident uppercase/digit prediction on a clearly
# x-height glyph while preserving all-caps lines with jittered heights.
UPPERCASE_SHORT_PENALTY = 7.0
DIGIT_SHORT_PENALTY = 1.0
LOWERCASE_SHORT_BONUS = 1.0
UPPERCASE_WEAK_SHORT_PENALTY = 1.0
DIGIT_WEAK_SHORT_PENALTY = 0.5
LOWERCASE_WEAK_SHORT_BONUS = 0.25
LOWERCASE_TALL_PENALTY = 1.3

X_HEIGHT_LOWERCASE = frozenset("acemnorsuvwxz")
ASCENDER_LOWERCASE = frozenset("bdfhklt")
DESCENDER_LOWERCASE = frozenset("gjpqy")
UPPERCASE = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGITS = frozenset("0123456789")


def geometry_adjustments(boxes: Sequence[BBox]) -> list[dict[str, float]]:
    """Return per-position candidate score adjustments for one line.

    ``boxes`` are the character cluster boxes in reading order.  Positions
    that are geometrically neutral map to an empty dictionary.  A line needs
    at least two clusters and a real short/full height contrast before any
    adjustment is produced; this keeps isolated characters and uniform
    all-caps/all-lowercase lines untouched.
    """
    if not boxes:
        return []

    heights = [max(0.0, float(box.height)) for box in boxes]
    reference = max(heights, default=0.0)
    if len(boxes) < 2 or reference <= 0.0:
        return [{} for _ in boxes]

    ratios = [height / reference for height in heights]
    has_short = any(TINY_RATIO <= ratio <= SHORT_RATIO for ratio in ratios)
    has_tall = any(ratio >= TALL_RATIO for ratio in ratios)
    if not (has_short and has_tall):
        return [{} for _ in boxes]

    adjustments: list[dict[str, float]] = []
    for ratio in ratios:
        if TINY_RATIO <= ratio <= SHORT_RATIO:
            if ratio <= STRONG_SHORT_RATIO:
                uppercase_penalty = UPPERCASE_SHORT_PENALTY
                digit_penalty = DIGIT_SHORT_PENALTY
                lowercase_bonus = LOWERCASE_SHORT_BONUS
            else:
                uppercase_penalty = UPPERCASE_WEAK_SHORT_PENALTY
                digit_penalty = DIGIT_WEAK_SHORT_PENALTY
                lowercase_bonus = LOWERCASE_WEAK_SHORT_BONUS
            mapping: dict[str, float] = {
                char: -uppercase_penalty for char in UPPERCASE
            }
            for char in DIGITS:
                mapping[char] = -digit_penalty
            for char in X_HEIGHT_LOWERCASE:
                mapping[char] = lowercase_bonus
            adjustments.append(mapping)
        elif ratio >= TALL_RATIO:
            adjustments.append(
                {
                    char: -LOWERCASE_TALL_PENALTY
                    for char in X_HEIGHT_LOWERCASE
                }
            )
        else:
            adjustments.append({})
    return adjustments


def short_glyph_ratio(box: BBox, reference_height: float) -> float:
    """Expose the normalised height used by the prior for diagnostics/tests."""
    if reference_height <= 0.0:
        return 0.0
    return max(0.0, float(box.height)) / reference_height
