"""Line-relative glyph geometry cues for soft case and punctuation recovery.

InkNet classifies each character cluster after it has been cropped and
max-fitted into a 64x64 square, so the classifier never sees how tall a glyph
was compared with its neighbours.  In real handwriting that relative height is
one of the strongest cues separating case pairs such as ``c/C``, ``o/O``,
``s/S``, ``u/U``, ``v/V`` and ``m/M``.

This module derives small, soft score adjustments per candidate from the
cluster boxes of one line and from stroke shapes.  It never hard-rewrites a
candidate, confidence, or lock: uppercase and digit candidates are mildly
penalised on clearly short x-height glyphs, x-height lowercase candidates are
mildly penalised on clearly full-height glyphs, and lines without a clear
short/full contrast receive no adjustment at all.

Tiny baseline marks (periods/commas), short upper ticks (apostrophes), and
two-stroke quote pairs are also exceptionally easy for a max-fitted crop to
turn into letters or asterisks.  ``punctuation_hints`` identifies those shapes
and returns a soft adjustment plus any target characters the engine may
rescue from the raw 95-class model probabilities (never fabricated).  The same
constants and rules are mirrored in Swift (``InkGeometryPrior.swift``) so both
engines stay in parity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .segment import (
    QUOTE_PAIR_MAX_GAP_FACTOR,
    CharCluster,
    quote_mark_box,
    quote_pair_compatible,
)
from .strokes import BBox, Stroke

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


# Quote-mark geometry constants and predicates live in ``segment.py`` because
# segmentation groups two matching short upright strokes into one quote-pair
# cluster; the punctuation prior below recognises an already-grouped pair.

# Vertical bands are fractions of the line box.  Upper ticks live in the top
# half (apostrophes/quotes); baseline marks live in the bottom third
# (periods/commas).  The middle band stays neutral so dashes and short letters
# are never pulled toward punctuation.
PUNCTUATION_TINY_RATIO = 0.55
UPPER_TICK_MAX_POSITION = 0.55
LOWER_MARK_MIN_POSITION = 0.65

# A tiny baseline mark must be short relative to the brush and not a wide
# horizontal dash/underscore.  Dots are compact single strokes; commas are
# taller/curved single strokes.
LOWER_MARK_MAX_STROKE_RATIO = 4.5
LOWER_MARK_MAX_WIDTH_HEIGHT = 2.5
DOT_MAX_STROKE_RATIO = 1.75
DOT_MAX_ASPECT = 2.25
DOT_MAX_PATH_FACTOR = 1.2

# Soft log-score nudges.  They are comparable to the case prior's 7-point
# short-glyph penalty because the model's crop is max-fitted and has lost the
# line-relative scale cue entirely; raw probabilities and confidences remain
# untouched.
UPPER_TICK_BONUS = 12.0
QUOTE_PAIR_BONUS = 12.0
LOWER_DOT_BONUS = 12.0
LOWER_DOT_COMMA_BONUS = 8.0
LOWER_MARK_DOT_BONUS = 8.0
LOWER_MARK_COMMA_BONUS = 12.0
STANDALONE_DOT_BONUS = 12.0
STANDALONE_DOT_COMMA_BONUS = 6.0


@dataclass(frozen=True)
class PunctuationHint:
    """Soft score adjustments and raw-model rescue targets for one cluster."""

    adjustments: dict[str, float] = field(default_factory=dict)
    rescue: tuple[str, ...] = ()


def _stroke_path_length(stroke: Stroke) -> float:
    points = stroke.points
    if len(points) < 2:
        return 0.0
    return sum(
        math.hypot(right.x - left.x, right.y - left.y)
        for left, right in zip(points, points[1:])
    )


def _dot_like(cluster: CharCluster) -> bool:
    if len(cluster.strokes) != 1:
        return False
    stroke = cluster.strokes[0]
    box = cluster.bbox
    if box.width <= 0.0 or box.height <= 0.0:
        return False
    shorter = min(box.width, box.height)
    if max(box.width, box.height) > DOT_MAX_ASPECT * shorter:
        return False
    stroke_width = max(1.0, float(stroke.width))
    if _stroke_path_length(stroke) > DOT_MAX_PATH_FACTOR * stroke_width:
        return False
    return box.height <= DOT_MAX_STROKE_RATIO * stroke_width


def _quote_pair_like(cluster: CharCluster, line_box: BBox) -> bool:
    if len(cluster.strokes) != 2:
        return False
    left_stroke, right_stroke = cluster.strokes
    left_box = left_stroke.bounds
    right_box = right_stroke.bounds
    if left_box is None or right_box is None:
        return False
    if not (
        quote_mark_box(left_box, left_stroke)
        and quote_mark_box(right_box, right_stroke)
    ):
        return False
    if not quote_pair_compatible(left_box, right_box, line_box):
        return False
    left, right = sorted(
        (left_box, right_box), key=lambda box: (box.x1, box.y1)
    )
    gap = max(0.0, right.x1 - left.x2)
    width = max(
        max(1.0, float(left_stroke.width)),
        max(1.0, float(right_stroke.width)),
    )
    return gap <= QUOTE_PAIR_MAX_GAP_FACTOR * width


def punctuation_hints(
    clusters: Sequence[CharCluster],
    line_box: BBox,
) -> list[PunctuationHint]:
    """Return per-cluster punctuation cues for one line, in reading order.

    The cues are purely geometric: a two-stroke quote pair, a short upper
    single tick, or a tiny baseline mark.  A hint carries both the soft score
    adjustments and the punctuation characters that may be added back from
    the raw model output when top-k truncation omitted them.
    """
    if not clusters:
        return []

    heights = [max(0.0, float(cluster.bbox.height)) for cluster in clusters]
    reference = max(heights, default=0.0)
    line_height = max(0.0, float(line_box.height))
    hints: list[PunctuationHint] = []

    for cluster, height in zip(clusters, heights):
        box = cluster.bbox
        hint = PunctuationHint()
        if _quote_pair_like(cluster, line_box):
            hint = PunctuationHint(
                {'"': QUOTE_PAIR_BONUS},
                ('"',),
            )
        elif len(cluster.strokes) == 1 and box.width > 0.0 and box.height > 0.0:
            stroke = cluster.strokes[0]
            stroke_width = max(1.0, float(stroke.width))
            has_context = reference > 1.5 * height
            tiny = (
                has_context
                and reference > 0.0
                and height <= PUNCTUATION_TINY_RATIO * reference
            )
            position = (
                ((box.y1 + box.y2) / 2.0 - line_box.y1) / line_height
                if line_height > 0.0
                else 0.5
            )
            if (
                tiny
                and position <= UPPER_TICK_MAX_POSITION
                and quote_mark_box(box, stroke)
            ):
                hint = PunctuationHint(
                    {"'": UPPER_TICK_BONUS},
                    ("'",),
                )
            elif (
                tiny
                and position >= LOWER_MARK_MIN_POSITION
                and height <= LOWER_MARK_MAX_STROKE_RATIO * stroke_width
                and box.width <= LOWER_MARK_MAX_WIDTH_HEIGHT * height
            ):
                if _dot_like(cluster):
                    hint = PunctuationHint(
                        {
                            ".": LOWER_DOT_BONUS,
                            ",": LOWER_DOT_COMMA_BONUS,
                        },
                        (".", ","),
                    )
                else:
                    hint = PunctuationHint(
                        {
                            ".": LOWER_MARK_DOT_BONUS,
                            ",": LOWER_MARK_COMMA_BONUS,
                        },
                        (".", ","),
                    )
            elif not has_context and _dot_like(cluster):
                hint = PunctuationHint(
                    {
                        ".": STANDALONE_DOT_BONUS,
                        ",": STANDALONE_DOT_COMMA_BONUS,
                    },
                    (".", ","),
                )
        hints.append(hint)
    return hints


def merge_adjustments(
    base: Sequence[Mapping[str, float]],
    hints: Sequence[PunctuationHint],
) -> list[dict[str, float]]:
    """Combine base line-relative adjustments with per-cluster hints."""
    merged: list[dict[str, float]] = []
    for index, mapping in enumerate(base):
        combined = dict(mapping)
        if index < len(hints):
            for char, value in hints[index].adjustments.items():
                combined[char] = combined.get(char, 0.0) + value
        merged.append(combined)
    return merged
