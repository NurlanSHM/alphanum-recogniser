"""Turn stroke geometry into lines, characters, and inferred spaces."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from .strokes import BBox, InkDocument, Stroke

DEFAULT_SPACE_RATIO = 0.60
DEFAULT_CHAR_GAP_RATIO = 0.06
DEFAULT_LINE_GAP_RATIO = 0.45
MIN_JOIN_OVERLAP_RATIO = 0.25
MAX_LINE_SPAN_FACTOR = 1.6
TINY_LOWER_MARK_RATIO = 0.40
QUOTE_MARK_MIN_STROKE_RATIO = 1.8
QUOTE_MARK_MAX_STROKE_RATIO = 7.0
QUOTE_MARK_MIN_UPRIGHT_RATIO = 1.25
QUOTE_PAIR_MAX_GAP_FACTOR = 3.0
QUOTE_PAIR_HEIGHT_TOLERANCE = 0.30
QUOTE_PAIR_MIN_OVERLAP = 0.65


def _escape_identifier(value: str) -> str:
    """Percent-escape cluster-ID delimiters while keeping ordinary IDs readable."""
    return value.replace("%", "%25").replace(":", "%3A").replace(",", "%2C")


def _cluster_id(stroke_ids: list[str]) -> str:
    ordered = sorted(
        stroke_ids,
        key=lambda value: value.encode("utf-8", "surrogatepass"),
    )
    return "c:" + ",".join(_escape_identifier(value) for value in ordered)


@dataclass
class CharCluster:
    id: str
    strokes: list[Stroke]
    bbox: BBox
    gap_before: float = 0.0
    space_before: bool = False


@dataclass
class LineCluster:
    bbox: BBox
    characters: list[CharCluster]


class _UnionFind:
    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, item: int) -> int:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self._parent[right_root] = left_root


def segment(
    document: InkDocument,
    *,
    space_ratio: float = DEFAULT_SPACE_RATIO,
    char_gap_ratio: float = DEFAULT_CHAR_GAP_RATIO,
    line_gap_ratio: float = DEFAULT_LINE_GAP_RATIO,
) -> list[LineCluster]:
    """Segment a document into lines and character clusters, left to right."""
    ratios = (space_ratio, char_gap_ratio, line_gap_ratio)
    if any(not math.isfinite(ratio) or ratio < 0 for ratio in ratios):
        raise ValueError("segmentation ratios must be finite and non-negative")

    strokes = [stroke for stroke in document.strokes if stroke.bounds is not None]
    if not strokes:
        return []

    bounds = [stroke.bounds for stroke in strokes]
    assert all(box is not None for box in bounds)
    boxes: list[BBox] = [box for box in bounds if box is not None]

    stroke_heights = [box.height for box in boxes if box.height > 0]
    median_height = statistics.median(stroke_heights) if stroke_heights else 1.0
    max_height = max(stroke_heights) if stroke_heights else 1.0
    reference_height = max(median_height, 0.5 * max_height)
    merge_gap = max(2.0, line_gap_ratio * reference_height)

    bands = _line_bands(boxes, merge_gap, MAX_LINE_SPAN_FACTOR)
    assignments = _assign_to_bands(boxes, bands)

    lines: list[LineCluster] = []
    for band_index in range(len(bands)):
        line_strokes = [
            strokes[index]
            for index, assignment in enumerate(assignments)
            if assignment == band_index
        ]
        if not line_strokes:
            continue
        line_boxes = [stroke.bounds for stroke in line_strokes]
        assert all(box is not None for box in line_boxes)
        line_box = _union_boxes([box for box in line_boxes if box is not None])
        line_height = max(line_box.height, median_height, 1.0)
        line = _build_line(line_strokes, line_height, char_gap_ratio, space_ratio)
        if line.characters:
            lines.append(line)

    lines.sort(key=lambda line: line.bbox.y1)
    return lines


def _line_bands(
    boxes: list[BBox],
    merge_gap: float,
    max_band_span_factor: float,
) -> list[tuple[float, float]]:
    """Group strokes into vertical bands without chaining separate lines.

    Overlapping or nearby strokes can still share one line, but a band is not
    allowed to grow beyond a bounded multiple of its tallest individual stroke.
    That prevents a descender and the next line's ascender from bridging two
    lines (or chaining through several lines) just because their gap is small.
    The limit uses the band's own tallest stroke so an unrelated giant glyph
    elsewhere does not inflate the allowance for short neighbouring lines.
    """
    bands: list[list[float]] = []
    for box in sorted(boxes, key=lambda item: (item.y1, item.y2)):
        y1, y2 = box.y1, box.y2
        if bands:
            band = bands[-1]
            candidate_bottom = max(band[1], y2)
            tallest = max(band[2], box.height)
            max_span = max(4.0, max_band_span_factor * tallest)
            fits = candidate_bottom - band[0] <= max_span
            overlaps = y1 <= band[1]
            near = y1 - band[1] <= merge_gap
            if fits and (overlaps or near):
                band[1] = candidate_bottom
                band[2] = tallest
                continue
        bands.append([y1, y2, box.height])
    return [(band[0], band[1]) for band in bands]


def _assign_to_bands(boxes: list[BBox], bands: list[tuple[float, float]]) -> list[int]:
    assignments: list[int] = []
    for box in boxes:
        best_index = 0
        best_overlap = float("-inf")
        for index, (y1, y2) in enumerate(bands):
            overlap = min(box.y2, y2) - max(box.y1, y1)
            if overlap > best_overlap:
                best_overlap = overlap
                best_index = index
        assignments.append(best_index)
    return assignments


def _build_line(
    strokes: list[Stroke],
    line_height: float,
    char_gap_ratio: float,
    space_ratio: float,
) -> LineCluster:
    boxes = [stroke.bounds for stroke in strokes]
    assert all(box is not None for box in boxes)
    line_boxes: list[BBox] = [box for box in boxes if box is not None]

    character_gap = max(2.0, char_gap_ratio * line_height)
    space_gap = max(character_gap * 1.5, space_ratio * line_height)

    union = _UnionFind(len(strokes))
    for left in range(len(strokes)):
        for right in range(left + 1, len(strokes)):
            if _strokes_join(
                strokes[left],
                strokes[right],
                line_boxes[left],
                line_boxes[right],
                character_gap,
            ):
                union.union(left, right)

    _join_quote_pairs(strokes, line_boxes, union)

    groups: dict[int, list[int]] = {}
    for index in range(len(strokes)):
        groups.setdefault(union.find(index), []).append(index)

    clusters: list[CharCluster] = []
    for indices in groups.values():
        cluster_strokes = [strokes[index] for index in indices]
        cluster_box = _union_boxes([line_boxes[index] for index in indices])
        cluster_id = _cluster_id([stroke.id for stroke in cluster_strokes])
        clusters.append(CharCluster(cluster_id, cluster_strokes, cluster_box))

    clusters.sort(key=lambda cluster: (cluster.bbox.x1, cluster.bbox.y1))

    previous: CharCluster | None = None
    for cluster in clusters:
        if previous is not None:
            gap = max(0.0, cluster.bbox.x1 - previous.bbox.x2)
            cluster.gap_before = gap
            cluster.space_before = gap > space_gap
        previous = cluster

    line_box = _union_boxes(line_boxes)
    return LineCluster(line_box, clusters)


def _strokes_join(
    left: Stroke,
    right: Stroke,
    left_box: BBox,
    right_box: BBox,
    character_gap: float,
) -> bool:
    """Decide whether two strokes belong to the same character cluster.

    A tiny horizontal overlap between slanted or kerned neighbours must not
    merge them.  Genuine multi-stroke joins either share a meaningful share of
    the narrower box (a dot over a stem, a crossbar meeting both stems) or the
    stroke centrelines touch/cross within brush contact.  Strokes separated
    horizontally still merge within ``character_gap``.
    """
    overlap = min(left_box.x2, right_box.x2) - max(left_box.x1, right_box.x1)
    if overlap > 0:
        narrower = min(left_box.width, right_box.width)
        if narrower <= 0:
            return True
        if overlap >= MIN_JOIN_OVERLAP_RATIO * narrower:
            return True
        return _strokes_touch(left, right)
    gap = max(0.0, left_box.gap_x(right_box))
    if gap > character_gap:
        return False
    return not (
        _tiny_lower_mark(left_box, right_box)
        or _tiny_lower_mark(right_box, left_box)
    )


def _tiny_lower_mark(box: BBox, other: BBox) -> bool:
    """Return whether *box* is a tiny mark beside a much taller glyph.

    Periods, commas, apostrophes, and lone quote halves are often written
    close to a previous/next letter.  Merging them into that letter turns
    ``world.`` into a single malformed cluster, so proximity alone must not
    bridge a tiny side mark to a much taller glyph.  A dot floating above the
    other glyph's midpoint stays joinable so a shifted ``i``/``j`` dot still
    attaches to its stem.
    """
    if other.height <= 0 or box.height > TINY_LOWER_MARK_RATIO * other.height:
        return False
    if box.y1 + box.y2 >= other.y1 + other.y2:
        return True
    return min(box.y2, other.y2) > max(box.y1, other.y1)


def quote_mark_box(box: BBox, stroke: Stroke) -> bool:
    """Whether a lone stroke looks like one half of a handwritten quote pair."""
    stroke_width = max(1.0, stroke.width)
    if box.height < QUOTE_MARK_MIN_STROKE_RATIO * stroke_width:
        return False
    if box.height > QUOTE_MARK_MAX_STROKE_RATIO * stroke_width:
        return False
    return box.width <= 0 or (
        box.height >= QUOTE_MARK_MIN_UPRIGHT_RATIO * box.width
    )


def _join_quote_pairs(
    strokes: list[Stroke],
    boxes: list[BBox],
    union: _UnionFind,
) -> None:
    """Group two nearby short upright marks into one double-quote cluster.

    A handwritten double quote is two separate short strokes; segmentation
    would otherwise emit two lone tick clusters (typically read as ``'`` or
    letter stems).  Only strokes that are already standalone clusters are
    eligible, and pairing requires matching height, shared vertical span, and
    a tight horizontal gap relative to brush width.  This keeps dots, commas,
    and full-height letter stems out of quote pairs.
    """
    if len(strokes) < 2:
        return
    root_sizes: dict[int, int] = {}
    for index in range(len(strokes)):
        root = union.find(index)
        root_sizes[root] = root_sizes.get(root, 0) + 1
    candidates = [
        index
        for index in range(len(strokes))
        if root_sizes[union.find(index)] == 1
        and quote_mark_box(boxes[index], strokes[index])
    ]
    if len(candidates) < 2:
        return
    candidates.sort(key=lambda index: (boxes[index].x1, boxes[index].y1, index))
    line_box = _union_boxes(boxes)
    used: set[int] = set()
    for position, left_index in enumerate(candidates):
        if left_index in used:
            continue
        left_box = boxes[left_index]
        left_stroke = strokes[left_index]
        for right_index in candidates[position + 1 :]:
            if right_index in used:
                continue
            right_box = boxes[right_index]
            right_stroke = strokes[right_index]
            gap = max(0.0, right_box.x1 - left_box.x2)
            gap_limit = QUOTE_PAIR_MAX_GAP_FACTOR * max(
                left_stroke.width, right_stroke.width
            )
            if gap > gap_limit:
                break
            if quote_pair_compatible(left_box, right_box, line_box):
                union.union(left_index, right_index)
                used.add(left_index)
                used.add(right_index)
                break


def quote_pair_compatible(
    left_box: BBox, right_box: BBox, line_box: BBox
) -> bool:
    left_height = max(0.0, left_box.height)
    right_height = max(0.0, right_box.height)
    shorter = min(left_height, right_height)
    taller = max(left_height, right_height)
    if shorter <= 0 or taller - shorter > QUOTE_PAIR_HEIGHT_TOLERANCE * taller:
        return False
    overlap = min(left_box.y2, right_box.y2) - max(left_box.y1, right_box.y1)
    if overlap < QUOTE_PAIR_MIN_OVERLAP * shorter:
        return False
    pair_top = min(left_box.y1, right_box.y1)
    pair_bottom = max(left_box.y2, right_box.y2)
    pair_center = (pair_top + pair_bottom) / 2.0
    # Reject two baseline comma-like marks beside a taller line: quotes sit
    # in the upper part of a line with real letters, commas sit near the base.
    if (
        line_box.height > 1.8 * taller
        and pair_center > line_box.y1 + 0.65 * line_box.height
    ):
        return False
    return True


def _strokes_touch(left: Stroke, right: Stroke) -> bool:
    """Return whether two stroke centreline polylines physically meet."""
    contact = (max(left.width, 1.0) + max(right.width, 1.0)) / 2.0
    limit_sq = contact * contact
    for left_segment in _segments(left):
        for right_segment in _segments(right):
            if _segment_distance_sq(left_segment, right_segment) <= limit_sq:
                return True
    return False


def _segments(stroke: Stroke) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    points = [(point.x, point.y) for point in stroke.points]
    if len(points) == 1:
        return [(points[0], points[0])]
    return list(zip(points, points[1:]))


def _segment_distance_sq(
    left: tuple[tuple[float, float], tuple[float, float]],
    right: tuple[tuple[float, float], tuple[float, float]],
) -> float:
    a, b = left
    c, d = right
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _point_segment_distance_sq(a, c, d),
        _point_segment_distance_sq(b, c, d),
        _point_segment_distance_sq(c, a, b),
        _point_segment_distance_sq(d, a, b),
    )


def _point_segment_distance_sq(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    px, py = point
    ax, ay = start
    bx, by = end
    dx = bx - ax
    dy = by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 0.0:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = ((px - ax) * dx + (py - ay) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    nearest_x = ax + t * dx
    nearest_y = ay + t * dy
    return (px - nearest_x) ** 2 + (py - nearest_y) ** 2


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    def cross(
        origin: tuple[float, float],
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (
            first[1] - origin[1]
        ) * (second[0] - origin[0])

    def on_segment(
        start: tuple[float, float],
        end: tuple[float, float],
        point: tuple[float, float],
    ) -> bool:
        return (
            min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
            and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
        )

    ab_c = cross(a, b, c)
    ab_d = cross(a, b, d)
    cd_a = cross(c, d, a)
    cd_b = cross(c, d, b)
    if ((ab_c > 0) != (ab_d > 0)) and ((cd_a > 0) != (cd_b > 0)):
        return True
    if abs(ab_c) <= 1e-9 and on_segment(a, b, c):
        return True
    if abs(ab_d) <= 1e-9 and on_segment(a, b, d):
        return True
    if abs(cd_a) <= 1e-9 and on_segment(c, d, a):
        return True
    return abs(cd_b) <= 1e-9 and on_segment(c, d, b)


def _union_boxes(boxes: list[BBox]) -> BBox:
    if not boxes:
        raise ValueError("cannot union an empty list of boxes")
    result = boxes[0]
    for box in boxes[1:]:
        result = result.union(box)
    return result
