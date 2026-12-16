"""Turn stroke geometry into lines, characters, and inferred spaces."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from .strokes import BBox, InkDocument, Stroke

DEFAULT_SPACE_RATIO = 0.60
DEFAULT_CHAR_GAP_RATIO = 0.30
DEFAULT_LINE_GAP_RATIO = 0.45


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
    if space_ratio < 0 or char_gap_ratio < 0 or line_gap_ratio < 0:
        raise ValueError("segmentation ratios must not be negative")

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

    bands = _line_bands(boxes, merge_gap)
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


def _line_bands(boxes: list[BBox], merge_gap: float) -> list[tuple[float, float]]:
    intervals = sorted((box.y1, box.y2) for box in boxes)
    bands: list[list[float]] = []
    for y1, y2 in intervals:
        if bands and y1 - bands[-1][1] <= merge_gap:
            bands[-1][1] = max(bands[-1][1], y2)
        else:
            bands.append([y1, y2])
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
            left_box = line_boxes[left]
            right_box = line_boxes[right]
            if left_box.overlaps_x(right_box):
                union.union(left, right)
            elif left_box.gap_x(right_box) <= character_gap:
                union.union(left, right)

    groups: dict[int, list[int]] = {}
    for index in range(len(strokes)):
        groups.setdefault(union.find(index), []).append(index)

    clusters: list[CharCluster] = []
    for indices in groups.values():
        cluster_strokes = [strokes[index] for index in indices]
        cluster_box = _union_boxes([line_boxes[index] for index in indices])
        cluster_id = "c:" + ",".join(sorted(stroke.id for stroke in cluster_strokes))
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


def _union_boxes(boxes: list[BBox]) -> BBox:
    if not boxes:
        raise ValueError("cannot union an empty list of boxes")
    result = boxes[0]
    for box in boxes[1:]:
        result = result.union(box)
    return result
