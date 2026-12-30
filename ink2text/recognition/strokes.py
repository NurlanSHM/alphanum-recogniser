"""Vector stroke documents and JSON validation.

Strokes are kept as points rather than pixels. That keeps the same input
usable by the SwiftUI/AppKit canvas, the bridge, and, later, PencilKit on iPad.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

MAX_CANVAS = 100_000.0
MAX_STROKES = 10_000
MAX_POINTS_PER_STROKE = 20_000
MAX_TOTAL_POINTS = 200_000
MAX_BRUSH = 1_000.0


class DocumentError(ValueError):
    """Raised when a stroke document is malformed."""


@dataclass(frozen=True)
class BBox:
    """Axis-aligned box with inclusive edges."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            x1, x2 = min(self.x1, self.x2), max(self.x1, self.x2)
            y1, y2 = min(self.y1, self.y2), max(self.y1, self.y2)
            object.__setattr__(self, "x1", x1)
            object.__setattr__(self, "x2", x2)
            object.__setattr__(self, "y1", y1)
            object.__setattr__(self, "y2", y2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    def union(self, other: BBox) -> BBox:
        return BBox(
            min(self.x1, other.x1),
            min(self.y1, other.y1),
            max(self.x2, other.x2),
            max(self.y2, other.y2),
        )

    def overlaps_x(self, other: BBox) -> bool:
        return min(self.x2, other.x2) > max(self.x1, other.x1)

    def overlaps_y(self, other: BBox) -> bool:
        return min(self.y2, other.y2) > max(self.y1, other.y1)

    def gap_x(self, other: BBox) -> float:
        """Horizontal gap; zero or negative when the boxes overlap."""
        return max(self.x1, other.x1) - min(self.x2, other.x2)

    def to_list(self) -> list[float]:
        return [
            round(self.x1, 2),
            round(self.y1, 2),
            round(self.width, 2),
            round(self.height, 2),
        ]


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    t: float | None = None


@dataclass
class Stroke:
    id: str
    points: list[Point] = field(default_factory=list)
    width: float = 1.0

    @property
    def bounds(self) -> BBox | None:
        if not self.points:
            return None
        half = max(self.width, 1.0) / 2.0
        xs = [point.x for point in self.points]
        ys = [point.y for point in self.points]
        return BBox(min(xs) - half, min(ys) - half, max(xs) + half, max(ys) + half)


@dataclass
class InkDocument:
    """A complete drawing plus the canvas and brush that produced it."""

    width: float
    height: float
    strokes: list[Stroke] = field(default_factory=list)
    brush_size: float = 1.0
    document_id: str = ""

    @classmethod
    def from_json(cls, payload: object) -> InkDocument:
        if not isinstance(payload, dict):
            raise DocumentError("request must be a JSON object")

        document_id = payload.get("document_id", "")
        if not isinstance(document_id, str):
            raise DocumentError("document_id must be a string")
        if len(document_id) > 200:
            raise DocumentError("document_id must be at most 200 characters")

        canvas = payload.get("canvas")
        if not isinstance(canvas, dict):
            raise DocumentError("canvas must be an object")

        width = _positive(canvas.get("width"), "canvas.width")
        height = _positive(canvas.get("height"), "canvas.height")
        if width > MAX_CANVAS or height > MAX_CANVAS:
            raise DocumentError(f"canvas must be at most {MAX_CANVAS:g} units")

        brush = payload.get("brush", {})
        if brush is None:
            brush = {}
        if not isinstance(brush, dict):
            raise DocumentError("brush must be an object")
        brush_size = _positive(brush.get("size", 1.0), "brush.size")
        if brush_size > MAX_BRUSH:
            raise DocumentError(f"brush.size must be at most {MAX_BRUSH:g}")

        raw_strokes = payload.get("strokes", [])
        if not isinstance(raw_strokes, list):
            raise DocumentError("strokes must be an array")
        if len(raw_strokes) > MAX_STROKES:
            raise DocumentError(f"too many strokes (limit {MAX_STROKES})")

        strokes: list[Stroke] = []
        seen_ids: set[str] = set()
        total_points = 0

        for index, raw in enumerate(raw_strokes):
            if not isinstance(raw, dict):
                raise DocumentError(f"strokes[{index}] must be an object")

            raw_id = raw.get("id", f"s{index}")
            if not isinstance(raw_id, str):
                raise DocumentError(f"strokes[{index}].id must be a string")
            stroke_id = raw_id
            if not stroke_id:
                raise DocumentError(f"strokes[{index}].id must not be empty")
            if stroke_id in seen_ids:
                raise DocumentError(f"duplicate stroke id: {stroke_id}")
            seen_ids.add(stroke_id)

            raw_points = raw.get("points")
            if not isinstance(raw_points, list) or not raw_points:
                raise DocumentError(f"strokes[{index}].points must be a non-empty array")
            if len(raw_points) > MAX_POINTS_PER_STROKE:
                raise DocumentError(
                    f"strokes[{index}] has too many points (limit {MAX_POINTS_PER_STROKE})"
                )
            total_points += len(raw_points)
            if total_points > MAX_TOTAL_POINTS:
                raise DocumentError(f"too many points in total (limit {MAX_TOTAL_POINTS})")

            points: list[Point] = []
            for point_index, raw_point in enumerate(raw_points):
                if not isinstance(raw_point, (list, tuple)) or len(raw_point) not in (2, 3):
                    raise DocumentError(
                        f"strokes[{index}].points[{point_index}] must be [x, y] or [x, y, t]"
                    )
                x = _finite(raw_point[0], f"strokes[{index}].points[{point_index}].x")
                y = _finite(raw_point[1], f"strokes[{index}].points[{point_index}].y")
                t = None
                if len(raw_point) == 3 and raw_point[2] is not None:
                    t = _finite(raw_point[2], f"strokes[{index}].points[{point_index}].t")
                points.append(Point(x, y, t))

            stroke_width = _positive(raw.get("width", brush_size), f"strokes[{index}].width")
            if stroke_width > MAX_BRUSH:
                raise DocumentError(f"strokes[{index}].width must be at most {MAX_BRUSH:g}")
            strokes.append(Stroke(stroke_id, points, stroke_width))

        return cls(
            width=width,
            height=height,
            strokes=strokes,
            brush_size=brush_size,
            document_id=document_id,
        )

    def to_json(self) -> dict:
        return {
            "protocol": 1,
            "document_id": self.document_id,
            "canvas": {"width": self.width, "height": self.height},
            "brush": {"size": self.brush_size},
            "strokes": [
                {
                    "id": stroke.id,
                    "width": stroke.width,
                    "points": [
                        [point.x, point.y]
                        if point.t is None
                        else [point.x, point.y, point.t]
                        for point in stroke.points
                    ],
                }
                for stroke in self.strokes
            ],
        }


def _finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DocumentError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise DocumentError(f"{field_name} must be finite")
    return number


def _positive(value: object, field_name: str) -> float:
    number = _finite(value, field_name)
    if number <= 0:
        raise DocumentError(f"{field_name} must be greater than zero")
    return number
