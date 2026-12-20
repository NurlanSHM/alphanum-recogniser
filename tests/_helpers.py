"""Shared fixtures for the Ink2Text unit tests."""

from __future__ import annotations

from PIL import Image

from ink2text.recognition.strokes import InkDocument, Point, Stroke


def make_stroke(
    stroke_id: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: float = 6.0,
) -> Stroke:
    return Stroke(stroke_id, [Point(x1, y1), Point(x2, y2)], width)


def make_polyline(
    stroke_id: str,
    points: list[tuple[float, float]],
    width: float = 6.0,
) -> Stroke:
    return Stroke(stroke_id, [Point(x, y) for x, y in points], width)


def make_document(
    *strokes: Stroke,
    width: float = 400.0,
    height: float = 300.0,
    document_id: str = "",
) -> InkDocument:
    return InkDocument(
        width,
        height,
        list(strokes),
        brush_size=6.0,
        document_id=document_id,
    )


class FakeClassifier:
    available = True

    def __init__(self, *rounds: list[list[tuple[str, float]]]) -> None:
        self.rounds = [list(round) for round in rounds]
        self.index = 0
        self.calls = 0
        self.image_counts: list[int] = []

    def predict(self, images: list[Image.Image]) -> list[list[tuple[str, float]]]:
        self.calls += 1
        self.image_counts.append(len(images))
        if not self.rounds:
            return [[] for _ in images]
        round_index = min(self.index, len(self.rounds) - 1)
        self.index += 1
        return self.rounds[round_index][: len(images)]
