"""Vector stroke document parsing, validation, and JSON round trips."""

from __future__ import annotations

import unittest

from ink2text.recognition.strokes import BBox, DocumentError, InkDocument, Stroke

from _helpers import make_document, make_stroke


class DocumentTests(unittest.TestCase):
    def test_round_trip(self):
        original = make_document(make_stroke("s1", 10, 20, 30, 40))
        clone = InkDocument.from_json(original.to_json())

        self.assertEqual(clone.width, original.width)
        self.assertEqual(clone.height, original.height)
        self.assertEqual(clone.brush_size, original.brush_size)
        self.assertEqual(len(clone.strokes), 1)
        self.assertEqual(clone.strokes[0].points[0].x, 10)

    def test_empty_document_is_valid(self):
        document = InkDocument.from_json({"canvas": {"width": 10, "height": 10}})
        self.assertEqual(document.strokes, [])

    def test_bbox_normalises_edges_and_exposes_geometry_helpers(self):
        box = BBox(30, 50, 10, 20)
        self.assertEqual((box.x1, box.y1, box.x2, box.y2), (10, 20, 30, 50))
        self.assertEqual((box.width, box.height), (20, 30))
        self.assertEqual((box.center_x, box.center_y), (20, 35))
        self.assertEqual(box.to_list(), [10, 20, 20, 30])

        other = BBox(25, 5, 40, 25)
        union = box.union(other)
        self.assertEqual((union.x1, union.y1, union.x2, union.y2), (10, 5, 40, 50))
        self.assertTrue(box.overlaps_x(other))
        self.assertTrue(box.overlaps_y(other))
        self.assertEqual(box.gap_x(BBox(35, 0, 40, 10)), 5)
        self.assertLess(box.gap_x(other), 0)

    def test_stroke_bounds_include_brush_width_and_empty_stroke_has_none(self):
        stroke = Stroke("s", points=[], width=4)
        self.assertIsNone(stroke.bounds)

        parsed = InkDocument.from_json(
            {
                "canvas": {"width": 100, "height": 100},
                "strokes": [{"id": "dot", "width": 2, "points": [[10, 20]]}],
            }
        )
        self.assertEqual(parsed.strokes[0].bounds, BBox(9, 19, 11, 21))

    def test_rejects_non_finite_points(self):
        payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
        payload["strokes"][0]["points"][0][0] = float("nan")
        with self.assertRaises(DocumentError):
            InkDocument.from_json(payload)

    def test_optional_point_timestamps_round_trip_and_null_timestamp_is_omitted(self):
        payload = {
            "document_id": "timed",
            "canvas": {"width": 200, "height": 100},
            "brush": {"size": 3},
            "strokes": [
                {
                    "id": "s1",
                    "points": [[10, 20, 1.5], [30, 40, None]],
                }
            ],
        }
        document = InkDocument.from_json(payload)
        self.assertEqual(document.document_id, "timed")
        self.assertEqual(document.brush_size, 3)
        self.assertEqual(document.strokes[0].width, 3)
        self.assertEqual(document.strokes[0].points[0].t, 1.5)
        self.assertIsNone(document.strokes[0].points[1].t)

        exported = document.to_json()
        self.assertEqual(exported["strokes"][0]["points"], [[10.0, 20.0, 1.5], [30.0, 40.0]])
        self.assertEqual(InkDocument.from_json(exported).to_json(), exported)

    def test_rejects_non_finite_timestamps_and_invalid_brush_and_canvas_values(self):
        base = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
        for timestamp in (float("nan"), float("inf"), "1"):
            payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
            payload["strokes"][0]["points"][0].append(timestamp)
            with self.subTest(timestamp=timestamp):
                with self.assertRaisesRegex(DocumentError, r"points\[0\]\.t"):
                    InkDocument.from_json(payload)

        for field, value in (
            ("width", True),
            ("width", 1_000_000),
            ("height", "10"),
        ):
            payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
            payload["canvas"][field] = value
            with self.subTest(canvas=field, value=value):
                with self.assertRaises(DocumentError):
                    InkDocument.from_json(payload)

        for brush in ({"size": 0}, {"size": True}, {"size": 1_000_000}):
            payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
            payload["brush"] = brush
            with self.subTest(brush=brush):
                with self.assertRaises(DocumentError):
                    InkDocument.from_json(payload)

        payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
        payload["strokes"][0]["width"] = 0
        with self.assertRaises(DocumentError):
            InkDocument.from_json(payload)
        self.assertEqual(InkDocument.from_json(base).width, 400)

    def test_rejects_duplicate_ids(self):
        payload = make_document(
            make_stroke("same", 10, 20, 30, 40),
            make_stroke("same", 50, 20, 70, 40),
        ).to_json()
        with self.assertRaises(DocumentError):
            InkDocument.from_json(payload)

    def test_rejects_bad_canvas(self):
        with self.assertRaises(DocumentError):
            InkDocument.from_json({"canvas": {"width": 0, "height": 10}})
        with self.assertRaises(DocumentError):
            InkDocument.from_json({"canvas": {"width": 10}})
        with self.assertRaises(DocumentError):
            InkDocument.from_json({"canvas": {"width": 10, "height": 10}, "strokes": [{}]})

    def test_rejects_non_string_stroke_ids_and_extra_point_elements(self):
        for bad_id in (123, None, True, 1.5):
            payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
            payload["strokes"][0]["id"] = bad_id
            with self.subTest(bad_id=bad_id):
                with self.assertRaisesRegex(DocumentError, "id must be a string"):
                    InkDocument.from_json(payload)

        payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
        payload["strokes"][0]["points"][0] = [10, 20, 30, 40]
        with self.assertRaisesRegex(DocumentError, r"must be \[x, y\] or \[x, y, t\]"):
            InkDocument.from_json(payload)

        payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
        del payload["strokes"][0]["id"]
        self.assertEqual(InkDocument.from_json(payload).strokes[0].id, "s0")

    def test_accepts_exact_canvas_brush_and_stroke_width_limits(self):
        payload = {
            "document_id": "limits",
            "canvas": {"width": 100_000, "height": 100_000},
            "brush": {"size": 1_000},
            "strokes": [
                {"id": "s1", "width": 1_000, "points": [[0, 0], [100_000, 100_000]]}
            ],
        }
        document = InkDocument.from_json(payload)
        self.assertEqual((document.width, document.height), (100_000, 100_000))
        self.assertEqual(document.brush_size, 1_000)
        self.assertEqual(document.strokes[0].width, 1_000)

        for field, limit in (("width", 100_000), ("height", 100_000)):
            payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
            payload["canvas"][field] = limit + 0.5
            with self.assertRaisesRegex(DocumentError, "canvas must be at most"):
                InkDocument.from_json(payload)

        payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
        payload["brush"]["size"] = 1_000.5
        with self.assertRaisesRegex(DocumentError, "brush.size must be at most"):
            InkDocument.from_json(payload)

        payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
        payload["strokes"][0]["width"] = 1_000.5
        with self.assertRaisesRegex(DocumentError, r"strokes\[0\]\.width must be at most"):
            InkDocument.from_json(payload)

    def test_rejects_structural_shape_errors_with_field_paths(self):
        canvas = {"width": 10, "height": 10}
        cases = [
            ([], "request must be a JSON object"),
            ({"document_id": 7, "canvas": canvas}, "document_id must be a string"),
            ({"canvas": []}, "canvas must be an object"),
            ({"canvas": canvas, "brush": []}, "brush must be an object"),
            ({"canvas": canvas, "strokes": {}}, "strokes must be an array"),
            ({"canvas": canvas, "strokes": ["bad"]}, r"strokes\[0\] must be an object"),
            (
                {"canvas": canvas, "strokes": [{"id": "", "points": [[0, 0]]}]},
                r"strokes\[0\]\.id must not be empty",
            ),
            (
                {"canvas": canvas, "strokes": [{"id": "s", "points": []}]},
                r"strokes\[0\]\.points must be a non-empty array",
            ),
            (
                {"canvas": canvas, "strokes": [{"id": "s", "points": [[1]]}]},
                r"strokes\[0\]\.points\[0\] must be \[x, y\]",
            ),
        ]
        for payload, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(DocumentError, message):
                    InkDocument.from_json(payload)

        null_brush = InkDocument.from_json(
            {"canvas": {"width": 10, "height": 10}, "brush": None}
        )
        self.assertEqual(null_brush.brush_size, 1.0)


if __name__ == "__main__":
    unittest.main()
