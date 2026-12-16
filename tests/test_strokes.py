"""Vector stroke document parsing, validation, and JSON round trips."""

from __future__ import annotations

import unittest

from ink2text.recognition.strokes import DocumentError, InkDocument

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

    def test_rejects_non_finite_points(self):
        payload = make_document(make_stroke("s1", 10, 20, 30, 40)).to_json()
        payload["strokes"][0]["points"][0][0] = float("nan")
        with self.assertRaises(DocumentError):
            InkDocument.from_json(payload)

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


if __name__ == "__main__":
    unittest.main()
