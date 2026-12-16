"""Stroke geometry -> lines, character clusters, and inferred spaces."""

from __future__ import annotations

import unittest

from ink2text.recognition.segment import segment

from _helpers import make_document, make_stroke


class SegmentationTests(unittest.TestCase):
    def test_two_characters_without_space(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 50, 10, 50, 90),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].characters), 2)
        self.assertFalse(lines[0].characters[1].space_before)

    def test_wide_gap_becomes_space(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 100, 90),
        )
        lines = segment(document)

        self.assertEqual(len(lines[0].characters), 2)
        self.assertTrue(lines[0].characters[1].space_before)

    def test_dot_above_stem_stays_one_character(self):
        document = make_document(
            make_stroke("stem", 10, 40, 10, 90),
            make_stroke("dot", 10, 22, 10, 22),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].characters), 1)

    def test_crossbar_joins_two_stems(self):
        document = make_document(
            make_stroke("left", 10, 10, 10, 90),
            make_stroke("right", 50, 10, 50, 90),
            make_stroke("bar", 10, 50, 50, 50),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].characters), 1)

    def test_two_lines(self):
        document = make_document(
            make_stroke("top", 10, 10, 10, 90),
            make_stroke("bottom", 10, 200, 10, 280),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 2)
        self.assertLess(lines[0].bbox.y1, lines[1].bbox.y1)

    def test_empty_document(self):
        self.assertEqual(segment(make_document()), [])


if __name__ == "__main__":
    unittest.main()
