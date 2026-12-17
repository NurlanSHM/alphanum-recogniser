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

    def test_tiny_overlap_between_slanted_neighbours_does_not_merge(self):
        document = make_document(
            make_stroke("first", 10, 90, 40, 10),
            make_stroke("second", 42, 90, 72, 10),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].characters), 2)

    def test_touching_diagonal_strokes_still_form_one_character(self):
        document = make_document(
            make_stroke("v-left", 10, 10, 30, 80),
            make_stroke("v-right", 30, 80, 50, 10),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].characters), 1)

    def test_crossing_strokes_form_one_character(self):
        document = make_document(
            make_stroke("slash", 10, 90, 40, 10),
            make_stroke("backslash", 40, 90, 10, 10),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].characters), 1)

    def test_offset_dot_still_joins_stem(self):
        document = make_document(
            make_stroke("stem", 10, 40, 10, 90),
            make_stroke("dot", 14, 22, 14, 22),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].characters), 1)

    def test_closely_spaced_lines_do_not_chain(self):
        document = make_document(
            make_stroke("line1", 10, 10, 10, 90),
            make_stroke("line2", 10, 100, 10, 180),
            make_stroke("line3", 10, 190, 10, 270),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].bbox.y2 < lines[1].bbox.y1)
        self.assertTrue(lines[1].bbox.y2 < lines[2].bbox.y1)

    def test_ascender_descender_near_miss_does_not_merge_lines(self):
        document = make_document(
            make_stroke("l1-main", 10, 10, 10, 90),
            make_stroke("l1-descender", 10, 60, 10, 110),
            make_stroke("l2-ascender", 10, 114, 10, 180),
            make_stroke("l2-main", 10, 120, 10, 200),
        )
        lines = segment(document)

        self.assertEqual(len(lines), 2)
        self.assertEqual(len(lines[0].characters), 1)
        self.assertEqual(len(lines[1].characters), 1)

    def test_empty_document(self):
        self.assertEqual(segment(make_document()), [])


if __name__ == "__main__":
    unittest.main()
