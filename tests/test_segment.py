"""Stroke geometry -> lines, character clusters, and inferred spaces."""

from __future__ import annotations

import unittest

from ink2text.recognition.segment import (
    DEFAULT_CHAR_GAP_RATIO,
    DEFAULT_LINE_GAP_RATIO,
    DEFAULT_SPACE_RATIO,
    quote_mark_box,
    quote_pair_compatible,
    segment,
)
from ink2text.recognition.strokes import BBox, Stroke

from _helpers import make_document, make_polyline, make_stroke


def _hi_strokes():
    """A two-stroke ``h`` beside a dotted ``i`` at normal handwriting spacing."""
    return [
        make_stroke("h-stem", 23, 10, 23, 92),
        make_polyline(
            "h-hump",
            [(23, 56), (31, 44), (41, 40), (52, 45), (57, 58), (57, 92)],
        ),
        make_stroke("i-stem", 77, 48, 77, 92),
        make_stroke("i-dot", 77, 28, 77, 30),
    ]


def _hello_strokes():
    """Lowercase ``hello`` with 11-14 px gaps between letters."""
    return [
        make_stroke("h-stem", 23, 10, 23, 92),
        make_polyline(
            "h-hump",
            [(23, 56), (31, 44), (41, 40), (52, 45), (57, 58), (57, 92)],
        ),
        make_polyline(
            "e",
            [(76, 66), (94, 66), (94, 50), (86, 41), (77, 46), (76, 63), (84, 80), (94, 76)],
        ),
        make_stroke("l1", 114, 10, 114, 92),
        make_stroke("l2", 134, 10, 134, 92),
        make_polyline(
            "o",
            [(154, 62), (161, 47), (170, 44), (178, 54), (176, 74), (164, 85), (151, 76), (154, 62)],
        ),
    ]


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

    def test_close_letters_segment_separately_by_default(self):
        lines = segment(make_document(*_hello_strokes()))

        self.assertEqual(len(lines), 1)
        self.assertEqual(
            [character.id for character in lines[0].characters],
            [
                "c:h-hump,h-stem",
                "c:e",
                "c:l1",
                "c:l2",
                "c:o",
            ],
        )
        self.assertTrue(all(not character.space_before for character in lines[0].characters))

    def test_quote_pair_strokes_group_into_one_cluster(self):
        for center_gap in (12, 20):
            with self.subTest(center_gap=center_gap):
                document = make_document(
                    make_stroke("q1", 200, 100, 200, 124, width=6),
                    make_stroke(
                        "q2", 200 + center_gap, 100, 200 + center_gap, 124, width=6
                    ),
                )
                lines = segment(document)
                self.assertEqual(len(lines), 1)
                self.assertEqual(
                    [character.id for character in lines[0].characters],
                    ["c:q1,q2"],
                )

    def test_full_height_stems_are_not_grouped_as_quotes(self):
        lines = segment(
            make_document(
                make_stroke("l1", 200, 10, 200, 90, width=6),
                make_stroke("l2", 212, 10, 212, 90, width=6),
            )
        )
        self.assertEqual(len(lines), 1)
        self.assertEqual(
            [character.id for character in lines[0].characters],
            ["c:l1", "c:l2"],
        )

    def test_period_does_not_merge_into_preceding_letter_or_descender(self):
        for label, y1, y2 in (("letter", 40, 90), ("descender", 50, 120)):
            with self.subTest(label=label):
                document = make_document(
                    make_stroke(label, 100, y1, 100, y2),
                    make_stroke("dot", 109, 89, 109, 89),
                )
                lines = segment(document)
                self.assertEqual(len(lines), 1)
                self.assertEqual(
                    [character.id for character in lines[0].characters],
                    [f"c:{label}", "c:dot"],
                )

    def test_offset_dot_above_stem_still_joins(self):
        lines = segment(
            make_document(
                make_stroke("i-stem", 100, 45, 100, 90),
                make_stroke("i-dot", 109, 30, 109, 30),
            )
        )
        self.assertEqual(len(lines), 1)
        self.assertEqual(
            [character.id for character in lines[0].characters],
            ["c:i-dot,i-stem"],
        )

    def test_apostrophe_beside_ascender_stays_separate(self):
        lines = segment(
            make_document(
                make_stroke("l", 100, 10, 100, 90),
                make_stroke("tick", 109, 35, 109, 47, width=6),
            )
        )
        self.assertEqual(len(lines), 1)
        self.assertEqual(
            [character.id for character in lines[0].characters],
            ["c:l", "c:tick"],
        )

    def test_multi_stroke_letters_join_while_neighbours_split(self):
        lines = segment(make_document(*_hi_strokes()))

        self.assertEqual(len(lines), 1)
        characters = lines[0].characters
        self.assertEqual(
            [character.id for character in characters],
            ["c:h-hump,h-stem", "c:i-dot,i-stem"],
        )
        self.assertAlmostEqual(characters[1].gap_before, 14.0)

    def test_cluster_ids_escape_delimiters_without_collisions(self):
        lines = segment(
            make_document(
                make_stroke("a", 10, 10, 10, 90),
                make_stroke("b", 16, 10, 16, 90),
                make_stroke("a,b", 80, 10, 80, 90),
                make_stroke("a%2Cb", 150, 10, 150, 90),
                make_stroke("a:b", 220, 10, 220, 90),
            )
        )

        self.assertEqual(len(lines), 1)
        self.assertEqual(
            [character.id for character in lines[0].characters],
            ["c:a,b", "c:a%2Cb", "c:a%252Cb", "c:a%3Ab"],
        )

    def test_default_segmentation_ratios_are_centralised(self):
        lines = segment(
            make_document(
                make_stroke("a", 10, 10, 10, 90),
                make_stroke("b", 100, 10, 100, 90),
                make_stroke("c", 10, 200, 10, 280),
            )
        )

        self.assertEqual(len(lines), 2)
        self.assertEqual(DEFAULT_SPACE_RATIO, 0.60)
        self.assertEqual(DEFAULT_CHAR_GAP_RATIO, 0.06)
        self.assertEqual(DEFAULT_LINE_GAP_RATIO, 0.45)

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

    def test_rejects_negative_and_non_finite_ratios(self):
        document = make_document(make_stroke("a", 10, 10, 10, 90))
        for name in ("space_ratio", "char_gap_ratio", "line_gap_ratio"):
            for value in (-0.01, float("nan"), float("inf"), float("-inf")):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        segment(document, **{name: value})

        self.assertEqual(len(segment(document, space_ratio=0, char_gap_ratio=0, line_gap_ratio=0)), 1)

    def test_empty_document(self):
        self.assertEqual(segment(make_document()), [])

    def test_quote_mark_box_checks_height_and_upright_shape(self):
        stroke = Stroke("tick", points=[], width=6)
        self.assertTrue(quote_mark_box(BBox(0, 0, 2, 20), stroke))
        self.assertTrue(quote_mark_box(BBox(0, 0, 0, 20), stroke))
        self.assertFalse(quote_mark_box(BBox(0, 0, 2, 10), stroke))
        self.assertFalse(quote_mark_box(BBox(0, 0, 2, 43), stroke))
        self.assertFalse(quote_mark_box(BBox(0, 0, 30, 20), stroke))

    def test_pointless_strokes_are_ignored_and_single_points_form_clusters(self):
        document = make_document(
            Stroke("empty", points=[], width=3),
            make_stroke("dot", 10, 10, 10, 10),
            make_stroke("bar", 100, 10, 100, 90),
        )
        lines = segment(document)
        self.assertEqual(len(lines), 1)
        characters = lines[0].characters
        self.assertEqual([character.id for character in characters], ["c:dot", "c:bar"])
        self.assertFalse(characters[0].space_before)
        self.assertTrue(characters[1].space_before)

    def test_quote_pair_compatible_requires_matching_height_and_upper_position(self):
        upper_left = BBox(0, 10, 6, 32)
        upper_right = BBox(12, 12, 18, 31)
        line = BBox(0, 0, 100, 100)
        self.assertTrue(quote_pair_compatible(upper_left, upper_right, line))
        self.assertFalse(
            quote_pair_compatible(upper_left, BBox(12, 10, 18, 60), line)
        )
        self.assertFalse(
            quote_pair_compatible(upper_left, BBox(12, 29, 18, 50), line)
        )
        baseline_left = BBox(0, 82, 6, 100)
        baseline_right = BBox(12, 83, 18, 99)
        self.assertFalse(quote_pair_compatible(baseline_left, baseline_right, line))


if __name__ == "__main__":
    unittest.main()
