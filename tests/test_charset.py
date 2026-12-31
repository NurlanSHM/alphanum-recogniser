"""Character-set contract: 95 printable ASCII slots and geometry-inferred space."""

from __future__ import annotations

import unittest

from ink2text.recognition.charset import (
    CLASSES,
    CONFUSION_PARTNERS,
    CONFUSION_SETS,
    NUM_CLASSES,
    is_predictable,
    is_printable,
)


class CharsetTests(unittest.TestCase):
    def test_printable_ascii_classes(self):
        self.assertEqual(NUM_CLASSES, 95)
        self.assertEqual(CLASSES[0], " ")
        self.assertEqual(CLASSES[-1], "~")
        self.assertNotIn("\n", CLASSES)
        self.assertEqual(len(set(CLASSES)), 95)

    def test_prediction_excludes_space(self):
        self.assertFalse(is_predictable(" "))
        self.assertTrue(is_predictable("A"))
        self.assertFalse(is_predictable("\n"))

    def test_is_printable_requires_exactly_one_printable_ascii_character(self):
        for char in (" ", "!", "A", "z", "~"):
            with self.subTest(char=char):
                self.assertTrue(is_printable(char))
        for value in ("", "AB", "\n", "\t", "\x7f", "é"):
            with self.subTest(value=value):
                self.assertFalse(is_printable(value))

    def test_confusion_groups_are_unique_and_reciprocal(self):
        members = [char for group in CONFUSION_SETS for char in group]
        self.assertEqual(len(members), len(set(members)))
        self.assertEqual(set(CONFUSION_PARTNERS), set(members))
        for group in CONFUSION_SETS:
            for char in group:
                with self.subTest(group=group, char=char):
                    self.assertNotIn(char, CONFUSION_PARTNERS[char])
                    self.assertEqual(
                        CONFUSION_PARTNERS[char],
                        frozenset(group) - {char},
                    )


if __name__ == "__main__":
    unittest.main()
