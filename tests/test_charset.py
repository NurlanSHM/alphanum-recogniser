"""Character-set contract: 95 printable ASCII slots and geometry-inferred space."""

from __future__ import annotations

import unittest

from ink2text.recognition.charset import CLASSES, NUM_CLASSES, is_predictable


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


if __name__ == "__main__":
    unittest.main()
