"""Rendering of character clusters and full documents."""

from __future__ import annotations

import unittest

from ink2text.recognition.render import render_cluster, render_document
from ink2text.recognition.segment import segment

from _helpers import make_document, make_stroke


class RenderTests(unittest.TestCase):
    def test_cluster_crop_size_and_content(self):
        cluster = segment(make_document(make_stroke("a", 10, 10, 10, 90)))[0].characters[0]
        image = render_cluster(cluster)

        self.assertEqual(image.size, (64, 64))
        self.assertIsNotNone(image.getbbox())

    def test_document_export_size(self):
        image = render_document(make_document(make_stroke("a", 10, 10, 20, 20)))

        self.assertEqual(image.size, (400, 300))
        self.assertIsNotNone(image.getbbox())


if __name__ == "__main__":
    unittest.main()
