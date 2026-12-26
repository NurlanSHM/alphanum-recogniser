"""Rendering of character clusters and full documents."""

from __future__ import annotations

import unittest
from unittest import mock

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

    def test_cluster_rejects_invalid_size_and_padding(self):
        cluster = segment(make_document(make_stroke("a", 10, 10, 10, 90)))[0].characters[0]
        for size, padding in (
            (64, -1),
            (64, 32),
            (64, 40),
            (True, 2),
            (64, True),
            (64.0, 2),
        ):
            with self.subTest(size=size, padding=padding):
                with self.assertRaises(ValueError):
                    render_cluster(cluster, size=size, padding=padding)

    def test_cluster_rejects_oversized_source_span_before_allocation(self):
        cluster = segment(
            make_document(make_stroke("a", 0, 0, 1_000_000, 1_000_000))
        )[0].characters[0]
        with mock.patch("ink2text.recognition.render.Image.new") as image_new:
            with self.assertRaises(ValueError):
                render_cluster(cluster)
        image_new.assert_not_called()

    def test_document_rejects_invalid_scale(self):
        document = make_document(make_stroke("a", 10, 10, 20, 20))
        for scale in (0, -1, float("nan"), float("inf"), True, "1"):
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError):
                    render_document(document, scale=scale)


if __name__ == "__main__":
    unittest.main()
