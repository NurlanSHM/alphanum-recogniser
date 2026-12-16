"""Tests for the Ink2Text core, bridge, and segmentation foundation."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from PIL import Image

from ink2text import support
from ink2text.bridge import create_server
from ink2text.charset import CLASSES, NUM_CLASSES, is_predictable
from ink2text.decode import ContextModel, LockStore, decode, normalize_candidates
from ink2text.engine import Engine, RecognitionOptions, UnavailableClassifier
from ink2text.render import render_cluster, render_document
from ink2text.segment import segment
from ink2text.strokes import DocumentError, InkDocument, Point, Stroke


def make_stroke(
    stroke_id: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: float = 6.0,
) -> Stroke:
    return Stroke(stroke_id, [Point(x1, y1), Point(x2, y2)], width)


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

    def predict(self, images: list[Image.Image]) -> list[list[tuple[str, float]]]:
        if not self.rounds:
            return [[] for _ in images]
        round_index = min(self.index, len(self.rounds) - 1)
        self.index += 1
        return self.rounds[round_index][: len(images)]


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


class DecodeTests(unittest.TestCase):
    def test_normalize_filters_and_deduplicates(self):
        candidates = normalize_candidates(
            [("O", 0.6), ("0", 0.4), (" ", 0.99), ("O", 0.7), ("!", 0.2)],
            top_k=3,
        )

        self.assertEqual(candidates, [("O", 0.7), ("0", 0.4), ("!", 0.2)])

    def test_digit_context_prefers_zero(self):
        candidates = [
            [("O", 0.6), ("0", 0.4)],
            [("1", 0.99)],
        ]
        result = decode(candidates, context=ContextModel())

        self.assertEqual(result, ["0", "1"])

    def test_word_context_prefers_dictionary(self):
        candidates = [
            [("e", 0.55), ("c", 0.5)],
            [("a", 0.9)],
            [("t", 0.9)],
        ]
        result = decode(candidates, context=ContextModel(frozenset({"cat"})))

        self.assertEqual(result, ["c", "a", "t"])

    def test_locked_candidate_is_forced(self):
        result = decode([[("O", 0.99)]], locked={0: "0"})

        self.assertEqual(result, ["0"])

    def test_lock_store_locks_then_reports_stale(self):
        store = LockStore(threshold=0.95, stable_frames=2)

        self.assertEqual(store.observe("c1", "H", 0.99), ("H", False, False))
        self.assertEqual(store.observe("c1", "H", 0.99), ("H", True, False))
        self.assertEqual(store.locked_char("c1"), "H")

        char, locked, stale = store.observe(
            "c1", "H", 0.0, evidence_char="A", evidence_confidence=0.99
        )
        self.assertEqual(char, "H")
        self.assertTrue(locked)
        self.assertTrue(stale)

        store.release("c1")
        self.assertFalse(store.is_locked("c1"))

    def test_lock_store_requires_stability(self):
        store = LockStore(threshold=0.95, stable_frames=2)

        store.observe("c1", "H", 0.99)
        store.observe("c1", "A", 0.99)
        _, locked, _ = store.observe("c1", "A", 0.99)

        self.assertTrue(locked)

    def test_lock_store_threshold(self):
        store = LockStore(threshold=0.95, stable_frames=1)

        _, locked, _ = store.observe("c1", "H", 0.94)

        self.assertFalse(locked)


class EngineTests(unittest.TestCase):
    def test_single_character_is_locked(self):
        engine = Engine(FakeClassifier([[("H", 0.99)]]))
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        result = engine.recognize(document, RecognitionOptions(stable_frames=1))

        self.assertEqual(result.text, "H")
        self.assertTrue(result.lines[0].characters[0].locked)

    def test_space_and_line_breaks(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90),
            make_stroke("b", 100, 10, 100, 90),
            make_stroke("c", 10, 200, 10, 280),
        )
        engine = Engine(FakeClassifier([[("H", 0.99)], [("i", 0.98)], [("!", 0.97)]]))

        result = engine.recognize(document, RecognitionOptions(stable_frames=1))

        self.assertEqual(result.text, "H i\n!")

    def test_locked_character_survives_new_evidence(self):
        document = make_document(make_stroke("a", 10, 10, 10, 90))
        classifier = FakeClassifier(
            [[("H", 0.99)]],
            [[("A", 0.99)]],
            [[("A", 0.99)]],
        )
        engine = Engine(classifier, lock_store=LockStore(threshold=0.95, stable_frames=1))

        first = engine.recognize(document)
        second = engine.recognize(document)

        self.assertEqual(first.text, "H")
        self.assertEqual(second.text, "H")
        self.assertTrue(second.lines[0].characters[0].stale)

    def test_document_ids_isolate_locks(self):
        first_document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="first"
        )
        second_document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="second"
        )
        classifier = FakeClassifier([[("H", 0.99)]], [[("A", 0.99)]])
        engine = Engine(classifier, lock_store=LockStore(threshold=0.95, stable_frames=1))

        first = engine.recognize(first_document)
        second = engine.recognize(second_document)

        self.assertEqual(first.text, "H")
        self.assertEqual(second.text, "A")

    def test_unavailable_classifier_warns(self):
        engine = Engine(UnavailableClassifier())
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        result = engine.recognize(document)

        self.assertIn("recognition model is not loaded", result.warnings)
        self.assertIn("no model candidates", " ".join(result.warnings))
        self.assertEqual(result.text, "?")

    def test_options_validation(self):
        with self.assertRaises(ValueError):
            RecognitionOptions(top_k=0)
        with self.assertRaises(ValueError):
            RecognitionOptions(lock_threshold=1.5)
        with self.assertRaises(ValueError):
            RecognitionOptions.from_dict({"unknown": True})
        with self.assertRaises(ValueError):
            RecognitionOptions.from_dict({"top_k": 0})

    def test_result_json_shape(self):
        engine = Engine(FakeClassifier([[("H", 0.99)]]))
        document = make_document(make_stroke("a", 10, 10, 10, 90))

        payload = engine.recognize(document).to_json()

        self.assertEqual(payload["protocol"], 1)
        self.assertEqual(payload["text"], "H")
        self.assertEqual(payload["lines"][0]["characters"][0]["char"], "H")
        self.assertIn("bbox", payload["lines"][0])


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(FakeClassifier([[("H", 0.99)]]))
        self.server = create_server(self.engine, token="test-token")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = int(self.server.server_address[1])
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, path, *, token="test-token", data=None):
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(
            self.base + path,
            data=data,
            headers=headers,
            method="POST" if data is not None else "GET",
        )
        return urllib.request.urlopen(request, timeout=5)

    def test_health_and_version(self):
        with self._request("/v1/health") as response:
            payload = json.load(response)
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["model"])

        with self._request("/v1/version") as response:
            payload = json.load(response)
        self.assertEqual(payload["protocol"], 1)

    def test_requires_token(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/health", token=None)
        self.assertEqual(caught.exception.code, 401)
        caught.exception.close()

    def test_recognize(self):
        document = make_document(make_stroke("a", 10, 10, 10, 90)).to_json()
        body = json.dumps(document).encode("utf-8")

        with self._request("/v1/recognize", data=body) as response:
            payload = json.load(response)

        self.assertEqual(payload["text"], "H")
        self.assertEqual(payload["lines"][0]["characters"][0]["char"], "H")

    def test_rejects_invalid_json(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/recognize", data=b"{not json")
        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()

    def test_rejects_bad_document(self):
        body = json.dumps({"canvas": {"width": -1, "height": 10}}).encode("utf-8")

        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/recognize", data=body)

        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()


class SupportTests(unittest.TestCase):
    def test_unset_donation_link_is_hidden(self):
        with mock.patch.object(support, "DONATE_URL", ""):
            self.assertIsNone(support.donate_url())
            self.assertFalse(support.open_donate_page())

    def test_donation_link_opens_browser(self):
        with mock.patch.object(support, "DONATE_URL", "https://example.com/support"):
            with mock.patch.object(support.webbrowser, "open", return_value=True) as opened:
                self.assertTrue(support.open_donate_page())
        opened.assert_called_once()

    def test_invalid_donation_link_is_rejected(self):
        with mock.patch.object(support, "DONATE_URL", "example.com"):
            with self.assertRaises(ValueError):
                support.donate_url()


if __name__ == "__main__":
    unittest.main()
