"""Loopback HTTP bridge: handshake auth, health/version, and recognition routes."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from ink2text.bridge import create_server
from ink2text.recognition.engine import Engine

from _helpers import FakeClassifier, make_document, make_stroke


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


if __name__ == "__main__":
    unittest.main()
