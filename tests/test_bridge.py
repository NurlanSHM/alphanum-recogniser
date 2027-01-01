"""Loopback HTTP bridge: handshake auth, health/version, and recognition routes."""

from __future__ import annotations

import http.client
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from ink2text import bridge
from ink2text.bridge import create_server, stdio_serve
from ink2text.recognition.engine import Engine
from ink2text.version import DISPLAY_NAME, PROTOCOL_VERSION, __version__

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

    def _request(self, path, *, token="test-token", data=None, method=None):
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(
            self.base + path,
            data=data,
            headers=headers,
            method=method or ("POST" if data is not None else "GET"),
        )
        return urllib.request.urlopen(request, timeout=5)

    def test_health_and_version(self):
        with self._request("/v1/health") as response:
            payload = json.load(response)
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["model"])

        with self._request("/v1/version") as response:
            payload = json.load(response)
        self.assertEqual(payload["protocol"], PROTOCOL_VERSION)
        self.assertEqual(payload["display"], DISPLAY_NAME)
        self.assertEqual(payload["version"], __version__)

    def test_unknown_routes_return_404(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/missing")
        self.assertEqual(caught.exception.code, 404)
        caught.exception.close()

        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/missing", data=b"{}")
        self.assertEqual(caught.exception.code, 404)
        caught.exception.close()

    def test_rejects_non_loopback_bind(self):
        with self.assertRaises(ValueError):
            create_server(self.engine, host="0.0.0.0")

    def test_requires_token(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/health", token=None)
        self.assertEqual(caught.exception.code, 401)
        caught.exception.close()

    def test_requires_exact_bearer_token_and_allows_open_local_server(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/health", token="wrong-token")
        self.assertEqual(caught.exception.code, 401)
        caught.exception.close()

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(
                "GET", "/v1/version", headers={"Authorization": "Basic test-token"}
            )
            response = connection.getresponse()
            self.assertEqual(response.status, 401)
            self.assertEqual(json.loads(response.read()), {"error": "unauthorized"})
        finally:
            connection.close()

        server = create_server(self.engine)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/v1/health"
            with urllib.request.urlopen(url, timeout=5) as response:
                payload = json.load(response)
            self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_recognize(self):
        document = make_document(make_stroke("a", 10, 10, 10, 90)).to_json()
        body = json.dumps(document).encode("utf-8")

        with self._request("/v1/recognize", data=body) as response:
            payload = json.load(response)

        self.assertEqual(payload["text"], "H")
        self.assertEqual(payload["lines"][0]["characters"][0]["char"], "H")

    def test_recognition_failure_returns_500_and_server_keeps_serving(self):
        body = json.dumps(
            make_document(make_stroke("a", 10, 10, 10, 90)).to_json()
        ).encode("utf-8")
        stderr = io.StringIO()

        with (
            mock.patch.object(
                self.engine, "recognize", side_effect=RuntimeError("boom")
            ),
            redirect_stderr(stderr),
            self.assertRaises(urllib.error.HTTPError) as caught,
        ):
            self._request("/v1/recognize", data=body)

        self.assertEqual(caught.exception.code, 500)
        self.assertEqual(
            json.load(caught.exception), {"error": "recognition failed"}
        )
        caught.exception.close()
        self.assertIn("RuntimeError: boom", stderr.getvalue())

        with self._request("/v1/health") as response:
            self.assertEqual(json.load(response)["status"], "ok")

    def test_lock_and_unlock_override_recognition(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="doc-1"
        ).to_json()
        lock_body = json.dumps(
            {"document_id": "doc-1", "character_id": "c:a", "char": "0"}
        ).encode("utf-8")

        with self._request("/v1/lock", data=lock_body) as response:
            locked_payload = json.load(response)
        self.assertEqual(locked_payload["locked"], True)
        self.assertEqual(locked_payload["char"], "0")

        with self._request("/v1/recognize", data=json.dumps(document).encode("utf-8")) as response:
            updated = json.load(response)
        self.assertEqual(updated["text"], "0")
        self.assertTrue(updated["lines"][0]["characters"][0]["locked"])
        self.assertFalse(updated["lines"][0]["characters"][0]["stale"])

        unlock_body = json.dumps(
            {"document_id": "doc-1", "character_id": "c:a"}
        ).encode("utf-8")
        with self._request("/v1/unlock", data=unlock_body) as response:
            unlocked_payload = json.load(response)
        self.assertEqual(unlocked_payload["locked"], False)

        with self._request("/v1/recognize", data=json.dumps(document).encode("utf-8")) as response:
            reverted = json.load(response)
        self.assertEqual(reverted["text"], "H")
        self.assertFalse(reverted["lines"][0]["characters"][0]["locked"])

    def test_lock_rejects_invalid_payloads(self):
        for body in (
            {"character_id": "", "char": "0"},
            {"character_id": "c:a", "char": " "},
            {"character_id": "c:a", "char": "AB"},
            {"character_id": "c:a", "char": 4},
            {"document_id": 4, "character_id": "c:a", "char": "0"},
        ):
            with self.subTest(body=body):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    self._request("/v1/lock", data=json.dumps(body).encode("utf-8"))
                self.assertEqual(caught.exception.code, 400)
                caught.exception.close()

    def test_unlock_rejects_invalid_payloads(self):
        for body in (
            {},
            {"document_id": 4, "character_id": "c:a"},
            {"document_id": "doc-1", "character_id": ""},
            {"document_id": "doc-1", "character_id": 4},
        ):
            with self.subTest(body=body):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    self._request("/v1/unlock", data=json.dumps(body).encode("utf-8"))
                self.assertEqual(caught.exception.code, 400)
                caught.exception.close()

    def test_lock_routes_enforce_identifier_length_limits(self):
        for path, body, message in (
            (
                "/v1/lock",
                {"document_id": "d" * 201, "character_id": "c:a", "char": "0"},
                "document_id must be at most 200 characters",
            ),
            (
                "/v1/lock",
                {"document_id": "doc", "character_id": "c" * 10_001, "char": "0"},
                "character_id is too long",
            ),
            (
                "/v1/unlock",
                {"document_id": "d" * 201, "character_id": "c:a"},
                "document_id must be at most 200 characters",
            ),
            (
                "/v1/unlock",
                {"document_id": "doc", "character_id": "c" * 10_001},
                "character_id is too long",
            ),
        ):
            with self.subTest(path=path, message=message):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    self._request(path, data=json.dumps(body).encode("utf-8"))
                self.assertEqual(caught.exception.code, 400)
                self.assertEqual(
                    json.load(caught.exception), {"error": message}
                )
                caught.exception.close()

        boundary = {"document_id": "d" * 200, "character_id": "c" * 10_000}
        with self._request(
            "/v1/unlock", data=json.dumps(boundary).encode("utf-8")
        ) as response:
            payload = json.load(response)
        self.assertEqual(payload["document_id"], boundary["document_id"])
        self.assertEqual(payload["character_id"], boundary["character_id"])
        self.assertFalse(payload["locked"])

    def test_lock_requires_token(self):
        body = json.dumps(
            {"character_id": "c:a", "char": "0"}
        ).encode("utf-8")
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/lock", token=None, data=body)
        self.assertEqual(caught.exception.code, 401)
        caught.exception.close()

    def test_rejects_invalid_json(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/recognize", data=b"{not json")
        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()

    def test_http_requires_object_bodies_and_matches_paths_without_query(self):
        for raw in (b"[]", b'"text"', b"123", b"null"):
            with self.subTest(raw=raw):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    self._request("/v1/recognize", data=raw)
                self.assertEqual(caught.exception.code, 400)
                self.assertEqual(
                    json.load(caught.exception),
                    {"error": "request must be a JSON object"},
                )
                caught.exception.close()

        with self._request("/v1/health?probe=1") as response:
            self.assertEqual(json.load(response)["status"], "ok")
        with self._request("/v1/version?cache=0") as response:
            self.assertEqual(json.load(response)["protocol"], PROTOCOL_VERSION)

    def test_http_auth_is_exact_case_insensitive_and_precedes_routing(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(
                "GET",
                "/v1/health",
                headers={"authorization": "Bearer test-token"},
            )
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["status"], "ok")
            connection.close()

            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            connection.request(
                "GET",
                "/v1/health",
                headers={"Authorization": "Bearer test-token "},
            )
            response = connection.getresponse()
            self.assertEqual(response.status, 401)
            self.assertEqual(json.loads(response.read()), {"error": "unauthorized"})
        finally:
            connection.close()

        for path, method, data in (
            ("/v1/health", "GET", None),
            ("/v1/missing", "GET", None),
            ("/v1/recognize", "POST", b"{}"),
            ("/v1/corrections", "DELETE", None),
        ):
            with self.subTest(method=method, path=path):
                request = urllib.request.Request(
                    self.base + path, data=data, method=method
                )
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(request, timeout=5)
                self.assertEqual(caught.exception.code, 401)
                caught.exception.close()

    def _raw_post(self, headers, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.putrequest("POST", "/v1/recognize", skip_accept_encoding=True)
            for name, value in headers.items():
                connection.putheader(name, value)
            connection.endheaders(body)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_http_validates_content_length_framing_and_size_limit(self):
        auth = {"Authorization": "Bearer test-token"}
        status, payload = self._raw_post(auth)
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"], "Content-Length is required")

        status, payload = self._raw_post({**auth, "Content-Length": "abc"})
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"], "Content-Length must be an integer")

        for length in ("0", "-1"):
            with self.subTest(length=length):
                status, payload = self._raw_post(
                    {**auth, "Content-Length": length}
                )
                self.assertEqual(status, 400)
                self.assertEqual(payload["error"], "request body is empty")

        status, payload = self._raw_post(
            {
                **auth,
                "Content-Length": str(bridge.MAX_REQUEST_BYTES + 1),
            }
        )
        self.assertEqual(status, 413)
        self.assertEqual(payload["error"], "request body is too large")

    def test_corrections_routes_report_and_clear_learning(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="doc-1"
        ).to_json()
        body = json.dumps(document).encode("utf-8")

        with self._request("/v1/recognize", data=body) as response:
            self.assertEqual(json.load(response)["text"], "H")

        lock_body = json.dumps(
            {"document_id": "doc-1", "character_id": "c:a", "char": "0"}
        ).encode("utf-8")
        with self._request("/v1/lock", data=lock_body):
            pass

        with self._request("/v1/corrections") as response:
            summary = json.load(response)
        self.assertEqual(summary["count"], 1)
        self.assertEqual(summary["characters"], [{"char": "0", "count": 1}])

        with self._request("/v1/corrections", method="DELETE") as response:
            cleared = json.load(response)
        self.assertEqual(cleared, {"count": 0, "characters": []})

        with self._request("/v1/corrections") as response:
            self.assertEqual(json.load(response)["count"], 0)

        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/corrections", token=None)
        self.assertEqual(caught.exception.code, 401)
        caught.exception.close()

        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/corrections", token=None, method="DELETE")
        self.assertEqual(caught.exception.code, 401)
        caught.exception.close()

        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/missing", method="DELETE")
        self.assertEqual(caught.exception.code, 404)
        caught.exception.close()

    def test_build_engine_uses_requested_corrections_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory" / "corrections.json"
            engine = bridge.build_engine(corrections_path=path)

        self.assertEqual(engine.corrections.path, path)
        self.assertIsInstance(engine.corrections, bridge.CorrectionMemory)

    def test_rejects_bad_document(self):
        body = json.dumps({"canvas": {"width": -1, "height": 10}}).encode("utf-8")

        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._request("/v1/recognize", data=body)

        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()

    def test_stdio_health_version_and_recognition(self):
        document = make_document(make_stroke("a", 10, 10, 10, 90)).to_json()
        requests = [
            json.dumps({"command": "health"}),
            json.dumps({"command": "version"}),
            json.dumps(document),
            "{not json",
        ]
        output = io.StringIO()

        with mock.patch("sys.stdin", io.StringIO("\n".join(requests) + "\n")):
            with redirect_stdout(output):
                stdio_serve(self.engine)

        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(responses), 4)
        self.assertEqual(responses[0]["status"], "ok")
        self.assertTrue(responses[0]["model"])
        self.assertEqual(responses[1]["display"], DISPLAY_NAME)
        self.assertEqual(responses[1]["version"], __version__)
        self.assertEqual(responses[2]["text"], "H")
        self.assertEqual(responses[3]["protocol"], PROTOCOL_VERSION)
        self.assertIn("error", responses[3])

    def test_stdio_skips_blank_lines_and_continues_after_bad_requests(self):
        requests = [
            "",
            "   \t",
            "[]",
            '"text"',
            "{}",
            json.dumps({"command": "not-a-command"}),
            json.dumps({"command": "health"}),
        ]
        output = io.StringIO()

        with mock.patch("sys.stdin", io.StringIO("\n".join(requests) + "\n")):
            with redirect_stdout(output):
                stdio_serve(self.engine)

        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(responses), 5)
        for response in responses[:4]:
            self.assertEqual(response["protocol"], PROTOCOL_VERSION)
            self.assertIn("error", response)
        self.assertEqual(responses[0]["error"], "request must be a JSON object")
        self.assertEqual(responses[1]["error"], "request must be a JSON object")
        self.assertEqual(responses[4]["status"], "ok")

    def test_stdio_lock_and_unlock(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="doc-1"
        ).to_json()
        requests = [
            json.dumps(
                {
                    "command": "lock",
                    "document_id": "doc-1",
                    "character_id": "c:a",
                    "char": "0",
                }
            ),
            json.dumps(document),
            json.dumps(
                {"command": "unlock", "document_id": "doc-1", "character_id": "c:a"}
            ),
            json.dumps(
                {
                    "command": "lock",
                    "document_id": "doc-1",
                    "character_id": "c:a",
                    "char": " ",
                }
            ),
        ]
        output = io.StringIO()

        with mock.patch("sys.stdin", io.StringIO("\n".join(requests) + "\n")):
            with redirect_stdout(output):
                stdio_serve(self.engine)

        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(responses), 4)
        self.assertEqual(responses[0]["locked"], True)
        self.assertEqual(responses[1]["text"], "0")
        self.assertEqual(responses[2]["locked"], False)
        self.assertIn("error", responses[3])

    def test_stdio_corrections_and_clear(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90), document_id="doc-1"
        ).to_json()
        requests = [
            json.dumps(document),
            json.dumps(
                {
                    "command": "lock",
                    "document_id": "doc-1",
                    "character_id": "c:a",
                    "char": "0",
                }
            ),
            json.dumps({"command": "corrections"}),
            json.dumps({"command": "clear_corrections"}),
            json.dumps({"command": "corrections"}),
        ]
        output = io.StringIO()

        with mock.patch("sys.stdin", io.StringIO("\n".join(requests) + "\n")):
            with redirect_stdout(output):
                stdio_serve(self.engine)

        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(responses[0]["text"], "H")
        self.assertEqual(responses[2]["count"], 1)
        self.assertEqual(responses[3]["count"], 0)
        self.assertEqual(responses[4]["count"], 0)

    def test_recognize_command_line_reads_json_file(self):
        with tempfile.TemporaryDirectory() as directory:
            request_path = Path(directory) / "request.json"
            request_path.write_text(
                json.dumps(make_document(make_stroke("a", 10, 10, 10, 90)).to_json()),
                encoding="utf-8",
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            with mock.patch.object(bridge, "build_engine", return_value=self.engine):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = bridge.main(["--recognize", str(request_path)])

        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), "")
        self.assertEqual(json.loads(stdout.getvalue())["text"], "H")

    def test_recognize_command_line_reads_stdin_document(self):
        document = make_document(make_stroke("a", 10, 10, 10, 90)).to_json()
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.object(bridge, "build_engine", return_value=self.engine),
            mock.patch("sys.stdin", io.StringIO(json.dumps(document))),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = bridge.main(["--recognize", "-"])

        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), "")
        self.assertEqual(json.loads(stdout.getvalue())["text"], "H")

        bad_stdout = io.StringIO()
        bad_stderr = io.StringIO()
        with (
            mock.patch.object(bridge, "build_engine", return_value=self.engine),
            mock.patch("sys.stdin", io.StringIO("[]")),
            redirect_stdout(bad_stdout),
            redirect_stderr(bad_stderr),
        ):
            bad_code = bridge.main(["--recognize", "-"])

        self.assertEqual(bad_code, 2)
        self.assertEqual(bad_stdout.getvalue(), "")
        self.assertIn("JSON object", json.loads(bad_stderr.getvalue())["error"])

    def test_recognize_command_line_reports_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.json"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with mock.patch.object(bridge, "build_engine", return_value=self.engine):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = bridge.main(["--recognize", str(missing)])

        self.assertEqual(code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("error", json.loads(stderr.getvalue()))

    def test_cli_rejects_conflicting_modes_and_invalid_arguments_before_setup(self):
        invalid = [
            ["--serve", "--stdio"],
            ["--serve", "--recognize", "request.json"],
            ["--stdio", "--recognize", "request.json"],
            ["--serve", "--port", "-1"],
            ["--serve", "--port", "65536"],
            ["--serve", "--host", "0.0.0.0"],
            ["--stdio", "--host", "0.0.0.0"],
            ["--recognize", ""],
        ]
        for argv in invalid:
            with self.subTest(argv=argv):
                stderr = io.StringIO()
                with (
                    mock.patch.object(bridge, "build_engine") as build,
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as caught,
                ):
                    bridge.main(argv)
                self.assertEqual(caught.exception.code, 2)
                build.assert_not_called()
                self.assertNotEqual(stderr.getvalue().strip(), "")

    def test_cli_reports_engine_setup_failure_with_exit_two(self):
        stderr = io.StringIO()
        with (
            mock.patch.object(
                bridge, "build_engine", side_effect=ValueError("bad checkpoint")
            ),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as caught,
        ):
            bridge.main(["--recognize", "request.json"])

        self.assertEqual(caught.exception.code, 2)
        self.assertIn("bad checkpoint", stderr.getvalue())

    def test_recognize_command_line_reports_invalid_requests(self):
        document = make_document(
            make_stroke("a", 10, 10, 10, 90)
        ).to_json()
        cases = [
            ("{not json", "Expecting"),
            ("[]", "JSON object"),
            (
                json.dumps({"canvas": {"width": 0, "height": 10}}),
                "canvas.width",
            ),
            (
                json.dumps({**document, "options": {"top_k": 0}}),
                "top_k",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for index, (raw, message) in enumerate(cases):
                with self.subTest(message=message):
                    path = Path(directory) / f"request-{index}.json"
                    path.write_text(raw, encoding="utf-8")
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    with mock.patch.object(
                        bridge, "build_engine", return_value=self.engine
                    ):
                        with redirect_stdout(stdout), redirect_stderr(stderr):
                            code = bridge.main(["--recognize", str(path)])

                    self.assertEqual(code, 2)
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertIn(message, json.loads(stderr.getvalue())["error"])

    def test_recognize_command_line_reports_recognition_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "request.json"
            path.write_text(
                json.dumps(make_document(make_stroke("a", 10, 10, 10, 90)).to_json()),
                encoding="utf-8",
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.object(bridge, "build_engine", return_value=self.engine),
                mock.patch.object(
                    self.engine, "recognize", side_effect=RuntimeError("boom")
                ),
            ):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = bridge.main(["--recognize", str(path)])

        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(json.loads(stderr.getvalue()), {"error": "recognition failed"})


class ServeLifecycleTests(unittest.TestCase):
    class FakeServer:
        server_address = ("127.0.0.1", 43210)

        def __init__(self):
            self.closed = False

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            self.closed = True

    def test_serve_writes_handshake_token_and_closes_server(self):
        engine = Engine(FakeClassifier())
        server = self.FakeServer()
        with tempfile.TemporaryDirectory() as directory:
            token_path = Path(directory) / "nested" / "bridge-token"
            stdout = io.StringIO()
            with (
                mock.patch.object(
                    bridge, "create_server", return_value=server
                ) as create,
                mock.patch.object(
                    bridge.secrets, "token_urlsafe", return_value="generated-token"
                ),
                redirect_stdout(stdout),
            ):
                bridge.serve(
                    engine,
                    host="127.0.0.1",
                    port=0,
                    token_file=token_path,
                )

            self.assertEqual(token_path.read_text(encoding="utf-8"), "generated-token")
            self.assertEqual(token_path.stat().st_mode & 0o777, 0o600)

        create.assert_called_once_with(
            engine,
            host="127.0.0.1",
            port=0,
            token="generated-token",
            verbose=False,
        )
        handshake = json.loads(stdout.getvalue())
        self.assertEqual(
            handshake,
            {
                "host": "127.0.0.1",
                "port": 43210,
                "token": "generated-token",
                "token_file": str(token_path),
                "version": __version__,
            },
        )
        self.assertTrue(server.closed)

    def test_serve_uses_explicit_token_and_default_app_data_token_file(self):
        engine = Engine(FakeClassifier())
        server = self.FakeServer()
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory) / "app-data"
            stdout = io.StringIO()
            with (
                mock.patch.object(
                    bridge, "create_server", return_value=server
                ) as create,
                mock.patch.object(
                    bridge, "ensure_app_data_dir", return_value=data_dir
                ),
                redirect_stdout(stdout),
            ):
                bridge.serve(engine, token="fixed-token")

            token_path = data_dir / "bridge-token"
            self.assertEqual(token_path.read_text(encoding="utf-8"), "fixed-token")

        create.assert_called_once_with(
            engine,
            host="127.0.0.1",
            port=0,
            token="fixed-token",
            verbose=False,
        )
        handshake = json.loads(stdout.getvalue())
        self.assertEqual(handshake["token"], "fixed-token")
        self.assertEqual(handshake["token_file"], str(token_path))
        self.assertTrue(server.closed)


class TokenFileTests(unittest.TestCase):
    def test_token_file_is_owner_only_and_tightens_existing_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "bridge-token"
            bridge._write_token_file(path, "first")
            self.assertEqual(path.read_text(encoding="utf-8"), "first")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

            path.chmod(0o644)
            bridge._write_token_file(path, "second")

            self.assertEqual(path.read_text(encoding="utf-8"), "second")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_token_file_replaces_symlink_without_touching_target(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "target.txt"
            target.write_text("keep", encoding="utf-8")
            target.chmod(0o644)
            path = Path(directory) / "bridge-token"
            path.symlink_to(target)

            bridge._write_token_file(path, "secret")

            self.assertFalse(path.is_symlink())
            self.assertEqual(path.read_text(encoding="utf-8"), "secret")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(target.read_text(encoding="utf-8"), "keep")
            self.assertEqual(target.stat().st_mode & 0o777, 0o644)

    def test_token_write_failure_cleans_up_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bridge-token"
            with mock.patch.object(
                bridge.os, "replace", side_effect=OSError("disk full")
            ):
                with self.assertRaises(OSError):
                    bridge._write_token_file(path, "secret")

            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
