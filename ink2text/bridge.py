"""Local JSON bridge for the Ink2Text engine.

A native front end launches this process and either speaks HTTP on loopback or
writes one JSON object per line to stdin. Recognition models are only imported
when a checkpoint is configured, so the bridge still answers health checks
without torch loaded.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import sys
import tempfile
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .recognition.decode import load_context
from .recognition.engine import (
    Engine,
    RecognitionOptions,
    UnavailableClassifier,
)
from .recognition.personalize import CorrectionMemory
from .paths import ensure_app_data_dir
from .recognition.strokes import DocumentError, InkDocument
from .version import DISPLAY_NAME, PROTOCOL_VERSION, __version__

MAX_REQUEST_BYTES = 8 * 1024 * 1024
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class _PayloadTooLarge(Exception):
    pass


class _BridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"Ink2Text/{__version__}"
    engine: Engine
    token: str | None = None
    verbose: bool = False

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"})
            return

        path = urlsplit(self.path).path
        if path == "/v1/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "version": __version__,
                    "protocol": PROTOCOL_VERSION,
                    "model": bool(getattr(self.engine.classifier, "available", True)),
                },
            )
        elif path == "/v1/version":
            self._send_json(
                200,
                {
                    "display": DISPLAY_NAME,
                    "version": __version__,
                    "protocol": PROTOCOL_VERSION,
                },
            )
        elif path == "/v1/corrections":
            self._send_json(200, self.engine.correction_stats())
        else:
            self._send_json(404, {"error": "not found"})

    def do_DELETE(self) -> None:  # noqa: N802 - http.server API
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"})
            return

        path = urlsplit(self.path).path
        if path == "/v1/corrections":
            self.engine.clear_corrections()
            self._send_json(200, self.engine.correction_stats())
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"})
            return

        path = urlsplit(self.path).path
        if path not in ("/v1/recognize", "/v1/lock", "/v1/unlock"):
            self._send_json(404, {"error": "not found"})
            return

        try:
            payload = self._read_json()
        except _PayloadTooLarge:
            self._send_json(413, {"error": "request body is too large"})
            return
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "request must be a JSON object"})
            return

        if path in ("/v1/lock", "/v1/unlock"):
            try:
                response = _lock_response(
                    self.engine, payload, lock=path == "/v1/lock"
                )
            except ValueError as error:
                self._send_json(400, {"error": str(error)})
                return
            self._send_json(200, response)
            return

        try:
            document = InkDocument.from_json(payload)
            options = RecognitionOptions.from_dict(payload.get("options"))
        except (DocumentError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
            return

        try:
            result = self.engine.recognize(document, options)
        except Exception:  # noqa: BLE001 - boundary: report and keep serving
            traceback.print_exc(file=sys.stderr)
            self._send_json(500, {"error": "recognition failed"})
            return

        self._send_json(200, result.to_json())

    def _authorized(self) -> bool:
        if not self.token:
            return True
        header = self.headers.get("Authorization", "")
        return hmac.compare_digest(header, f"Bearer {self.token}")

    def _read_json(self) -> object:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError("Content-Length is required")
        try:
            length = int(raw_length)
        except ValueError as error:
            raise ValueError("Content-Length must be an integer") from error
        if length <= 0:
            raise ValueError("request body is empty")
        if length > MAX_REQUEST_BYTES:
            raise _PayloadTooLarge
        body = self.rfile.read(length)
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("request body is not valid JSON") from error

    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        if self.verbose:
            super().log_message(format, *args)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_server(
    engine: Engine,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    token: str | None = None,
    verbose: bool = False,
) -> ThreadingHTTPServer:
    """Create a loopback HTTP server without starting it."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError("the bridge only binds to a loopback address")

    handler = type(
        "Ink2TextBridgeHandler",
        (_BridgeHandler,),
        {"engine": engine, "token": token, "verbose": verbose},
    )
    return _Server((host, port), handler)


def serve(
    engine: Engine,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    token: str | None = None,
    token_file: str | Path | None = None,
    verbose: bool = False,
) -> None:
    """Run the HTTP bridge until interrupted.

    The chosen port and token are printed as one JSON line on stdout so a
    parent process can read them without parsing logs.
    """
    token = token or secrets.token_urlsafe(32)
    server = create_server(engine, host=host, port=port, token=token, verbose=verbose)
    actual_port = int(server.server_address[1])

    target = Path(token_file).expanduser() if token_file else ensure_app_data_dir() / "bridge-token"
    _write_token_file(target, token)

    handshake = {
        "host": host,
        "port": actual_port,
        "token": token,
        "token_file": str(target),
        "version": __version__,
    }
    print(json.dumps(handshake), flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def stdio_serve(engine: Engine) -> None:
    """Serve one JSON object per line on stdin/stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            response = _handle_stdio_payload(engine, payload)
        except Exception as error:  # noqa: BLE001 - boundary: answer every line
            response = {"protocol": PROTOCOL_VERSION, "error": str(error)}
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def _handle_stdio_payload(engine: Engine, payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("request must be a JSON object")

    command = payload.get("command")
    if command == "health":
        return {
            "status": "ok",
            "version": __version__,
            "protocol": PROTOCOL_VERSION,
            "model": bool(getattr(engine.classifier, "available", True)),
        }
    if command == "version":
        return {
            "display": DISPLAY_NAME,
            "version": __version__,
            "protocol": PROTOCOL_VERSION,
        }
    if command == "corrections":
        return engine.correction_stats()
    if command == "clear_corrections":
        engine.clear_corrections()
        return engine.correction_stats()
    if command in ("lock", "unlock"):
        return _lock_response(engine, payload, lock=command == "lock")

    document = InkDocument.from_json(payload)
    options = RecognitionOptions.from_dict(payload.get("options"))
    return engine.recognize(document, options).to_json()


def _lock_response(engine: Engine, payload: dict, *, lock: bool) -> dict:
    document_id = payload.get("document_id", "")
    if not isinstance(document_id, str):
        raise ValueError("document_id must be a string")
    if len(document_id) > 200:
        raise ValueError("document_id must be at most 200 characters")

    character_id = payload.get("character_id")
    if not isinstance(character_id, str) or not character_id:
        raise ValueError("character_id must be a non-empty string")
    if len(character_id) > 10_000:
        raise ValueError("character_id is too long")

    if lock:
        char = payload.get("char")
        if not isinstance(char, str):
            raise ValueError("char must be a string")
        engine.lock_character(document_id, character_id, char)
        return {
            "document_id": document_id,
            "character_id": character_id,
            "char": char,
            "locked": True,
        }

    engine.unlock_character(document_id, character_id)
    return {
        "document_id": document_id,
        "character_id": character_id,
        "locked": False,
    }


def build_engine(
    checkpoint: str | Path | None = None,
    *,
    corrections_path: str | Path | None = None,
) -> Engine:
    if checkpoint:
        from .inknet.model import TorchClassifier

        classifier = TorchClassifier(checkpoint)
    else:
        classifier = UnavailableClassifier()
    path = (
        Path(corrections_path).expanduser()
        if corrections_path
        else ensure_app_data_dir() / "corrections.json"
    )
    return Engine(
        classifier,
        context=load_context(),
        corrections=CorrectionMemory(path),
    )


def _write_token_file(path: Path, token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    try:
        os.chmod(temporary_name, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(token)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ink2text.bridge",
        description="Run the Ink2Text JSON bridge.",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--serve", action="store_true", help="run the loopback HTTP bridge")
    actions.add_argument("--stdio", action="store_true", help="serve JSON lines on stdin/stdout")
    actions.add_argument("--recognize", metavar="PATH", help="recognise one JSON document and exit")
    parser.add_argument("--checkpoint", help="InkNet checkpoint to load")
    parser.add_argument(
        "--corrections",
        help="local correction memory JSON path (default: app data directory)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="loopback address to bind")
    parser.add_argument("--port", type=int, default=0, help="port (0 chooses a free port)")
    parser.add_argument("--token-file", help="write the bearer token here")
    parser.add_argument("--quiet", action="store_true", help="suppress per-request logs")
    args = parser.parse_args(argv)

    if args.recognize == "":
        parser.error("--recognize requires a non-empty path")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if args.host not in LOOPBACK_HOSTS:
        parser.error("the bridge only binds to a loopback address")

    try:
        engine = build_engine(args.checkpoint, corrections_path=args.corrections)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.recognize is not None:
        return _recognize_once(engine, args.recognize)

    if args.stdio:
        try:
            stdio_serve(engine)
        except KeyboardInterrupt:
            pass
        return 0

    try:
        serve(
            engine,
            host=args.host,
            port=args.port,
            token_file=args.token_file,
            verbose=not args.quiet,
        )
    except ValueError as error:
        parser.error(str(error))
    return 0


def _recognize_once(engine: Engine, source: str) -> int:
    try:
        raw = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
        payload = json.loads(raw)
        document = InkDocument.from_json(payload)
        options = RecognitionOptions.from_dict(
            payload.get("options") if isinstance(payload, dict) else None
        )
    except (OSError, ValueError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2
    try:
        result = engine.recognize(document, options)
    except Exception:  # noqa: BLE001 - boundary: report CLI failure without a traceback
        print(json.dumps({"error": "recognition failed"}), file=sys.stderr)
        return 1
    print(json.dumps(result.to_json(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
