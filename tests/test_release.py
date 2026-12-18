"""Release readiness: packaging auth, model artifact fetch, and workflow wiring."""

from __future__ import annotations

import hashlib
import http.server
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "apps" / "Ink2Text" / "Packaging"
PACKAGE_SCRIPT = PACKAGING / "package-app.sh"
FETCH_SCRIPT = PACKAGING / "fetch-model.sh"
RELEASE_WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
RELEASE_DOC = ROOT / "docs" / "RELEASE.md"


def _clean_env(**overrides: str) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("NOTARY_")
        and key not in {"INK2TEXT_MODEL_TOKEN", "INK2TEXT_COREML", "MODEL"}
    }
    env.update(overrides)
    return env


def _run(
    script: Path | str,
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],
        cwd=ROOT,
        env=env if env is not None else _clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )


def _make_model_archive(
    directory: Path,
    entries: dict[str, str],
) -> tuple[Path, str]:
    archive = directory / "model.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, content in entries.items():
            bundle.writestr(name, content)
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


class PackagingScriptAuthTests(unittest.TestCase):
    def _temporary_key(self, directory: str) -> Path:
        key = Path(directory) / "AuthKey_TESTKEY123.p8"
        key.write_text("-----BEGIN PRIVATE KEY-----\ntest\n-----END PRIVATE KEY-----\n")
        return key

    def test_scripts_parse_with_bash(self):
        for script in (PACKAGE_SCRIPT, FETCH_SCRIPT):
            result = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_package_help_documents_notary_api_key_auth(self):
        result = _run(PACKAGE_SCRIPT, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in (
            "--notarize",
            "--notary-key",
            "--notary-key-id",
            "--notary-issuer",
            "NOTARY_PROFILE",
            "NOTARY_KEY",
            "NOTARY_KEY_ID",
            "NOTARY_ISSUER",
        ):
            self.assertIn(option, result.stdout)

    def test_profile_and_api_key_auth_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            key = self._temporary_key(directory)
            result = _run(
                PACKAGE_SCRIPT,
                "--allow-missing-model",
                "--notarize",
                "ink2text",
                "--notary-key",
                str(key),
                "--notary-key-id",
                "TESTKEY123",
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not both", result.stderr)

    def test_api_key_auth_requires_key_and_key_id(self):
        missing_key = _run(
            PACKAGE_SCRIPT,
            "--allow-missing-model",
            "--notary-key-id",
            "TESTKEY123",
        )
        self.assertNotEqual(missing_key.returncode, 0)
        self.assertIn("requires --notary-key", missing_key.stderr)

        with tempfile.TemporaryDirectory() as directory:
            key = self._temporary_key(directory)
            missing_id = _run(
                PACKAGE_SCRIPT,
                "--allow-missing-model",
                "--notary-key",
                str(key),
            )
        self.assertNotEqual(missing_id.returncode, 0)
        self.assertIn("requires --notary-key-id", missing_id.stderr)

    def test_api_key_auth_requires_existing_key_file(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.p8"
            result = _run(
                PACKAGE_SCRIPT,
                "--allow-missing-model",
                "--notary-key",
                str(missing),
                "--notary-key-id",
                "TESTKEY123",
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not found", result.stderr)

    def test_api_key_auth_requires_developer_id_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            key = self._temporary_key(directory)
            result = _run(
                PACKAGE_SCRIPT,
                "--allow-missing-model",
                "--notary-key",
                str(key),
                "--notary-key-id",
                "TESTKEY123",
            )
            from_env = _run(
                PACKAGE_SCRIPT,
                "--allow-missing-model",
                env=_clean_env(NOTARY_KEY=str(key), NOTARY_KEY_ID="TESTKEY123"),
            )
        for outcome in (result, from_env):
            self.assertNotEqual(outcome.returncode, 0)
            self.assertIn("Developer ID signing identity", outcome.stderr)
            self.assertNotIn("--notary-issuer", outcome.stderr)


@unittest.skipUnless(
    sys.platform == "darwin"
    and all(shutil.which(tool) for tool in ("ditto", "plutil")),
    "requires macOS ditto and plutil",
)
class PackagingNotaryInvocationTests(unittest.TestCase):
    def _run_packaging(
        self,
        *extra_args: str,
        env_overrides: dict[str, str] | None = None,
    ) -> tuple[str, list[Path]]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub_dir = root / "bin"
            stub_dir.mkdir()
            bin_dir = root / "swift-bin"
            bin_dir.mkdir()
            executable = bin_dir / "Ink2Text"
            executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            executable.chmod(0o755)
            log = root / "tools.log"
            quoted_log = shlex.quote(str(log))
            quoted_bin = shlex.quote(str(bin_dir))

            swift = stub_dir / "swift"
            swift.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f"printf 'swift %s\\n' \"$*\" >> {quoted_log}\n"
                "case \"$*\" in\n"
                f"  *--show-bin-path*) printf '%s\\n' {quoted_bin} ;;\n"
                "esac\n",
                encoding="utf-8",
            )
            for name in ("codesign", "xcrun", "spctl"):
                stub = stub_dir / name
                body = (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    f"printf '{name} %s\\n' \"$*\" >> {quoted_log}\n"
                )
                if name == "xcrun":
                    body += (
                        "if [[ \"${1:-}\" == \"coremlcompiler\" && \"${2:-}\" == \"compile\" ]]; then\n"
                        "  source=\"${3:?}\"\n"
                        "  dest=\"${4:?}\"\n"
                        "  base=\"$(basename \"$source\")\"\n"
                        "  base=\"${base%.mlpackage}\"\n"
                        "  mkdir -p \"$dest/${base}.mlmodelc\"\n"
                        "  printf 'stub' > \"$dest/${base}.mlmodelc/coremldata.bin\"\n"
                        "fi\n"
                    )
                stub.write_text(body, encoding="utf-8")
                stub.chmod(0o755)
            swift.chmod(0o755)

            output = root / "dist"
            env = _clean_env(
                PATH=f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                **(env_overrides or {}),
            )
            result = _run(
                PACKAGE_SCRIPT,
                "--allow-missing-model",
                "--skip-verify",
                "--output",
                str(output),
                "--bundle-id",
                "com.ink2text.ReleaseTest",
                "--sign",
                "Developer ID Application: Ink2Text Test (TEAMID)",
                "--zip",
                *extra_args,
                env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            archives = sorted(output.glob("Ink2Text-*.zip"))
            self.assertEqual(len(archives), 1)
            with zipfile.ZipFile(archives[0]) as archive:
                self.assertIn("Ink2Text.app/Contents/Info.plist", archive.namelist())
            return log.read_text(encoding="utf-8"), archives

    @staticmethod
    def _notary_submit_line(log_text: str) -> str:
        lines = [
            line
            for line in log_text.splitlines()
            if line.startswith("xcrun notarytool submit")
        ]
        if len(lines) != 1:
            raise AssertionError(f"expected one notarytool submit line, got: {lines}")
        return lines[0]

    def test_api_key_notarization_passes_key_id_and_optional_issuer(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "AuthKey_TESTKEY123.p8"
            key.write_text("-----BEGIN PRIVATE KEY-----\ntest\n-----END PRIVATE KEY-----\n")
            individual_log, _ = self._run_packaging(
                "--notary-key",
                str(key),
                "--notary-key-id",
                "TESTKEY123",
            )
            team_log, _ = self._run_packaging(
                "--notary-key",
                str(key),
                "--notary-key-id",
                "TESTKEY123",
                "--notary-issuer",
                "TEAM-ISSUER-UUID",
            )

        individual = self._notary_submit_line(individual_log)
        self.assertIn(f"--key {key}", individual)
        self.assertIn("--key-id TESTKEY123", individual)
        self.assertIn("--wait", individual)
        self.assertNotIn("--issuer", individual)

        team = self._notary_submit_line(team_log)
        self.assertIn("--key-id TESTKEY123", team)
        self.assertIn("--issuer TEAM-ISSUER-UUID", team)
        self.assertIn("--wait", team)

    def test_profile_notarization_uses_keychain_profile_without_api_key(self):
        log_text, _ = self._run_packaging(
            env_overrides={"NOTARY_PROFILE": "ink2text"},
        )
        line = self._notary_submit_line(log_text)
        self.assertIn("--keychain-profile ink2text", line)
        self.assertIn("--wait", line)
        self.assertNotIn("--key ", line)
        self.assertNotIn("--issuer", line)


@unittest.skipUnless(
    all(shutil.which(tool) for tool in ("curl", "ditto", "shasum")),
    "requires macOS curl, ditto, and shasum",
)
class FetchModelScriptTests(unittest.TestCase):
    def test_downloads_verifies_and_extracts_mlpackage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, digest = _make_model_archive(
                root,
                {"inknet_byclass.mlpackage/Manifest.json": "{}"},
            )
            output = root / "model"
            result = _run(
                FETCH_SCRIPT,
                "--url",
                archive.as_uri(),
                "--sha256",
                digest.upper(),
                "--output",
                str(output),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            model = Path(result.stdout.strip().splitlines()[-1])
            self.assertEqual(
                model.resolve(),
                (output / "inknet_byclass.mlpackage").resolve(),
            )
            self.assertTrue((model / "Manifest.json").is_file())
            self.assertEqual(list(output.glob(".model-stage.*")), [])

    def test_downloads_and_extracts_compiled_mlmodelc(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, digest = _make_model_archive(
                root,
                {"compiled/inknet_byclass.mlmodelc/coremldata.bin": "compiled"},
            )
            output = root / "model"
            result = _run(
                FETCH_SCRIPT,
                "--url",
                archive.as_uri(),
                "--sha256",
                digest,
                "--output",
                str(output),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            model = Path(result.stdout.strip().splitlines()[-1])
            self.assertEqual(model.name, "inknet_byclass.mlmodelc")
            self.assertTrue((model / "coremldata.bin").is_file())

    def test_rejects_checksum_mismatch_before_extracting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, _ = _make_model_archive(
                root,
                {"inknet_byclass.mlpackage/Manifest.json": "{}"},
            )
            output = root / "model"
            result = _run(
                FETCH_SCRIPT,
                "--url",
                archive.as_uri(),
                "--sha256",
                "0" * 64,
                "--output",
                str(output),
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA-256 mismatch", result.stderr)
            self.assertFalse((output / "inknet_byclass.mlpackage").exists())

    def test_rejects_invalid_sha256_argument(self):
        result = _run(
            FETCH_SCRIPT,
            "--url",
            "file:///does-not-matter.zip",
            "--sha256",
            "not-a-hash",
            "--output",
            "/tmp/unused",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("64-character hex SHA-256", result.stderr)

    def test_rejects_archive_without_model_or_with_multiple_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty_archive, empty_digest = _make_model_archive(
                root, {"notes.txt": "no model"}
            )
            no_model = _run(
                FETCH_SCRIPT,
                "--url",
                empty_archive.as_uri(),
                "--sha256",
                empty_digest,
                "--output",
                str(root / "no-model"),
            )
            self.assertNotEqual(no_model.returncode, 0)
            self.assertIn("exactly one", no_model.stderr)

            mixed_archive, mixed_digest = _make_model_archive(
                root,
                {
                    "a.mlpackage/Manifest.json": "{}",
                    "b.mlmodelc/coremldata.bin": "compiled",
                },
            )
            multiple = _run(
                FETCH_SCRIPT,
                "--url",
                mixed_archive.as_uri(),
                "--sha256",
                mixed_digest,
                "--output",
                str(root / "multiple"),
            )
            self.assertNotEqual(multiple.returncode, 0)
            self.assertIn("found 2", multiple.stderr)

    def test_rejects_incomplete_model_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, digest = _make_model_archive(
                root,
                {"inknet_byclass.mlpackage/Data/model.bin": "incomplete"},
            )
            result = _run(
                FETCH_SCRIPT,
                "--url",
                archive.as_uri(),
                "--sha256",
                digest,
                "--output",
                str(root / "model"),
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing Manifest.json", result.stderr)

    def test_rejects_unsafe_token_characters(self):
        result = _run(
            FETCH_SCRIPT,
            "--url",
            "file:///unused.zip",
            "--sha256",
            "0" * 64,
            "--output",
            "/tmp/unused",
            env=_clean_env(INK2TEXT_MODEL_TOKEN="bad token"),
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must not contain", result.stderr)

    def test_optional_bearer_token_is_sent_for_private_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, digest = _make_model_archive(
                root,
                {"inknet_byclass.mlpackage/Manifest.json": "{}"},
            )
            payload = archive.read_bytes()
            token = "test-token_123"

            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    if self.headers.get("Authorization") != f"Bearer {token}":
                        self.send_response(401)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

                def log_message(self, format, *args):
                    return

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_address[1]}/model.zip"
            try:
                output = root / "authorized"
                authorized = _run(
                    FETCH_SCRIPT,
                    "--url",
                    url,
                    "--sha256",
                    digest,
                    "--output",
                    str(output),
                    env=_clean_env(INK2TEXT_MODEL_TOKEN=token),
                )
                denied = _run(
                    FETCH_SCRIPT,
                    "--url",
                    url,
                    "--sha256",
                    digest,
                    "--output",
                    str(root / "denied"),
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

            self.assertEqual(authorized.returncode, 0, authorized.stderr)
            self.assertTrue(
                (output / "inknet_byclass.mlpackage" / "Manifest.json").is_file()
            )
            self.assertNotEqual(denied.returncode, 0)
            self.assertFalse(
                (root / "denied" / "inknet_byclass.mlpackage").exists()
            )


class ReleaseWorkflowTests(unittest.TestCase):
    def test_release_workflow_has_tag_and_manual_triggers(self):
        workflow = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        for expected in (
            "workflow_dispatch:",
            '      - "v*"',
            "contents: write",
            "environment: release",
            "if: always()",
        ):
            self.assertIn(expected, workflow)

    def test_release_workflow_uses_checksum_pinned_model_download(self):
        workflow = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        for expected in (
            "apps/Ink2Text/Packaging/fetch-model.sh",
            "--sha256 \"$INK2TEXT_MODEL_SHA256\"",
            "secrets.INK2TEXT_MODEL_URL",
            "secrets.INK2TEXT_MODEL_SHA256",
            "secrets.INK2TEXT_MODEL_TOKEN",
            "INK2TEXT_COREML=$model_path",
        ):
            self.assertIn(expected, workflow)

    def test_release_workflow_signs_and_notarizes_with_api_key(self):
        workflow = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        for expected in (
            "secrets.MACOS_CERTIFICATE_P12",
            "secrets.MACOS_CERTIFICATE_PASSWORD",
            "security create-keychain",
            "security import",
            "secrets.APPSTORE_CONNECT_API_KEY",
            "secrets.APPSTORE_CONNECT_API_KEY_ID",
            "secrets.APPSTORE_CONNECT_API_ISSUER_ID",
            "NOTARY_KEY=$key_path",
            "NOTARY_KEY_ID=$APPSTORE_CONNECT_API_KEY_ID",
            "NOTARY_ISSUER=$APPSTORE_CONNECT_API_ISSUER_ID",
            "make -C apps/Ink2Text package",
        ):
            self.assertIn(expected, workflow)

    def test_release_workflow_verifies_and_publishes_artifacts(self):
        workflow = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        for expected in (
            "codesign --verify --deep --strict",
            "xcrun stapler validate",
            "spctl --assess --type execute",
            "shasum -a 256",
            "gh \"${args[@]}\"",
            "release create \"$TAG\"",
            "--notes-file \"$notes\"",
            "docs/RELEASE.md",
        ):
            self.assertIn(expected, workflow)

    def test_workflow_never_sources_model_weights_from_git(self):
        ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in ("*.pth", "*.onnx", "*.mlpackage/", "*.mlmodelc/"):
            self.assertIn(pattern, ignore)
        workflow = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        self.assertNotIn("git add", workflow)
        self.assertNotIn("git commit", workflow)

    def test_release_document_covers_credentials_and_provenance(self):
        self.assertTrue(RELEASE_DOC.is_file())
        document = RELEASE_DOC.read_text(encoding="utf-8")
        for expected in (
            "MACOS_CERTIFICATE_P12",
            "MACOS_CERTIFICATE_PASSWORD",
            "APPSTORE_CONNECT_API_KEY",
            "APPSTORE_CONNECT_API_KEY_ID",
            "APPSTORE_CONNECT_API_ISSUER_ID",
            "INK2TEXT_MODEL_URL",
            "INK2TEXT_MODEL_SHA256",
            "INK2TEXT_MODEL_TOKEN",
            "NOTARY_PROFILE",
            "notarytool",
            "EMNIST",
            "CC BY-SA 4.0",
            "provenance",
            "never committed to git",
            "weights",
        ):
            self.assertIn(expected, document)


if __name__ == "__main__":
    unittest.main()
