"""Release readiness: packaging auth, model artifact fetch, and workflow wiring."""

from __future__ import annotations

import hashlib
import http.server
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from dataclasses import dataclass
from pathlib import Path

from ink2text import version as ink_version

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "apps" / "Ink2Text" / "Packaging"
PACKAGE_SCRIPT = PACKAGING / "package-app.sh"
INSTALL_DEV_SCRIPT = PACKAGING / "install-dev-app.sh"
FETCH_SCRIPT = PACKAGING / "fetch-model.sh"
RELEASE_WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
RELEASE_DOC = ROOT / "docs" / "RELEASE.md"


@dataclass(frozen=True)
class PackagingRun:
    log: str
    archive_name: str
    entries: tuple[str, ...]
    info: dict[str, object]
    resource_info: dict[str, object]
    pkg_info: bytes
    words: bytes
    icon: bytes


def _clean_env(**overrides: str) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("NOTARY_")
        and key
        not in {
            "ALLOW_MISSING_MODEL",
            "BUILD_DIR",
            "BUILD_NUMBER",
            "BUNDLE_ID",
            "CODESIGN_IDENTITY",
            "CONFIGURATION",
            "DEV_APP_DIR",
            "DEV_APP_NAME",
            "DEV_BUNDLE_ID",
            "INK2TEXT_COREML",
            "INK2TEXT_MODEL_TOKEN",
            "MODEL",
            "OUTPUT_DIR",
            "SKIP_VERIFY",
        }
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
        for script in (PACKAGE_SCRIPT, FETCH_SCRIPT, INSTALL_DEV_SCRIPT):
            result = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_fetch_help_documents_url_scheme_contract(self):
        result = _run(FETCH_SCRIPT, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in (
            "https://",
            "file://",
            "loopback http://",
            "127.0.0.1",
            "localhost",
            "[::1]",
        ):
            self.assertIn(expected, result.stdout)

    def test_package_rejects_empty_option_values(self):
        options = (
            "--configuration",
            "--output",
            "--model",
            "--bundle-id",
            "--build-number",
            "--sign",
            "--notarize",
            "--notary-key",
            "--notary-key-id",
            "--notary-issuer",
        )
        for option in options:
            with self.subTest(option=option):
                result = _run(PACKAGE_SCRIPT, option, "")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("requires a non-empty value", result.stderr)

    def test_install_dev_rejects_empty_paths_and_invalid_name(self):
        cases = (
            ({"DEV_APP_DIR": ""}, "DEV_APP_DIR"),
            ({"DEV_APP_NAME": ""}, "DEV_APP_NAME"),
            ({"DEV_APP_NAME": "bad/name"}, "DEV_APP_NAME"),
            ({"DEV_BUNDLE_ID": ""}, "DEV_BUNDLE_ID"),
            ({"BUILD_DIR": ""}, "BUILD_DIR"),
        )
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                result = _run(INSTALL_DEV_SCRIPT, env=_clean_env(**overrides))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)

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


class ReleaseAssetTemplateTests(unittest.TestCase):
    def test_info_plist_template_has_expected_bundle_contract(self):
        document = plistlib.loads((PACKAGING / "Info.plist").read_bytes())
        self.assertEqual(document["CFBundleIdentifier"], "__BUNDLE_ID__")
        self.assertEqual(document["CFBundleShortVersionString"], "__VERSION__")
        self.assertEqual(document["CFBundleVersion"], "__BUILD_NUMBER__")
        self.assertEqual(document["CFBundleExecutable"], "Ink2Text")
        self.assertEqual(document["CFBundleIconFile"], "AppIcon")
        self.assertEqual(document["LSMinimumSystemVersion"], "14.0")
        self.assertIn("__DISPLAY_NAME__", document["CFBundleGetInfoString"])
        self.assertTrue(
            document["NSAppTransportSecurity"]["NSAllowsLocalNetworking"]
        )

        exported = {
            item["UTTypeIdentifier"]: item
            for item in document["UTExportedTypeDeclarations"]
        }
        ink_type = exported["com.ink2text.document"]
        self.assertIn("public.json", ink_type["UTTypeConformsTo"])
        self.assertIn(
            "ink2text",
            ink_type["UTTypeTagSpecification"]["public.filename-extension"],
        )
        self.assertTrue(
            any(
                "com.ink2text.document" in item.get("LSItemContentTypes", [])
                for item in document["CFBundleDocumentTypes"]
            )
        )

    def test_app_icon_is_a_nonempty_icns_archive(self):
        icon = (PACKAGING / "AppIcon.icns").read_bytes()
        self.assertGreater(len(icon), 16)
        self.assertEqual(icon[:4], b"icns")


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
        model_source: Path | None = None,
    ) -> PackagingRun:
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
            arguments = [
                "--skip-verify",
                "--output",
                str(output),
                "--bundle-id",
                "com.ink2text.ReleaseTest",
                "--sign",
                "Developer ID Application: Ink2Text Test (TEAMID)",
                "--zip",
            ]
            if model_source is None:
                arguments.insert(0, "--allow-missing-model")
            else:
                arguments.extend(["--model", str(model_source)])
            arguments.extend(extra_args)
            result = _run(PACKAGE_SCRIPT, *arguments, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            archives = sorted(output.glob("Ink2Text-*.zip"))
            self.assertEqual(len(archives), 1)
            with zipfile.ZipFile(archives[0]) as archive:
                entries = tuple(archive.namelist())
                self.assertIn(
                    "Ink2Text.app/Contents/Info.plist",
                    entries,
                )
                info = plistlib.loads(
                    archive.read("Ink2Text.app/Contents/Info.plist")
                )
                resource_info = plistlib.loads(
                    archive.read(
                        "Ink2Text.app/Contents/Resources/"
                        "Ink2Text_Ink2TextNative.bundle/Contents/Info.plist"
                    )
                )
                pkg_info = archive.read("Ink2Text.app/Contents/PkgInfo")
                words = archive.read(
                    "Ink2Text.app/Contents/Resources/"
                    "Ink2Text_Ink2TextNative.bundle/Contents/Resources/words.txt"
                )
                icon = archive.read(
                    "Ink2Text.app/Contents/Resources/AppIcon.icns"
                )
            return PackagingRun(
                log=log.read_text(encoding="utf-8"),
                archive_name=archives[0].name,
                entries=entries,
                info=info,
                resource_info=resource_info,
                pkg_info=pkg_info,
                words=words,
                icon=icon,
            )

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
            individual_run = self._run_packaging(
                "--notary-key",
                str(key),
                "--notary-key-id",
                "TESTKEY123",
            )
            team_run = self._run_packaging(
                "--notary-key",
                str(key),
                "--notary-key-id",
                "TESTKEY123",
                "--notary-issuer",
                "TEAM-ISSUER-UUID",
            )

        individual = self._notary_submit_line(individual_run.log)
        self.assertIn(f"--key {key}", individual)
        self.assertIn("--key-id TESTKEY123", individual)
        self.assertIn("--wait", individual)
        self.assertNotIn("--issuer", individual)

        team = self._notary_submit_line(team_run.log)
        self.assertIn("--key-id TESTKEY123", team)
        self.assertIn("--issuer TEAM-ISSUER-UUID", team)
        self.assertIn("--wait", team)

    def test_profile_notarization_uses_keychain_profile_without_api_key(self):
        result = self._run_packaging(
            env_overrides={"NOTARY_PROFILE": "ink2text"},
        )
        line = self._notary_submit_line(result.log)
        self.assertIn("--keychain-profile ink2text", line)
        self.assertIn("--wait", line)
        self.assertNotIn("--key ", line)
        self.assertNotIn("--issuer", line)

    def test_package_script_renders_bundle_metadata_and_resources(self):
        result = self._run_packaging()
        self.assertEqual(
            result.archive_name,
            f"Ink2Text-{ink_version.__version__}.zip",
        )
        self.assertEqual(
            result.info["CFBundleShortVersionString"],
            ink_version.__version__,
        )
        self.assertEqual(result.info["CFBundleVersion"], ink_version.__version__)
        self.assertEqual(
            result.info["CFBundleIdentifier"],
            "com.ink2text.ReleaseTest",
        )
        self.assertEqual(
            result.info["CFBundleGetInfoString"],
            f"{ink_version.DISPLAY_NAME}, MIT License",
        )
        self.assertEqual(result.info["CFBundleIconFile"], "AppIcon")
        self.assertEqual(result.info["LSMinimumSystemVersion"], "14.0")
        self.assertEqual(result.pkg_info, b"APPL????")
        self.assertEqual(result.resource_info["CFBundlePackageType"], "BNDL")
        self.assertEqual(
            result.resource_info["CFBundleIdentifier"],
            "ink2text.Ink2TextNative.resources",
        )
        self.assertEqual(
            result.words,
            (
                ROOT / "ink2text" / "recognition" / "data" / "words.txt"
            ).read_bytes(),
        )
        self.assertEqual(
            result.icon,
            (PACKAGING / "AppIcon.icns").read_bytes(),
        )
        sign_lines = [
            line
            for line in result.log.splitlines()
            if line.startswith("codesign --force --sign ")
        ]
        self.assertEqual(len(sign_lines), 2)
        self.assertTrue(
            all("--options runtime --timestamp" in line for line in sign_lines)
        )
        self.assertIn("codesign --verify --deep --strict", result.log)

    def test_package_script_compiles_mlpackage_and_copies_mlmodelc(self):
        destination = (
            "Ink2Text.app/Contents/Resources/inknet_byclass.mlmodelc/"
            "coremldata.bin"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package_source = root / "model source" / "Ink2Text.mlpackage"
            package_source.mkdir(parents=True)
            (package_source / "Manifest.json").write_text("{}", encoding="utf-8")
            compiled = self._run_packaging(model_source=package_source)
            self.assertIn(destination, compiled.entries)
            self.assertIn(
                f"xcrun coremlcompiler compile {package_source}",
                compiled.log,
            )

            model_source = root / "compiled source" / "InkNet.mlmodelc"
            model_source.mkdir(parents=True)
            (model_source / "coremldata.bin").write_text(
                "compiled",
                encoding="utf-8",
            )
            copied = self._run_packaging(model_source=model_source)
            self.assertIn(destination, copied.entries)
            self.assertNotIn("xcrun coremlcompiler compile", copied.log)


@unittest.skipUnless(
    all(shutil.which(tool) for tool in ("curl", "ditto", "shasum")),
    "requires macOS curl, ditto, and shasum",
)
class FetchModelScriptTests(unittest.TestCase):
    @staticmethod
    def _write_stub(directory: Path, name: str, body: str) -> Path:
        path = directory / name
        path.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n" + body,
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def test_rejects_unsupported_schemes_non_loopback_http_and_unsafe_urls(self):
        cases = (
            (
                "ftp://example.com/model.zip",
                "must use https://, file://, or loopback http://",
            ),
            ("http://example.com/model.zip", "loopback http:// must use"),
            ("http://10.0.0.1/model.zip", "loopback http:// must use"),
            (
                "http://127.0.0.1.evil.test/model.zip",
                "loopback http:// must use",
            ),
            (
                "http://localhost.evil.test/model.zip",
                "loopback http:// must use",
            ),
            ("http://user@127.0.0.1/model.zip", "loopback http:// must use"),
            ("http://127.0.0.1:0/model.zip", "loopback http:// must use"),
            ("http://127.0.0.1:/model.zip", "loopback http:// must use"),
            (
                "http://127.0.0.1:70000/model.zip",
                "port must be between 1 and 65535",
            ),
            ("-https://example.com/model.zip", "must not start with '-'"),
            ("https://example.com/model.zip\n", "must not contain whitespace"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for url, expected in cases:
                with self.subTest(url=url):
                    output = root / "rejected"
                    result = _run(
                        FETCH_SCRIPT,
                        "--url",
                        url,
                        "--sha256",
                        "0" * 64,
                        "--output",
                        str(output),
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(expected, result.stderr)
                    self.assertFalse(output.exists())

    def test_accepts_https_file_and_loopback_http_with_curl_separator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tmp = root / "tmp"
            tmp.mkdir()
            stub_dir = root / "bin"
            stub_dir.mkdir()
            log = root / "curl.log"
            self._write_stub(
                stub_dir,
                "curl",
                'for arg in "$@"; do\n'
                '  if [[ "$arg" == "--config" ]]; then\n'
                "    cat >/dev/null\n"
                "  fi\n"
                "done\n"
                f"printf '%s\\n' \"$@\" > {shlex.quote(str(log))}\n"
                "exit 42\n",
            )
            base_env = _clean_env(
                PATH=f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                TMPDIR=str(tmp),
            )
            urls = (
                "https://example.com/model.zip",
                "file:///tmp/model.zip",
                "http://127.0.0.1/model.zip",
                "http://127.0.0.1:8080/model.zip",
                "http://localhost/model.zip",
                "http://localhost:8080/model.zip",
                "http://[::1]/model.zip",
                "http://[::1]:8080/model.zip",
            )
            for url in urls:
                with self.subTest(url=url):
                    result = _run(
                        FETCH_SCRIPT,
                        "--url",
                        url,
                        "--sha256",
                        "0" * 64,
                        "--output",
                        str(root / "out"),
                        env=base_env,
                    )
                    self.assertEqual(result.returncode, 42, result.stderr)
                    arguments = log.read_text(encoding="utf-8").splitlines()
                    self.assertEqual(arguments[-2:], ["--", url])
            token_result = _run(
                FETCH_SCRIPT,
                "--url",
                "http://127.0.0.1:8080/model.zip",
                "--sha256",
                "0" * 64,
                "--output",
                str(root / "out-token"),
                env={
                    **base_env,
                    "INK2TEXT_MODEL_TOKEN": "test-token",
                },
            )
            self.assertEqual(token_result.returncode, 42, token_result.stderr)
            arguments = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                arguments[-2:],
                ["--", "http://127.0.0.1:8080/model.zip"],
            )
            self.assertIn("--config", arguments)
            self.assertEqual(list(tmp.iterdir()), [])

    def test_cleanup_runs_when_download_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tmp = root / "tmp"
            tmp.mkdir()
            stub_dir = root / "bin"
            stub_dir.mkdir()
            self._write_stub(stub_dir, "curl", "exit 42\n")
            output = root / "out"
            result = _run(
                FETCH_SCRIPT,
                "--url",
                "https://example.com/model.zip",
                "--sha256",
                "0" * 64,
                "--output",
                str(output),
                env=_clean_env(
                    PATH=f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                    TMPDIR=str(tmp),
                ),
            )
            self.assertEqual(result.returncode, 42, result.stderr)
            self.assertEqual(list(tmp.iterdir()), [])
            self.assertEqual(list(output.glob(".model-stage.*")), [])

    def test_failed_stage_temp_creation_still_cleans_download_temp_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tmp = root / "tmp"
            tmp.mkdir()
            stub_dir = root / "bin"
            stub_dir.mkdir()
            marker = root / "mktemp-called"
            fake_temp = tmp / "ink2text-model-download.first"
            self._write_stub(
                stub_dir,
                "mktemp",
                f"if [[ -f {shlex.quote(str(marker))} ]]; then\n"
                "  exit 1\n"
                "fi\n"
                f"touch {shlex.quote(str(marker))}\n"
                f"mkdir -p {shlex.quote(str(fake_temp))}\n"
                f"printf '%s\\n' {shlex.quote(str(fake_temp))}\n",
            )
            result = _run(
                FETCH_SCRIPT,
                "--url",
                "https://example.com/model.zip",
                "--sha256",
                "0" * 64,
                "--output",
                str(root / "out"),
                env=_clean_env(
                    PATH=f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                    TMPDIR=str(tmp),
                ),
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(marker.is_file())
            self.assertFalse(fake_temp.exists())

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

    def test_rejects_incomplete_compiled_model_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, digest = _make_model_archive(
                root,
                {"inknet_byclass.mlmodelc/weights.bin": "incomplete"},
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
        self.assertIn("missing coremldata.bin", result.stderr)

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
            "`https://`",
            "`file://`",
            "loopback `http://`",
        ):
            self.assertIn(expected, document)


class DocumentationDriftTests(unittest.TestCase):
    def test_docs_match_current_model_and_file_maps(self):
        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("geometry.py", root_readme)
        self.assertNotIn("(torch-importing modules)", root_readme)
        self.assertIn("make -C apps/Ink2Text package", root_readme)

        architecture = (ROOT / "docs" / "ARCHITECTURE.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("tests/test_paths.py", architecture)
        self.assertIn("Ink2TextAppTests", architecture)
        self.assertIn("CanvasGestureTests", architecture)
        self.assertIn("loopback HTTP", architecture)

        spec = (ROOT / "docs" / "SPEC.md").read_text(encoding="utf-8")
        self.assertNotIn("No sample upload in 0.28", spec)
        self.assertIn("geometry.py", spec)
        self.assertIn("CharacterTextEdit.swift", spec)
        self.assertIn("`https://`", spec)
        self.assertIn("`file://`", spec)
        self.assertIn("loopback `http://`", spec)

        app_readme = (ROOT / "apps" / "Ink2Text" / "README.md").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("before Beta 0.20", app_readme)
        self.assertIn("CharacterTextEdit.swift", app_readme)
        self.assertIn("CanvasGestureTests", app_readme)

        package_readme = (ROOT / "ink2text" / "README.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("geometry.py", package_readme)

        tests_readme = (ROOT / "tests" / "README.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("test_paths.py", tests_readme)


if __name__ == "__main__":
    unittest.main()
