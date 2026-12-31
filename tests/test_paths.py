"""Local application data path resolution tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ink2text import paths


class AppDataDirTests(unittest.TestCase):
    def test_macos_uses_application_support_and_ignores_env(self):
        home = Path("/Users/example")
        base = paths._base_data_dir(
            "darwin",
            "posix",
            {"APPDATA": "/ignored", "XDG_DATA_HOME": "/ignored"},
            home,
        )
        self.assertEqual(base, home / "Library" / "Application Support")
        self.assertEqual(
            base / paths.APP_NAME,
            home / "Library" / "Application Support" / "Ink2Text",
        )

    def test_windows_uses_absolute_appdata(self):
        home = Path("/Users/example")
        base = paths._base_data_dir(
            "win32",
            "nt",
            {"APPDATA": "/var/appdata"},
            home,
        )
        self.assertEqual(base, Path("/var/appdata"))
        self.assertEqual(base / "Ink2Text", Path("/var/appdata/Ink2Text"))

    def test_windows_ignores_empty_and_relative_appdata(self):
        home = Path("/Users/example")
        fallback = home / "AppData" / "Roaming"
        for value in ("", ".", "relative/appdata", "~/appdata", None):
            environ = {} if value is None else {"APPDATA": value}
            with self.subTest(value=value):
                base = paths._base_data_dir("win32", "nt", environ, home)
                self.assertEqual(base, fallback)
                self.assertTrue(base.is_absolute())

    def test_linux_uses_absolute_xdg_data_home(self):
        home = Path("/home/example")
        base = paths._base_data_dir(
            "linux",
            "posix",
            {"XDG_DATA_HOME": "/var/xdg"},
            home,
        )
        self.assertEqual(base, Path("/var/xdg"))

    def test_linux_ignores_empty_and_relative_xdg_data_home(self):
        home = Path("/home/example")
        fallback = home / ".local" / "share"
        for value in ("", ".", "relative/data", "~/data", None):
            environ = {} if value is None else {"XDG_DATA_HOME": value}
            with self.subTest(value=value):
                base = paths._base_data_dir("linux", "posix", environ, home)
                self.assertEqual(base, fallback)
                self.assertTrue(base.is_absolute())

    def test_app_data_dir_appends_requested_name(self):
        with mock.patch.object(paths, "_base_data_dir", return_value=Path("/base")):
            self.assertEqual(paths.app_data_dir(), Path("/base/Ink2Text"))
            self.assertEqual(paths.app_data_dir("Custom"), Path("/base/Custom"))

    def test_ensure_app_data_dir_creates_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            with mock.patch.object(paths, "_base_data_dir", return_value=base):
                created = paths.ensure_app_data_dir("Created")
            self.assertEqual(created, base / "Created")
            self.assertTrue(created.is_dir())

    def test_absolute_env_path_requires_an_absolute_existing_shape(self):
        self.assertIsNone(paths._absolute_env_path(None))
        self.assertIsNone(paths._absolute_env_path(""))
        self.assertIsNone(paths._absolute_env_path("relative/path"))
        self.assertIsNone(paths._absolute_env_path("~/expanded"))
        self.assertEqual(paths._absolute_env_path("/absolute/path"), Path("/absolute/path"))

    def test_ensure_app_data_dir_is_idempotent_and_keeps_existing_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            app_dir = base / "Ink2Text"
            app_dir.mkdir()
            sentinel = app_dir / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with mock.patch.object(paths, "_base_data_dir", return_value=base):
                created = paths.ensure_app_data_dir()
            self.assertEqual(created, app_dir)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
