"""Package import boundaries and lazy top-level exports."""

from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LazyImportTests(unittest.TestCase):
    def test_recognition_charset_imports_without_pillow_or_torch(self):
        script = """
import importlib.abc
import sys

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"PIL", "torch", "torchvision"}:
            raise ModuleNotFoundError(f"blocked {fullname}", name=fullname)
        return None

sys.meta_path.insert(0, Blocker())
import ink2text
from ink2text.recognition import charset
assert charset.NUM_CLASSES == 95
assert ink2text.__version__
assert "Engine" in ink2text.__all__
assert "Engine" not in vars(ink2text)
assert "Engine" in dir(ink2text)
print("ok")
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertEqual(result.stdout.strip(), "ok")

    def test_only_model_and_train_import_torch(self):
        allowed = {
            Path("ink2text/inknet/model.py"),
            Path("ink2text/inknet/train.py"),
        }
        violations: list[str] = []
        for path in sorted((ROOT / "ink2text").rglob("*.py")):
            relative = path.relative_to(ROOT)
            if relative in allowed:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                imported: list[str] = []
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    imported = [node.module]
                if any(
                    name.split(".", 1)[0] in {"torch", "torchvision"}
                    for name in imported
                ):
                    violations.append(str(relative))
        self.assertEqual(violations, [])

    def test_preprocess_and_synthetic_import_without_torch_or_torchvision(self):
        script = """
import importlib.abc
import sys

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"torch", "torchvision"}:
            raise ModuleNotFoundError(f"blocked {fullname}", name=fullname)
        return None

sys.meta_path.insert(0, Blocker())
from ink2text.inknet import preprocess, synthetic
assert preprocess.input_array
array, target = synthetic.SyntheticAscii(
    1, train=False, augment=False, classes=("!",)
)[0]
assert array.shape == (1, 64, 64)
assert target == 1
print("ok")
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertEqual(result.stdout.strip(), "ok")

    def test_evaluation_imports_without_torch_or_torchvision(self):
        script = """
import importlib.abc
import sys

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"torch", "torchvision"}:
            raise ModuleNotFoundError(f"blocked {fullname}", name=fullname)
        return None

sys.meta_path.insert(0, Blocker())
from ink2text import evaluation
assert evaluation.score_predictions(["a"], ["a"])["cer"] == 0.0
print("ok")
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertEqual(result.stdout.strip(), "ok")

    def test_top_level_recognition_exports_load_lazily(self):
        import ink2text

        from ink2text import Engine, InkDocument, Point, Stroke

        self.assertIs(ink2text.Engine, Engine)
        self.assertIs(Engine, vars(ink2text)["Engine"])
        self.assertEqual(Stroke("s", [Point(1.0, 2.0)]).id, "s")
        self.assertEqual(InkDocument(100.0, 100.0, []).strokes, [])
        with self.assertRaises(AttributeError):
            getattr(ink2text, "MissingSymbol")

    def test_module_dir_is_sorted_unique_and_includes_public_exports(self):
        import ink2text

        names = dir(ink2text)
        self.assertEqual(names, sorted(set(names)))
        self.assertTrue(set(ink2text.__all__) <= set(names))
        with self.assertRaisesRegex(AttributeError, "has no attribute 'MissingSymbol'"):
            getattr(ink2text, "MissingSymbol")


class VersionParityTests(unittest.TestCase):
    def test_swift_and_python_version_constants_match(self):
        from ink2text import version

        swift_source = (
            ROOT / "apps/Ink2Text/Sources/Ink2TextCore/Models/Version.swift"
        ).read_text(encoding="utf-8")
        self.assertIn(f'semantic = "{version.__version__}"', swift_source)
        self.assertIn(f'displayName = "{version.DISPLAY_NAME}"', swift_source)
        self.assertIn(
            f"protocolVersion = {version.PROTOCOL_VERSION}",
            swift_source,
        )


if __name__ == "__main__":
    unittest.main()
