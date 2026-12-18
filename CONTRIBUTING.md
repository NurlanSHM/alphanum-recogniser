# Contributing

Thanks for your interest in Ink2Text. The project is a free, local-only
handwriting-to-text app with a Python recognition core and a native macOS Swift
shell. Focused issues and well-scoped pull requests are welcome.

## Code of conduct

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs and requesting features

- Search existing issues before opening a new one.
- Use the issue templates for bug reports and feature requests.
- For a bug, include the Python version, macOS version, exact command, and the
  full traceback if one is available.
- Do not attach private data, credentials, personal drawings, or large model
  files.

## Development setup

```bash
git clone https://github.com/NurlanSHM/alphanum-recogniser.git
cd alphanum-recogniser

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Run the checks before opening a pull request:

```bash
ruff check .
python -m unittest discover -s tests -v
```

The Python test suite is display-free and uses synthetic tensors, so it does not
require EMNIST or pretrained weights. Core ML conversion tests are skipped
unless `coremltools` is installed (optional `requirements-coreml.txt` in a
Python 3.12 environment on macOS). The macOS shell has its own tests:

```bash
make -C apps/Ink2Text test       # contract and state tests, no Python needed
make -C apps/Ink2Text test-all   # also runs the live bridge test
```

To check app-bundle assembly without a Core ML model (layout only):

```bash
make -C apps/Ink2Text bundle CONFIGURATION=debug ALLOW_MISSING_MODEL=1
```

## Pull requests

Medium and major code changes must go through a pull request; do not commit
them directly to `main`.

1. Open an issue first for larger changes or behaviour changes.
2. Create a focused branch from `main`.
3. Keep the change scoped to one concern.
4. Add or update tests when behaviour changes.
5. Update the README, model card, or specification when user-facing behaviour
   changes.
6. Open the pull request using the repository template.

Small fixes, documentation improvements, and test additions can go straight to
a pull request.

## Style

- Follow the existing Python package structure under `ink2text/`. The
  `recognition/` modules (`charset`, `strokes`, `segment`, `render`, `decode`,
  `engine`) stay free of UI imports and torch; only `inknet/model.py` and
  `inknet/train.py` import torch.
- Check [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) before moving files or
  adding a new module; update its ownership tables in the same pull request.
- Keep `Ink2TextCore` free of SwiftUI and AppKit imports so it ports to iPad.
  The Swift wire format mirrors the Python JSON contract and must not invent
  fields.
- Keep icon-only controls accessibility-labelled, give stateful controls spoken
  values, and hide decorative icons from assistive technology.
- Keep paths relative to the project directory so entry points work from any
  working directory.
- Prefer standard-library `unittest` for Python tests; the suite must run
  without a display.
- Use clear, concise UI text and match the existing SwiftUI style.

## Data and model files

Do not commit:

- `*.pth`, `*.pt`, `*.onnx`, `*.mlpackage`, `*.mlmodelc`, or report files
- EMNIST data under `data/`
- generated training reports (`*.report.json`)
- Swift build products under `apps/Ink2Text/.build/` and bundles under
  `apps/Ink2Text/dist/` or `*.app/`
- local environment files or virtual environments

These are ignored by `.gitignore` and are not part of the source distribution.

## License

By contributing, you agree that your contribution is licensed under the same
terms as the project. See [LICENSE](LICENSE).
