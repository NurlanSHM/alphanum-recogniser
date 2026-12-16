# Contributing

Thanks for your interest in CharNet Studio. This project is a small desktop
machine-learning application, so focused bug reports and well-scoped pull
requests are especially useful.

## Code of conduct

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs and requesting features

- Search existing issues before opening a new one.
- Use the issue templates for bug reports and feature requests.
- For a bug, include the Python version, operating system, exact command, and
  the full traceback if one is available.
- Do not attach private data, credentials, or large model files.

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

The tests are display-free and use synthetic tensors, so they do not require
EMNIST or pretrained weights.

## Pull requests

Medium and major code changes must go through a pull request; do not commit
them directly to `main`.

1. Open an issue first for larger changes or behaviour changes.
2. Create a focused branch from `main`.
3. Keep the change scoped to one concern.
4. Add or update tests when behaviour changes.
5. Update the README or model card when user-facing behaviour changes.
6. Open the pull request using the repository template.

Small fixes, documentation improvements, and test additions can go straight
to a pull request.

## Style

- Follow the existing Python style and keep the single-file application
  structure unless a refactor is the explicit purpose of the change.
- Keep paths relative to the project directory so every entry point works from
  any working directory.
- Prefer standard-library `unittest` for tests; the suite must run without a
  display.
- Keep UI text concise and consistent with the existing dark theme.

## Data and model files

Do not commit:

- `*.pth`, `*.pt`, or `*.onnx` files
- EMNIST data under `data/`
- correction prototypes such as `charnet32_corrections.pt`
- local environment files or virtual environments

These are ignored by `.gitignore` and are not part of the source distribution.

## License

By contributing, you agree that your contribution is licensed under the same
terms as the project. See [LICENSE](LICENSE).
