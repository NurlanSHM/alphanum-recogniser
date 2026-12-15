# macOS App Bundle

[![macOS app](https://github.com/NurlanSHM/alphanum-recogniser/actions/workflows/macos-app.yml/badge.svg?branch=main)](https://github.com/NurlanSHM/alphanum-recogniser/actions/workflows/macos-app.yml)

This directory builds a lightweight macOS `.app` wrapper for CharNet Studio.
The bundle is useful for launching the app from Finder, Spotlight, or the Dock
without remembering a terminal command.

It is **not** a standalone distribution yet: it points at this checkout and at
a Python interpreter that has Tkinter and PyTorch installed.

## Build

From the repository root:

```bash
./macos/build_app.sh
open "macos/build/CharNet Studio.app"
```

Or use the local Makefile:

```bash
make -C macos run
```

The build script:

1. Finds a Python interpreter with `tkinter` and `torch`.
2. Creates `macos/build/CharNet Studio.app`.
3. Stores the project path and interpreter path in the bundle resources.
4. Adds the app icon and metadata.
5. Ad-hoc signs the bundle for local use.

The generated `build/` directory is ignored by git.

## Verify

```bash
./macos/verify_app.sh
```

The verification script checks the bundle metadata, icon, executable, and code
signature, then runs the bundled launcher with `--help`. It is also run in CI
on every change under `macos/`.

## Interpreter selection

The launcher checks, in order:

1. `CHARNET_PYTHON`
2. `.venv/bin/python` in the repository
3. The interpreter recorded at build time
4. `/usr/local/bin/python3`
5. `/opt/homebrew/bin/python3`
6. `python3` from `PATH`

Every candidate is checked with `import tkinter, torch` before it is used.

If your default `python3` lacks Tkinter, use a python.org build or set:

```bash
CHARNET_PYTHON=/path/to/python3 ./macos/build_app.sh
```

## Icon

The bundle ships `AppIcon.icns`. The source generator is `make_icon.py`; it
uses Pillow, which is already a runtime dependency.

Regenerate the icon after changing the design:

```bash
python3 macos/make_icon.py macos/AppIcon.icns
```

To use a different icon without changing the repository, pass `CHARNET_ICON`:

```bash
CHARNET_ICON=/path/to/MyIcon.icns ./macos/build_app.sh
```

## Gatekeeper

The bundle is ad-hoc signed for local use. If you copy it to another Mac and
macOS blocks it, right-click the app and choose **Open**, or allow it under
**System Settings → Privacy & Security**. For wider distribution the app needs
a Developer ID signature and notarisation.

## Logs and overrides

- Finder launches write output to:
  `~/Library/Logs/CharNet Studio/CharNet Studio.log`
- Logs are rotated once at 5 MB to `CharNet Studio.log.1`.
- Set `CHARNET_HOME` to run the bundle against a different checkout.
- Set `CHARNET_PYTHON` to force a specific interpreter at launch time.
- Set `CHARNET_LOG` to send launcher output somewhere else.

## Cleaning

```bash
make -C macos clean
```

## Current limitations

- The app expects the project directory to remain available.
- Dependencies are not bundled inside the `.app`.
- The bundle is not signed for distribution; it is ad-hoc signed for local use.
- The app menu may be labelled with the active Python distribution rather than
  CharNet Studio; a standalone PyInstaller or py2app build would fix this.
- A future standalone build can use PyInstaller or py2app and ship the Python
  runtime and dependencies inside the bundle.
