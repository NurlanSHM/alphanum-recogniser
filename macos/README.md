# macOS App Bundle

This directory builds a lightweight macOS `.app` wrapper for CharNet Studio.
The bundle is useful for launching the app from Finder without remembering a
terminal command.

It is **not** a standalone distribution yet: it points at this checkout and at
a Python interpreter that has Tkinter and PyTorch installed.

## Build

From the repository root:

```bash
./macos/build_app.sh
open "macos/build/CharNet Studio.app"
```

The build script:

1. Finds a Python interpreter with `tkinter` and `torch`.
2. Creates `macos/build/CharNet Studio.app`.
3. Stores the project path and interpreter path in the bundle resources.
4. Ad-hoc signs the bundle for local use.

The generated `build/` directory is ignored by git.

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

## Gatekeeper

The bundle is ad-hoc signed for local use. If you copy it to another Mac and
macOS blocks it, right-click the app and choose **Open**, or allow it under
**System Settings → Privacy & Security**. For wider distribution the app needs
a Developer ID signature and notarisation.

## Logs and overrides

- Finder launches write output to:
  `~/Library/Logs/CharNet Studio/CharNet Studio.log`
- Set `CHARNET_HOME` to run the bundle against a different checkout.
- Set `CHARNET_PYTHON` to force a specific interpreter at launch time.

## Current limitations

- The app expects the project directory to remain available.
- Dependencies are not bundled inside the `.app`.
- The bundle is unsigned for distribution; it is ad-hoc signed for local use.
- A future standalone build can use PyInstaller or py2app and ship the Python
  runtime and dependencies inside the bundle.
