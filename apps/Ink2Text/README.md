# Ink2Text for macOS (SwiftUI foundation)

This folder is the start of the native Ink2Text app: SwiftUI for the shell,
AppKit for the drawing surface, and the Python core behind the existing JSON
bridge.

It is a development shell, not a packaged release. There is no `.app`, no Core
ML model, and no App Store build yet. Beta 0.17 ships the Python core and this
SwiftUI macOS foundation.

## What works

- A pannable, zoomable canvas that draws with a black brush and keeps vector
  strokes, not pixels. Scroll or option-drag pans; pinch, ⌘-scroll, or a mouse
  wheel zooms; double-click fits the page.
- Debounced whole-canvas recognition against the live Python bridge, launched
  and stopped by the app. If `inknet_byclass.pth` exists in the repository the
  bridge loads it automatically.
- Live text panel, copy to clipboard, save canvas as PNG, undo/redo, new
  drawing.
- Character strip with confidence, lock and stale markers.
- A model view card showing a 64×64 crop of the selected character, its top
  three guesses with confidence bars, and a confident/unsure/no-signal status.
- Clicking a guess locks the selected character as a manual override through
  the bridge. Manual overrides persist for the drawing and can be released from
  the model card to return to automatic decoding.
- Settings for the engine, debounce, candidate count, context, segmentation
  thresholds with reset, brush, and the quiet support link. Recognition option
  changes trigger a fresh pass.
- Clean shutdown of the bridge on quit and on `SIGTERM`/`SIGINT`/`SIGHUP`.

## What is deliberately missing

- A published 95-class InkNet checkpoint. Train the EMNIST ByClass baseline
  locally with `python -m ink2text.inknet.train` from the repository root and the
  app will pick up `inknet_byclass.pth`; punctuation and symbols are not
  supervised yet.
- Free-form editing of recognised text. The text panel is copyable and
  individual characters can be corrected with manual locks, but the text is not
  an editable document yet.
- Core ML. The `InkRecognitionEngine` protocol is the seam where a native
  classifier will plug in.
- App packaging, signing, notarisation, and an app icon.

## Requirements

- macOS 14 or later
- Xcode (SwiftUI's `@State`/`@Environment` macros need the Xcode toolchain, not
  only the Command Line Tools)
- Python 3.12+ with the packages in the repository `requirements.txt`

## Build and run

From this folder:

```bash
make run          # build and launch the app
make test         # unit tests, no Python needed
make test-all     # unit tests plus the live bridge test
```

or directly:

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  swift run Ink2Text
```

`make` picks Xcode automatically. If Xcode lives elsewhere, set
`DEVELOPER_DIR` yourself.

The app finds the repository by walking up from its working directory and
bundle, then launches:

```text
python3 -u -m ink2text.bridge --serve --quiet
```

It reads the one-line handshake from stdout, stores the bearer token, and talks
to `127.0.0.1` only. Override discovery when needed:

| Variable | Purpose |
| --- | --- |
| `INK2TEXT_PYTHON` | Python interpreter to use. |
| `INK2TEXT_ROOT` | Repository root containing `ink2text/`. |
| `INK2TEXT_CHECKPOINT` | InkNet checkpoint passed to the bridge; defaults to `inknet_byclass.pth` when present. |
| `INK2TEXT_SUPPORT_URL` | Shows the Support button when set to an `https` URL. |
| `INK2TEXT_INTEGRATION` | `1` enables the live bridge test. |

## Architecture

```text
Ink2TextCore      Foundation only: Models/ (JSON models, options, response
                  shapes, version) and Bridge/ (client, process, locator).
Ink2TextStudio    StudioModel.swift: @Observable drawing, undo/redo, debounce,
                  selection, model-view state, connection lifecycle.
Ink2Text          App/ entry point + support link; Canvas/ AppKit drawing +
                  PNG export; Views/ window, inspector, settings, character
                  crop.
```

See [`docs/ARCHITECTURE.md`](../../docs/ARCHITECTURE.md) for the file-by-file
map shared with the Python package.

Rules worth keeping:

- `Ink2TextCore` has no SwiftUI, AppKit, or Python imports. It is the part that
  ports to iPad.
- The wire format is owned by `ink2text/` in Python. Swift mirrors it and never
  invents fields. Unknown option keys are rejected by the server, so
  `InkRecognitionOptions` must gain a field before the UI can send it.
- `document_id` changes with `New Drawing`. Reusing it while editing is what
  keeps character locks stable; changing it stops locks leaking across
  drawings.
- Confidence thresholds in the UI mirror the server lock threshold (95%).
- All state mutation happens on the main actor. Recognition is the only async
  boundary.

## Tests

`Tests/Ink2TextCoreTests` pins the JSON shapes against the spec example,
validation limits, option ranges, handshake decoding, and (opt-in) a real
bridge round trip including lock/unlock overrides. `Tests/Ink2TextStudioTests`
covers undo/redo, debounce coalescing, stale-result rejection after
`New Drawing`, brush clamping, model-view status, manual lock actions, and
segmentation option handoff/reset.

```bash
make test-all
```

## Next steps

1. Decide how to distribute the trained EMNIST ByClass baseline; reference
   metrics are in [`MODEL_CARD.md`](../../docs/MODEL_CARD.md), and you can train
   locally meanwhile with `python -m ink2text.inknet.train`.
2. Add the 95-class symbol data and tune context decoding.
3. Expose segmentation thresholds for tuning on real drawings and add
   free-form text editing.
4. Move segmentation and inference to Core ML for the iPad build; the JSON
   contract stays as the reference.
5. Package, sign, and notarise the macOS app after the 0.16 UI polish.
