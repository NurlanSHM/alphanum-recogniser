# Ink2Text for macOS (SwiftUI foundation)

This folder is the start of the native Ink2Text app: SwiftUI for the shell,
AppKit for the drawing surface, and the Python core behind the existing JSON
bridge.

It is a development shell, not a packaged release. There is no `.app`, no Core
ML model, and no App Store build yet. Beta 0.20 ships the Python core and this
SwiftUI macOS foundation.

## What works

- A pannable, zoomable canvas that draws with a black brush and keeps vector
  strokes, not pixels. Scroll or option-drag pans; pinch, ⌘-scroll, or a mouse
  wheel zooms; double-click fits the page.
- Debounced whole-canvas recognition against the live Python bridge, launched
  and stopped by the app. If `inknet_byclass.pth` exists in the repository the
  bridge loads it automatically.
- Live text panel with direct free-form editing: typing stores a local edit,
  an Edited badge tracks it, and Restore returns to live recognition.
- Character strip with confidence, lock and stale markers.
- A model view card showing a 64×64 crop of the selected character, its top
  three guesses with confidence bars, a free-form single-character lock field,
  and a confident/unsure/no-signal status.
- Clicking a guess or entering any printable non-space ASCII glyph locks the
  selected character as a manual override through the bridge. Manual overrides
  persist for the drawing and can be released from the model card to return to
  automatic decoding.
- Manual overrides teach a local correction memory. Similar character crops get
  a soft candidate boost on later drawings; Settings shows learned sample counts
  and offers a Clear Learned Corrections action.
- Settings for the engine, debounce, candidate count, context, corrections,
  segmentation thresholds with reset, brush, and the quiet support link.
  Recognition option changes trigger a fresh pass.
- Clean shutdown of the bridge on quit and on `SIGTERM`/`SIGINT`/`SIGHUP`.

## What is deliberately missing

- A published 95-class InkNet checkpoint. Train the default mixed baseline
  locally with `python -m ink2text.inknet.train` from the repository root and
  the app will pick up `inknet_byclass.pth`. Retrain checkpoints created before
  Beta 0.20 (the pooled classifier head is now 4x4 instead of 8x8). The
  default recipe supervises all 94 non-space classes with EMNIST plus synthetic
  glyphs; punctuation is not validated on real handwriting yet.
- Character-level replacement of ranges inside the text editor. Text edits are
  currently a whole-text local override; per-character overrides use manual
  locks and the correction memory.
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
validation limits, option ranges, handshake and correction decoding, and (opt-in)
a real bridge round trip including lock/unlock overrides and correction memory.
`Tests/Ink2TextStudioTests` covers undo/redo, debounce coalescing,
stale-result rejection after `New Drawing`, brush clamping, model-view status,
text editing/restore, custom character locks, correction summary actions, and
segmentation option handoff/reset.

```bash
make test-all
```

## Next steps

1. Decide how to distribute the mixed 94-class baseline; reference metrics are
   in [`MODEL_CARD.md`](../../docs/MODEL_CARD.md), and you can train locally
   meanwhile with `python -m ink2text.inknet.train`.
2. Validate synthetic symbol training against real handwriting, then tune
   context decoding and multi-line/space thresholds on real drawings.
3. Move segmentation and inference to Core ML for the iPad build; the JSON
   contract stays as the reference.
4. Package, sign, and notarise the macOS app after the 0.20 UI polish.
