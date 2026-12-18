# Ink2Text for macOS (SwiftUI foundation)

This folder is the start of the native Ink2Text app: SwiftUI for the shell,
AppKit for the drawing surface, a native Core ML recognition engine
(`Ink2TextNative`), and the Python core behind the JSON bridge as fallback.

It is a development shell, not a packaged release. There is no `.app`, no
bundled Core ML model, and no App Store build yet. Beta 0.22 ships the Python
core (including optional Core ML export), the Swift native recognition engine,
and this SwiftUI macOS foundation.

## What works

- A pannable, zoomable canvas that draws with a black brush and keeps vector
  strokes, not pixels. Scroll or option-drag pans; pinch, ⌘-scroll, or a mouse
  wheel zooms; double-click fits the page.
- Debounced whole-canvas recognition through a pluggable
  `InkRecognitionEngine`. Automatic mode prefers the native Core ML engine when
  an exported `.mlpackage` or compiled `.mlmodelc` is found via `INK2TEXT_COREML`,
  app/bundle resources, or walking up the repository; otherwise it starts and
  stops the live Python bridge. If `inknet_byclass.pth` exists in the repository
  the bridge loads it automatically. Settings can force either backend and
  shows the active engine, model path, and any fallback notice.
- `Ink2TextNative` ports segmentation, 64x64 crop rendering and features,
  context decoding, automatic/manual locks, and local correction memory to
  Swift, and loads the exported Core ML classifier directly. It shares
  `corrections.json` with the Python bridge and enables the opt-in pixel-keyed
  prediction cache for unchanged crops.
- Stale-result protection: recognition passes carry a generation token and
  results from superseded passes are discarded, even inside the same document.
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
- Settings for the backend preference, engine status/model path, debounce,
  candidate count, context, corrections, segmentation thresholds with reset,
  brush, and the quiet support link. Recognition option changes trigger a fresh
  pass.
- VoiceOver labels, values, help, and selected traits for the canvas, toolbar,
  slider controls, character chips, candidate locks, and crop preview.
- Clean shutdown of native inference work and the bridge process on quit and on
  `SIGTERM`/`SIGINT`/`SIGHUP`.

## What is deliberately missing

- A published 95-class InkNet checkpoint. Train the default mixed baseline
  locally with `python -m ink2text.inknet.train` from the repository root and
  the app will pick up `inknet_byclass.pth`. Retrain checkpoints created before
  Beta 0.20 (the pooled classifier head is now 4x4 instead of 8x8). The
  default recipe supervises all 94 non-space classes with EMNIST plus synthetic
  glyphs; punctuation is not validated on real handwriting yet. Fresh mixed
  baseline metrics are in [`MODEL_CARD.md`](../../docs/MODEL_CARD.md).
- Character-level replacement of ranges inside the text editor. Text edits are
  currently a whole-text local override; per-character overrides use manual
  locks and the correction memory.
- A published/bundled Core ML model. Export a locally trained checkpoint with
  `python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --coreml inknet_byclass.mlpackage`
  in a Python 3.12 environment with `requirements-coreml.txt`; the native engine
  loads it automatically. Without a local model, automatic mode falls back to
  the Python bridge.
- App packaging, signing, notarisation, and an app icon.

## Requirements

- macOS 14 or later
- Xcode (SwiftUI's `@State`/`@Environment` macros need the Xcode toolchain, not
  only the Command Line Tools)
- Python 3.12+ with the packages in the repository `requirements.txt` for
  training, Core ML export, and the Python bridge fallback. Native Core ML
  recognition does not require Python once an exported model exists.

## Build and run

From this folder:

```bash
make run          # build and launch the app
make test         # unit tests, no Python needed
make test-all     # unit tests plus the live bridge test
make smoke        # live bridge integration tests only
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
| `INK2TEXT_COREML` | Explicit `.mlpackage`/`.mlmodelc` path (or directory) for the native Core ML engine. |
| `INK2TEXT_SUPPORT_URL` | Shows the Support button when set to an `https` URL. |
| `INK2TEXT_INTEGRATION` | `1` enables the live bridge test. |

## Architecture

```text
Ink2TextCore      Foundation only: Models/ (JSON models, options, response
                  shapes, version) and Bridge/ (client, process, locator).
Ink2TextNative    Core ML + CoreGraphics: InkCoreMLClassifier and model
                  locator, InkNativeEngine (port of segmentation, rendering,
                  decoding, locks, correction memory), bundled words.txt.
Ink2TextStudio    StudioModel.swift: @Observable drawing, undo/redo, debounce,
                  generation-guarded recognition, selection, model-view state,
                  backend preference/fallback, connection lifecycle.
Ink2Text          App/ entry point + support link; Canvas/ AppKit drawing +
                  VoiceOver canvas + PNG export; Views/ window, inspector,
                  settings, character crop.
```

See [`docs/ARCHITECTURE.md`](../../docs/ARCHITECTURE.md) for the file-by-file
map shared with the Python package.

Rules worth keeping:

- `Ink2TextCore` has no SwiftUI, AppKit, or Python imports. It is the part that
  ports to iPad.
- `Ink2TextNative` conforms to `InkRecognitionEngine`; automatic mode prefers
  it when a Core ML model is available and falls back to the Python bridge on
  missing/failed models. Explicit native/bridge selection is persisted in
  `UserDefaults`. Native and Python engines share the same local
  `corrections.json`.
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
`Tests/Ink2TextNativeTests` covers the Swift segmentation/decoding/lock/correction
port, Core ML model validation/locator, bundled context, and a local Core ML
smoke test when a model exists.
`Tests/Ink2TextStudioTests` covers undo/redo, debounce coalescing,
stale-result rejection after `New Drawing` and for superseded in-flight passes
in the same document, brush clamping, model-view status, text editing/restore,
custom character locks, correction summary actions, segmentation option
handoff/reset, automatic native preference and bridge fallback, explicit
backend selection, preference persistence, and (opt-in) live automatic/bridge
integration.

```bash
make test
make test-all
make smoke
```

## Accessibility

The macOS shell targets VoiceOver and keyboard use across the drawing and
inspection flow:

- Toolbar buttons are icon-only visually but carry explicit accessibility
  labels such as “Recognise now”, “Copy text”, and “Save canvas as PNG”.
- The AppKit canvas is an accessibility group labelled “Handwriting canvas”
  whose value reports the stroke count (or “Empty canvas”) and whose help text
  describes the current brush size plus pan, zoom, and fit gestures.
- Character chips announce the character (with “space” for gaps), rounded
  confidence, and locked/stale state, and expose the selected trait.
- Model-view candidate rows announce “Lock as …” and mark the chosen guess as
  selected; the crop preview is described as a 64 by 64 character crop.
- Sliders for brush size, recognition debounce, and segmentation ratios expose
  names and spoken values; decorative icons, progress indicators, and status
  dots are hidden from assistive technology.
- The recognised text editor is labelled “Recognised text”; all other actions
  use visible text labels.

Manual checklist before a UI release:

1. Turn on VoiceOver (`⌘F5`) and tab through the toolbar, canvas, inspector,
   and Settings without using the pointer.
2. Confirm the canvas announces stroke-count changes after drawing and Undo.
3. Select character chips and confirm glyph, confidence, lock/stale state, and
   selection are spoken; confirm candidate locks announce the selected guess.
4. Check that the brush, debounce, and segmentation sliders speak their labels
   and current values.

## Screenshots

No binary screenshots are committed yet. When preparing documentation images:

1. Run `make run` with a locally trained `inknet_byclass.pth` and draw a short
   two-line sample that exercises lowercase, uppercase, digits, and punctuation.
2. Capture the full window at 2x on a Retina display (about 2360×1520 pixels)
   with the inspector visible, using `⌘⇧4` then Space, or from the repository
   root `screencapture -w -o docs/screenshots/studio.png`.
3. Capture Settings with the Engine/Recognition sections visible at a 1000×1440
   window size.
4. Use only synthetic or non-private drawings; never include personal notes,
   paths, or tokens. Optimise PNGs before adding them to the repository and
   reference them from the README.

## Next steps

1. Validate synthetic symbol training against real handwriting, then tune
   context decoding and multi-line/space thresholds on real drawings.
2. Decide how to distribute the mixed 94-class baseline; fresh metrics are in
   [`MODEL_CARD.md`](../../docs/MODEL_CARD.md), and you can train locally
   meanwhile with `python -m ink2text.inknet.train`.
3. Bundle an exported Core ML model inside the signed app, then package, sign,
   and notarise macOS releases after the Beta 0.22 native-engine pass; the JSON
   bridge stays available as a compatibility fallback.
