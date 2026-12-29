# Ink2Text for macOS (native SwiftUI shell)

This folder is the native Ink2Text app: SwiftUI for the shell, AppKit for the
drawing surface, a native Core ML recognition engine (`Ink2TextNative`), and
the Python core behind the JSON bridge as fallback.

Beta 0.41 scales and balances training data on the same residual attention
InkNet and 64x64-to-95 contract: 120,000 synthetic glyphs across expanded
print, serif, monospace, and handwriting-style fonts, anisotropic aspect and
stroke augmentation, optional EMNIST class-balanced sampling
(`--balance-power`, default 0.75), and selectable top-1 or macro-F1 checkpoint
selection (`--select-metric`, default `macro_f1`). The local 8-epoch reference
run improves EMNIST macro F1 from 73.52% to 75.93% and synthetic-holdout macro
F1 from 91.47% to 91.68% while trading 1.38 points of EMNIST top-1 (85.39%)
and 0.21 points of synthetic top-1 (92.50%); see
[`MODEL_CARD.md`](../../docs/MODEL_CARD.md). Earlier checkpoints must be
retrained with the current architecture. Beta 0.40 extends raw-supported
candidate rescue beyond ASCII case twins to
the decoder's look-alike groups (`O/0`, `1/l/I/|`, `Z/2`, `S/5`, `G/6/b`,
`B/8`, `q/9`, `T/7`, and punctuation pairs) in both engines, keeping real raw
confidences, locks, and the model contract unchanged. It also adds round-cap
crop/document rendering, double-quote stroke grouping, tiny-mark separation
from adjacent letters, and geometric punctuation cues that rescue only
raw-supported `.`, `,`, `'`, and `"` predictions in both engines. It builds on
Beta 0.39's residual convolution InkNet and label-smoothed training (the
64x64-to-95 model contract is unchanged; retrain earlier checkpoints). It
builds on Beta 0.38's **character-level text edits**: replacing recognised
characters in place updates explicit manual locks and
teaches local correction memory, while insertions, deletions, or line/space
changes remain a separate free-form whole-text edit with Restore. It also
builds on Beta 0.37's **File > Export Text…**
to save the displayed text (live recognition or a local edit) to a local
`.txt` file, Beta 0.36's **File > Save a Copy…** to write the current drawing
to a new local `.ink2text` file without changing the current document's path,
unsaved marker, or undo history. It builds on Beta 0.35's **File > Revert to Saved**
to reload the current local `.ink2text` drawing from disk after confirming
through the unsaved-changes prompt, clearing unsaved markers and undo/redo
history. It builds on Beta
0.34's window-close unsaved-changes prompt (red close button, ⌘W, and File >
Close Window), Beta 0.33's drag-and-drop `.ink2text` opening, Beta 0.32's local
**File > Open Recent** menu, which remembers up to 10 drawing paths opened or
saved on this Mac, and Beta 0.31's saved explicit manual character locks; it
also builds on Beta 0.30's **File > Export Evaluation Fixture…** and Beta
0.29's `.ink2text` drawing files, which save and open strokes, text edits,
recognition options, and manual locks on this Mac, prompt before discarding
unsaved changes on New/Open/Quit and on window close, and show the file name
plus an Edited marker in the window title. It keeps Beta 0.28.1's case-pair
preservation (now extended with raw-supported look-alike partners),
settled-character automatic locks, and exact Model view, which sit on Beta
0.39's residual attention InkNet and Beta 0.28's line-relative glyph-height
prior. It keeps the 222,036-word bundled context vocabulary with prefix
guidance,
sentence-aware casing, and standalone-`I` priors. It keeps local `.app`
packaging, the headless evaluation helper, and
the signed-release workflow, and includes local debug app targets:
`make package` assembles `dist/Ink2Text.app` with its icon, version metadata,
bundled context words, and a compiled Core ML model supplied from a local
export; `make dev` builds and opens `dist/dev/Ink2Text.app`; `make dev-install`
installs and opens `~/Applications/Ink2Text Dev.app`; and `make xcode` opens
`Package.swift`. `swift build --product ink2text-native-eval` builds the
helper used by `ink2text.evaluation` for Python/native parity checks on local
fixtures (see [`docs/EVALUATION.md`](../../docs/EVALUATION.md)). The
tag/manual GitHub Actions release workflow uses Developer ID signing, App
Store Connect API-key notarization, checksum-pinned model artifact download,
and release `.sha256` verification (see [`docs/RELEASE.md`](../../docs/RELEASE.md));
no credentials, weights, or signed public release are committed to git.

## What works

- A pannable, zoomable canvas that draws with a black brush and keeps vector
  strokes, not pixels. Scroll or option-drag pans; pinch, ⌘-scroll, or a mouse
  wheel zooms; double-click fits the page.
- Local `.ink2text` drawing files through **File > New/Open/Save/Save As/Save
  a Copy/Revert to Saved** (⌘N, ⌘O, ⌘S, ⇧⌘S, ⌥⇧⌘S). A file stores the vector
  strokes, brush, canvas size, free-form text edits, recognition options, and
  explicit manual character locks (kept as distinct saved fields); opening
  validates the file, restores the drawing and saved manual locks,
  re-applies those locks to the engine before recognition (including after a
  reconnect), and starts a fresh runtime document so old automatic or
  previous-document locks do not leak between canvases. Automatic locks are
  re-learned from the restored drawing. Unsaved drawing, text, option, or
  manual-lock changes prompt to Save, Don't Save, or Cancel before New, Open,
  Quit, or closing the window, and the window title shows the file name with an
  Edited marker. Save a Copy writes the current drawing snapshot to another
  local file and records it in Open Recent without changing the current
  document's file path or Edited state.
  **File > Export Text…** writes the displayed text (live recognition or local
  edit) to a local `.txt` file, normalizing the extension and reporting write
  errors; it is disabled when no text is available.
  Double-clicking a `.ink2text`
  file in Finder or using `open -a` loads it into the existing drawing window
  without spawning a duplicate. **File > Open Recent** lists up to 10 recently
  opened or saved `.ink2text` paths stored locally in this Mac's app
  preferences (newest first, duplicates collapsed); choosing one uses the same
  unsaved-changes prompt, a missing file is removed from the list after the
  alert, and Clear Menu resets it. The packaged `Info.plist` exports
  `com.ink2text.document` (`.ink2text`) as an Editor document type. Dragging
  a local `.ink2text` file from Finder anywhere onto the drawing window opens
  it through the same unsaved-changes prompt and recent list, with a
  drop-target hint while dragging; other dropped URLs are rejected.
- **Export Evaluation Fixture…**: the File menu saves the current drawing and
  the displayed text as one JSON Lines record for the offline evaluation
  harness, with `app-export` tags, a local source label, and a unique fixture
  id. It validates that expected text is printable ASCII plus newlines before
  showing the save panel, prompts instead of exporting an empty drawing or
  empty text, and writes only to the chosen local `.jsonl` path.
- Debounced whole-canvas recognition through a pluggable
  `InkRecognitionEngine`. Automatic mode prefers the native Core ML engine when
  an exported `.mlpackage` or compiled `.mlmodelc` is found via `INK2TEXT_COREML`,
  app/bundle resources, or walking up the repository; otherwise it starts and
  stops the live Python bridge. If `inknet_byclass.pth` exists in the repository
  the bridge loads it automatically. Settings can force either backend and
  shows the active engine, model path, and any fallback notice.
- `Ink2TextNative` ports quote-pair/tiny-mark-aware segmentation, round-cap
  64x64 crop rendering and features, sentence-aware word/prefix/case context
  decoding, line-relative geometry and punctuation shape cues, case,
  look-alike, and raw-supported punctuation rescue, settled automatic/manual
  locks, and local correction memory to Swift, and loads the exported Core ML
  classifier directly with all 95 raw class predictions. The bundled 222,036-word
  context list is cached and searched by prefix in Swift and matches the
  Python list byte-for-byte. It shares `corrections.json` with the Python
  bridge and enables the opt-in pixel-keyed prediction cache for unchanged
  crops.
- Stale-result protection: recognition passes carry a generation token and
  results from superseded passes are discarded, even inside the same document.
- Live text panel with character-level and free-form editing. Replacing
  recognised characters in place while preserving spaces and line breaks maps
  them to character IDs as explicit manual locks (green **Character locks**
  badge) and teaches local corrections. Insertions, deletions, line/space
  changes, non-ASCII input, or a disconnected engine store a whole-text
  **Free-form edit** (orange badge) with Restore returning to live recognition
  with any manual locks applied.
- Character strip with confidence, lock and stale markers.
- A model view card showing the exact centred 64×64 white-on-black glyph
  raster sent to the classifier (re-rendered with active segmentation/render
  options), all of the selected character's candidates with confidence bars—
  including model-supported case, look-alike, and punctuation alternatives
  beyond top-k—a free-form single-character lock field, and a
  confident/unsure/no-signal status.
- Clicking a guess or entering any printable non-space ASCII glyph locks the
  selected character as a manual override through the bridge. Manual overrides
  persist for the drawing and can be released from the model card to return to
  automatic decoding.
- Manual overrides, including in-place character text edits, teach a local
  correction memory. Similar character crops get a soft candidate boost on
  later drawings; Settings shows learned sample counts and offers a Clear
  Learned Corrections action.
- Settings for the backend preference, engine status/model path, debounce,
  candidate count, context, corrections, segmentation thresholds with reset,
  brush, and the quiet support link. Recognition option changes trigger a fresh
  pass.
- VoiceOver labels, values, help, and selected traits for the canvas, toolbar,
  slider controls, character chips, candidate locks, and exact model-input
  view.
- Clean shutdown of native inference work and the bridge process on quit and on
  `SIGTERM`/`SIGINT`/`SIGHUP`.
- Local app packaging: `make bundle` / `make package` build a self-contained
  `dist/Ink2Text.app` (and zip) with `Info.plist`, `AppIcon.icns`, bundled
  `words.txt`, and a locally exported Core ML model compiled to `.mlmodelc`.
  Bundles are ad-hoc signed by default, with Developer ID signing and
  notarization/stapling hooks (keychain profile or App Store Connect API key)
  plus a tag/manual GitHub Actions release workflow that verifies and downloads
  a checksum-pinned model archive. `Ink2Text --self-check` verifies model
  discovery, Core ML inference, bundled context, and native engine setup
  without opening a window or needing Python.

## What is deliberately missing

- A published 95-class InkNet checkpoint or prebuilt Core ML model. Train the
  default mixed baseline locally with `python -m ink2text.inknet.train` from
  the repository root and the app will pick up `inknet_byclass.pth`. Retrain
  checkpoints created before Beta 0.39: the current residual attention
  architecture has 841,972 parameters and a 4x4 pooled head, replacing the
  Beta 0.28–0.38 attention model (694,132) and earlier heads. The default
  recipe supervises all 94 non-space classes with EMNIST plus 120,000
  synthetic glyphs across expanded fonts, balances EMNIST classes, and selects
  the best epoch by macro F1; punctuation is not validated on real
  handwriting yet and characters outside printable ASCII (such as `≤`, `≥`,
  or `±`) are unsupported. Fresh mixed baseline metrics are in
  [`MODEL_CARD.md`](../../docs/MODEL_CARD.md). Export a local
  `.mlpackage` and packaging compiles it into the app bundle without ever
  committing weights.
- Autosave, iCloud sync, or document sharing. Drawings are saved explicitly to
  local `.ink2text` files chosen in the system panels.
- Developer ID signing/notarization credentials and a published release. The
  packaging script, release workflow, and docs support `CODESIGN_IDENTITY`,
  `NOTARY_PROFILE`, and App Store Connect API-key auth, but no certificate,
  API key, notary profile, or prebuilt model is distributed with the repo;
  model asset licensing/provenance must be approved before publishing.
- An App Store build, a Windows executable, and the iPad app.
- A bundled Python runtime for the bridge fallback. The packaged app's native
  Core ML path is self-contained; the Python bridge remains a development
  fallback that finds a local repository and interpreter via environment
  variables.

## Requirements

- macOS 14 or later
- Xcode (SwiftUI's `@State`/`@Environment` macros need the Xcode toolchain, not
  only the Command Line Tools, and packaging uses `xcrun coremlcompiler`)
- Python 3.12+ with the packages in the repository `requirements.txt` for
  training, Core ML export, and the Python bridge fallback. Native Core ML
  recognition and running a packaged app do not require Python. Regenerating
  the app icon uses Pillow (already in `requirements.txt`) and `iconutil`.

## Build and run

From this folder:

```bash
make run          # build and launch the development app
make dev          # debug build in dist/dev + open it
make dev-install  # install and open ~/Applications/Ink2Text Dev.app
make xcode        # open Package.swift in Xcode for breakpoints
make bundle       # assemble dist/Ink2Text.app with a bundled Core ML model
make package      # dist/Ink2Text.app + dist/Ink2Text-0.41.0.zip
make test         # unit tests, no Python needed
make test-all     # unit tests plus the live bridge test
make smoke        # live bridge integration tests only
make clean        # remove Swift build products and dist/
```

or directly:

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  swift run Ink2Text
```

`make` picks Xcode automatically. If Xcode lives elsewhere, set
`DEVELOPER_DIR` yourself.

### Debug app and Xcode

For a quickly launchable debug build, use:

```bash
make dev          # build dist/dev/Ink2Text.app and open it
make dev-install  # build and install ~/Applications/Ink2Text Dev.app
make xcode        # open Package.swift in Xcode
```

`make dev` keeps its output in `dist/dev/` so it does not replace a release
bundle. It bundles the repository model when present; without one it allows a
missing model and relies on the Python bridge while iterating in the checkout.
`make dev-install` builds a standalone debug app with the local Core ML model,
uses the separate bundle identifier `com.ink2text.Ink2Text.Dev`, installs it in
`~/Applications`, and opens it. Use `./Packaging/install-dev-app.sh --no-open`
to install without launching, or override `DEV_APP_DIR` / `DEV_APP_NAME`.

To debug with breakpoints and the view debugger, run `make xcode`, select the
`Ink2Text` scheme, and press Run. The packaged app also supports a headless
check from any directory:

```bash
apps/Ink2Text/dist/dev/Ink2Text.app/Contents/MacOS/Ink2Text --self-check
```

Settings shows the active backend, model path, and fallback notice, which is
usually the quickest way to confirm whether native Core ML or the Python bridge
is handling recognition.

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

## Packaging the app

`make bundle` runs `Packaging/package-app.sh` in release mode and writes:

```text
dist/Ink2Text.app/Contents/
├── Info.plist                  # rendered from Packaging/Info.plist
├── PkgInfo
├── MacOS/Ink2Text
└── Resources/
    ├── AppIcon.icns
    ├── Ink2Text_Ink2TextNative.bundle/Contents/Resources/words.txt
    └── inknet_byclass.mlmodelc   # compiled from the local export
```

The model is never committed. The script looks for a `.mlpackage` or
`.mlmodelc` at `--model PATH`, `INK2TEXT_COREML`, `MODEL`, or the repository
root (`inknet_byclass.mlpackage` / `.mlmodelc`). Compile a `.mlpackage` from a
local checkpoint first:

```bash
python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --coreml inknet_byclass.mlpackage
make -C apps/Ink2Text package
```

The `.mlpackage` is compiled with `xcrun coremlcompiler` into
`inknet_byclass.mlmodelc` and discovery resolves it from the app bundle
(`Bundle.main.resourceURL`), so the packaged app needs neither Python nor the
repository checkout. Without a model, automatic mode still falls back to the
Python bridge in a development checkout. Passing `--allow-missing-model`
(or `ALLOW_MISSING_MODEL=1`) is for layout checks such as CI and emits a
warning.

Useful packaging variables:

| Variable | Purpose |
| --- | --- |
| `MODEL` / `INK2TEXT_COREML` | Explicit `.mlpackage`, `.mlmodelc`, or model directory. |
| `CONFIGURATION` | `release` (default) or `debug` Swift build configuration. |
| `CODESIGN_IDENTITY` | `-` for ad-hoc local signing (default), or a Developer ID identity. |
| `NOTARY_PROFILE` | `notarytool` keychain profile; signs with hardened runtime, submits the zip, waits, staples, validates, and re-zips. |
| `NOTARY_KEY`, `NOTARY_KEY_ID`, `NOTARY_ISSUER` | App Store Connect API-key auth for `notarytool` (mutually exclusive with `NOTARY_PROFILE`); issuer is for Team keys and omitted for Individual keys. |
| `BUILD_NUMBER` | `CFBundleVersion`; defaults to the version string (`0.41.0`). |
| `BUNDLE_ID` | `CFBundleIdentifier`; defaults to `com.ink2text.Ink2Text`. |
| `ALLOW_MISSING_MODEL` | `1` allows a layout-only bundle without a model. |
| `SKIP_VERIFY` | `1` skips the automatic `--self-check` after packaging. |

Sign and notarize a release once credentials exist:

```bash
CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" \
NOTARY_PROFILE=ink2text \
make -C apps/Ink2Text package

# Or with an App Store Connect API key (omit NOTARY_ISSUER for Individual keys):
CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" \
NOTARY_KEY="$PWD/AuthKey_KEYID.p8" NOTARY_KEY_ID=KEYID NOTARY_ISSUER=ISSUER_UUID \
make -C apps/Ink2Text package
```

`Packaging/fetch-model.sh` downloads and SHA-256-verifies a model ZIP for CI
(`https://`, `file://`, or loopback `http://` URLs only; `INK2TEXT_MODEL_TOKEN`
optional) before packaging. The tag/manual
`.github/workflows/release.yml` workflow uses it together with temporary
keychain/API-key secrets, publishes the notarized zip with its `.sha256`, and
cleans up; see [`docs/RELEASE.md`](../../docs/RELEASE.md) for secret setup,
model archive preparation, provenance/licensing, and verification.

The script checks that `Version.swift` and `ink2text/version.py` agree, signs
the nested resource bundle and app (hardened runtime with a timestamp for
Developer IDs), and validates the signature. After packaging with a model it
runs `Ink2Text.app/Contents/MacOS/Ink2Text --self-check` from a temporary
directory with a clean environment and verifies that the model path is inside
the bundle and reports `status: ok`. The check loads the bundled context,
validates the Core ML contract, scores a sample crop, and initialises
`InkNativeEngine`.

Run the same diagnostic manually after copying the app:

```bash
/Applications/Ink2Text.app/Contents/MacOS/Ink2Text --self-check
```

Regenerate `Packaging/AppIcon.icns` with
`python Packaging/make_icon.py` (Pillow + `iconutil`).

## Architecture

```text
Ink2TextCore      Foundation only: Models/ (JSON models, options, response
                  shapes, version) and Bridge/ (client, process, locator).
Ink2TextNative    Core ML + CoreGraphics: InkCoreMLClassifier and model
                  locator, InkNativeEngine (port of segmentation, rendering,
                  geometry prior, decoding, locks, correction memory), and
                  InkNativeEvaluation fixture helper; bundled words.txt.
Ink2TextStudio    StudioModel.swift: @Observable drawing, undo/redo, debounce,
                  generation-guarded recognition, selection, model-view state,
                  backend preference/fallback, connection lifecycle;
                  CharacterTextEdit.swift: in-place edit-to-lock mapping and
                  lock overlays; RecentDrawingStore.swift: local recent paths.
Ink2Text          App/ entry point, support link, --self-check; Canvas/ AppKit
                  drawing + VoiceOver canvas + PNG export; Views/ window,
                  inspector, settings, exact model-input glyph view.
Packaging         package-app.sh, install-dev-app.sh, fetch-model.sh,
                  Info.plist template, AppIcon.icns, and make_icon.py.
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
- Local `.ink2text` drops use the same Open path and unsaved-changes prompt as
  the File menu; only local file URLs with the `ink2text` extension are
  accepted. The wire format is owned by `ink2text/` in Python. Swift mirrors it
  and never invents fields. Unknown option keys are rejected by the server, so
  `InkRecognitionOptions` must gain a field before the UI can send it.
- `document_id` changes with `New Drawing`. Reusing it while editing is what
  keeps character locks stable; changing it stops locks leaking across
  drawings.
- Confidence thresholds in the UI mirror the server lock threshold (95%).
- All state mutation happens on the main actor. Recognition is the only async
  boundary.

## Tests

`Tests/Ink2TextCoreTests` pins the JSON shapes against the spec example,
validation limits, option ranges, local `.ink2text` document-file
round-trip/format/version/size validation including saved manual locks and
drawing-file URL eligibility, handshake and correction decoding, and (opt-in)
a real bridge round trip including lock/unlock overrides and correction
memory.
`Tests/Ink2TextNativeTests` covers the Swift segmentation/decoding/lock/correction
port, two-stage line-relative geometry prior and parity with Python, app-data
path validation, Core ML model validation/locator (including
`.app/Contents/Resources` discovery), bundled context, local evaluation fixture
decoding and JSONL encoding/validation, and a local Core ML smoke test when a
model exists. CI also assembles a layout-only app bundle and validates its
version metadata, `Info.plist`, resources, executable, and ad-hoc signature.
`--self-check` covers full packaged-bundle model discovery and inference
locally.
`Tests/Ink2TextAppTests` covers `CanvasGestureTests` (single-click stroke,
double-click fit without adding a stroke, drag points), the AppKit
window-close delegate guard and forwarding to SwiftUI's original window
delegate, document actions (dropped-file filtering, missing recent-file
cleanup, Save/Don't Save/Cancel decisions, close-window discard reset,
untitled Revert no-op, Save As/Save a Copy panel-cancel and chosen-URL paths,
menu enablement, Export Text exact UTF-8/extension behavior), and an offscreen
`NSHostingView` `StudioView` smoke harness checking window title, close guard
installation, and drop-overlay rendering without launching a foreground app.
`Tests/Ink2TextStudioTests` covers `CharacterTextEdit` slot
alignment/classification/overlay, undo/redo, local document save/load
snapshots and unsaved-change markers, recent-drawing deduplication, capping,
persistence, filtering, removal and clearing, manual-lock saving/releasing
and dirty tracking, restoring saved locks into a fresh document with one engine
lock application, reapplying locks after reconnect, debounce coalescing,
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
  selected; the glyph preview is described as the exact 64 by 64 model input.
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
3. Complete the model-asset licensing/provenance record, provision Developer
   ID/App Store Connect API-key secrets and a checksum-pinned model archive,
   then publish a signed/notarized release with `.github/workflows/release.yml`
   (see [`docs/RELEASE.md`](../../docs/RELEASE.md)); keep the JSON bridge
   available as a compatibility fallback for development.
