# Architecture and file map

This is the fastest way to find which file owns a behaviour. For product
decisions and the JSON wire schema see [`SPEC.md`](SPEC.md); for the model
setup and evaluation see [`MODEL_CARD.md`](MODEL_CARD.md).

## At a glance

```text
macOS SwiftUI shell (apps/Ink2Text)
        |
        +--> Ink2TextNative (Swift segment/render/decode/corrections + Core ML)
        |        |
        |        v
        |    exported InkNet.mlpackage / .mlmodelc
        |
        +--> loopback HTTP with bearer token, or stdio JSON (fallback)
                 |
                 v
        Python bridge (ink2text/bridge.py)
                 |
                 v
        recognition pipeline (ink2text/recognition/)
          strokes -> segment -> render -> InkNet -> decode -> engine
                                              ^
                                              |
                                 model + trainer (ink2text/inknet/)
```

Drawings stay as vector strokes until the recogniser renders one 64x64 crop per
character cluster. Space and newline are derived from stroke geometry, never
from the classifier. Settled characters (earlier lines and earlier words of
the final line) are locked automatically at high confidence, while the active
final word stays open for later geometry/context revision; manual locks apply
immediately through `/v1/lock` (or the native engine's matching lock
methods), keyed by `document_id` + cluster id, and unlocking returns a
character to automatic decoding. The text panel maps focused in-place edits
onto recognised character IDs as manual locks via `CharacterTextEdit`, while
structural rewrites use a whole-document free-form override. `StudioModel` prefers `Ink2TextNative` in automatic mode when a Core
ML model is available and falls back to the Python bridge when it is missing or
fails to load; both engines share `corrections.json` on macOS.

Offline evaluation is a sidecar to the same engines: `ink2text.evaluation`
loads local JSONL fixtures and runs them through the Python `Engine` and/or
the native helper executable `ink2text-native-eval` (`InkNativeEvaluation`),
then writes per-class metrics, spacing/line-break checks, parity, and baseline
gates. See [`EVALUATION.md`](EVALUATION.md); no fixture data is bundled.

Release packaging is also offline from the app's perspective: the tag/manual
GitHub Actions workflow (`.github/workflows/release.yml`) downloads a
checksum-pinned model archive with `Packaging/fetch-model.sh`, imports a
temporary Developer ID keychain, uses App Store Connect API-key or keychain
profile notarization auth, and runs `Packaging/package-app.sh` to build, sign,
notarize, staple, verify, and zip `Ink2Text.app`. Model weights/datasets stay
outside git; see [`RELEASE.md`](RELEASE.md) for credentials, model provenance,
and licensing. For local iteration, `make dev` builds and opens
`dist/dev/Ink2Text.app`, `make dev-install` builds and installs
`~/Applications/Ink2Text Dev.app` with bundle ID `com.ink2text.Ink2Text.Dev`
and the local model, and `make xcode` opens `Package.swift`; the root Makefile
also exposes `app-dev`, `app-dev-install`, and `app-xcode` (see the app
README).

## Repository map

```text
.
├── README.md                     Project overview and quick start
├── CONTRIBUTING.md               Setup, checks, and PR rules
├── CODE_OF_CONDUCT.md            Community guidelines
├── SECURITY.md                   Vulnerability reporting
├── LICENSE                       MIT
├── Makefile                      Root shortcuts: test, lint, train, bridge, export, app, dev app
├── pyproject.toml                Ruff configuration
├── requirements.txt              Runtime Python dependencies
├── requirements-dev.txt          Runtime + lint dependencies
├── requirements-coreml.txt       Optional Core ML export dependency (Python 3.12)
├── .github/
│   ├── workflows/ci.yml          Python lint/tests + Swift tests + layout app bundle
│   ├── workflows/release.yml     Tag/manual signed, notarized, model-pinned release
│   ├── dependabot.yml            Weekly pip and GitHub Actions updates
│   ├── ISSUE_TEMPLATE/           Bug report and feature request forms
│   └── pull_request_template.md
├── docs/
│   ├── ARCHITECTURE.md           This file: flow and file ownership
│   ├── EVALUATION.md             Local fixture format, metrics, parity, baselines
│   ├── MODEL_CARD.md             InkNet data, training, metrics, limitations
│   ├── RELEASE.md                Release secrets, model pipeline, licensing
│   └── SPEC.md                   Beta 0.41 product/wire specification
├── ink2text/                     Python package (see ink2text/README.md)
│   ├── bridge.py                 HTTP + stdio JSON server
│   ├── evaluation.py             Offline local fixture evaluation, parity, baselines
│   ├── paths.py                  Platform data directories
│   ├── support.py                Optional donation link
│   ├── version.py                Version/display constants
│   ├── recognition/              Stroke-to-text pipeline (no torch at import)
│   └── inknet/                   Model definition, glyph data, and trainer
├── tests/                        Python tests, split by module
└── apps/Ink2Text/                Native macOS Swift package
    ├── Package.swift             Five library/executable products
    ├── Makefile                  Xcode-aware build/test/run/bundle/package/dev shortcuts
    ├── README.md                 App features, env vars, packaging, limitations
    ├── Packaging/
    │   ├── Info.plist            App bundle metadata template
    │   ├── package-app.sh        Builds, compiles, bundles, signs, notarizes
    │   ├── install-dev-app.sh    Builds/installs ~/Applications/Ink2Text Dev.app
    │   ├── fetch-model.sh        Downloads, SHA-256 verifies, extracts model ZIP
    │   ├── AppIcon.icns          App icon copied into Ink2Text.app
    │   └── make_icon.py          Icon generator (Pillow + iconutil)
    ├── Sources/
    │   ├── Ink2TextCore/
    │   │   ├── Models/           JSON contract, options, local document files, version constants
    │   │   └── Bridge/           Loopback client + bridge process
    │   ├── Ink2TextNative/       Swift pipeline port + Core ML engine
    │   ├── Ink2TextNativeEval/   Headless `ink2text-native-eval` fixture helper
    │   ├── Ink2TextStudio/       Observable app state, text-edit mapping, recent paths
    │   └── Ink2Text/
    │       ├── App/              Entry point, --self-check, support link, local document actions
    │       ├── Canvas/           AppKit drawing canvas + PNG export
    │       └── Views/            SwiftUI window, inspector, settings, model-input view
    └── Tests/
        ├── Ink2TextCoreTests/
        │   ├── Models/           Document, option, and recognition tests
        │   └── Bridge/           Locator + integration tests
        ├── Ink2TextNativeTests/  Native pipeline, locks, corrections, Core ML, bundle lookup
        ├── Ink2TextStudioTests/  Studio state + backend selection/fallback
        └── Ink2TextAppTests/     Canvas gestures, close guard, document actions
```

## Python package: `ink2text/`

### `ink2text/recognition/` — stroke to recognised text

| File | Responsibility |
| --- | --- |
| `charset.py` | The 95 printable ASCII classes, index maps, and look-alike groups used to rescue raw-supported candidate partners. Space is not predictable. |
| `strokes.py` | `Point`, `Stroke`, `BBox`, `InkDocument`, and strict JSON validation/limits. |
| `segment.py` | Groups strokes into line bands, merges strokes into characters, keeps tiny baseline marks separate from adjacent taller glyphs while preserving stem dots, groups matching short upright quote strokes into quote-pair clusters, infers spaces and line breaks. |
| `render.py` | Draws one cluster or a whole document to a PIL image with round line caps; creates centred 64x64 crops for the model. |
| `decode.py` | Candidate normalisation, model-supported swapcase and look-alike candidate preservation plus raw-supported punctuation rescue after top-k truncation, beam-search decoding, soft word/prefix/trigram/sentence-aware case/class/standalone-`I` context model, optional per-position geometry adjustments, automatic and manual locks (`LockStore`). |
| `geometry.py` | Line-relative glyph height cues for soft case/digit disambiguation (`geometry_adjustments`): a two-stage prior (strong ≤60% short band, weak 60%–82% band, tall ≥90%) only when a line mixes short x-height and full-height clusters; `punctuation_hints` adds soft cues and rescue targets for quote pairs, upper ticks, and tiny baseline marks; raw probabilities, confidences, and locks are untouched. Mirrored by Swift `InkGeometryPrior.swift`. |
| `personalize.py` | Local correction memory: compact crop features, atomic JSON persistence, cosine matching, soft candidate reranking, clearable stats. |
| `engine.py` | Whole-canvas contract: runs segmentation, renders crops, batches uncached crops through the classifier while reusing a bounded pixel-keyed prediction cache, preserves raw-supported case and look-alike alternatives and punctuation rescue after correction reranking, applies settled-character automatic and immediate manual locks, learns from manual overrides, returns positioned `RecognitionResult`. |
| `data/words.txt` | Bundled context list (222,036 lowercase ASCII words ≤14 chars: filtered 1934 `web2` plus curated modern/technical terms and contractions). `decode.load_context()` derives character trigram scores from it and uses sorted binary search for prefix guidance. |

### `ink2text/inknet/` — model and training

| File | Responsibility |
| --- | --- |
| `model.py` | `InkNet` CNN with residual convolution blocks, three CBAM-style channel/spatial attention blocks, a 4x4 pooled classifier head, `TorchClassifier` safe checkpoint loader/inference (opting into prediction caching), ONNX export with normalisation and softmax inside the graph, and optional lazy-imported Core ML `mlprogram` export. |
| `preprocess.py` | Torch-free shared glyph framing (`fit_glyph`), NumPy normalisation (`glyph_array`/`input_array`), and Pillow stroke-weight/affine/aspect augmentation. |
| `synthetic.py` | Torch-free local-font renderer (print, serif, monospace, and handwriting-style candidates) and balanced deterministic dataset for all 94 non-space printable ASCII glyphs; optional extra font paths. |
| `train.py` | EMNIST ByClass download/IDX parsing and label mapping, per-worker RNG seeding, torch dataset wrappers (`_TorchSynthetic`), synthetic mix/`--synthetic-only`, optional EMNIST `WeightedRandomSampler` class balancing (`--balance-power`), selectable top-1/macro-F1 checkpoint selection, rich evaluation metrics (macro/weighted precision/recall/F1, per-class metrics, unseen classes, confusion pairs, synthetic holdout), atomic primitive-metadata checkpoint saving, CLI (`python -m ink2text.inknet.train`). |

### Top-level modules

| File | Responsibility |
| --- | --- |
| `bridge.py` | Loopback HTTP server (`--serve`) and stdio loop (`--stdio`), bearer-token handshake, `/v1/health`, `/v1/version`, `/v1/recognize`, `/v1/lock`, `/v1/unlock`, `/v1/corrections` (GET/DELETE), stdio `corrections`/`clear_corrections`, one-shot `--recognize`, correction-memory path configuration. |
| `paths.py` | OS-appropriate data/settings directories and bridge token files; Windows/Linux use `APPDATA`/`XDG_DATA_HOME` only when absolute and fall back to home-relative defaults, while macOS uses Application Support. |
| `support.py` | Optional `DONATE_URL` lookup and browser opener; no payment code. |
| `version.py` | `__version__`, `DISPLAY_NAME`, `PROTOCOL_VERSION`. Mirrored by `Ink2TextCore/Models/Version.swift`. |
| `evaluation.py` | Offline local JSONL fixture loader/validator, Python engine evaluation, metrics (CER, 95-class per-class/macro/weighted, confusions, spacing, line breaks), native-helper invocation and parity, baseline gates, CLI summary/JSON reports. Torch is imported lazily only for `--checkpoint`. |

Only `ink2text/inknet/model.py` and `ink2text/inknet/train.py` import torch (or
torchvision). `preprocess.py`, `synthetic.py`, the recognition modules, the
bridge, and the evaluation module (at import time) do not require torch unless
a checkpoint is configured; `evaluation.py` imports `TorchClassifier` lazily
only when `--checkpoint` is used. See [`EVALUATION.md`](EVALUATION.md) for the
fixture schema, metrics, parity, and baseline rules.

## Swift package: `apps/Ink2Text/`

### `Ink2TextCore/Models` — Foundation only, ports to iPad

| File | Responsibility |
| --- | --- |
| `Document.swift` | `InkPoint`, `InkStroke`, `InkDocument`; validation limits mirroring `ink2text/recognition/strokes.py`. |
| `DocumentFile.swift` | Versioned local `.ink2text` drawing file: protocol document, optional text edit, recognition options, optional manual character-lock map, local `.ink2text` URL eligibility, strict validation, size caps, and atomic write/load. |
| `Options.swift` | `InkRecognitionOptions` and segmentation defaults, mirroring `RecognitionOptions` in `engine.py`. |
| `Recognition.swift` | Response models: lines, characters, candidates, warnings, correction summary, health/version payloads. |
| `Version.swift` | Fallback app version constants, mirroring `ink2text/version.py`. |

### `Ink2TextCore/Bridge` — local bridge process

| File | Responsibility |
| --- | --- |
| `BridgeClient.swift` | Authenticated HTTP calls to the loopback bridge, including recognize, lock, unlock, correction summary, and clearing corrections. |
| `BridgeProcess.swift` | Launches/stops the Python bridge, reads the handshake, finds Python/repo/checkpoint (`BridgeLocator`), cleans up on termination. |

### `Ink2TextNative` — Swift pipeline port + Core ML engine

| File | Responsibility |
| --- | --- |
| `InkASCII.swift` | 95 printable ASCII classes, predictable-character helpers, and confusion groups mirroring `charset.py`. |
| `InkSegmenter.swift` | Swift port of `segment.py`: line bands, character clusters, quote-pair grouping, tiny-mark separation, spaces, and geometry ordering. |
| `InkGlyph.swift` | 64x64 glyph storage, quantised area-average features, and round-capped CoreGraphics crop rendering mirroring `render.py`/`personalize.py`. |
| `InkContextModel.swift` | Bundled `Resources/words.txt` loading (cached, lowercased, sorted for binary-search prefix checks) and sentence-aware word/prefix/case/standalone-`I`/trigram priors mirroring Python `ContextModel`. |
| `InkDecoder.swift` | Candidate normalisation, raw-supported swapcase, look-alike, and punctuation rescue preservation, beam decoding, context and geometry-prior scoring, and `InkLockStore` auto/manual locks. |
| `InkGeometryPrior.swift` | Swift mirror of `geometry.py`: two-stage line-relative short/tall glyph height adjustments plus punctuation shape cues for soft case/digit/punctuation disambiguation without changing candidate confidences or locks. |
| `InkCorrectionMemory.swift` | Local correction prototypes, atomic JSON persistence, cosine matching, soft reranking, and validation matching `personalize.py`. |
| `InkCoreMLClassifier.swift` | `InkGlyphClassifier` protocol, Core ML wrapper validating the fixed input/output contract, `InkCoreMLModelLocator`, and `INK2TEXT_COREML`/bundle/repository discovery. |
| `InkNativeEngine.swift` | Actor conforming to `InkRecognitionEngine`: full-canvas pipeline, all-95-class raw predictions, case/look-alike/punctuation rescue, punctuation cues, settled auto-lock gating, opt-in pixel-keyed prediction cache, warnings, health/version, overrides, and correction learning/clearing. |
| `InkNativeEvaluation.swift` | `InkEvaluationFixture`/`InkNativePrediction` JSONL models, schema-only single-line fixture encoding with expected-text validation, and `InkNativeEvaluation.run` used by the native evaluation helper and tests. |
| `InkNativeError.swift` | Localised native engine errors. |

The native classifier takes the raw `[1, 1, 64, 64]` float32 input named
`image_0_1` and returns `[1, 95]` float32 `probabilities`; normalisation and
softmax are inside the exported Core ML graph. Native and Python engines share
`~/Library/Application Support/Ink2Text/corrections.json` on macOS.

### `Ink2TextNativeEval` — headless native evaluation helper

| File | Responsibility |
| --- | --- |
| `main.swift` | `ink2text-native-eval` CLI: loads a verified Core ML model and `--options-json`, reads a local JSONL fixture file, runs each fixture through a fresh `InkNativeEngine`, and writes per-fixture text/warnings/latency JSONL for `ink2text.evaluation` parity checks. |

### `Ink2TextStudio` — observable state

| File | Responsibility |
| --- | --- |
| `StudioModel.swift` | `@Observable` drawing/history/selection state, debounce scheduling, generation-guarded stale-result rejection, text editing dispatch (in-place edits to manual locks, structural rewrites to a free-form override) and restore, displayed-text lock overlay, manual and custom-character override actions with saved manual-lock tracking and dirty marking, engine lock reapplication before recognition/after reconnect, correction summary/clear, segmentation option reset, local document file identity (`.ink2text`) and unsaved-change tracking/load snapshot, persisted backend preference (automatic/native/bridge), generation-guarded connection lifecycle, native preference and bridge fallback, bridge configuration, and exact model-view glyph re-rendering with active options. |
| `CharacterTextEdit.swift` | Aligns `InkRecognition` characters with assembled spaces/line breaks, classifies in-place edited character ranges as printable non-space ASCII manual-lock maps versus free-form overrides, and overlays active locks on displayed text. |
| `RecentDrawingStore.swift` | `@Observable` local recent `.ink2text` path list persisted in `UserDefaults`: newest-first recording, deduplication, cap, validation/filtering on load, removal, and clearing for File > Open Recent. |

### `Ink2Text` — SwiftUI + AppKit UI

| File | Responsibility |
| --- | --- |
| `App/Ink2TextApp.swift` | App entry point, single-window scene (external-event spawning disabled), New/Open/Open Recent/Save/Save As/Save a Copy/Revert/Export Text/Export Evaluation Fixture/Close menu commands, Finder file-open event delivery, `--self-check` dispatch, unsaved-change quit prompt, lifecycle shutdown. |
| `App/WindowCloseGuard.swift` | AppKit window-delegate proxy that intercepts `windowShouldClose(_:)` for the red close button, ⌘W, and programmatic close, prompts for unsaved changes, forwards all other callbacks to SwiftUI's delegate, and resets discarded documents. |
| `App/DocumentActions.swift` | Main-actor Open/Open Recent/Save/Save As/Save a Copy/Revert/export panels, dropped-file opening, `.ink2text` read/write including snapshot copies with errors, recent-drawing recording/removal, local `.txt` text export, local `.jsonl` evaluation-fixture export, Save/Don't Save/Cancel prompts for New/Open/Quit/Revert/window close (with discard reset), and bringing the drawing window forward after a file-open event. |
| `App/InkDocumentType.swift` | `UTType` resolution for `.ink2text` exported as `com.ink2text.document` and local `.jsonl` evaluation fixtures. |
| `App/SelfCheck.swift` | Headless packaging diagnostic: app-bundle model discovery, Core ML contract and sample inference, bundled context, native engine setup. |
| `App/SupportLink.swift` | Reads optional `INK2TEXT_SUPPORT_URL` for the quiet Support button. |
| `Canvas/DrawingCanvas.swift` | AppKit `NSViewRepresentable` canvas: drawing, pan, zoom, double-click fit, VoiceOver group label/value/help. |
| `Canvas/CanvasExporter.swift` | Renders strokes to PNG data for saving the canvas. |
| `Views/StudioView.swift` | Main split layout, window title synced to the active document, window-close unsaved-changes guard, toolbar with accessibility labels, copy text, save PNG, and whole-window `.ink2text` drop target with visual/accessibility hint. |
| `Views/InspectorPanel.swift` | Editable text panel with distinct Free-form edit/Restore and Character locks indicators, character strip/chips with spoken state, model card showing the exact model-input glyph and all candidates with clickable candidate locks, custom-character lock field and release, warnings, footer. |
| `Views/ModelGlyphView.swift` | Accessible exact 64x64 white-on-black model-input raster rendered by `InkGlyphRenderer` for the selected character. |
| `Views/SettingsView.swift` | Accessible engine backend picker, active engine/model path/fallback status, connection controls, recognition and segmentation options with reset, correction-memory count/clear, about, support. |

The Swift wire format mirrors the Python JSON contract and must not invent
fields. Manual character alternatives, text edits, and correction-memory
actions all stay local; corrections are cleared through the active engine
(HTTP `DELETE /v1/corrections` on the bridge, or the matching native method).

### Packaging — local `.app` assembly and release workflow

| File | Responsibility |
| --- | --- |
| `Packaging/package-app.sh` | Builds `Ink2Text` with SwiftPM, assembles `dist/Ink2Text.app`, renders `Info.plist`, copies the resource bundle/icon, compiles or copies the local Core ML model into `Resources/inknet_byclass.mlmodelc`, checks version parity, signs (ad-hoc or Developer ID hardened runtime), runs `--self-check`, optionally creates the zip and performs `notarytool` submit/staple/re-zip via `NOTARY_PROFILE` or App Store Connect API-key auth (`NOTARY_KEY`/`NOTARY_KEY_ID`/optional `NOTARY_ISSUER`). |
| `Packaging/fetch-model.sh` | Validates the archive URL (HTTPS/file URLs or loopback HTTP for local tests; optional `INK2TEXT_MODEL_TOKEN` bearer auth), downloads a release model ZIP, verifies SHA-256 before extraction, cleans up temporary download/stage directories on success or failure, requires exactly one `.mlpackage`/`.mlmodelc`, validates `Manifest.json`/`coremldata.bin`, and prints the extracted path for packaging. |
| `Packaging/install-dev-app.sh` | Builds a debug app through `package-app.sh --configuration debug` with bundle ID `com.ink2text.Ink2Text.Dev`, installs it as `~/Applications/Ink2Text Dev.app`, rewrites the display/name metadata, re-signs ad hoc, and opens it unless `--no-open`; supports `DEV_APP_DIR`, `DEV_APP_NAME`, `DEV_BUNDLE_ID`, `BUILD_DIR`, `MODEL`, and `INK2TEXT_COREML`. |
| `Packaging/Info.plist` | Bundle metadata template: identifier, executable/name, version placeholders, macOS 14 minimum, icon, exported `.ink2text` document type/editor association, local-networking ATS allowance, copyright. |
| `Packaging/AppIcon.icns` | Checked-in app icon used for the bundle (not model/data). |
| `Packaging/make_icon.py` | Reproducible icon renderer and `iconutil` wrapper; requires Pillow. |
| `.github/workflows/release.yml` | Pushed `v*` tag or manual dispatch: validates tag/version parity, preflights secrets, fetches the model archive, imports a temporary Developer ID keychain, writes the App Store Connect `.p8` and notary env, runs `make -C apps/Ink2Text package`, verifies the stapled zip, writes the `.sha256`, creates the GitHub Release, and always cleans up signing material. No secrets or weights live in the repo. |
| `docs/RELEASE.md` | Release secret setup (certificate, App Store Connect Team/Individual API key, model URL/checksum/token), release procedure/verification, troubleshooting/rotation, and model asset provenance/licensing (EMNIST CC BY-SA 4.0, font candidates, weights record). |

## Where to change what

| I want to change... | Start here |
| --- | --- |
| Supported characters or look-alike priors | `ink2text/recognition/charset.py` |
| Stroke JSON shape, validation, or limits | `ink2text/recognition/strokes.py` and `apps/Ink2Text/Sources/Ink2TextCore/Models/Document.swift` |
| Line/character merging, quote grouping, tiny-mark separation, or space threshold | `ink2text/recognition/segment.py` (and `RecognitionOptions` if exposed); Swift `InkSegmenter.swift` |
| Crop framing or line-cap style for the classifier | `ink2text/recognition/render.py`; keep `fit_glyph` in `inknet/preprocess.py` and `InkGlyph.swift` in sync |
| Candidate ranking, raw-supported rescue, context, locking, and manual overrides | `ink2text/recognition/decode.py` and `engine.py`; Swift `InkDecoder.swift` and `InkNativeEngine.swift` |
| Case/digit height or punctuation shape cues | `ink2text/recognition/geometry.py`; Swift `InkGeometryPrior.swift` |
| Correction memory features, persistence, and reranking | `ink2text/recognition/personalize.py` and `Engine` wiring; Swift `InkCorrectionMemory.swift` |
| Native Core ML model loading, contract validation, or locator | `apps/Ink2Text/Sources/Ink2TextNative/InkCoreMLClassifier.swift` |
| Engine backend preference, native selection, or bridge fallback | `apps/Ink2Text/Sources/Ink2TextStudio/StudioModel.swift` and `Views/SettingsView.swift` |
| Text editing, in-place edit-to-lock mapping, custom-character locks, and correction UI | `apps/Ink2Text/Sources/Ink2TextStudio/StudioModel.swift`, `CharacterTextEdit.swift`, and `Views/InspectorPanel.swift` |
| Whole-canvas response shape or warnings | `ink2text/recognition/engine.py` and `Ink2TextCore/Models/Recognition.swift` |
| Bridge routes, auth, handshake, override payloads | `ink2text/bridge.py` and `Ink2TextCore/Bridge/BridgeClient.swift` / `BridgeProcess.swift` |
| Bridge launch location or environment | `Ink2TextCore/Bridge/BridgeProcess.swift` (`BridgeLocator`) |
| Model architecture, ONNX/Core ML export | `ink2text/inknet/model.py` |
| Evaluation fixture format, metrics, parity, or baseline gates | `ink2text/evaluation.py`, `docs/EVALUATION.md`, `tests/test_evaluation.py` |
| Native evaluation helper output or fixture decoding | `apps/Ink2Text/Sources/Ink2TextNative/InkNativeEvaluation.swift` and `Sources/Ink2TextNativeEval/main.swift` |
| Training data, synthetic glyphs, augmentation, metrics, checkpointing | `ink2text/inknet/train.py`, `synthetic.py`, `preprocess.py`, `tests/test_training.py`, `tests/test_synthetic.py` |
| Canvas pan/zoom/drawing | `apps/Ink2Text/Sources/Ink2Text/Canvas/DrawingCanvas.swift` |
| `.ink2text` file format, manual-lock persistence, recent drawings, drag-and-drop opening, save/open panels, unsaved prompts and window-close guard, local fixture export | `Ink2TextCore/Models/DocumentFile.swift`, `Ink2Text/App/DocumentActions.swift`, `Ink2Text/App/Ink2TextApp.swift`, `Ink2Text/App/WindowCloseGuard.swift`, `Ink2Text/Views/StudioView.swift`, `Ink2TextNative/InkNativeEvaluation.swift`, `Ink2TextStudio/StudioModel.swift`, `Ink2TextStudio/RecentDrawingStore.swift` |
| App layout or model card UI | `apps/Ink2Text/Sources/Ink2Text/Views/` |
| Debounce, history, connection state | `apps/Ink2Text/Sources/Ink2TextStudio/StudioModel.swift` |
| Version display | `ink2text/version.py` **and** `Ink2TextCore/Models/Version.swift` (packaging verifies parity) |
| Local app data directory resolution | `ink2text/paths.py`, `tests/test_paths.py`, `Ink2TextNative/InkCoreMLClassifier.swift` (`InkNativePaths`), `InkNativeTests.swift` |
| App bundle layout, Info.plist, icon, signing/notarization | `apps/Ink2Text/Packaging/package-app.sh`, `Info.plist`, `AppIcon.icns`, `make_icon.py` |
| Release workflow, secret/credential wiring, notary auth modes | `.github/workflows/release.yml`, `apps/Ink2Text/Packaging/package-app.sh`, `docs/RELEASE.md` |
| Model artifact download/checksum/extraction | `apps/Ink2Text/Packaging/fetch-model.sh`, `.github/workflows/release.yml`, `tests/test_release.py` |
| Model asset provenance/licensing and release procedure | `docs/RELEASE.md`, `docs/MODEL_CARD.md` |
| Packaged bundle verification | `apps/Ink2Text/Sources/Ink2Text/App/SelfCheck.swift` (`Ink2Text --self-check`) |
| App bundle model/resource discovery | `InkCoreMLModelLocator.defaultModelURL` + SwiftPM `Ink2Text_Ink2TextNative.bundle` in `Contents/Resources` |

## Test map

| Test file | Covers |
| --- | --- |
| `tests/test_charset.py` | 95-class contract and predictable-character filter |
| `tests/test_strokes.py` | Document JSON round trip and validation errors |
| `tests/test_segment.py` | Characters, spaces, dots/crossbars, tiny-mark separation, quote-pair grouping, line bands |
| `tests/test_render.py` | Round-capped 64x64 cluster crops and full-document export |
| `tests/test_decode.py` | Candidate normalisation, raw-supported swapcase/look-alike/punctuation rescue, word/prefix/trigram/sentence-aware case/standalone-`I` context decoding, two-stage line-relative geometry and punctuation cues, word-list parity/content, automatic and manual locks |
| `tests/test_personalize.py` | Correction features, persistence, validation, and candidate reranking |
| `tests/test_engine.py` | Whole-canvas engine, settled auto-lock gating, lock isolation, manual overrides, correction learning, warnings, crop prediction cache, case/look-alike/punctuation rescue after correction rerank, line geometry case disambiguation, JSON shape |
| `tests/test_bridge.py` | Token auth, health/version, recognize, lock/unlock, corrections, error responses, non-loopback bind, stdio mode, one-shot CLI |
| `tests/test_evaluation.py` | Local JSONL fixture validation, CER/per-class/confusion/spacing/line-break metrics, Python engine evaluation, baseline gating, native helper invocation/parity, CLI reports and exit codes |
| `tests/test_paths.py` | macOS/Windows/Linux app-data directory resolution and absolute env override fallback |
| `tests/test_support.py` | Optional donation link behaviour |
| `tests/test_training.py` | IDX parsing, label mapping, glyph framing, rich metrics, synthetic mix/only training, worker seeding, compact model/ONNX contract, optional Core ML contract, safe checkpoint loading, CLI validation |
| `tests/test_package.py` | Lazy package exports, torch/torchvision import isolation, torch-free preprocessing/synthetic imports, Swift/Python version parity |
| `tests/test_release.py` | Bash syntax, notary profile/API-key auth validation, model fetch URL scheme/curl separator/temp cleanup/checksum/token/extraction checks, plist/icon templates and rendered-bundle metadata, workflow wiring, ignore rules, release documentation, documentation drift |
| `tests/test_synthetic.py` | Synthetic charset coverage, font discovery, glyph rendering, deterministic balanced dataset |
| `apps/Ink2Text/Tests/Ink2TextCoreTests/Models/` | Document JSON and validation, local `.ink2text` document-file round trip/validation/limits including manual-lock validation and drawing-file URL eligibility, options and segmentation ratios, response and health decoding |
| `apps/Ink2Text/Tests/Ink2TextCoreTests/Bridge/` | Checkpoint locator, IPv6 handshake, live bridge including lock/unlock and corrections |
| `apps/Ink2Text/Tests/Ink2TextNativeTests/InkNativeTests.swift` | Swift segmentation/quote grouping/tiny-mark separation, decoding/case-pair, look-alike and punctuation rescue, round-cap rendering, raw-95 predictions, settled locks, correction memory, app-data path validation, native fixture evaluation (`InkNativeEvaluation`), Core ML contract/model locator (including `.app/Contents/Resources`), bundled context, live local Core ML smoke |
| `apps/Ink2Text/Tests/Ink2TextNativeTests/InkGeometryPriorTests.swift` | Swift two-stage geometry-prior and punctuation shape-cue rules and parity with Python, neutral single/uniform lines, beam scoring without rewriting raw candidates |
| `apps/Ink2Text/Tests/Ink2TextStudioTests/` | `CharacterTextEdit` slot alignment/classification/overlay, Studio undo/redo, debounce, old-document and superseded in-flight stale results, exact model-view glyph and all-candidate state, override actions, saved manual-lock dirty tracking and release, restored-lock reapplication on load/reconnect, in-place character/range text edits to locks and correction learning, free-form override/restore coexistence with locks, local document save/load snapshots and unsaved-change markers, recent-drawing persistence/deduplication/cap/filtering/clear, correction summary, segmentation options, backend preference/fallback, live engine integration |
| `apps/Ink2Text/Tests/Ink2TextAppTests/` | `CanvasGestureTests` single-click stroke/drag points and double-click fit without a stroke, AppKit window-close delegate guard prompting/cancellation, original-delegate veto forwarding, callback forwarding for SwiftUI, coordinator install/idempotence, `DocumentActionsTests` dropped-file acceptance/rejection, missing vs invalid recent-file load behavior, Save/Don't Save/Cancel decision matrix, close-window discard reset vs cancel preservation, untitled revert no-op, Save As/Save a Copy panel-cancel and chosen-URL flows, menu enablement, Export Text exact UTF-8/extension/overwrite behavior, and `OffscreenStudioHarnessTests` offscreen `StudioView` hosting with window title, close guard, and drop overlay rendering |

`tests/_helpers.py` holds shared stroke/document fixtures and the fake
classifier; it is not a test file itself.

Core ML conversion tests in `tests/test_training.py` are skipped when the
optional `coremltools` package is absent from the test interpreter; install
`requirements-coreml.txt` in a Python 3.12 environment on macOS to exercise
them. CI also assembles a layout-only `Ink2Text.app`
(`ALLOW_MISSING_MODEL=1`) and validates its plist, executable, resource
bundle, icon, and ad-hoc signature.

## Adding a feature

1. Change the Python contract or pipeline first if the behaviour is
   recognition-related. Update `docs/SPEC.md` when the wire format changes.
2. Mirror any new wire field in `Ink2TextCore`; never add client-only JSON keys.
3. Add tests in the matching `tests/test_<module>.py` or Swift test target.
4. Update the model card for model/training changes and this file if ownership
   moves.
5. Open a pull request; medium and major changes never go directly to `main`.
