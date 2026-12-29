# Ink2Text — Beta 0.41 specification

Status: draft for review
Product name: **Ink2Text**
Version display: **Ink2Text - Beta 0.41**
License: MIT for code; model and dataset assets documented separately.

## 1. What Ink2Text is

Ink2Text turns handwriting drawn on a large canvas into editable, copyable
text. It runs locally, has no accounts, and never uploads a drawing. The Python
`ink2text` core is the executable specification. The native macOS SwiftUI shell
lives in `apps/Ink2Text`; iPad is the eventual product target.

The beta line is deliberately versioned as `0.21`, `0.22`, `0.23`, `0.24`,
`0.25`, `0.26`, `0.27`, `0.28`, `0.29`, `0.30`, `0.31`, `0.32`, `0.33`, `0.34`, `0.35`, `0.36`, `0.37`, `0.38`, `0.39`, `0.40`, `0.41`, with
patch releases such as `0.28.1` for fixes. The product stays in beta until a signed, notarized distribution
exists.

## 2. Locked decisions

- **Characters:** all 95 printable ASCII characters (`0x20`–`0x7E`),
  case-sensitive. Space is inferred from a wide gap; line breaks are inferred
  from separate lines.
- **Canvas:** a large, pannable drawing surface with an adjustable black
  brush. The user can move the canvas around while drawing.
- **Whole-canvas contract:** the recogniser receives the entire canvas and
  returns positioned characters. Internally the first implementation segments
  strokes and classifies crops; the public contract does not depend on that
  choice, so a detection model can replace it later.
- **Locking:** automatic locking applies only to settled characters—earlier
  lines and earlier words of the final line. Once a settled character is
  decoded with at least 95% confidence and is stable across frames, it is
  locked and no longer changes; the active final word stays unlocked so
  geometry and context can revise its case as more glyphs arrive. A locked
  character that later conflicts with the model is flagged, not silently
  rewritten. Manual character choices override the model, take effect
  immediately even in the active word, and are never marked stale.
- **Correction memory:** manual overrides record compact downsampled crop
  features locally (`corrections.json`) and softly boost matching candidates in
  later frames and drawings. Releasing a lock or clearing corrections forgets
  the learned prototype; features stay on the device.
- **Context:** look-alike characters (`O/0`, `l/1/I`, `S/5`, `Z/2`, `B/8`,
  `G/6`, `q/9`, punctuation) are disambiguated with a candidate lattice,
  a bundled lowercase word list with derived character trigram scores,
  prefix guidance, sentence-aware casing priors, a standalone `I` bonus, and
  digit/letter class priors. The classifier returns all 95 class
  probabilities; top-k truncation keeps the displayed candidates, and any
  model-supported ASCII swapcase twin or look-alike partner from the
  confusion sets (for example `c` alongside `C`, `O` alongside `0`, or `l`,
  `I`, and `|` alongside `1`) of a top-k candidate is appended with its real
  raw confidence after correction reranking, never fabricated. Existing
  top-k entries keep their order and probabilities. Context is soft so codes,
  identifiers, all-caps text, and non-dictionary words still follow confident
  model evidence. A line-relative height prior softly favours x-height lowercase on
  clearly short glyphs in mixed-height lines, with a strong band at ≤60% of
  the tallest cluster and a weaker band up to 82%, and disfavours x-height
  lowercase on tall glyphs (≥90%).
- **Punctuation recovery:** both renderers draw round line caps so short
  horizontal strokes remain dots instead of becoming tall bars after
  max-fit. Segmentation groups two nearby matching short upright strokes into
  one double-quote cluster and prevents tiny baseline marks (periods/commas)
  from joining adjacent much taller glyphs, while still allowing `i`/`j` dots
  above their stems. Line geometry supplies soft score cues for quote pairs,
  upper ticks, and tiny dot-like or comma-like baseline marks; when a cue
  identifies likely punctuation that top-k truncation omitted, the engine
  appends only `.`, `,`, `'`, or `"` entries the raw 95-class model actually
  predicts, with their real confidences. Existing candidates keep their order
  and probabilities, absent punctuation is never fabricated, and confidence,
  lock, stale, and context-off behavior are unchanged.
- **Privacy:** fully local. No telemetry, no accounts, no image uploads.
- **UI:** simple mode by default; an **Advanced** mode keeps the network view,
  training, corrections, and export.
- **Support:** one small button beside Settings, no prompts, no nagging.
  One-time and monthly options are added once a donation account exists.
- **Platforms:** macOS `.app` bundle built locally since 0.23 with a bundled
  Core ML model; Windows later; iPad is the eventual target. No `.exe` is
  produced.
- **Evaluation:** labelled local JSONL fixtures are scored offline by
  `ink2text.evaluation` through the Python and/or native Core ML engines,
  producing per-class 95-ASCII metrics, confusion pairs, spacing and
  line-break regressions, Python/native parity, and baseline gates. Fixtures
  and reports stay local and are never committed or uploaded.
- **Local drawings:** the macOS app saves and opens versioned `.ink2text`
  files containing the protocol-1 canvas document, any free-form whole-text
  edit, the active recognition options, and explicit manual character locks as
  distinct optional fields. Files are validated strictly, stay on the local
  disk chosen by the user, and never enter the bridge or network. Focused
  in-place character/range text edits map back to recognised character IDs as
  manual locks and feed correction memory; insertions, deletions, line/space
  changes, non-ASCII input, or a disconnected engine remain whole-document
  `text_override` edits. Opening uses a fresh runtime document id and reapplies
  only the saved manual locks before recognition (and after a reconnect);
  automatic locks are re-learned from the restored drawing. Lock, in-place
  text-edit, and release changes count as unsaved changes, and unsaved changes
  prompt before New, Open, Quit, closing the drawing window, or reverting to the
  saved file. Closing with Don't Save resets the in-memory drawing before the
  window closes. File > Save a Copy… writes the current drawing snapshot to a
  separate local file without changing the current document's path, Edited
  marker, or undo history, and records the copy in Open Recent. File > Export
  Text… writes the displayed text to a local `.txt` file without changing the
  drawing. Manual character-lock, in-place character-edit, and free-form
  text-edit semantics are preserved across reopening.
- **Recent drawings:** the macOS app's File > Open Recent submenu lists up to
  10 recently opened or saved local `.ink2text` paths, newest first and without
  duplicates. The list lives only in this Mac's app preferences, reopens files
  through the existing unsaved-changes prompt, drops a missing entry after its
  alert, and can be cleared from the menu. Paths and drawings are never
  uploaded. Dropping a local `.ink2text` file from Finder anywhere on the main
  window opens it through the same prompt, validation, and recent-list update,
  with a drop-target hint while dragging; other dropped URLs are rejected.
- **Release assets:** signed/notarized release automation downloads a
  checksum-pinned Core ML model archive at build time into a temporary
  workspace; model weights, datasets, training fixtures, and `.mlpackage` /
  `.mlmodelc` files never enter git. App Store Connect API-key or keychain
  profile notarization credentials and the model archive provenance/licensing
  record (EMNIST CC BY-SA 4.0, fonts, weights) live outside the repository and
  are documented in `docs/RELEASE.md`; no signed public release is published
  until a maintainer provisions credentials and approves model licensing.
- **Versioning:** feature pull request → minor bump; bug fix → patch bump.

## 3. Architecture

```
docs/ARCHITECTURE.md   file-by-file ownership and "where to change what" map
docs/EVALUATION.md     local fixture format, metrics, parity, and baselines
docs/RELEASE.md        release credentials, model artifact pipeline, licensing
.github/workflows/
  ci.yml               Python lint/tests, Swift tests, layout bundle check
  release.yml          tag/manual signed, notarized, checksum-verified release
ink2text/
  evaluation.py      offline JSONL fixture evaluation, metrics, parity, baselines
  recognition/
    charset.py       95 printable ASCII, index maps, confusion sets
    strokes.py       Point, Stroke, BBox, InkDocument, JSON validation
    segment.py       stroke geometry -> lines, quote pairs, characters -> spaces
    render.py        round-capped stroke clusters -> normalised 64x64 crops
    decode.py        candidate lattice, raw-supported rescue, context, lock store
    geometry.py      line-relative glyph height + punctuation shape cues
    personalize.py   local correction memory and soft candidate reranking
    engine.py        whole-canvas recognition contract and crop prediction cache
    data/words.txt   bundled lowercase context word list (~222k web2 + curated terms)
  inknet/
    model.py         InkNet definition, safe checkpoint loader, ONNX/Core ML export
    preprocess.py    torch-free crop framing, normalisation, augmentation
    synthetic.py     torch-free 94-class printable-ASCII glyph dataset
    train.py         EMNIST + synthetic training, worker seeding, metrics, CLI
  bridge.py          JSON over stdio and loopback HTTP
  paths.py           platform-aware data directories
  support.py         donation link foundation
  version.py         version and display string
apps/Ink2Text/
  Sources/Ink2TextCore/    JSON models, options, bridge client, process
  Sources/Ink2TextNative/  Swift port of segment/render/decode/geometry/corrections,
                           Core ML classifier wrapper, InkNativeEngine, and
                           native fixture evaluation
  Sources/Ink2TextNativeEval/ headless ink2text-native-eval CLI helper
  Sources/Ink2TextStudio/  observable drawing, history, scheduling,
                           text-edit-to-lock mapping (CharacterTextEdit.swift),
                           recent-drawing state, backend preference and fallback
  Sources/Ink2Text/        App/ entry point, Canvas/ AppKit drawing, Views/
  Packaging/package-app.sh  build/bundle/sign/notarize/make zip hooks
  Packaging/fetch-model.sh  URL-checked download, SHA-256 verify, extract model archive
  Tests/                   contract, native engine, state, and app tests
tests/
  test_<module>.py         one test file per package module (incl. evaluation)
```

Rules:

- `recognition/` modules do not import torch or platform UI modules.
- Only `inknet/model.py` and `inknet/train.py` import torch; `preprocess.py`,
  `synthetic.py`, and all recognition/bridge modules are torch-free.
  `evaluation.py` is torch-free at import time and loads `TorchClassifier`
  lazily only for `--checkpoint` runs.
- The bridge and the SwiftUI app use the same JSON contract.
- The model uses only ONNX- and Core ML-friendly operations.
- `Ink2TextCore` has no UI imports, so it ports to iPad; `Ink2TextNative`
  conforms to `InkRecognitionEngine` with Core ML and shares the Python
  correction-memory format; `Ink2TextStudio` holds app state; `Ink2Text` holds
  SwiftUI and AppKit views.
- The macOS app prefers the native Core ML engine when an exported model is
  available and falls back to the Python bridge otherwise; Settings also
  allows forcing either backend.

## 4. JSON contract, version 1

Request:

```json
{
  "protocol": 1,
  "document_id": "session-1",
  "canvas": {"width": 1600, "height": 1000},
  "brush": {"size": 6},
  "strokes": [
    {"id": "s1", "points": [[10, 20], [11, 21.5]], "width": 6}
  ],
  "options": {
    "top_k": 5,
    "lock_threshold": 0.95,
    "stable_frames": 2,
    "context": true
  }
}
```

Response:

```json
{
  "protocol": 1,
  "version": "0.41.0",
  "text": "Hi",
  "lines": [
    {
      "bbox": [10, 12, 80, 90],
      "characters": [
        {
          "id": "c:s1",
          "bbox": [10, 12, 30, 90],
          "candidates": [{"char": "H", "confidence": 0.99}],
          "confidence": 0.99,
          "locked": true,
          "stale": false
        }
      ]
    }
  ],
  "latency_ms": 12.4,
  "warnings": []
}
```

Transport:

- `POST /v1/recognize`, `GET /v1/health`, `GET /v1/version` on `127.0.0.1`.
- `POST /v1/lock` with `{"document_id", "character_id", "char"}` locks one
  character from an explicit user choice and returns `{"document_id",
  "character_id", "char", "locked": true}`.
- `POST /v1/unlock` with `{"document_id", "character_id"}` drops the lock and
  returns `{"document_id", "character_id", "locked": false}`.
- `GET /v1/corrections` returns `{"count", "characters": [{"char", "count"}]}`
  for the local correction memory; `DELETE /v1/corrections` clears it.
- Random port, bearer token, token written to the app data directory.
- A stdio mode reads and writes one JSON object per line; the `lock` and
  `unlock` commands mirror the HTTP override payloads, and `corrections` /
  `clear_corrections` mirror the correction routes.
- `--corrections PATH` overrides the default app-data `corrections.json`.
- Request size limit and input validation are enforced before recognition.

`document_id` is optional. Reuse it while one drawing is being edited so
locked characters persist; change it when a new canvas starts so locks do not
leak between drawings. Override locks use the same key, so a manual choice only
applies to the drawing where it was made and lasts until it is released.

## 5. Recognition pipeline

1. Validate the document and normalise coordinates.
2. Merge stroke y-intervals into line bands, then assign strokes to lines.
3. Merge strokes within a line by x-overlap and gap into character clusters,
   keeping tiny baseline marks separate from adjacent much taller glyphs and
   grouping matching short upright strokes into double-quote pairs.
4. Inflate gaps into spaces when the gap exceeds the line-height ratio.
5. Render each cluster to a centred 64×64 grayscale crop with round line caps.
6. Classify crops in one batch, reusing cached predictions for crops whose
   rendered pixels have not changed since the previous recognition pass.
7. Apply the local correction memory to softly re-rank candidates, preserve
   raw-supported case and look-alike alternatives for top-k candidates, and
   rescue punctuation targets identified by line shape cues only when the raw
   model predicts them. Then decode each line with beam search over candidates,
   a soft context model (lowercase word and prefix bonuses from the bundled
   list, derived character trigrams, sentence-aware initial-uppercase and
   uppercase/mixed-case penalties favoring lowercase output, standalone-`I`
   bonus, digit/letter priors, and case-consistency transitions),
   line-relative glyph geometry cues (short x-height glyphs favour lowercase
   and disfavour uppercase/digits; full-height glyphs disfavour x-height
   lowercase; uniform or isolated lines stay neutral; quote pairs, upper ticks,
   and tiny baseline marks add soft punctuation cues), and locks. Geometry and
   punctuation adjustments run when context is enabled and affect beam scores
   only; they never rewrite raw candidate confidences.
8. Observe confidence; lock stable characters at or above the threshold.
   Manual overrides take precedence, are never marked stale, and record a
   compact crop feature when the crop is known.
9. Assemble text; local in-place character edits map to manual locks and
   correction learning, while whole-document rewrites overlay a free-form
   override in the app.

Isolated characters remain ambiguous by nature. The UI shows alternatives
instead of pretending certainty.

## 6. Model and data

- Working model name: **InkNet**.
- Input: `1×64×64` grayscale, values in `[0, 1]`.
- Output: 95 logits; softmax is applied before export.
- Compact CNN with batch norm and dropout: three stride-2 pooling stages
  (32 -> 64 -> 128 channels). Each stage convolution is followed by a
  stride-preserving residual 3x3 convolution with an identity skip
  (`ResidualConv`) and a lightweight channel and spatial attention block
  (CBAM-style: squeeze ratio 8 channel MLP plus a 3x3 spatial gate over
  channel mean/max). `AdaptiveAvgPool2d((4, 4))` and a
  2048 -> 256 -> 95 classifier head follow (841,972 parameters total since
  Beta 0.39; the Beta 0.28–0.38 attention model had 694,132).
- Training uses cross-entropy with label smoothing `0.05` by default
  (`--label-smoothing 0` disables it) and cosine learning-rate decay; the
  trainer records `label_smoothing`, `balance_power`, and selection metadata
  in checkpoints and reports the best epoch's full metrics under `best_test`.
- Checkpoints are plain state dictionaries with primitive metadata, loaded with
  `torch.load(..., weights_only=True)` by default; legacy pickle files require an
  explicit `allow_legacy=True` opt-in. Beta 0.39 adds residual blocks in all
  three stages (including a new third-stage 128-channel residual convolution),
  so Beta 0.28–0.38 attention checkpoints (694,132 parameters) and earlier
  checkpoints (Beta 0.20–0.27
  4x4 pooled head without attention, 688,447 parameters; Beta 0.19 and earlier
  8x8 head, 2,261,311 parameters) must be retrained with the current trainer.
- Export: ONNX opset 17 with input `image_0_1` `[N, 1, 64, 64]` and output
  `probabilities` `[N, 95]`. Optional Core ML export writes an mlprogram
  `.mlpackage` with input `image_0_1` `[1, 1, 64, 64]` and output
  `probabilities` `[1, 95]`, normalisation and softmax included, using the
  optional `requirements-coreml.txt` dependency on Python 3.12.

Data plan:

- EMNIST ByClass for handwritten letters and digits.
- Synthetic rendering of every non-space printable ASCII glyph from an
  expanded set of local print and handwriting-style fonts, with affine
  jitter, anisotropic aspect scaling, and stroke-weight variation.
- Public handwritten-symbol datasets where the licence allows, to validate
  synthetic-to-real transfer.
- Local corrections stay on the device; no drawings, samples, fixtures, or
  reports are ever uploaded.
- Licences and provenance are recorded in `docs/MODEL_CARD.md`.

EMNIST ByClass supervises 62 classes (digits, upper-case, lower-case) mapped
into the fixed 95 output slots. `inknet/synthetic.py` renders all 94 non-space
printable classes offline, adding punctuation and symbol supervision without
a second dataset; 120,000 synthetic glyphs across expanded local print,
serif, monospace, and handwriting-style fonts are mixed in by default.
Mixed training optionally balances EMNIST classes with
`--balance-power` (default `0.75`, weight `class_count ** -power`; `0` keeps
natural frequencies, `1` samples classes equally) while keeping synthetic
weights natural. `--synthetic-only` trains/evaluates without downloading
EMNIST, and `--font PATH` adds local font files. Space remains geometry-only.
The trainer matches the renderer's crop framing and writes the best
checkpoint atomically with metadata, charset, and metrics.

Metrics: top-1/top-5, macro and weighted precision/recall/F1, per-class
precision/recall/F1/support, unseen class characters, the most frequent
non-diagonal confusion pairs, per-epoch history (including macro F1/recall),
and a separate synthetic holdout score when mixing sources. Checkpoint
selection uses the primary test metric chosen by `--select-metric`
(`top1` or `macro_f1`, default `macro_f1`). Sequence character error rate on
real multi-character drawings is measured by the offline evaluation harness
(`ink2text.evaluation`; see `docs/EVALUATION.md`) on local fixtures; no
real-handwriting corpus is bundled.

## 7. UI

Simple mode:

- Large pannable canvas, adjustable black brush, undo/redo, clear.
- File menu saves and opens local `.ink2text` drawings (New, Open, Save,
  Save As, Save a Copy, Revert to Saved) with the drawing, free-form text edit,
  manual locks, and recognition options; **Open Recent** lists up to 10 local paths
  opened or saved on this Mac with Clear Menu, and the window title names the
  file and marks unsaved edits. New, Open, Quit, closing the drawing window,
  and Revert to Saved prompt before discarding unsaved changes. Save a Copy
  writes a separate snapshot without changing the current document's path or
  Edited marker. Dropping a local `.ink2text` file from Finder anywhere on the main
  window opens it through the same prompt and recent list, showing a
  drop-target hint while dragging.
- File > Export Text… writes the displayed text (live recognition or local
  edit) as UTF-8 to a local `.txt` file, normalizing a missing or different
  extension, overwriting atomically, and showing an alert on write errors. It
  is disabled when the displayed text is empty and does not change the drawing
  or its unsaved state.
- File > Export Evaluation Fixture… writes the current drawing and displayed
  text (live recognition or local edit) as one `.jsonl` record for
  `ink2text.evaluation`, tagged `app-export` with source `Ink2Text macOS app`.
  The expected text is validated as printable ASCII plus newlines; empty
  drawings or text prompt instead of saving. Fixtures stay local.
- Save canvas as PNG; copy text; clear text.
- Live text panel is directly editable. Replacing recognised non-space
  characters in place while preserving spaces and line breaks maps changed
  characters to their recognised IDs as explicit manual locks and teaches the
  active engine's correction memory; local locks display immediately and are
  reapplied before recognition on reopen. Insertions, deletions, line/space
  changes, non-ASCII input, or a disconnected engine become a whole-document
  free-form edit with an orange **Free-form edit** badge and Restore. Active
  character locks show a distinct green **Character locks** badge; saved
  `.ink2text` files store free-form overrides in `text_override` and focused
  character/range edits in `manual_locks`.
- Character chips show confidence and lock state.
- Clicking a chip offers its top alternatives; choosing one locks that
  character as a manual override, and a custom-character field accepts any
  printable non-space ASCII glyph. The model card can release the lock.
- A compact model card shows the exact 64×64 centred white-on-black glyph
  raster the active engine sends to the classifier (re-rendered with the
  current segmentation/render options), all of the selected character's
  candidates—including model-supported case and look-alike alternatives beyond
  top-k—with confidence bars, and a confident/unsure/blank status.
- Settings exposes a backend picker (automatic, native Core ML, Python
  bridge), active engine and model-path/status details, space, character-gap,
  and line-gap thresholds with reset, plus learned correction sample counts
  and a clear action. Changing a recognition option triggers a fresh pass.
- Support button beside Settings.

Local drawing file (`.ink2text`, app-only and separate from the wire contract):

```json
{
  "format": "ink2text.document",
  "version": 1,
  "document": {
    "protocol": 1,
    "document_id": "saved-doc",
    "canvas": {"width": 2400, "height": 1600},
    "brush": {"size": 6},
    "strokes": [
      {"id": "s1", "width": 6, "points": [[10, 20], [11, 21.5]]}
    ]
  },
  "text_override": "Hello",
  "options": {"top_k": 5, "context": true},
  "manual_locks": {"c:s1": "H"}
}
```

`document` uses the validated protocol-1 canvas shape from the recognition
request body. `text_override`, `options`, and `manual_locks` are optional
(omitted when unset); `options` records the active recognition settings so
reopening reproduces the same decoding. `text_override` is a whole-document
free-form rewrite. Focused in-place character/range edits are stored in
`manual_locks`, never in `text_override`, and both fields may coexist when a
free-form rewrite is shown over manual locks. `manual_locks` maps character ids
(`c:` followed by the cluster's sorted stroke ids, for example `c:s1`) to one
printable, non-space ASCII character (`0x21`–`0x7E`). Keys must be non-empty
and the map may hold at most 10,000 entries. Automatic locks are never stored;
they are re-learned from the restored drawing. Explicit manual locks are
re-applied to the connected engine once before recognition and again after a
reconnect, and locking or releasing a lock marks the drawing as edited.
Releasing removes that entry from the saved map. Files are rejected when
`format` is not `ink2text.document`, `version` is not `1`, the embedded
document, options, or `manual_locks` fail validation, the saved text exceeds
200,000 characters, or the file exceeds 64 MB; saves are atomic. Opening
validates before replacing the current drawing, clears undo/redo, and assigns
a fresh runtime `document_id` so locks from another canvas never leak; only
explicit manual locks stored in the file are reapplied. The packaged app
exports the type as `com.ink2text.document` and registers it as an Editor for
`.ink2text`.

Advanced mode:

- Network view, training panel, correction manager, checkpoint loading,
  ONNX export, metrics, and logs.

Ergonomics: space-drag or middle-drag to pan, scroll to zoom, visible focus on
custom controls, high-DPI scaling, and platform keyboard shortcuts.

Accessibility: icon-only toolbar buttons carry labels; the AppKit canvas is a
labelled accessibility group reporting stroke count and pan/zoom/brush help;
character chips announce glyph, confidence, lock and stale state with a
selected trait; chosen lock candidates are marked selected; the exact 64×64
model-input view is labelled as the model input; sliders expose names and
spoken values; decorative
icons, progress indicators, and status dots are hidden from assistive
technology. The VoiceOver checklist and screenshot guidance live in
`apps/Ink2Text/README.md`.

## 8. Privacy

Local-only. Settings, corrections, and the bridge token live in the platform
data directory. Correction prototypes store only compact downsampled features
in `corrections.json`, can be cleared from Settings or `DELETE /v1/corrections`,
and are never uploaded. Drawings opened or saved through the macOS File menu
are read and written only at the local path chosen in the system panels. The
only network action is opening the Support link in the system browser.

The optional evaluation harness is equally local: it reads a local JSONL
fixture file, runs the existing local engines, and writes/prints a report. It
never uploads fixtures or reports, and personal samples/reports are kept out
of git (see `docs/EVALUATION.md`).

## 9. Packaging path

- `paths.py` resolves `~/Library/Application Support/Ink2Text` on macOS,
  `%APPDATA%\Ink2Text` on Windows, and the XDG data directory on Linux;
  Windows/Linux use `APPDATA`/`XDG_DATA_HOME` only when absolute and ignore
  empty or relative values, matching `InkNativePaths` in Swift.
- The core has no shell scripts, AppleScript, or POSIX-only calls.
- macOS `.app`: SwiftUI shell (`apps/Ink2Text`) with a bundled Swift native
  Core ML engine and local packaging script; the JSON bridge remains fallback.
- Windows `.exe`: the same PyInstaller pipeline.
- iPad: SwiftUI + PencilKit for strokes, Core ML for inference; the stroke and
  JSON schemas are the compatibility layer.

The SwiftUI shell lives in `apps/Ink2Text`, and packaging builds on Beta 0.23:
`apps/Ink2Text/Packaging/package-app.sh` builds `dist/Ink2Text.app` with
`Info.plist`, version metadata from `Version.swift`, `AppIcon.icns`, the
bundled `words.txt` resource bundle, and a locally exported Core ML model
compiled to `Contents/Resources/inknet_byclass.mlmodelc`. The script verifies
that `Version.swift` and `ink2text/version.py` agree, supports ad-hoc signing
or a Developer ID identity with hardened runtime, and can submit, staple, and
re-zip with `notarytool` via `NOTARY_PROFILE` or App Store Connect API key auth
(`NOTARY_KEY`, `NOTARY_KEY_ID`, optional `NOTARY_ISSUER`; profile and key auth
are mutually exclusive). Model weights, datasets, ONNX files, and `.mlpackage`
artifacts stay out of git; the script consumes a local export and fails with
export instructions when none is available (unless `--allow-missing-model` is
used for layout checks). `make app-bundle` and `make app-package` wrap the
script. It does not change the protocol.

Beta 0.25 adds `docs/RELEASE.md` and `.github/workflows/release.yml`: pushed
`v*` tags or manual dispatch validate tag/version parity, download a
checksum-pinned model archive via `Packaging/fetch-model.sh` (`https://`,
`file://`, or loopback `http://` URLs only; SHA-256 verified before extraction;
optional bearer token), import a temporary Developer ID
keychain, configure App Store Connect API-key notarization, package/sign/
notarize/staple through `make -C apps/Ink2Text package`, verify the unpacked
archive, write a `.sha256` checksum, create the GitHub Release, and always
delete temporary signing material. Model asset provenance and licensing
(EMNIST CC BY-SA 4.0, local font candidates, weight distribution review) are
documented in `docs/RELEASE.md` and `docs/MODEL_CARD.md`; no credentials or
weights are in the repository, and CI does not run live notarization.

The packaged app's `Ink2TextNative` engine loads the bundled `.mlmodelc`
through Core ML (discovery checks `INK2TEXT_COREML`, app bundle resources,
and repository search paths), runs the Swift port of segmentation, rendering,
decoding, locks, and correction memory, and shares `corrections.json` with the
Python bridge. Automatic mode prefers native Core ML when a model is found;
explicit backend choices and fallback status are in Settings. The packaged
bundle runs recognition without Python or the repository checkout;
`Ink2Text --self-check` verifies model discovery, bundled context, Core ML
inference, and native engine setup headlessly. The Python bridge remains a
development fallback (and requires a local repository/interpreter when no
model is bundled).

Beta 0.26 adds a local debug workflow: `make dev` builds a debug bundle in
`dist/dev/` and opens it, `make dev-install` (`Packaging/install-dev-app.sh`)
builds and installs `~/Applications/Ink2Text Dev.app` with a separate bundle
identifier (`com.ink2text.Ink2Text.Dev`) and the local Core ML model, and
`make xcode` opens `Package.swift` for breakpoints. The root Makefile exposes
matching `app-dev`, `app-dev-install`, and `app-xcode` shortcuts. Debug builds
stay local and do not change the wire contract.

App Store note: external donation links are not allowed in the iPad App Store
build. The Support button is for the macOS build; the iPad build uses an
"about" note or an approved in-app purchase route.

## 10. Milestones

### 0.14 — Foundation

- New `ink2text` core package and version string.
- 95-character set, stroke document, segmentation, rendering.
- JSON bridge over stdio and loopback HTTP.
- MIT licence cleanup.
- Tests for charset, segmentation, rendering, decoding, locking, bridge, and
  the EMNIST ByClass training pipeline.
- Legacy Tkinter CharNet Studio app and bundle tooling removed; the SwiftUI
  shell in `apps/Ink2Text` is the macOS UI foundation for this release.

### 0.15 — Manual corrections

- Manual character overrides through `/v1/lock` and `/v1/unlock`, mirrored in
  stdio and the Swift bridge client.
- Clickable model-card alternatives and release; manual overrides are
  authoritative and never marked stale.

### 0.16 — Context priors

- Bundled word list derives character trigram scores at load time; explicit
  trigram scores still override them.
- Token-boundary-aware word, trigram, digit/letter, and case-consistency
  scoring for look-alike characters.

### 0.17 — Segmentation controls

- Settings exposes space, character-gap, and line-gap thresholds with reset.
- Recognition option changes trigger a fresh pass.

### 0.18 — Editable text and correction memory

- Editable recognised text with local edit badge and restore to live output.
- Free-form single-character lock field in the model card.
- Local correction memory: manual overrides record compact crop features;
  similar crops receive a soft candidate boost in later frames/drawings.
- Correction routes/stdio commands and Settings summary with clear action.

### 0.19 — Full ASCII training and metrics

- Synthetic 94-class glyph dataset with local fonts, seeded augmentation,
  `--synthetic-only`, and `--font` overrides.
- Default training mixes EMNIST ByClass with 12,000 synthetic glyphs; space
  remains geometry-only.
- Rich reports: macro/weighted precision, recall, and F1, per-class metrics,
  unseen classes, top confusion pairs, and a synthetic holdout score.

### 0.20 — Engineering review hardening

- Segmentation rejects tiny slanted-stroke x-overlap merges while preserving
  touching multi-stroke joins, and prevents line bands from chaining across
  closely spaced lines or ascender/descender near-misses.
- Correction-memory reranking caps learned boosts strictly below the 95%
  automatic-lock threshold (0.94) and votes across matching prototypes.
- Beam decoding scores each expansion once; top-level package exports load
  lazily so `ink2text.recognition.charset` imports without Pillow or torch.
- The AppKit canvas resets stuck pan/space state on focus/window/view changes
  and skips redundant redraws when strokes or brush width are unchanged.
- InkNet uses a 4x4 pooled classifier head (688,447 parameters, down from
  2,261,311); checkpoints are loaded with `weights_only=True` by default,
  primitive-only metadata is enforced on save, training seeds per-worker RNGs
  via `get_worker_info()`, and `preprocess.py`/`synthetic.py` are torch-free.
  Synthetic supervision still covers all 94 non-space printable ASCII classes
  and ONNX opset-17 export is preserved.

### 0.21 — Product polish and performance

- `Engine` caches per-crop predictions by rendered 64x64 pixels and batches
  only changed crops, so repeated whole-canvas passes are incremental while
  diagnostics, correction memory, and locks stay unchanged.
- `StudioModel` guards recognition with a generation token and discards
  in-flight results from superseded passes, even within the same document.
- Optional Core ML export via PyTorch `torch.export` writes a fixed-batch
  mlprogram `.mlpackage` with the same raw input, normalisation, softmax, and
  95-class output contract as ONNX; `coremltools` is an optional dependency in
  `requirements-coreml.txt` for Python 3.12.
- A fresh mixed EMNIST + synthetic 4-epoch checkpoint was trained and evaluated
  with the current 4x4 head; metrics and confusions are published in
  `docs/MODEL_CARD.md`.
- Accessibility pass across the canvas, toolbar, character chips, candidate
  rows, exact model-input view, and sliders, with a VoiceOver checklist and screenshot
  guidance in `apps/Ink2Text/README.md`.
- Documentation, Makefile shortcuts (`export`, `export-coreml`, `app-smoke`),
  and Swift live-bridge smoke coverage updated for 0.21.
- Still open pending a real drawing corpus: multi-line and space threshold
  tuning on real handwriting and real screenshots. Packaging follows later.

### 0.22 — Native Core ML recognition engine

- `Ink2TextNative` implements `InkRecognitionEngine` directly in Swift,
  porting Python segmentation, 64x64 crop rendering and features, decoder and
  lock store, context scoring with bundled words, and local correction memory.
- `InkCoreMLClassifier` loads the exported `.mlpackage`/`.mlmodelc` through
  Core ML and validates the `image_0_1` `[1,1,64,64]` float32 input and
  `probabilities` `[1,95]` float32 output contract; normalisation and softmax
  stay inside the model.
- Prediction caching is opt-in (`cachesPredictions`) and enabled for Core ML,
  matching the Python engine's pixel-keyed cache without changing test fakes.
- `StudioModel` gains backend preference (automatic, native Core ML, Python
  bridge) persisted in `UserDefaults`; automatic prefers native when a model is
  found and falls back to the Python bridge when the model is missing or fails
  to load. Settings shows the active backend, model status/path, and fallback
  notice; explicit backend changes reconnect cleanly with stale-connect guards.
- Native and Python engines share `~/Library/Application Support/Ink2Text/corrections.json`
  on macOS, and manual overrides remain authoritative and never stale.

### 0.23 — Local macOS app packaging

- `apps/Ink2Text/Packaging/package-app.sh` and `make app-bundle` /
  `make app-package` assemble `dist/Ink2Text.app` with `Info.plist`, version
  metadata, `AppIcon.icns`, bundled `words.txt`, and a local Core ML export
  compiled to `Contents/Resources/inknet_byclass.mlmodelc`; no model weights
  or `.mlpackage` artifacts enter git.
- The packaging script keeps `Version.swift` and `ink2text/version.py` in
  sync, supports model override paths, ad-hoc local signing by default, and
  Developer ID hardened-runtime signing plus `notarytool` submit/staple/re-zip
  hooks through `CODESIGN_IDENTITY` and `NOTARY_PROFILE`.
- `Ink2Text --self-check` verifies app-bundle model discovery, Core ML contract
  validation and inference, bundled context words, and native engine setup
  without a window or Python; packaging runs it automatically from a sanitized
  environment and checks the model path is inside the bundle.
- `InkCoreMLModelLocator` supports injectable bundle search for tests; native
  tests cover `.app/Contents/Resources` discovery, and CI assembles and
  validates a layout-only app bundle.
- Adds the packaged app icon and generator, docs, and version 0.23 metadata;
  a signed/notarized public release still awaits distribution credentials.

### 0.24 — Local handwriting evaluation harness

- Adds `ink2text/evaluation.py`, an offline, torch-free-at-import CLI and
  library that scores labelled local JSONL whole-canvas fixtures through the
  Python `Engine` and/or the native Core ML engine. Fixture documents are
  isolated by fixture id with fresh correction-free state; fixture and report
  data stay local and are never committed or uploaded.
- Reports schema-versioned JSON with whole-string CER/character accuracy,
  exact match, per-class precision/recall/F1 for all 95 printable ASCII
  classes (space included), macro/weighted F1 over seen classes, unseen
  classes, top confusion pairs, spacing and line-break precision/recall/F1,
  line-count exactness, per-fixture warnings/latency, and recognized text.
- Adds `ink2text-native-eval` (`InkNativeEvaluation`) and `--native-eval` /
  `--model` integration to compute native predictions from the same fixture
  file and a Python/native parity report; mismatches above
  `--max-parity-mismatches` exit `1`.
- Adds `--report`, `--baseline`, and `--baseline-tolerance` regression gates:
  baseline fixture-id sets must match, and worse CER or lower accuracy/F1/
  spacing/line-break metrics fail the run. `make eval` wraps the CLI.
- Adds recognition option flags matching the bridge, docs in
  `docs/EVALUATION.md`, CI build of the native helper, Python/Swift tests with
  synthetic fixtures, version 0.24 metadata, and updates README/SPEC/
  ARCHITECTURE/MODEL_CARD references.

### 0.25 — Release readiness: signed/notarized workflow and model pipeline

- Adds `.github/workflows/release.yml` for pushed `v*` tags and manual
  `workflow_dispatch` runs in the `release` environment: validates
  tag/version parity, preflights required secrets, fetches the model archive,
  imports a temporary Developer ID keychain, configures App Store Connect
  API-key notarization, runs `make -C apps/Ink2Text package`, verifies
  signature/stapler/Gatekeeper assessment on the unpacked zip, writes
  `Ink2Text-<version>.zip.sha256`, creates the GitHub Release (optionally
  draft for manual runs), and always removes temporary key material.
- Extends `Packaging/package-app.sh` with mutually exclusive App Store Connect
  API-key notarization auth (`--notary-key`, `--notary-key-id`, optional
  `--notary-issuer`; `NOTARY_KEY`, `NOTARY_KEY_ID`, `NOTARY_ISSUER`) alongside
  `NOTARY_PROFILE`, supporting Team keys (issuer) and Individual keys (no
  issuer) with Developer ID hardened-runtime signing.
- Adds `Packaging/fetch-model.sh` to download a model ZIP via HTTPS or file
  URL (optional bearer token), verify SHA-256 before extraction, require
  exactly one `.mlpackage` or `.mlmodelc`, validate `Manifest.json` or
  `coremldata.bin`, and print the extracted path. Weights stay outside git;
  CI does not run live notarization.
- Adds `docs/RELEASE.md` covering GitHub secrets, Developer ID certificate
  export, App Store Connect API key setup/source, model archive preparation/
  checksum, release execution and verification, rotation/troubleshooting, and
  EMNIST CC BY-SA 4.0/font/weight provenance and licensing records.
- Adds `tests/test_release.py`, version 0.25 metadata, and README/SPEC/
  ARCHITECTURE/MODEL_CARD updates; no signed/notarized public release exists
  until maintainers provision credentials and approve model asset licensing.

### 0.26 — Local debug app workflow and recognition fixes

- Adds `make dev`, `make dev-install`, and `make xcode` (root shortcuts
  `app-dev`, `app-dev-install`, `app-xcode`) plus
  `Packaging/install-dev-app.sh`: debug builds in `dist/dev/`, a double-clickable
  `~/Applications/Ink2Text Dev.app` with bundle ID `com.ink2text.Ink2Text.Dev`
  and the local Core ML model, or `Package.swift` open in Xcode. Docs and
  packaging masks are updated; no release behavior or wire schema changes.
- Fixes the native glyph renderer's double vertical flip so Core ML receives
  upright 64x64 crops, matching Python `render_cluster`; previously an
  upside-down glyph could turn lowercase `h` into `P` and `6` into `e`.
- Lowers the default `char_gap_ratio` from `0.30` to `0.06` in Python
  (`segment.py`/`engine.py`) and Swift (`InkSegmenter.swift`/`Options.swift`)
  so closely spaced letters segment into separate character clusters while
  multi-stroke letters (dots, crossbars, humps) still join; adds Python and
  Swift regression tests and aligns defaults across both engines.
- Updates version metadata to 0.26 and docs/README/ARCHITECTURE/MODEL_CARD
  references.

### 0.27 — Sentence-aware casing and prefix/word disambiguation

- Expands the bundled context word list from a small list to 222,036
  lowercase ASCII alphabetic words of 1–14 characters: `/usr/share/dict/web2`
  (1934 Webster's Second International, copyright lapsed per supplier README)
  plus curated modern/technical vocabulary and contractions. Python
  `data/words.txt` and the Swift resource copy remain byte-identical with
  provenance headers.
- Replaces uniform word/case scoring with a sentence-aware soft prior in
  Python `ContextModel` and Swift `InkContextModel`, kept in parity: lowercase
  word bonus 8.0 with scaled prefix guidance (3.0 per extra letter up to word
  bonus, using binary search over sorted words), sentence-initial uppercase
  penalty 0.75 versus mid-sentence 1.5, other uppercase penalty 1.5, mixed-case
  penalty 2.0, letter/digit class penalty 1.0, and standalone `I` bonus 1.0.
  Lowercase is favored against the MLP's uppercase bias, while titlecase,
  all-caps, codes, and confident model choices still win; the bundled list is
  cached once in Swift and normalized to lowercase in both engines.
- Adds Python/Swift regressions for lowercase bias correction, titlecase and
  all-caps survival, mid-sentence capitals, sentence restarts after
  `.`/`!`/`?`, prefix guidance, standalone `I` vs `1`, lowercase word
  normalization, cross-language score parity, and bundled word-list content
  and byte parity.
- Updates version metadata to 0.27 and README/SPEC/ARCHITECTURE/MODEL_CARD
  references; no model, wire schema, or lock-contract changes.

### 0.28 — Attention feature extractor and line-relative case geometry

- Adds `BasicAttention` to InkNet after each of its three convolutional
  stages: channel squeeze-and-excitation (reduction ratio 8 via 1x1
  convolutional gates) and a 3x3 spatial gate from channel mean/max. The
  model grows to 694,132 parameters; ONNX/Core ML `[N, 1, 64, 64]` ->
  `[N, 95]` contracts, normalisation/softmax placement, and wire schema stay
  unchanged. Beta 0.27 and earlier checkpoints must be retrained.
- Adds a soft line-relative geometry prior in Python (`geometry.py`) and
  Swift (`InkGeometryPrior.swift`), applied during beam decoding only. Lines
  that mix short x-height clusters (22%-82% of the tallest box) with
  full-height clusters (>=90%) softly favour lowercase on short glyphs and
  disfavour x-height lowercase on tall glyphs; isolated characters, tiny
  punctuation, and uniform-height lines stay neutral. Raw candidate
  probabilities, displayed confidences, the 95% lock threshold, manual
  overrides, and context-off behavior are unchanged.
- Fixes the trainer's default `--data` path to the repository-root `data/`
  directory and updates tests/docs/version metadata to 0.28.
- The local 8-epoch reference run reaches 86.68% EMNIST top-1, 73.05% macro
  F1, and 91.79% synthetic-holdout top-1 (90.13% macro F1); see
  `docs/MODEL_CARD.md` for the epoch table, confusions, and comparison with
  the earlier attention-free baseline.

### 0.28.1 — Case rescue, settled locks, and exact model input

- Fixes live casing failures (`hello`/`world` decoding as `hellO`/`World`)
  in Python and Swift: the decoder preserves model-supported ASCII swapcase
  twins of top-k candidates with their real raw confidences after correction
  reranking, so context and geometry can select lowercase forms that raw
  top-k truncation previously dropped. Classifier wrappers and the Swift
  engine now expose all 95 raw class predictions; top-k entries keep their
  order and probabilities and no candidate confidence is fabricated.
- Refines the line-relative geometry prior with a two-stage short-glyph
  gate (`STRONG_SHORT_RATIO = 0.60` above the existing 0.22–0.82 band):
  clearly short glyphs use stronger uppercase/digit penalties and lowercase
  x-height bonus, while moderate short glyphs and tall glyphs keep the mild
  prior. Manual overrides and raw confidences are unchanged.
- Auto-lock now observes only settled characters (earlier lines and earlier
  words of the final line); earlier words lock normally while the active
  final word and unlocked characters stay open for later geometry/context
  revision. Existing automatic and manual locks are always observed and never
  stale when manual.
- The macOS Model card now displays the exact centred 64×64 model input
  raster rendered by `InkGlyphRenderer` with active segmentation/render
  options, replacing the client-side crop approximation, and lists every
  candidate so a chosen alternative beyond the first three remains visible
  and selectable. Python/Swift parity tests, live `hello\nworld` repro, and
  docs/version metadata cover the patch; wire schema and model contract are
  unchanged.

### 0.29 — Local drawing documents

- Adds `InkDocumentFile` (versioned `ink2text.document` JSON, extension
  `.ink2text`) storing the protocol-1 canvas document, an optional whole-text
  local edit, and active recognition options. Decoding enforces format,
  version, document/options validation, a 64 MB file cap, and a text-length
  cap, with atomic writes and user-facing errors.
- Adds File menu actions New (⌘N), Open (⌘O), Save (⌘S), Save As (⇧⌘S), and
  Close Window (⌘W) in the macOS app. Opening restores strokes, brush, canvas
  size, options, and text edit, clears undo/redo history, and assigns a fresh
  runtime document id so character locks from a previous canvas cannot leak
  across documents. Finder `open` events and cold launches with a `.ink2text`
  file load into the single drawing window; external-event window spawning is
  disabled so macOS does not open a duplicate blank window.
- Tracks save/open file identity and unsaved changes from drawing edits, undo/
  redo, text-edit changes, and recognition-option changes; successful saves
  clear the marker. New, Open, and application quit prompt to Save, Don't
  Save, or Cancel, and the window title shows the local file name plus an
  Edited marker.
- Exports `com.ink2text.document` in the app `Info.plist` with the `.ink2text`
  extension. All file I/O remains local. Recognition, model contract, wire
  schema, and protocol version are unchanged.

### 0.30 — Local evaluation-fixture export

- Adds File > Export Evaluation Fixture… to the macOS app. It writes the
  current protocol-1 drawing document and the displayed text (live or local
  edit) as one sorted-key JSONL record accepted by `ink2text.evaluation`,
  with a unique `app-…` fixture id, `app-export` tag, and local app source
  metadata.
- `InkEvaluationFixture` now preserves optional `tags`, `source`, and `notes`
  metadata, encodes one newline-terminated JSON line with only schema fields,
  and validates expected text as printable ASCII plus `\n` before saving.
  Empty drawings or empty displayed text show explanatory alerts instead of
  writing a fixture; write failures show an error and the `.jsonl` extension
  is enforced.
- Export runs entirely in-process using the same drawing state and text shown
  in the editor; nothing is uploaded, fixtures stay at the local save-panel
  path, and recognition, model contract, wire schema, and protocol version are
  unchanged.

### 0.31 — Saved manual character locks

- Adds optional `manual_locks` to `InkDocumentFile`: a map of character ids to
  single printable, non-space ASCII glyphs. Files reject empty keys, invalid
  characters, or more than 10,000 entries; older `.ink2text` files without
  `manual_locks` still open with no saved overrides. The map is omitted when
  empty.
- `StudioModel` records successful model-alternative and custom-character
  locks in the saved map and marks the document Edited; releasing a lock
  removes its entry and marks the document Edited only when a saved entry
  changed. New Drawing clears the map, while disconnecting keeps it so locks
  can be reapplied to the next engine.
- Before recognition, saved locks are applied to the connected engine in
  sorted character-id order under the fresh runtime document id, with
  generation and document guards; each engine receives each saved lock once
  and retries safely after failure or cancellation. Reconnecting re-applies
  the saved map to the new engine. Automatic locks remain transient and are
  re-learned from the restored strokes, and release returns the character to
  automatic decoding.
- Clearing the canvas keeps manual-lock entries so undo can restore them;
  New Drawing clears them and opening another file replaces them from the
  file. Recognition, model contract, wire schema, and protocol version are
  unchanged.

### 0.32 — Local recent drawings

- Adds a File > Open Recent submenu to the macOS app listing up to 10 local
  `.ink2text` paths opened or saved on this Mac, newest first and without
  duplicates, with a disabled placeholder when empty and a Clear Menu action.
- Successful Open, Open Recent, Save, and Save As record the chosen path in
  app `UserDefaults` (`Ink2Text.recentDocumentPaths`); opening a recent file
  goes through the same unsaved-changes prompt and moves it to the front.
  Non-file URLs and non-`.ink2text` paths are ignored, stored duplicates or
  invalid entries are filtered and capped on load, and selecting a recent file
  that no longer exists removes its entry after the error alert.
- Recent paths stay in local preferences and never leave the Mac. Recognition,
  model contract, wire schema, and protocol version are unchanged.

### 0.33 — Drag-and-drop local drawings

- Dropping local `.ink2text` files from Finder anywhere on the macOS app's main
  window opens the first drawing through the existing Open path, including
  the unsaved-changes prompt, validation and error alerts, fresh runtime
  document id, saved manual-lock restoration, recent-list update, and
  bring-to-front behavior.
- Shows a dashed drop-target overlay with an explanatory hint while a URL is
  dragged over the window. Adds `InkDocumentFile.isDrawingFileURL(_:)` for
  local file URLs with the `.ink2text` extension (case-insensitive), shared by
  drop handling and the recent-drawing store. Non-drawing or non-file URLs
  are rejected.
- Recognition, model contract, wire schema, and protocol version are
  unchanged; dropped files stay local and never touch the network.

### 0.34 — Window-close unsaved-changes prompt

- Adds a window-close delegate guard to the macOS app so the red close
  button, Close Window (⌘W), and programmatic window close all prompt Save /
  Don't Save / Cancel when the drawing has unsaved changes. The guard forwards
  every other AppKit window-delegate callback to SwiftUI's original delegate.
- Choosing Save writes the drawing before closing and keeps the saved drawing
  available if the window is reopened. Choosing Cancel leaves the window and
  drawing untouched. Choosing Don't Save resets the in-memory drawing to a
  blank untitled document before closing, so reopening the window cannot
  resurrect discarded edits.
- New, Open, and Quit keep the existing Save / Don't Save / Cancel prompt.
  Recognition, model contract, wire schema, and protocol version are
  unchanged; drawings stay local.

### 0.35 — Revert to Saved

- Adds **File > Revert to Saved** to the macOS app, enabled when the current
  drawing has a local `.ink2text` path. Choosing it confirms through the
  existing Save / Don't Save / Cancel prompt when the drawing has unsaved
  changes, then reloads and validates the saved file through the same local
  Open path (fresh runtime document id, restored saved manual locks, recent
  list update, and error alerts).
- Discarding edits reloads the disk version, clearing unsaved markers and
  undo/redo history; cancel leaves the current drawing untouched. Revert is a
  no-op for untitled drawings. Recognition, model contract, wire schema, and
  protocol version are unchanged; drawings stay local.

### 0.36 — Save a Copy

- Adds **File > Save a Copy…** (⌥⇧⌘S) to the macOS app's File menu. The save
  panel defaults to `<document name> copy.ink2text`, normalizes a missing or
  different extension to `.ink2text`, and writes the current validated
  drawing, text edit, recognition options, and manual locks atomically.
- The current document keeps its file path and name, Edited marker,
  recognition state, and undo/redo history, even when it is untitled or has
  unsaved edits. The copy path is recorded in local **Open Recent**; write
  errors show an alert and leave the current drawing untouched.
  Recognition, model contract, wire schema, and protocol version are
  unchanged; drawings stay local.

### 0.37 — Export Text

- Adds **File > Export Text…** to the macOS app's File menu, writing the
  displayed text (live recognition or local free-form edit) as UTF-8 to a
  local `.txt` file. The save panel defaults to `<document name>.txt`,
  normalizes a missing or different extension to `.txt`, and writes
  atomically; write errors show an alert. The item is disabled when there is
  no displayed text.
- Exporting text does not change the drawing, its file association, Edited
  marker, recognition state, undo/redo history, or Open Recent, and never
  uploads anything. Recognition, model contract, wire schema, and protocol
  version are unchanged.

### 0.38 — Character-level text edits

- Adds `CharacterTextEdit` to `Ink2TextStudio`, aligning recognition lines and
  character IDs with assembled spaces and line breaks. In-place replacements of
  recognised non-space printable ASCII characters that preserve structure map
  back to character IDs; `StudioModel.editText(_:)` stores them as explicit
  manual locks, overlays active locks on the displayed text immediately, marks
  the drawing Edited only when lock state changes, and schedules immediate
  recognition so the active engine applies each lock once and records local
  correction prototypes through the existing bridge/native lock APIs.
- Insertions, deletions, line/space changes, non-ASCII input, disconnected
  engines, and edits after an existing rewrite fall back to the existing
  whole-document `text_override` free-form path. Restore clears only the
  free-form override and keeps manual locks. Loading `.ink2text` files still
  reapplies saved locks before recognition and re-learns automatic locks.
- The text panel now shows distinct **Free-form edit** (orange, with Restore)
  and **Character locks** (green, with count) badges and help explaining the
  distinction. Saved files keep `text_override` and `manual_locks` separate.
  Recognition, model contract, wire schema, protocol version, local-only
  behavior, stale-lock rules, undo history, and Python/Swift parity are
  unchanged; docs, UI copy, and version metadata update to Beta 0.38.

### 0.39 — Residual attention InkNet and label-smoothed training

- Adds `ResidualConv`, a stride-preserving 3x3 residual convolution with batch
  norm and an identity skip, to InkNet. It converts the second convolution in
  the first two stages to a residual block and adds a third-stage
  128-channel residual convolution, increasing the model from 694,132 to
  841,972 parameters while keeping the
  fixed `[N, 1, 64, 64]` -> `[N, 95]` contract, normalisation/softmax
  placement, ONNX opset 17, Core ML mlprogram export, and decoder/lock
  behavior unchanged. Checkpoints from Beta 0.28–0.38 and earlier must be
  retrained.
- Adds `--label-smoothing` (default `0.05`; `0` disables) to the trainer's
  95-way cross-entropy loss, validates it in `[0, 1)`, and records it in
  checkpoint metadata. The JSON report now stores the selected epoch's full
  test metrics under `best_test` and computes `best_test_top5` from that same
  epoch instead of taking the maximum across epochs.
- Updates model architecture tests, trainer pipeline/metadata/CLI tests, model
  card, specification, architecture map, READMEs, and version metadata to
  Beta 0.39. The local 8-epoch reference run reaches 86.77% EMNIST top-1,
  73.52% macro F1, and 92.71% synthetic-holdout top-1 (91.47% macro F1),
  compared with 86.68% / 73.05% / 91.79% / 90.13% for Beta 0.28's attention
  model; see `docs/MODEL_CARD.md` for the epoch table, confusions, and
  limitations.

### 0.40 — Raw-supported look-alike and punctuation recovery

- Extends model-supported candidate rescue in Python and Swift from ASCII
  swapcase twins to the decoder's existing confusion groups (`O/0/o`,
  `1/l/I/|`, `2/Z/z`, `5/S/s`, `6/G/b`, `8/B`, `9/g/q`, `7/T`, punctuation
  pairs). The classifier already returns all 95 raw probabilities; top-k
  truncation could drop a real look-alike prediction, preventing context,
  class priors, and line geometry from choosing it. The new
  `preserve_lookalike_alternatives` / `preserveLookalikeAlternatives` helpers
  append every raw-supported partner of a top-k candidate with its actual raw
  confidence after correction reranking.
- Existing top-k entries keep their order and probabilities, and absent
  partners are never fabricated. `preserve_case_alternatives` /
  `preserveCaseAlternatives` keep their case-only contract. Auto-lock,
  stale-lock, manual override, confidence reporting, and context-off behavior
  are unchanged, as are the 64x64-to-95 model contract and wire schema.
- Switches Python and Swift crop/document line caps to round so tiny
  horizontal dots survive max-fit as compact marks rather than tall bars.
- Groups two nearby matching short upright strokes into one double-quote
  cluster across segmentation gaps and refines tiny-lower-mark separation so
  periods/commas do not merge into adjacent taller letters while offset `i`/`j`
  dots still join their stems.
- Adds `punctuation_hints` / Swift `InkGeometryPrior` punctuation cues for
  quote pairs, upper ticks, and tiny dot-like or comma-like baseline marks,
  plus `rescue_candidates` / `rescueCandidates` to append only raw-supported
  `.`, `,`, `'`, or `"` predictions with real confidences. Existing candidate
  order, confidences, locks, stale rules, and context-off behavior are
  unchanged; characters outside printable ASCII remain unsupported.
- Adds Python and Swift segmentation, renderer, decoder, geometry, and engine
  regression tests for quote grouping, tiny-mark separation, round caps,
  punctuation priors/rescue, and no fabricated candidates; updates docs and
  version metadata to Beta 0.40.

### 0.41 — Scaled, balanced training data and macro-F1 selection

- Expands the default synthetic training mix from 12,000 to 120,000 glyphs
  across expanded local print, serif, monospace, and handwriting-style font
  candidates, with wider size/stroke variation and anisotropic aspect scaling
  alongside rotation, translation, scale, and shear. Adds deterministic
  optional EMNIST class balancing (`--balance-power`, default `0.75`;
  per-sample weight `class_count ** -power`, `0` natural, `1` uniform) while
  keeping natural synthetic weights, and adds `--select-metric`
  (`top1`/`macro_f1`, default `macro_f1`) for checkpoint selection with
  metadata and per-epoch macro-F1/recall reporting.
- Updates tests, model card, specification, architecture map, READMEs, release
  provenance notes, and version metadata to Beta 0.41. A local 8-epoch MPS
  reference run (batch 256, 120,000 synthetic glyphs, balance power `0.75`,
  macro-F1 selection) selects epoch 4: EMNIST ByClass top-1 85.39%, top-5
  99.77%, macro precision 76.17%, macro recall 77.02%, macro F1 75.93%,
  weighted F1 85.34%; synthetic holdout (5,000 glyphs) top-1 92.50%, top-5
  100%, macro F1 91.68%. Compared with Beta 0.39, EMNIST top-1 trades -1.38
  points for +2.41 macro F1 and +3.05 macro recall (especially lowercase
  recall), synthetic top-1 trades -0.21 points for +0.21 macro F1, and local
  heldout-font evaluations improve +5.10 points on the expanded font set and
  +3.86 points on unseen print fonts. Model architecture, 64x64-to-95
  contract, wire schema, locks, and local-only behavior are unchanged;
  checkpoints still require the Beta 0.39 residual attention architecture.

## 11. Risks

- Case-sensitive handwriting is inherently ambiguous; context only reduces it.
- Public symbol data is scarce, so synthetic-to-real accuracy is the main risk.
- Locking can conflict with later context revisions; the contract flags stale
  characters rather than rewriting them.
- App Store rules block external donation links on iPad.
- EMNIST is CC BY-SA 4.0 and local fonts have varying licences; model-asset
  licensing/provenance review must be completed before publishing weights.
- No Developer ID certificate, App Store Connect API key, or approved model
  archive is committed; the release workflow cannot be live-tested until a
  maintainer provisions them.
- Large-canvas recognition needs debouncing and batch inference.
- Real-handwriting validation currently depends on local fixtures: no
  redistributable real-handwriting corpus is bundled, so evaluation results
  vary with the user's own samples.
