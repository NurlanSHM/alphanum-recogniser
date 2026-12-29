# Ink2Text

[![CI](https://github.com/NurlanSHM/alphanum-recogniser/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NurlanSHM/alphanum-recogniser/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Ink2Text - Beta 0.41.** Free, open-source, local-only handwriting-to-text.

Draw on a large canvas with a black brush; Ink2Text turns the strokes into
positioned characters and copyable text. The drawing, strokes, and recognised
text stay on the machine. There are no accounts, no uploads, and no telemetry.

Ink2Text replaces the earlier Tkinter CharNet Studio demo. Beta 0.41 scales
and balances training data on the same residual attention InkNet and
64×64-to-95 contract: 120,000 synthetic glyphs across expanded print, serif,
monospace, and handwriting-style font families, anisotropic aspect and stroke
augmentation, optional EMNIST class-balanced sampling (`--balance-power`,
default 0.75), and selectable top-1 or macro-F1 checkpoint selection
(`--select-metric`, default `macro_f1`). The local 8-epoch reference run
reaches 85.39% EMNIST top-1, 75.93% macro F1 (up 2.41 points from Beta 0.39),
92.50% synthetic-holdout top-1 (91.68% macro F1), and improves heldout-font
macro accuracy; earlier checkpoints must be retrained with the current
architecture. Beta 0.40 extends
raw-supported candidate rescue beyond ASCII case twins to the decoder's
look-alike groups (`O/0`, `1/l/I/|`, `Z/2`, `S/5`, `G/6/b`, `B/8`, `q/9`,
`T/7`, and punctuation pairs), so context, class priors, and geometry can
choose real raw-predicted partners that top-k truncation used to drop without
changing confidences, locks, or the model contract. It also fixes punctuation
recovery in both engines: crop renderers use round line caps, two nearby short
upright strokes group into a double-quote cluster, tiny baseline marks stay
separate from adjacent letters, and geometric punctuation cues softly favour
periods, commas, apostrophes, and quote pairs while rescuing only punctuation
the raw 95-class model already predicts. It builds on Beta 0.39's
residual convolution InkNet and label-smoothed training, which kept the
64×64-to-95 Core ML and ONNX contract unchanged; earlier checkpoints must be
retrained. It builds on Beta 0.38's character-level text edits: replacing
recognised characters in place locks their character IDs and teaches local
correction memory, while
insertions, deletions, or line/space changes remain a distinct free-form text
override with Restore. It also builds on Beta 0.37's **File > Export Text…**
to save the displayed text (live recognition or a local edit) to a local
`.txt` file, Beta 0.36's
**File > Save a Copy…**, Beta 0.35's **File > Revert to Saved**, Beta 0.34's
Save / Don't Save / Cancel prompt when closing the drawing window, Beta 0.33's
drag-and-drop `.ink2text` opening, Beta 0.32's local File > Open Recent
submenu, which remembers the last 10 `.ink2text` paths opened or saved on this
Mac and offers Clear Menu, and Beta 0.31's saved explicit manual character
locks, which are stored in `.ink2text` drawings, reapplied after reopening or
reconnecting, and removed from the saved map when released.

The project builds on the UI-independent Python recognition core, local JSON
bridge, full-ASCII InkNet training pipeline, native macOS SwiftUI/AppKit shell
with a native Core ML recognition engine (automatic or selectable, with Python
bridge fallback), incremental crop-prediction caching, stale-result protection,
optional Core ML export, and an accessibility pass; it keeps the local `.app`
packaging with a bundled Core ML model, app icon, and signing/notarization
hooks, adds an offline evaluation harness for local real-handwriting fixtures
with per-class metrics, Python/native parity, and regression baselines, adds a
tag/manual signed-release workflow with App Store Connect API-key
notarization and checksum-pinned model artifact download, adds local debug
app targets (`make app-dev`, `make app-dev-install`, `make app-xcode`), and
fixes native glyph orientation and close-letter segmentation. Beta 0.27 adds
a 222,036-word bundled context vocabulary with prefix guidance and
sentence-aware casing and standalone-`I` priors to reduce letter and case
mix-ups while keeping confident model choices primary. Beta 0.28 adds
lightweight three-stage channel and spatial (CBAM-style) attention to InkNet
to help the model focus on handwritten stroke features, plus a soft
line-relative glyph-height prior that helps casing on mixed-case lines
without changing raw confidences or locks; the architecture change requires
retraining earlier checkpoints. Beta 0.28.1 fixes mixed-case recognition by
preserving model-supported case alternatives for context and geometry, gates
automatic locks to settled characters so the active word can still be revised,
and shows the exact 64×64 model input plus all candidates in the Model view.
The iPad app is the eventual product target; Windows follows later.

## Features

- **Whole-canvas recognition.** The recogniser receives the complete vector
  stroke document and returns lines, characters, bounding boxes, candidates,
  and confidence. Internally it segments strokes into lines and character
  clusters and classifies normalised 64x64 crops.
- **Residual attention InkNet.** Three residual convolution blocks and
  lightweight CBAM-style attention blocks (channel squeeze-and-excitation with
  a spatial stroke gate) run across 32/64/128-channel stages before the fixed
  4x4 pool and 2048 -> 256 -> 95 head (841,972 parameters). The 64x64-to-95
  contract stays unchanged for ONNX, Core ML, and the local app.
- **Line-aware casing and look-alike rescue.** In Python and Swift, when
  context is enabled, lines that mix short x-height clusters with full-height
  clusters softly prefer lowercase forms on short glyphs and penalise
  x-height lowercase on full-height glyphs. Clearly short glyphs (≤60% of the
  tallest cluster) get the stronger gate while moderate short glyphs stay
  mild. It is a beam-scoring prior only: raw candidate probabilities, the 95%
  auto-lock rule, and manual overrides are unchanged. Model-supported ASCII
  swapcase twins and look-alike partners (`O/0`, `1/l/I/|`, `Z/2`, `S/5`,
  `G/6/b`, `B/8`, `q/9`, `T/7`, and punctuation pairs) of top-k candidates are
  appended with their real raw confidence after correction reranking so
  context and geometry can choose forms that top-k truncation used to drop;
  absent partners are never fabricated.
- **Punctuation rendering, segmentation, and rescue.** Python and Swift crop
  and document renderers use round line caps so short horizontal strokes stay
  dots instead of tall bars. Segmentation pairs matching short upright quote
  strokes into one double-quote cluster and keeps tiny baseline marks from
  merging into adjacent taller glyphs while still allowing dots above `i`/`j`
  stems. Line geometry identifies quote pairs, upper ticks, and tiny baseline
  marks to softly favour `.`, `,`, `'`, and `"` and rescue only raw-supported
  punctuation predictions with their real confidences; top-k order,
  probabilities, auto-lock thresholds, and stale semantics are unchanged.
- **Incremental recognition.** `Engine` caches predictions by rendered crop
  pixels and batches only changed 64x64 crops, so earlier characters are not
  re-classified while later ones are being drawn. The Swift shell also drops
  in-flight results from superseded recognition passes in the same document.
- **Native Core ML engine.** On macOS, `Ink2TextNative` implements
  `InkRecognitionEngine` in Swift — segmentation, 64x64 rendering, decoding,
  locks, and correction memory — and loads an exported InkNet `.mlpackage`
  through Core ML. Automatic mode prefers native Core ML when a model is found
  and falls back to the Python bridge; Settings lets you choose the backend and
  shows the active engine, model path, and fallback status. Both engines share
  `corrections.json`.
- **Local evaluation harness.** `python -m ink2text.evaluation` scores local
  JSONL fixtures of whole-canvas drawings through the Python engine and/or
  the native Core ML helper. Reports cover whole-string exact match and CER,
  per-class precision/recall/F1 for all 95 printable ASCII classes, confusion
  pairs, spacing and line-break precision/recall/F1, engine parity, and
  baseline regression gates. The macOS **File > Export Evaluation Fixture…**
  command writes the current drawing and displayed text as one local JSONL
  record with `app-export` metadata, validating expected text before saving;
  fixtures and reports stay local and no samples are uploaded or committed.
- **Self-contained macOS app bundle.** `make app-package` assembles
  `Ink2Text.app` (and a zip) with `Info.plist`, version metadata, icon, bundled
  context words, and a locally exported Core ML model compiled to `.mlmodelc`.
  `--self-check` verifies model discovery, contract validation, bundled words,
  and inference without Python or the repository checkout. Bundles are ad-hoc
  signed locally, with Developer ID signing and notarization hooks available.
- **Local debug app.** `make app-dev` builds `dist/dev/Ink2Text.app` and opens
  it, `make app-dev-install` installs `~/Applications/Ink2Text Dev.app` with
  bundle ID `com.ink2text.Ink2Text.Dev` and the local Core ML model, and
  `make app-xcode` opens `Package.swift` for breakpoints and the view debugger.
- **Signed release workflow.** `.github/workflows/release.yml` runs on pushed
  `v*` tags or by manual dispatch: validates tag/version parity, downloads a
  SHA-256-pinned Core ML model archive (HTTPS/file or loopback HTTP URLs only;
  optional bearer token) with `Packaging/fetch-model.sh`, imports a temporary
  Developer ID keychain,
  notarizes with App Store Connect API-key auth (Individual or Team key),
  staples, verifies the unpacked zip, publishes the zip plus `.sha256`, and
  always deletes signing material. Model provenance, including EMNIST
  CC BY-SA 4.0 and local font licensing, is documented in
  [`docs/RELEASE.md`](docs/RELEASE.md); no credentials, weights, or datasets
  live in git, and no signed public release exists yet.
- **95 printable ASCII target.** The charset covers `0x20`-`0x7E`, case
  sensitive. Space is inferred from stroke geometry rather than predicted by
  the classifier; separate lines become newlines. Characters outside this
  contract (for example `≤`, `≥`, or `±`) are not recognised.
- **Settled-confidence locking.** A character is locked automatically only
  once it is settled—in an earlier line, or before the active final word of
  the last line—and is decoded with at least 95% confidence and stable across
  frames. The active final word stays open so geometry and context can revise
  its case as more glyphs arrive; manual locks apply immediately. Locked
  characters are reported as stale instead of silently rewritten when later
  evidence differs.
- **Manual character corrections.** Select a character chip, then click one of
  the model's candidates or enter any printable ASCII glyph to lock that
  character as an override. Release the lock to return to automatic decoding;
  manual overrides are never marked stale.
- **Editable recognised text.** The text panel is directly editable. Replacing
  recognised characters in place (preserving spaces and line breaks) maps the
  edit back to character IDs as explicit manual locks and teaches local
  correction memory; insertions, deletions, or line/space changes become a
  clearly marked orange **Free-form edit** with Restore. Saved drawings keep
  free-form overrides and character locks as distinct fields.
- **Local personalisation.** Manual overrides, including in-place character
  edits, teach a compact on-device correction memory (`corrections.json` in the
  app data directory). Similar crops get a soft candidate boost in later
  drawings; nothing is uploaded and Settings shows the learned sample count
  with a clear action.
- **Context disambiguation.** A candidate lattice combines a bundled
  222,036-word context list and derived character trigram scores with scaled
  prefix guidance, sentence-aware casing penalties that favor lowercase
  against the model's uppercase bias, a standalone-`I` bonus, and
  letter/digit priors for look-alikes such as `O/0`, `l/1/I`, `S/5`, `Z/2`,
  and `B/8`. Raw-supported look-alike partners of top-k candidates are added
  to the lattice with their actual model confidence, and context stays soft,
  so titlecase, all-caps, codes, and confident model choices still win.
- **Segmentation controls.** Settings exposes space, character-gap, and
  line-gap thresholds with a reset; changing an option triggers a fresh
  recognition pass.
- **Pannable canvas and local drawing files.** The macOS shell draws with an
  adjustable black brush on a zoomable, pannable canvas with undo/redo, new
  drawing, copy text, and save canvas as PNG. File > Open/Save/Save As writes
  versioned `.ink2text` files containing the canvas document, free-form text
  edits, recognition options, and explicit manual character locks. Opening validates
  the file, assigns a fresh runtime document id, restores the drawing and
  saved manual locks (reapplying them before recognition and after reconnect),
  and lets automatic locks re-learn so old automatic locks do not leak between
  drawings. Lock and release changes mark the drawing Edited; unsaved changes
  prompt before New, Open, Quit, closing the window, or reverting. File > Open Recent lists up to 10 recently
  opened or saved local `.ink2text` paths from this Mac's app preferences;
  opening a missing file removes its stale entry, and Clear Menu forgets the
  list. Dropping a local `.ink2text` file from Finder anywhere on the drawing
  window opens it through the same prompt and recent list, with a drop-target
  hint while dragging; other dropped URLs are ignored. File > Revert to Saved
  reloads the current local drawing from disk through the same prompt, clearing
  unsaved changes and history. File > Save a Copy… writes the current drawing
  to a separate local `.ink2text` file without changing the current document's
  path, Edited marker, or undo history, and records the copy in Open Recent.
  File > Export Text… writes the displayed text (live recognition or local
  edit) to a local `.txt` file, normalizing the extension and showing an alert
  if the file cannot be written; the menu item is disabled when there is no
  text. The exported
  `com.ink2text.document` type registers `.ink2text` with macOS.
- **Model view.** A card shows the exact centred 64×64 white-on-black glyph
  raster the active engine sends to the classifier (re-rendered with current
  segmentation/render options), all of the selected character's candidates
  with clickable lock actions—including model-supported case and look-alike
  alternatives beyond top-k—confidence bars, lock/stale state, and whether
  the signal is
  confident, unsure, or empty.
- **Local bridge.** The Swift shell falls back to the Python core over loopback
  HTTP with a one-time bearer token (or stdio for other local clients) when the
  native Core ML engine is unavailable or explicitly not selected.
- **Training pipeline.** `python -m ink2text.inknet.train` mixes EMNIST ByClass
  (62 handwritten classes) with 120,000 locally rendered synthetic glyphs for
  all 94 non-space printable ASCII classes (`inknet/synthetic.py`) across an
  expanded set of print, serif, monospace, and handwriting-style fonts with
  anisotropic/stroke augmentation and optional EMNIST class-balanced sampling
  (`--balance-power`). Labels map into the fixed 95-character output space,
  the best checkpoint is saved atomically, and a metrics report is written.
  Use `--synthetic-only` for a fast offline run and `--font PATH` to add local
  font files; `--select-metric` chooses top-1 or macro F1 checkpoint selection.
- **Rich evaluation metrics.** Reports include top-1/top-5, macro and weighted
  precision/recall/F1, per-class precision/recall/F1/support, unseen classes,
  the most frequent confusion pairs, per-epoch macro F1/recall, and a separate
  synthetic holdout score.
- **Optional Core ML export.** `python -m ink2text.inknet.model --coreml`
  converts a checkpoint to a fixed-batch Core ML `mlprogram` `.mlpackage` with
  the same raw `[0, 1]` input, normalisation, softmax, and 95-class output as
  the ONNX model, using the optional `requirements-coreml.txt` dependency. The
  macOS app's native engine consumes that package directly.
- **Accessible controls.** Icon-only toolbar actions, the drawing canvas,
  character chips, the exact model-input view, candidate locks, and sliders
  expose VoiceOver labels, values, and help.

## Quick start

### Requirements

- Python **3.12+** with the packages in [`requirements.txt`](requirements.txt)
- Xcode (for the macOS SwiftUI shell; `make` picks it up automatically)

```bash
git clone https://github.com/NurlanSHM/alphanum-recogniser.git
cd alphanum-recogniser

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Train the baseline

```bash
# Downloads EMNIST ByClass to data/EMNIST/raw on first use, adds 120,000
# synthetic full-ASCII glyphs by default, balances EMNIST classes, then
# trains 8 epochs.
python -m ink2text.inknet.train --output inknet_byclass.pth

# Fast offline smoke run over all 94 non-space classes (no download).
python -m ink2text.inknet.train --synthetic-only --synthetic 1880 --epochs 2

# EMNIST-only run (no synthetic glyphs).
python -m ink2text.inknet.train --synthetic 0 --output inknet_byclass.pth

# Recognise a JSON document from the command line.
python -m ink2text.bridge --recognize request.json

# Serve the model to the macOS app or any local HTTP client.
python -m ink2text.bridge --serve --checkpoint inknet_byclass.pth

# Export the checkpoint to ONNX (opset 17) or Core ML.
python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --onnx inknet_byclass.onnx
python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --coreml inknet_byclass.mlpackage
```

Core ML export is optional and uses `coremltools`, which ships macOS wheels for
Python 3.12; install `requirements-coreml.txt` in that environment, or run
`make export-coreml PYTHON=/path/to/python3.12-venv/bin/python`. The exported
`mlprogram` takes one `[1, 1, 64, 64]` crop named `image_0_1` and returns
`probabilities` with shape `[1, 95]`. ONNX keeps its dynamic batch dimension;
Core ML callers score one crop per `prediction` call.

Training uses MPS automatically on Apple silicon and falls back to CUDA or CPU.
InkNet's current residual attention architecture has 841,972
parameters and a 4x4 pooled head; checkpoints trained before Beta 0.39
(including the Beta 0.28–0.38 694,132-parameter attention model, the earlier
688,447-parameter attention-free model, and the 8x8 head) must be retrained.
No model weights or datasets are committed. See
[`MODEL_CARD.md`](docs/MODEL_CARD.md) for the fresh mixed baseline metrics,
training setup, and current limitations.

### Evaluate on local handwriting fixtures

Fixtures are JSON Lines files of protocol-1 stroke documents with an
`expected` text string. Keep personal samples and reports out of git (for
example outside the repo or in the ignored `data/` directory).

```bash
# Score a checkpoint with the Python engine.
python -m ink2text.evaluation my-fixtures.jsonl \
  --checkpoint inknet_byclass.pth --report eval.report.json

# Build the native helper once, then check native Core ML and parity.
(cd apps/Ink2Text && swift build --product ink2text-native-eval)
python -m ink2text.evaluation my-fixtures.jsonl \
  --checkpoint inknet_byclass.pth \
  --native-eval auto --model inknet_byclass.mlpackage \
  --report eval.report.json

# Compare a later run against the saved baseline (exit 1 on regression).
python -m ink2text.evaluation my-fixtures.jsonl \
  --checkpoint inknet_byclass.pth --report new.report.json \
  --baseline eval.report.json
```

`make eval FIXTURES=my-fixtures.jsonl` wraps the Python run. See
[`docs/EVALUATION.md`](docs/EVALUATION.md) for the fixture schema, metrics,
report fields, parity rules, and exit codes.

### Run or package the macOS app

```bash
cd apps/Ink2Text
make run            # development run
make dev            # debug build in dist/dev + open it
make dev-install    # install and open ~/Applications/Ink2Text Dev.app
make xcode          # open Package.swift in Xcode
make bundle         # build dist/Ink2Text.app with a bundled Core ML model
make package        # dist/Ink2Text.app + dist/Ink2Text-0.41.0.zip
```

For a double-clickable debug app without opening a terminal, run
`make app-dev-install` from the repository root, or use the **Ink2Text Dev**
app in `~/Applications` after it is installed. The debug app uses a separate
bundle identifier from release builds and bundles the local model.

Packaging requires a locally exported Core ML model. By default it uses
`inknet_byclass.mlpackage` from the repository root (or `--model` /
`INK2TEXT_COREML`) and compiles it into
`Contents/Resources/inknet_byclass.mlmodelc`; no weights are committed to git.
The bundled app uses native Core ML recognition and does not need Python or
the repository checkout. If you run the development shell without a bundled
model, it launches the Python bridge itself and loads `inknet_byclass.pth` from
the repository root when present. Environment variables and signing hooks are
documented in [`apps/Ink2Text/README.md`](apps/Ink2Text/README.md).

Verify a built bundle headlessly from any directory:

```bash
cd /tmp
/Applications/Ink2Text.app/Contents/MacOS/Ink2Text --self-check
```

The app is ad-hoc signed (`CODESIGN_IDENTITY=-`) by default. Set a Developer ID
identity and a `notarytool` keychain profile to sign, notarize, staple, and
re-zip:

```bash
CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" \
NOTARY_PROFILE=ink2text make -C apps/Ink2Text package
```

App Store Connect API-key auth is also supported locally and in CI via
`NOTARY_KEY`, `NOTARY_KEY_ID`, and optional `NOTARY_ISSUER`. Release secrets,
model artifact preparation/checksums, verification, and model licensing/
provenance are documented in [`docs/RELEASE.md`](docs/RELEASE.md).

## How it works

```text
vector strokes
      |
      v
segment.py        lines -> character clusters -> inferred spaces
      |
      v
render.py         64x64 grayscale crops, ink-cropped and centred by mass
      |
      v
InkNet            CNN classifier -> 95-class softmax probabilities
      |
      v
decode.py         candidate lattice, case-pair rescue, context, locks
      |
      v
engine.py        lines, characters, bounding boxes, candidates, text, crop cache
      |
      v
bridge.py         JSON over stdio or 127.0.0.1 HTTP with a bearer token
```

The `ink2text/inknet/` modules `model.py` and `train.py` are the only ones
that import torch; `preprocess.py` and `synthetic.py` use NumPy and Pillow
only. The `coremltools` import is lazy and optional inside `model.py`. The
recognition pipeline, decoding, engine, and bridge can run without a GUI or
torch (unless a checkpoint is loaded). The public contract is intentionally
whole-canvas, so a different internal detector or classifier can replace the
current pipeline without changing clients.

Checkpoints are loaded with `torch.load(..., weights_only=True)` by default and
must contain only tensors and primitive metadata; legacy pickle files require
an `allow_legacy=True` opt-in. InkNet uses a 4x4 pooled classifier head with
residual convolution blocks, three-stage attention, and 841,972 parameters
since Beta 0.39; checkpoints trained before Beta 0.39 (including the
694,132-parameter Beta 0.28–0.38 model and the earlier 8x8 head) must be
retrained.

For a file-by-file map of the Python package, Swift shell, tests, and "where to
change what", see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The full wire
schema and product decisions are in [`docs/SPEC.md`](docs/SPEC.md).

The output layer has slots for all 95 printable ASCII characters. Training
mixes EMNIST ByClass (62 handwritten digit and letter classes) with locally
rendered synthetic glyphs for every non-space printable character, so
punctuation and symbols receive supervision without a second dataset. Space
and line breaks still come from geometry, never from the classifier. The
EMNIST-only reference checkpoint remains weaker on punctuation and symbols;
synthetic-to-real handwritten accuracy is the main open evaluation risk.

## Development

```bash
# Python core and training tests (no display, dataset, or weights required)
python -m unittest discover -s tests -v

# Lint
ruff check .

# macOS shell tests, including opt-in live bridge integration
make -C apps/Ink2Text test
make -C apps/Ink2Text test-all
make -C apps/Ink2Text smoke

# Build a local app bundle (requires a locally exported Core ML model)
make app-bundle
make app-package
```

Core ML conversion tests are skipped automatically when the optional
`coremltools` package is not installed in the test interpreter. CI runs the
Python lint and tests and the Swift tests on macOS. Contributions follow
[`CONTRIBUTING.md`](CONTRIBUTING.md); medium and major code changes go through a
pull request.

## Project structure

```text
.
├── ink2text/                   # Python package (see ink2text/README.md)
│   ├── recognition/            # Stroke -> text pipeline (no torch at import)
│   │   ├── charset.py          # 95 printable ASCII classes and look-alikes
│   │   ├── strokes.py          # Vector strokes and JSON validation
│   │   ├── segment.py          # Lines, characters, and inferred spaces
│   │   ├── render.py           # 64x64 crops and PNG export
│   │   ├── decode.py           # Candidate lattice, context, auto/manual locks
│   │   ├── geometry.py         # Line-relative glyph-height case prior
│   │   ├── personalize.py      # Local correction memory and crop reranking
│   │   ├── engine.py           # Whole-canvas contract and crop prediction cache
│   │   └── data/words.txt      # Bundled lowercase context list (222,036 words)
│   ├── inknet/                 # Model and training (only model.py/train.py import torch)
│   │   ├── model.py            # InkNet definition, checkpoints, ONNX/Core ML export
│   │   ├── preprocess.py       # Shared crop framing, normalisation, augmentation
│   │   ├── synthetic.py        # Offline 94-class printable-ASCII glyph dataset
│   │   └── train.py            # EMNIST + synthetic training, metrics, CLI
│   ├── bridge.py               # HTTP and stdio JSON bridge
│   ├── evaluation.py           # Offline fixture evaluation, parity, baselines
│   ├── paths.py                # Platform data and token directories
│   ├── support.py              # Donation link foundation (unconfigured)
│   ├── version.py              # Version and protocol constants
│   └── README.md               # Package entry points and folder guide
├── apps/Ink2Text/              # Native macOS SwiftUI/AppKit shell
│   ├── Sources/Ink2TextCore/   # Foundation-only JSON contract and bridge
│   │   ├── Models/             # Document, options, recognition, version
│   │   └── Bridge/             # Loopback client and bridge process
│   ├── Sources/Ink2TextNative/ # Swift Core ML recognition engine + pipeline port
│   ├── Sources/Ink2TextNativeEval/ # Headless native fixture evaluation helper
│   ├── Sources/Ink2TextStudio/ # Observable drawing, text-edit mapping, and recognition state
│   ├── Sources/Ink2Text/       # App, Canvas, and Views subfolders
│   ├── Packaging/              # Info.plist, package-app.sh, install-dev-app.sh, fetch-model.sh, icon
│   └── Tests/                  # Contract, native engine, and state tests
├── docs/
│   ├── ARCHITECTURE.md         # Flow and file-by-file ownership map
│   ├── EVALUATION.md           # Local fixture format, metrics, parity, baselines
│   ├── MODEL_CARD.md           # InkNet data, training, metrics, limitations
│   ├── RELEASE.md              # Release secrets, model pipeline, licensing
│   └── SPEC.md                 # Beta 0.41 product and wire specification
├── requirements-coreml.txt     # Optional Core ML export dependency
├── tests/                      # Python tests split by module
├── .github/workflows/ci.yml    # Python + Swift CI
├── .github/workflows/release.yml # Tag/manual signed, notarized release
├── CONTRIBUTING.md
├── LICENSE                     # MIT
└── README.md
```

## Accessibility

The macOS shell labels every icon-only toolbar action, exposes the drawing
canvas with its stroke count and control help, announces each character chip's
glyph, confidence, lock, and stale state, marks the chosen lock candidate as
selected, describes the 64x64 model-input crop, and gives sliders accessible
names and spoken values. Decorative icons and status dots are hidden from
VoiceOver. See [`apps/Ink2Text/README.md`](apps/Ink2Text/README.md) for the
VoiceOver checklist and screenshot guidance.

## Privacy

Ink2Text is local-only by design. Drawings and recognised text are never
uploaded. The bridge binds only to `127.0.0.1`, requires a bearer token, and
rejects non-loopback hosts. Learned correction prototypes are compact
downsampled features stored locally in `corrections.json`; they can be cleared
from Settings. There are no accounts, analytics, telemetry, or network requests
during recognition. Network access is limited to the explicit EMNIST dataset
download during training, the optional release workflow's model artifact
download and Apple notarization during packaging, and opening an explicitly
configured Support link; the app and evaluation harness never upload drawings,
fixtures, or reports.

The optional evaluation harness is also local-only: it reads local JSONL
fixture files, writes reports on disk, and makes no uploads. Personal
handwriting fixtures and reports are never committed to git.

## Support

Ink2Text is free and open source, and every feature is available without
payment. When a donation page is ready, optional one-time or monthly support
will be linked here and shown as a quiet button beside Settings in the macOS
app (configured with `INK2TEXT_SUPPORT_URL`). It will never prompt or nag.
No payment account is configured yet.

## License

MIT for the source code. See [`LICENSE`](LICENSE) for the full terms. Model
weights, datasets, and font-derived assets may carry their own terms; see
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and
[`docs/RELEASE.md`](docs/RELEASE.md) for provenance and licensing records.

## Acknowledgements

- [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) for
  the handwritten-character dataset.
- [PyTorch](https://pytorch.org/) for the training stack.
