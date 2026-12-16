# Ink2Text

[![CI](https://github.com/NurlanSHM/alphanum-recogniser/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NurlanSHM/alphanum-recogniser/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Ink2Text - Beta 0.14.** The project is moving from the CharNet Studio name to
Ink2Text. This release adds the new UI-independent recognition core and JSON
bridge. The current Tkinter window remains the reference UI until the new
Ink2Text canvas lands.

**A desktop studio for drawing, inspecting, and training a 47-class handwritten
character recogniser.**

The current reference build is a single-window Tkinter application built around
**CharNet32**, a compact convolutional network trained on EMNIST Balanced.
It combines drawing, live inference, network visualisation, correction
prototypes, training, and ONNX export in one place.

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Training](#training)
- [Development](#development)
- [Project structure](#project-structure)
- [Model and limitations](#model-and-limitations)
- [Contributing](#contributing)
- [Support](#support)
- [License](#license)

## Features

- **Draw and predict** with a live preview, adjustable brush, undo/redo, and
  keyboard shortcuts (`Enter` to predict, `Esc` to clear).
- **See what the model sees** through the 32x32 preprocessed-input preview.
- **Inspect the classifier** with a sampled 1024 -> 128 -> 47 network view,
  activations, hover tooltips, connection tracing, zoom, pan, and SVG export.
- **Teach corrections** with feature prototypes stored separately from the
  model weights in `charnet32_corrections.pt`.
- **Train without freezing the UI** with configurable epochs, batch size, and
  learning rate, plus batch progress, a live accuracy chart, and a log.
- **Stop safely** at any batch. Completed epochs are written to
  `charnet32_stopped.pth`; existing weights are left untouched.
- **Load and export checkpoints** from the app, including ONNX export for
  Netron or deployment.

## Quick start

### Requirements

- Python **3.12+**
- A Python build with **Tkinter** support
- PyTorch, torchvision, Pillow, NumPy, and ONNX (installed below)

> **macOS:** use a Python distribution that includes Tk, such as the
> [python.org installer](https://www.python.org/downloads/macos/). Some
> Homebrew Python builds ship without `_tkinter`; those cannot open the GUI.

### Install and run

```bash
git clone https://github.com/NurlanSHM/alphanum-recogniser.git
cd alphanum-recogniser

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python charnet_studio.py
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

If `charnet32.pth` is present it is loaded automatically. Pretrained weights,
datasets, and ONNX files are intentionally not committed. If no checkpoint is
available, open the **Train** panel and press **Start training**; EMNIST is
downloaded on first use.

To launch from Finder, Spotlight, or the Dock, build the lightweight macOS
bundle:

```bash
./macos/build_app.sh
open "macos/build/CharNet Studio.app"
```

See [`macos/README.md`](macos/README.md) for interpreter selection, logging,
verification, and Gatekeeper notes.

## Usage

### Desktop app

Run `python charnet_studio.py` and use the three-panel workspace:

- **Draw** on the left; predictions update as you draw.
- **Inspect** the preprocessed input, confidence bars, and live network view.
- **Train**, load weights, reset corrections, or export ONNX from the right.

### Command line

```bash
# Train with the default settings.
python charnet_studio.py --train --epochs 15

# Train with a custom batch size and learning rate.
python charnet_studio.py --train --epochs 30 --batch-size 64 --lr 0.0005

# Train to a custom checkpoint and export it.
python charnet_studio.py --train --output models/charnet32.pth \
  --export-onnx models/charnet32.onnx

# Export the default checkpoint.
python charnet_studio.py --export-onnx
```

| Flag | Description |
| --- | --- |
| `--train` | Train from the terminal instead of opening the GUI. |
| `--epochs` | Number of training epochs (default: 15). |
| `--batch-size` | Mini-batch size (default: 128). |
| `--lr` | Learning rate (default: 0.001). |
| `--output` | Training checkpoint path (default: `charnet32.pth`). |
| `--weights` | Checkpoint used for export. |
| `--export-onnx [PATH]` | Export weights to ONNX and exit. |
| `--seed` | Optional random seed. |

When `--train` and `--export-onnx` are combined, the export uses the new
`--output` checkpoint unless `--weights` is given explicitly.

Exported ONNX models take a float32 tensor named `image_0_1` of shape
`[N, 1, 32, 32]` with values in `[0, 1]`; normalisation and softmax are
included in the graph. The output is named `probabilities` and has shape
`[N, 47]`.

Pressing `Ctrl+C` during terminal training stops after the current batch.
Completed epochs are saved to `<output>_stopped.pth`; the existing
`--output` checkpoint is left untouched. During training, the best epoch is
also written to `<output>_best.pth`, a resumable checkpoint (weights,
optimizer and epoch) to `<output>_resume.pth`, and replacing `--output`
first copies the previous file to `<output>_backup.pth`.

### Ink2Text core and bridge (beta 0.14)

The `ink2text` package is the UI-independent recognition core. It takes vector
strokes, segments lines and characters, renders 64x64 crops, decodes a
candidate lattice with context, and locks stable characters at or above 95%
confidence. The same core is exposed as a local JSON bridge:

```bash
# Recognise one document and print the JSON result.
python -m ink2text.bridge --recognize request.json

# Run a loopback HTTP bridge for a native front end.
python -m ink2text.bridge --serve

# Or one JSON object per line on stdin/stdout.
python -m ink2text.bridge --stdio
```

The bridge binds to `127.0.0.1`, prints the chosen port and bearer token as one
JSON line, and refuses a non-loopback host. See
[`docs/SPEC.md`](docs/SPEC.md) for the request and response schema.

The 95-class InkNet checkpoint is not shipped yet, so `--serve` without
`--checkpoint` returns a clear "model not loaded" warning rather than failing.
Segmentation, decoding, locking, and the contract are covered by tests without
trained weights.

Train an InkNet baseline on EMNIST ByClass (62 classes mapped into the
95-character output space):

```bash
# Downloads EMNIST ByClass to data/EMNIST/raw on first use.
python -m ink2text.train --epochs 4 --batch-size 256 --output inknet_byclass.pth

# Serve the trained checkpoint to the Swift app or any HTTP client.
python -m ink2text.bridge --serve --checkpoint inknet_byclass.pth
```

Training writes the best checkpoint atomically and a metrics report next to
it. On Apple silicon it uses MPS automatically. Space, punctuation, and symbols
have output slots but no training labels yet; the 0.15 milestone adds symbol
data and context tuning.

### macOS SwiftUI shell (in development)

[`apps/Ink2Text`](apps/Ink2Text) is the beginning of the native macOS app:
SwiftUI for the window, AppKit for the canvas, and the Python bridge for
recognition. It draws on a pannable canvas, shows live text, character
confidence, a 64×64 model-view crop, and saves the canvas as PNG.

```bash
cd apps/Ink2Text
make run
```

It requires Xcode and runs from source; there is no `.app` yet, and the
recognition pipeline still lives in Python. See
[`apps/Ink2Text/README.md`](apps/Ink2Text/README.md) for the architecture,
environment variables, and test commands.

## How it works

```mermaid
flowchart LR
    canvas["280 x 280 drawing canvas"] --> preprocess["Centre + scale"]
    preprocess --> input["32 x 32 grayscale input"]
    input --> cnn["CharNet32<br/>3 convolution blocks"]
    cnn --> features["128-d feature vector"]
    features --> head["47-class classifier"]
    head --> top5["Top-5 predictions"]
    features -.-> corrections["Correction prototypes"]
```

The drawing pipeline mirrors the evaluation pipeline: the glyph is cropped,
scaled, centred, converted to grayscale, and normalised with the EMNIST
mean/std before inference.

**Classes:** 47 EMNIST Balanced labels (digits, uppercase letters, and the
distinguishable lowercase letters). See [`MODEL_CARD.md`](MODEL_CARD.md) for
details and limitations.

## Training

Training uses AdamW with cosine learning-rate decay and cross-entropy loss.
The best completed epoch is selected by test accuracy, then saved atomically
through a temporary file and `os.replace`.

- Both GUI Stop and terminal `Ctrl+C` preserve completed work in a separate
  `*_stopped.pth` checkpoint.
- Training arguments are validated before data loading or checkpoint writes.
- Checkpoint loading accepts plain state dicts and common
  `state_dict` / `model_state_dict` wrappers, including DataParallel
  `module.` prefixes.

## Development

Install the development dependencies and run the same checks as CI:

```bash
python -m pip install -r requirements-dev.txt

ruff check .
python -m unittest discover -s tests -v
```

The test suite is display-free and does not require EMNIST or pretrained
weights. It covers preprocessing, model shapes, training validation,
correction memory, checkpoint loading, cancellation behaviour, GUI edge cases,
and the Ink2Text core, decoding, locking, and bridge. GUI-dependent tests skip
automatically when no display is available. The stress and edge-case checks in
`tests/test_stress_edge_cases.py` run as part of the same discovery command.

GitHub Actions runs linting and tests on every push and pull request. See
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

The macOS shell has its own Swift test suite:

```bash
cd apps/Ink2Text
make test       # contract and state tests, no Python needed
make test-all   # also launches the Python bridge
```

## Project structure

```text
.
├── charnet_studio.py          # Current reference GUI and CLI
├── ink2text/                  # UI-independent recognition core
│   ├── charset.py             # 95 printable ASCII classes
│   ├── strokes.py             # Vector strokes and JSON validation
│   ├── segment.py             # Lines, characters, and inferred spaces
│   ├── render.py              # 64x64 crops and PNG export
│   ├── decode.py              # Candidate lattice, context, locking
│   ├── engine.py              # Whole-canvas recognition contract
│   ├── model.py               # InkNet definition and ONNX export
│   ├── train.py               # EMNIST ByClass training pipeline
│   └── bridge.py              # Loopback HTTP and stdio JSON bridge
├── apps/Ink2Text/             # SwiftUI macOS shell (in development)
│   ├── Sources/Ink2TextCore/  # JSON contract, bridge client and process
│   ├── Sources/Ink2TextStudio/# Observable drawing and recognition state
│   ├── Sources/Ink2Text/      # SwiftUI views, AppKit canvas, PNG export
│   └── Tests/                 # Contract and state tests
├── docs/
│   └── SPEC.md                # Beta 0.14 specification
├── main.py                    # Legacy standalone drawing app
├── train.py                   # Legacy training wrapper
├── export.py                  # Legacy ONNX wrapper
├── draw_web.py                # Legacy static SVG generator
├── live_web.py                # Legacy live-network window
├── tests/
│   ├── test_charnet_studio.py
│   ├── test_ink2text_core.py
│   ├── test_ink2text_training.py
│   └── test_stress_edge_cases.py
├── macos/
│   ├── build_app.sh
│   ├── launcher.sh
│   └── README.md
├── .github/
│   ├── ISSUE_TEMPLATE/
│   ├── workflows/ci.yml
│   └── pull_request_template.md
├── README.md
├── MODEL_CARD.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

All entry points resolve model, dataset, correction, and export paths relative
to their own directory, so they can be launched from any working directory.

## Model and limitations

- **Input:** one 32x32 grayscale character per prediction.
- **Output:** 47 EMNIST Balanced classes with top-5 confidences.
- **Scope:** a local desktop demo and learning tool, not a production OCR
  service.
- **Accuracy:** depends on the training run; the repository does not ship
  pretrained weights.
- **Corrections:** prototype-based and tied to the feature space of the model
  that created them. Retraining offers to clear stale prototypes.

See [`MODEL_CARD.md`](MODEL_CARD.md) for the full model card.

## Contributing

Contributions are welcome. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and
the [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before opening a pull request.
For larger changes, open an issue first so the approach can be discussed.

## Security

Please do not report security vulnerabilities in public issues. See
[`SECURITY.md`](SECURITY.md) for the private reporting process.

## Support

Ink2Text is free, open source, and local-only. If it saves you time, a
one-time or monthly donation toward maintenance is appreciated. The in-app
Support link is intentionally quiet and never prompts. A donation page will be
linked here once the account is ready.

## License

MIT. See [`LICENSE`](LICENSE) for the full terms. Model weights and dataset
assets may carry their own terms; see [`MODEL_CARD.md`](MODEL_CARD.md).

## Acknowledgements

- [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) for
  the handwritten-character dataset.
- [PyTorch](https://pytorch.org/) and
  [torchvision](https://pytorch.org/vision/) for the training stack.
- [Tkinter](https://docs.python.org/3/library/tkinter.html) for the desktop UI.
