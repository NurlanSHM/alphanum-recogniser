# CharNet Studio

A unified studio for drawing, inspecting and training **CharNet32**, a 47-class
handwritten character recogniser (EMNIST Balanced: digits, uppercase letters
and the distinguishable lowercase letters).

`charnet_studio.py` combines the separate `main.py`, `live_web.py`,
`train.py`, `draw_web.py` and `export.py` workflows in one window. The old
entry points remain available as compatibility wrappers.

## Model

- **Model:** `CharNet32` — 3-block CNN + classifier head
  (feature dim 1024 → hidden 128 → 47 character classes)
- **Training data:** EMNIST Balanced (digits + letters)
- **Input:** 32×32 grayscale glyph, cropped/scaled/centred from a 280×280
  drawing canvas
- **Output:** top-5 predictions with confidence bars
- **Corrections:** optional feature prototypes stored separately from the
  network weights

## Quick start

```bash
python3 -m pip install -r requirements.txt
python3 charnet_studio.py
```

If `charnet32.pth` is present it is loaded automatically. If not, open the
**Train** panel on the right and press **Start training**; the EMNIST data is
downloaded on first use.

### What you can do

- **Draw** with an adjustable brush, live predictions while drawing, auto-predict,
  undo/redo (`Cmd/Ctrl+Z`, `Shift+Cmd/Ctrl+Z`), clear (`Esc`), predict
  (`Enter`).
- **See what the model sees**: the 32×32 preprocessed input preview.
- **Read the top-5 confidence bars** and the predicted character.
- **Inspect the live network**: sampled 1024 → 128 → 47 view with
  activations, hover tooltips, click-to-trace connections, scroll zoom,
  right-drag pan and SVG export.
- **Teach corrections**: `Correct` reinforces the current class; `Wrong`
  opens a character picker. Corrections are stored as feature prototypes in
  `charnet32_corrections.pt` and never modify the network weights.
- **Train without blocking the UI**: choose epochs/batch/learning rate,
  watch batch progress, a live train/test accuracy chart and a log. Stop
  safely at any batch; the previous weights are kept, and completed epochs
  are saved to `charnet32_stopped.pth` so they can be loaded from the header.
- **Load alternative weights** from the header, and **export ONNX** for
  Netron or deployment.

## Training from the terminal

```bash
python3 charnet_studio.py --train --epochs 20
python3 charnet_studio.py --train --epochs 30 --batch-size 64 --lr 0.0005
python3 charnet_studio.py --export-onnx
python3 charnet_studio.py --export-onnx my_model.onnx
```

Useful flags: `--output`, `--weights`, `--seed`.

When `--train` and `--export-onnx` are combined, the export uses the new
`--output` checkpoint unless `--weights` is given explicitly.

Pressing `Ctrl+C` during terminal training stops after the current batch.
Completed epochs are saved to `<output>_stopped.pth`; the existing
`--output` checkpoint is left untouched.

## Tests

The non-GUI logic has fast unit tests:

```bash
python3 -m unittest discover -s tests -v
```

They cover preprocessing, the model's forward shapes, training argument
validation, correction memory, checkpoint loading and cancellation safety.
They do not need a display or the EMNIST dataset.

## Files

| File | Purpose |
| --- | --- |
| `charnet_studio.py` | Unified application and CLI. **Use this.** |
| `requirements.txt` | Runtime dependencies. |
| `tests/` | Fast unit tests for the non-GUI logic. |
| `charnet32.pth` | Current model weights (not tracked by git). |
| `charnet32_stopped.pth` | Best completed epoch from a cancelled training run, when one exists. |
| `charnet32_corrections.pt` | Saved correction prototypes. |
| `main.py` | Legacy standalone drawing app. |
| `live_web.py` | Legacy standalone live-network window. |
| `train.py` | Legacy training wrapper. |
| `draw_web.py` | Legacy static SVG generator. |
| `export.py` | Legacy ONNX wrapper. |
| `LICENSE` | Project licensing terms. |

All entry points resolve their files relative to the project directory, so
the app and legacy wrappers can be started from any working directory.

## Notes

- Requires Python 3.10+, PyTorch, torchvision, Pillow and NumPy. `onnx` is
  needed for ONNX export. Tkinter ships with the standard macOS Python build.
- On Apple Silicon the best available device is selected automatically
  (MPS, then CUDA, then CPU).
- EMNIST-balanced is downloaded from a mirror first, with torchvision's
  downloader as fallback. SSL verification is relaxed only for that fallback.
- Retraining changes the feature space, so the app offers to clear stale
  correction prototypes after a successful run.
- Trained checkpoints (`.pth` / `.pt`), ONNX files, datasets and correction
  files are intentionally excluded from the repository.

## License

See [`LICENSE`](LICENSE). The project is source-available for non-commercial
use; commercial use requires prior written permission from the copyright
holder.
