# `ink2text` Python package

The UI-independent recognition core, local JSON bridge, and InkNet trainer.
See [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) for the full flow and the
Swift-side mirror.

## Folders

- `recognition/` — stroke-to-text pipeline. Pure Python/Pillow modules, no torch
  at import time:
  - `charset.py` — 95 printable ASCII classes and look-alike priors
  - `strokes.py` — vector strokes and JSON validation
  - `segment.py` — lines, quote-pair grouping, tiny-mark separation, clusters, inferred spaces
  - `render.py` — round-capped 64x64 crops and document PNGs
  - `decode.py` — candidate lattice, raw-supported rescue, word/trigram/case context, auto/manual locks
  - `geometry.py` — line-relative glyph-height and punctuation shape cues for soft disambiguation
  - `personalize.py` — local correction memory, crop features, soft reranking
  - `engine.py` — whole-canvas recognition contract, correction learning, crop prediction cache
  - `data/words.txt` — bundled word list (trigrams are derived from it)
- `inknet/` — model and training; only `model.py` and `train.py` import torch:
  - `model.py` — `InkNet` definition, checkpoint loader, ONNX/Core ML export
  - `preprocess.py` — shared Pillow/NumPy crop framing, normalisation, augmentation
  - `synthetic.py` — offline 94-class synthetic glyph renderer/dataset (Pillow/NumPy)
  - `train.py` — EMNIST + synthetic training, rich metrics, evaluation CLI
- Top level:
  - `bridge.py` — loopback HTTP and stdio JSON bridge (recognize, lock, unlock, corrections)
  - `evaluation.py` — offline local JSONL fixture evaluation, parity, and baselines
  - `paths.py` — platform data/token directories (absolute `APPDATA`/`XDG_DATA_HOME` overrides only)
  - `support.py` — optional donation link
  - `version.py` — version constants

## Entry points

```bash
# Train the baseline (downloads EMNIST ByClass on first run; adds 120k synthetic
# glyphs across print/handwriting-style fonts and balances EMNIST classes)
python -m ink2text.inknet.train --output inknet_byclass.pth

# Fast offline synthetic-only run over all 94 non-space printable ASCII classes
python -m ink2text.inknet.train --synthetic-only --synthetic 1880 --epochs 2

# Reference 8-epoch run (batch 256), EMNIST-only run, and custom font files
python -m ink2text.inknet.train --epochs 8 --batch-size 256 --output inknet_byclass.pth
python -m ink2text.inknet.train --synthetic 0
python -m ink2text.inknet.train --font /path/to/font.ttf --synthetic 120000

# Class-balance power (0 = natural EMNIST frequencies, 1 = uniform) and
# checkpoint selection metric (top1 or macro_f1)
python -m ink2text.inknet.train --balance-power 0.75 --select-metric macro_f1

# One-shot recognition from a JSON request file
python -m ink2text.bridge --recognize request.json

# Export a checkpoint to ONNX opset 17, or optionally Core ML (.mlpackage)
python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --onnx inknet_byclass.onnx
python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --coreml inknet_byclass.mlpackage

# HTTP bridge for the macOS app or any local client
python -m ink2text.bridge --serve --checkpoint inknet_byclass.pth

# Offline evaluation on local labelled fixtures (no uploads)
python -m ink2text.evaluation samples.jsonl --checkpoint inknet_byclass.pth --report eval.report.json

# Persist correction memory somewhere other than the app data directory
python -m ink2text.bridge --serve --corrections ./corrections.json

# One JSON request/response per stdio line
python -m ink2text.bridge --stdio
```

The bridge accepts only loopback clients and prints one JSON handshake line
with the port and bearer token. See [`docs/SPEC.md`](../docs/SPEC.md) for the
request and response schema. Core ML export needs `coremltools` from the
optional `requirements-coreml.txt`; install it in a Python 3.12 environment on
macOS (the main interpreter is unchanged for runtime and ONNX).
