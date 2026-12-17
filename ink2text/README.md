# `ink2text` Python package

The UI-independent recognition core, local JSON bridge, and InkNet trainer.
See [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) for the full flow and the
Swift-side mirror.

## Folders

- `recognition/` — stroke-to-text pipeline. Pure Python/Pillow modules, no torch
  at import time:
  - `charset.py` — 95 printable ASCII classes and look-alike priors
  - `strokes.py` — vector strokes and JSON validation
  - `segment.py` — lines, character clusters, inferred spaces
  - `render.py` — 64x64 crops and document PNGs
  - `decode.py` — candidate lattice, word/trigram/case context, auto/manual locks
  - `personalize.py` — local correction memory, crop features, soft reranking
  - `engine.py` — whole-canvas recognition contract, correction learning
  - `data/words.txt` — bundled word list (trigrams are derived from it)
- `inknet/` — model and training; only `model.py` and `train.py` import torch:
  - `model.py` — `InkNet` definition, checkpoint loader, ONNX export
  - `preprocess.py` — shared Pillow/NumPy crop framing, normalisation, augmentation
  - `synthetic.py` — offline 94-class synthetic glyph renderer/dataset (Pillow/NumPy)
  - `train.py` — EMNIST + synthetic training, rich metrics, evaluation CLI
- Top level:
  - `bridge.py` — loopback HTTP and stdio JSON bridge (recognize, lock, unlock, corrections)
  - `paths.py` — platform data/token directories
  - `support.py` — optional donation link
  - `version.py` — version constants

## Entry points

```bash
# Train the baseline (downloads EMNIST ByClass on first run; adds 12k synthetic glyphs)
python -m ink2text.inknet.train --epochs 4 --batch-size 256 --output inknet_byclass.pth

# Fast offline synthetic-only run over all 94 non-space printable ASCII classes
python -m ink2text.inknet.train --synthetic-only --synthetic 1880 --epochs 2

# EMNIST-only reference recipe and custom font files
python -m ink2text.inknet.train --synthetic 0 --epochs 4 --batch-size 256
python -m ink2text.inknet.train --font /path/to/font.ttf --synthetic 12000

# One-shot recognition from a JSON request file
python -m ink2text.bridge --recognize request.json

# HTTP bridge for the macOS app or any local client
python -m ink2text.bridge --serve --checkpoint inknet_byclass.pth

# Persist correction memory somewhere other than the app data directory
python -m ink2text.bridge --serve --corrections ./corrections.json

# One JSON request/response per stdio line
python -m ink2text.bridge --stdio
```

The bridge accepts only loopback clients and prints one JSON handshake line
with the port and bearer token. See [`docs/SPEC.md`](../docs/SPEC.md) for the
request and response schema.
