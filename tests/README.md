# Python tests

Run from the repository root:

```bash
python -m unittest discover -s tests -v
```

The suite is display-free and needs neither EMNIST data nor a trained
checkpoint. Test files are grouped by the module they cover:

- `test_charset.py` — printable ASCII classes and predictable characters
- `test_strokes.py` — stroke document JSON and validation
- `test_segment.py` — character clustering, quote pairs, tiny-mark separation, spaces, and line bands
- `test_render.py` — round-capped 64x64 crops and document export
- `test_decode.py` — candidates, raw-supported rescue, punctuation/geometry priors, word/trigram/case context, auto/manual locks
- `test_personalize.py` — correction features, persistence, and reranking
- `test_synthetic.py` — synthetic glyph rendering, augmentation, and dataset validation
- `test_engine.py` — whole-canvas recognition, punctuation/case rescue, locking, and correction learning
- `test_evaluation.py` — local JSONL fixtures, CER/per-class/confusion/spacing/line-break metrics, Python and native parity, baseline gates, CLI reports
- `test_bridge.py` — loopback HTTP auth/routes, lock/unlock, corrections, stdio, one-shot CLI
- `test_paths.py` — platform data directory resolution and absolute env overrides
- `test_support.py` — optional donation link
- `test_training.py` — EMNIST layout, synthetic mix, rich metrics, worker seeding, model/ONNX contract, safe checkpoints, CLI validation
- `test_package.py` — lazy top-level exports, torch-import isolation boundaries, and Swift/Python version parity
- `test_release.py` — packaging auth/asset/bundle metadata checks, model archive URL/checksum/temp-cleanup checks, release workflow wiring, documentation drift, and release docs/licensing checks
- `_helpers.py` — shared fixtures (not collected as a test)

See [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) for what each source file
does and the Swift test targets under `apps/Ink2Text/Tests/`.
