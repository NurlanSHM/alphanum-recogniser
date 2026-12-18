# Model Card: InkNet (Beta 0.27)

## Model details

- **Name:** InkNet
- **Task:** Handwritten character classification as one stage of whole-canvas
  recognition
- **Input:** 64x64 grayscale crop of one character cluster, raw pixel values in
  `[0, 1]`, normalised inside the model with mean `0.1307` and standard
  deviation `0.3081`
- **Output:** 95 probabilities, one per printable ASCII character
  (`0x20`-`0x7E`), after softmax
- **Architecture:** Convolutional feature extractor (three stride-2 pooling
  stages, channels 32 -> 64 -> 128, batch norm, ReLU) followed by a fixed
  4x4 average pool (`AdaptiveAvgPool2d((4, 4))`), dropout, a 256-unit hidden
  layer, and the 95-class linear output. 688,447 parameters total.
- **Checkpoint compatibility:** Beta 0.20 shrank the classifier input from
  128 x 8 x 8 = 8192 (Beta 0.19's 2,261,311-parameter model) to
  128 x 4 x 4 = 2048; Beta 0.21 through 0.27 keep that 4x4 pooled head.
  Checkpoints from Beta 0.19 and earlier have incompatible classifier shapes
  and must be retrained. Checkpoints store only tensors and primitive metadata and are
  loaded with `weights_only=True` by default; legacy pickle files require an
  explicit `allow_legacy=True` opt-in.
- **Framework:** PyTorch for training and reference inference. ONNX export
  includes normalisation and softmax in the graph (opset 17, input `image_0_1`
  `[N, 1, 64, 64]`, output `probabilities` `[N, 95]`). Optional Core ML export
  (`requirements-coreml.txt`, `coremltools` on Python 3.12) writes an mlprogram
  `.mlpackage` with input `image_0_1` `[1, 1, 64, 64]`, output `probabilities`
  `[1, 95]`, and the same normalisation and softmax in the graph. On macOS the
  app's `Ink2TextNative` target loads that package through Core ML for local
  inference, with the Python bridge as fallback; the packaging script compiles
  a local export into `Ink2Text.app` as
  `Contents/Resources/inknet_byclass.mlmodelc` without committing weights.
  Beta 0.27's release workflow downloads a SHA-256-pinned model archive at
  build time (see [`RELEASE.md`](RELEASE.md)) and bundles only the compiled
  model in the signed, notarized release zip; the app never fetches a model.
- **Source:** [`ink2text/inknet/model.py`](../ink2text/inknet/model.py),
  [`preprocess.py`](../ink2text/inknet/preprocess.py),
  [`synthetic.py`](../ink2text/inknet/synthetic.py), and
  [`train.py`](../ink2text/inknet/train.py).

The deployment contract is whole-canvas. Canvas strokes are segmented by
`ink2text/recognition/segment.py` into lines and character clusters, each
cluster is rendered to a centred 64x64 crop by
`ink2text/recognition/render.py`, and the classifier scores those crops. Space
is inferred from horizontal gaps and newlines from separate line bands; neither
is a model class. `ink2text/recognition/decode.py` combines candidate
probabilities with context priors and locks stable characters at or above 95%
confidence. The macOS native engine ports this same contract to Swift and uses
Core ML for crop classification; the Python core remains the executable
specification and JSON bridge fallback.

The decoder's context model is a soft prior applied over candidate log
probabilities in Python (`ContextModel`) and Swift (`InkContextModel`, kept in
parity and covered by cross-language score tests). It uses a bundled
222,036-word lowercase list (`data/words.txt`, filtered 1934 `web2` plus
curated modern/technical vocabulary and contractions; provenance in its
header), lowercased and sorted for binary-search prefix guidance. Word and
prefix bonuses, derived character trigrams, sentence-aware casing penalties,
a standalone-`I` bonus, and digit/letter and case-consistency transitions only
rerank model candidates; confident non-dictionary text, codes, titlecase,
all-caps, and manual locks remain governed by model evidence and lock rules.
No model parameters change in Beta 0.27.

## Training data

- **Handwritten source:** EMNIST ByClass (IDX files downloaded at training
  time into `data/EMNIST/raw/`; not committed), 62 classes covering digits,
  upper-case letters, and lower-case letters.
- **Synthetic source:** `ink2text/inknet/synthetic.py` renders all 94
  non-space printable ASCII classes offline with Pillow using local font
  files and seeded variations of font family, size, stroke weight, and
  affine jitter. It adds punctuation and symbols without a second external
  dataset; default training adds 12,000 synthetic glyphs. `--synthetic-only`
  trains and evaluates on synthetic glyphs alone for offline smoke tests.
- **Supervised classes:** all 94 non-space printable ASCII characters when
  synthetic glyphs are enabled (62 handwritten EMNIST classes plus 32
  synthetic punctuation/symbol classes). Each label maps into its matching
  slot in the fixed 95-character ASCII output space.
- **Unsupervised output slot:** space is never a training target; it is
  inferred from stroke geometry and stays in the fixed 95-way output layer
  for wire compatibility.
- **Preprocessing:** both sources share the torch-free `inknet/preprocess.py`:
  crop to ink, scale to fit with 2 px padding, Lanczos resample, centre by
  pixel mass, and normalise to `[0, 1]`. This mirrors the renderer's crop
  framing; `train.py` converts the resulting NumPy arrays to tensors.
- **Augmentation:** shared random affine rotation, translation, scale,
  shear, and stroke-weight variation (max/min filter or light Gaussian
  blur), implemented with Pillow/NumPy without torchvision. No horizontal
  flips.
- **Split:** EMNIST ByClass published train/test splits. Synthetic training
  glyphs are deterministic by seed; a separate synthetic holdout (20% of
  `--synthetic`, capped at 5,000) is reported alongside EMNIST metrics when
  mixing sources. `--synthetic-only` evaluates on its own deterministic
  holdout.

## Training procedure

- **Optimiser:** AdamW, initial learning rate `1e-3`, weight decay `1e-4`, cosine
  learning-rate decay.
- **Loss:** cross-entropy over the 95-way output.
- **Default run:** 4 epochs, batch size 256, 12,000 synthetic glyphs mixed
  with EMNIST ByClass, seed 0, on MPS on Apple silicon (CUDA or CPU
  elsewhere). Use `--synthetic 0` for EMNIST-only training or
  `--synthetic-only --synthetic N` for an offline run with no download.
- **Checkpoint selection:** best primary test top-1 epoch (EMNIST test in
  mixed mode, synthetic holdout in synthetic-only mode); written atomically
  with model state, charset, and primitive metadata including the architecture
  label, data-source counts, supervised classes, fonts, and synthetic holdout
  accuracy. DataLoader workers seed their NumPy/PyTorch RNGs deterministically
  from `get_worker_info()`. A JSON report
  next to the checkpoint records overall top-1/top-5, training loss, macro
  and weighted precision/recall/F1, per-class precision/recall/F1/support,
  unseen class characters, the top confusion pairs, and synthetic holdout
  metrics.

The baseline run in this repository is local only and is not committed
(`*.pth` is ignored). Train it yourself with:

```bash
# Full-ASCII default: EMNIST ByClass + 12,000 synthetic glyphs
python -m ink2text.inknet.train --epochs 4 --batch-size 256 --output inknet_byclass.pth

# Fast offline synthetic-only run over all 94 non-space classes
python -m ink2text.inknet.train --synthetic-only --synthetic 1880 --epochs 2

# Reference EMNIST-only run used for the older Beta 0.19 baseline
python -m ink2text.inknet.train --synthetic 0 --epochs 4 --batch-size 256 --output inknet_byclass.pth
```

Exports use the same checkpoint:

```bash
python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --onnx inknet_byclass.onnx
# Optional: run in a Python 3.12 environment with requirements-coreml.txt
python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --coreml inknet_byclass.mlpackage
```

The Core ML package was checked on macOS with coremltools 9.0: its
`probabilities` output matched PyTorch softmax within `1e-6` on a seeded sample
and summed to 1.0 within float32 rounding.

## Evaluation

Metrics are computed with test-time augmentation disabled. In mixed mode the
primary `test_*` figures cover the 62 labelled EMNIST ByClass test classes,
while `final_synthetic_test` / `best_synthetic_test` and per-epoch
`synthetic_top1` / `synthetic_top5` cover the separate synthetic holdout
across all 94 non-space classes. Reports include top-1/top-5, macro and
weighted precision/recall/F1, per-class precision/recall/F1/support, unseen
class characters, and the most frequent non-diagonal confusion pairs
(`expected`, `predicted`, `count`).

No checkpoint is distributed in the repository. A fresh local 4-epoch mixed
run on the **current Beta 0.27 4x4 architecture** (`--epochs 4 --batch-size
256 --workers 2 --device mps`, 12,000 default synthetic glyphs, seed 0; 709,932
training samples made of 697,932 EMNIST and 12,000 synthetic, 116,323 EMNIST
test samples, 2,400 synthetic holdout samples) produced:

| Epoch | Train loss | EMNIST top-1 | EMNIST top-5 | Synthetic top-1 | Synthetic top-5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.5697 | 85.55% | 99.60% | 84.83% | 99.92% |
| 2 | 0.4362 | 85.75% | 99.69% | 90.29% | 100.00% |
| 3 | 0.4034 | 86.55% | 99.73% | 90.00% | 100.00% |
| 4 | 0.3802 | **86.60%** | **99.75%** | **90.79%** | **100.00%** |

Best checkpoint: epoch 4, selected on EMNIST test top-1. Final report figures:

- **EMNIST ByClass (62 classes, 116,323 samples):** top-1 86.60%, top-5
  99.75%, macro precision 80.39%, macro recall 73.25%, macro F1 72.65%,
  weighted F1 85.08%. The 32 non-space punctuation/symbol classes plus space
  are unseen in this test split.
- **Synthetic holdout (94 non-space classes, 2,400 samples):** top-1 90.79%,
  top-5 100.00%, macro precision 89.77%, macro recall 90.75%, macro F1 88.80%,
  weighted F1 88.82%. Space remains geometry-only and unseen.
- **Top EMNIST confusions:** `O→0` (2,263), `l→1` (1,368), `1→l` (1,084),
  `I→1` (988), `0→O` (588), `u→U` (425), `c→C` (422), `m→M` (411), `v→V`
  (405), `s→S` (390). Case mismatches and narrow look-alikes dominate errors.
- **Top synthetic holdout confusions:** case pairs on the rendered fonts
  (`c→C` 26, `s→S` 26, `o→O` 25, `x→X` 25, `z→Z` 22, `v→V` 18, `w→W` 14)
  plus `I→|` (12), `-→_` (14), and `l→/` (8).

Training took about 17m51s on MPS; the report is written next to the
checkpoint as `inknet_byclass.report.json` and is ignored by git. The synthetic
holdout measures rendered-font generalisation, not real handwritten punctuation
or end-to-end multi-character accuracy. Sequence character error rate,
spacing, and line breaks are measured end-to-end by the local evaluation
harness (`python -m ink2text.evaluation`; see
[`EVALUATION.md`](EVALUATION.md)) on user-supplied local fixtures through the
Python and/or native Core ML engines, with per-class metrics, confusions,
Python/native parity, and baseline gates. No real-handwriting corpus is
bundled, so real-world accuracy still needs local validation. The older
Beta 0.19 8x8-head baseline is superseded and not directly comparable.

## Intended use

Ink2Text is intended as a free, local-only handwriting-to-text tool for macOS
and, later, iPad:

- drawing characters on a canvas and inspecting recognition confidence
- copyable local text from handwriting
- a readable reference implementation for training and evaluating a small
  character recogniser
- an executable specification for the Swift/Core ML client

## Out-of-scope use

This model is not intended for:

- production OCR, document digitisation, or archival transcription
- security-sensitive verification or identity checks
- medical, legal, or financial decisions
- recognising handwriting in languages outside printable ASCII
- server-side or cloud recognition

## Limitations

- **Synthetic symbols:** punctuation and symbols (32 non-space classes plus
  the geometry-only space slot) are supervised only by rendered fonts, not
  real handwriting. Printed-glyph training may not transfer well to
  handwritten symbols, and no real symbol validation set is bundled yet.
- **Handwriting variability:** accuracy depends on handwriting style, stroke
  thickness, letter spacing, and canvas zoom. Training augmentation covers only
  modest affine and stroke-weight variation.
- **Ambiguity:** characters such as `O/0`, `l/1/I`, `S/5`, and `Z/2` are
  inherently ambiguous in isolation. The fresh mixed baseline additionally
  confuses lowercase and uppercase forms (`u/U`, `c/C`, `m/M`, `v/V`, `s/S`,
  and similar pairs), with very low lowercase recall for several letters
  because EMNIST uppercase classes dominate. Beta 0.27's soft context model
  counters that bias with a large lowercase word list, prefix guidance,
  sentence-aware capital penalties, and standalone-`I`/`1` separation, but
  context is a prior, not a guarantee: unusual casing, names, codes, and
  non-dictionary words can still be mis-cased or misread as digits.
- **Geometry thresholds:** spaces, line breaks, and character merging depend on
  gap ratios tuned to the renderer's coordinate system and need validation on
  real drawings.
- **No published weights:** the repository does not ship a trained checkpoint;
  run the training command to create one locally, or train your own and compare
  with the fresh mixed reference metrics above.
- **Beta status:** interfaces, segmentation, and accuracy can change between
  0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, and later versions.

## Data licensing and privacy

- **EMNIST ByClass:** distributed by NIST under **CC BY-SA 4.0**. Attribution
  should cite the [NIST EMNIST dataset page](https://www.nist.gov/itl/products-and-services/emnist-dataset)
  and Cohen et al., "EMNIST: an extension of MNIST to handwritten letters"
  (2017). Training downloads the IDX files over HTTPS into a local `data/`
  directory; raw data is not committed or redistributed. Trained model weights
  that incorporate EMNIST data need a CC BY-SA attribution/share-alike review
  before distribution; the MIT code licence does not automatically settle
  model-asset licensing.
- **Synthetic glyph fonts:** `ink2text/inknet/synthetic.py` discovers local
  font files at training time (candidates include macOS Arial/Courier
  New/Helvetica, Windows Arial/Consolas, DejaVu Sans/Mono, Liberation
  Sans/Mono, and GNU FreeSans). Font files are not redistributed, but their
  licences differ (platform fonts, Bitstream Vera/DejaVu terms, SIL Open Font
  License, GPL with font exception, Microsoft font licences), so record the
  fonts actually used and review rasterised-glyph/weight licensing before
  publishing a checkpoint or `.mlpackage`.
- **Model asset provenance:** no weights, `.pth`, `.onnx`, `.mlpackage`, or
  `.mlmodelc` files are in git. The release workflow (`docs/RELEASE.md`,
  `.github/workflows/release.yml`) downloads one checksum-pinned archive from
  configured storage with `Packaging/fetch-model.sh`, validates its type and
  SHA-256 before extraction, and bundles the compiled model inside the signed
  app zip. Record each published model's archive/checkpoint hashes, training
  recipe/data counts, fonts, licence-review outcome, and local evaluation
  summary outside git; see `docs/RELEASE.md` for the record template.
- **Local-only runtime:** recognition runs entirely on the local machine. The
  bridge binds to `127.0.0.1`, uses a per-launch bearer token, and sends no
  telemetry. No personal drawings are collected or uploaded by the app. Manual
  overrides store only compact downsampled features in the local correction
  memory. The evaluation harness keeps fixtures and reports local and never
  commits personal samples.
- ONNX and Core ML export convert a local checkpoint on disk without network
  access.

## Maintenance

This card describes the InkNet baseline shipped with Beta 0.27 (architecture
unchanged since Beta 0.22) and training pipeline. Update the evaluation section
with concrete mixed-class metrics whenever a checkpoint distribution process
exists, and record font and dataset licence/provenance details in
`docs/RELEASE.md` before shipping trained weights.
