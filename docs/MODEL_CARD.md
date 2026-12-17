# Model Card: InkNet (Beta 0.20)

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
- **Checkpoint compatibility:** Beta 0.20 shrinks the classifier input from
  128 x 8 x 8 = 8192 (Beta 0.19's 2,261,311-parameter model) to
  128 x 4 x 4 = 2048; checkpoints from Beta 0.19 and earlier have incompatible
  classifier shapes and must be retrained. Checkpoints store only tensors and
  primitive metadata and are loaded with `weights_only=True` by default;
  legacy pickle files require an explicit `allow_legacy=True` opt-in.
- **Framework:** PyTorch for training and local inference; ONNX export with
  normalisation and softmax in the graph (opset 17, input `image_0_1`
  `[N, 1, 64, 64]`, output `probabilities` `[N, 95]`).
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
confidence.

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

# Reference EMNIST-only run used for the baseline below
python -m ink2text.inknet.train --synthetic 0 --epochs 4 --batch-size 256 --output inknet_byclass.pth
```

## Evaluation

Metrics are computed with test-time augmentation disabled. In mixed mode the
primary `test_*` figures cover the 62 labelled EMNIST ByClass test classes,
while `final_synthetic_test` / `best_synthetic_test` and per-epoch
`synthetic_top1` / `synthetic_top5` cover the separate synthetic holdout
across all 94 non-space classes. Reports include top-1/top-5, macro and
weighted precision/recall/F1, per-class precision/recall/F1/support, unseen
class characters, and the most frequent non-diagonal confusion pairs
(`expected`, `predicted`, `count`).

No checkpoint is distributed in the repository. For reference, a local
4-epoch EMNIST-only run on the **Beta 0.19 architecture** (`--synthetic 0`,
`batch_size=256`, `lr=1e-3`, `weight_decay=1e-4`, seed 0, MPS; the older
2,261,311-parameter 8x8 pooled head) produced:

| Epoch | Train loss | Test top-1 | Test top-5 |
| --- | --- | --- | --- |
| 1 | 0.5999 | 84.59% | 99.51% |
| 2 | 0.4560 | 85.82% | 99.62% |
| 3 | 0.4180 | **86.65%** | **99.73%** |
| 4 | 0.3921 | 86.25% | 99.73% |

Best checkpoint: epoch 3, evaluated on 116,323 test samples. Training took about
25 minutes. These numbers cover the 62 EMNIST classes only, were measured
before the Beta 0.20 4x4 pooled head change, and are not a claim about
punctuation, symbols, synthetic-to-real transfer, end-to-end multi-character
accuracy on real handwriting, or the shrunk model. No new metrics have been
published yet for the Beta 0.20 head or a mixed 94-class run; retrain with the
current trainer and update this section when publishing a checkpoint. Sequence
character error rate on real multi-character drawings remains a later
milestone.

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
  inherently ambiguous in isolation. Context scoring is a soft prior, not a
  guarantee.
- **Geometry thresholds:** spaces, line breaks, and character merging depend on
  gap ratios tuned to the renderer's coordinate system and need validation on
  real drawings.
- **No published weights:** the repository does not ship a trained checkpoint;
  run the training command to create one locally, or train your own and compare
  with the reference metrics above.
- **Beta status:** interfaces, segmentation, and accuracy can change between
  0.20, 0.21, and later versions.

## Data licensing and privacy

- EMNIST is distributed by NIST; check the dataset's upstream licence and
  citation terms before redistributing data or trained weights. See the
  [EMNIST dataset page](https://www.nist.gov/itl/products-and-services/emnist-dataset).
- Training downloads the dataset over HTTPS to a local `data/` directory.
- Recognition runs entirely on the local machine. The bridge binds to
  `127.0.0.1`, uses a per-launch bearer token, and sends no telemetry.
- No personal drawings are collected or uploaded by the app. Manual overrides
  store only compact downsampled features in the local correction memory.

## Maintenance

This card describes the Beta 0.20 InkNet baseline and training pipeline.
Update the evaluation section with concrete mixed-class metrics whenever a
checkpoint distribution process exists, and record font and dataset
licence/provenance details before shipping trained weights.
