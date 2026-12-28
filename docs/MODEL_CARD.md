# Model Card: InkNet (Beta 0.40)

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
  stages, channels 32 -> 64 -> 128, batch norm, ReLU). Each stage convolution
  is followed by a stride-preserving residual 3x3 convolution with batch norm
  and an identity skip (`ResidualConv`), then a lightweight CBAM-style
  attention block: channel squeeze-and-excitation (reduction ratio 8 via 1x1
  convolutions) followed by a 3x3 spatial gate computed from channel mean and
  max. A fixed 4x4 average pool (`AdaptiveAvgPool2d((4, 4))`), dropout, a
  256-unit hidden layer, and the 95-class linear output follow. 841,972
  parameters total.
- **Checkpoint compatibility:** Beta 0.20 shrank the classifier input from
  128 x 8 x 8 = 8192 (Beta 0.19's 2,261,311-parameter model) to
  128 x 4 x 4 = 2048; Beta 0.21 through 0.27 kept that 4x4 pooled head
  without attention. Beta 0.28 added three attention blocks (694,132
  parameters). Beta 0.39 converts the second convolution in the first two
  stages to residual blocks and adds a third-stage 128-channel residual
  convolution (841,972 parameters), so checkpoints from Beta 0.38 and earlier
  are incompatible and must be retrained. Checkpoints store only tensors and
  primitive metadata and are loaded with `weights_only=True` by default;
  legacy pickle files require an explicit `allow_legacy=True` opt-in.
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
  The release workflow downloads a SHA-256-pinned model archive at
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
probabilities with context priors and locks stable, settled characters at or
above 95% confidence. The macOS native engine ports this same contract to Swift and uses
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
Beta 0.27 added that context model without changing model parameters; Beta
0.28 changed the InkNet feature extractor with attention, and Beta 0.39 adds
residual convolution blocks, an extra third-stage 128-channel residual
convolution, and label-smoothed training without changing the 64x64-to-95
contract. Beta 0.40 extends raw-supported candidate rescue from ASCII case
twins to the decoder's look-alike groups (`O/0`, `1/l/I/|`, `Z/2`, `S/5`,
`G/6/b`, `B/8`, `q/9`, `T/7`, punctuation pairs) without changing model
parameters, architecture, training, confidences, or lock behavior. Beta 0.40
also fixes punctuation recovery in the crop pipeline: Python and Swift
renderers use round line caps, segmentation pairs matching short upright
strokes into double-quote clusters and keeps tiny baseline marks separate from
adjacent taller glyphs, and geometric punctuation cues softly favour `.`, `,`,
`'`, or `"` while appending only punctuation targets present in the raw
95-class probabilities with their real confidences. These are decoder,
segmentation, and rendering changes; the model and its 95-class contract are
unchanged.

Beta 0.28 also adds a soft line-relative geometry prior
(`ink2text/recognition/geometry.py`, mirrored by `InkGeometryPrior.swift`) to
recover case information lost when every character cluster is max-fitted into
the same 64x64 crop. On lines that mix short x-height clusters (box height
22%-82% of the tallest cluster) with full-height clusters (>=90%), short
glyphs softly favour x-height lowercase and disfavour uppercase/digits, while
full-height glyphs disfavour x-height lowercase. Beta 0.28.1 splits the short
band into a strong gate at <=60% of the tallest cluster (uppercase penalty 7.0,
digit penalty 1.0, x-height lowercase bonus 1.0) and a weak 60%-82% band
(1.0 / 0.5 / 0.25), with tall glyphs penalising x-height lowercase by 1.3.
Isolated characters and uniform-height lines receive no case adjustment;
punctuation uses separate shape cues described above. The priors only nudge
beam-search scores; candidate probabilities, displayed confidences, and 95%
automatic locks still come from the raw classifier output, and manual
overrides remain authoritative.

Beta 0.28.1 also fixes live mixed-case decoding without retraining: Python
`TorchClassifier` and the Swift engine expose all 95 raw class predictions,
and decoding preserves each top-k candidate's ASCII swapcase twin when the raw
model prediction contains it, appending it after correction reranking with
its real raw confidence. Top-k order and probabilities are unchanged and no
confidence is fabricated. Automatic locks are gated to settled characters
(earlier lines and earlier words of the final line), leaving the active final
word open for later geometry/context revision while existing automatic and
manual locks are always observed. The macOS Model view renders the exact
centred 64x64 white-on-black model input with active segmentation/render
options and lists all candidates, including rescued alternatives beyond top-k.

## Training data

- **Handwritten source:** EMNIST ByClass (IDX files downloaded at training
  time into `data/EMNIST/raw/`; not committed), 62 classes covering digits,
  upper-case letters, and lower-case letters.
- **Synthetic source:** `ink2text/inknet/synthetic.py` renders all 94
  non-space printable ASCII classes offline with Pillow using local font
  files and seeded variations of font family, size (44-83 px on a 112 px
  canvas), stroke weight (0-2 px outlines), and affine jitter. Default font
  candidates cover print sans/serif/mono faces (Arial, Arial Narrow, Arial
  Rounded Bold, Helvetica, Helvetica Neue, Verdana, Georgia, Times New Roman,
  Courier New, Menlo, Monaco) and handwriting-style block faces (Noteworthy,
  Marker Felt, Chalkboard, Chalkboard SE, Chalkduster, Bradley Hand Bold,
  Comic Sans MS), with Linux/Windows fallback candidates. Connected cursive
  script fonts are excluded. It adds punctuation and symbols without a
  second external dataset; default training adds 120,000 synthetic glyphs.
  `--synthetic-only` trains and evaluates on synthetic glyphs alone for
  offline smoke tests.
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
- **Augmentation:** shared random affine rotation, translation, isotropic
  scale, independent horizontal/vertical aspect scaling, shear, and
  stroke-weight variation (max/min filter or light Gaussian blur),
  implemented with Pillow/NumPy without torchvision. Because the warp runs
  before `fit_glyph`, translation and isotropic scale are normalised away
  while rotation, shear, and anisotropic aspect changes survive. No
  horizontal flips.
- **Split:** EMNIST ByClass published train/test splits. Synthetic training
  glyphs are deterministic by seed; a separate synthetic holdout (20% of
  `--synthetic`, capped at 5,000) is reported alongside EMNIST metrics when
  mixing sources. `--synthetic-only` evaluates on its own deterministic
  holdout.

## Training procedure

- **Optimiser:** AdamW, initial learning rate `1e-3`, weight decay `1e-4`, cosine
  learning-rate decay.
- **Loss:** cross-entropy over the 95-way output with label smoothing `0.05`
  by default (`--label-smoothing`; `0` disables label smoothing).
- **Default run:** 8 epochs, batch size 128, 120,000 synthetic glyphs mixed
  with EMNIST ByClass, seed 0, on MPS on Apple silicon (CUDA or CPU
  elsewhere). In mixed mode the EMNIST portion is sampled with per-sample
  weight `class_count ** -balance_power` (`--balance-power`, default `0.75`;
  `0` keeps natural class frequencies, `1` samples every present class
  equally) via a seeded `WeightedRandomSampler`; synthetic samples keep
  natural unit weights, preserving the overall source mix. Use
  `--synthetic 0` for EMNIST-only training or `--synthetic-only --synthetic N`
  for an offline run with no download.
- **Checkpoint selection:** best primary test epoch by the configured
  `--select-metric` (`top1` or `macro_f1`, default `macro_f1`) on EMNIST test
  in mixed mode or the synthetic holdout in synthetic-only mode; written
  atomically with model state, charset, and primitive metadata including the
  architecture label, data-source counts, supervised classes, fonts, label
  smoothing, selection metric/value, balance power, and synthetic holdout
  accuracy. DataLoader workers seed their NumPy/PyTorch RNGs deterministically
  from `get_worker_info()`. A JSON report next to the checkpoint records the
  selected epoch's full metrics under `best_test` (with
  `best_test_top1`/`best_test_top5`), the last epoch under `final_test`, and
  per-epoch training loss, top-1/top-5, macro F1/recall, and synthetic
  holdout metrics. Full test metrics include macro and weighted
  precision/recall/F1, per-class precision/recall/F1/support, unseen class
  characters, and the top confusion pairs.

The baseline run in this repository is local only and is not committed
(`*.pth` is ignored). Train it yourself with:

```bash
# Full-ASCII default: EMNIST ByClass + 120,000 synthetic glyphs (8 epochs)
python -m ink2text.inknet.train --output inknet_byclass.pth

# Reference Beta 0.39 residual attention run (8 epochs, batch 256; metrics above)
python -m ink2text.inknet.train --epochs 8 --batch-size 256 --output inknet_byclass.pth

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

No checkpoint is distributed in the repository. A fresh local 8-epoch mixed
run on the **Beta 0.39 residual attention architecture** (`--epochs 8
--batch-size 256 --workers 2 --device mps`, 12,000 default synthetic glyphs,
label smoothing `0.05`, seed 0; 709,932 training samples made of 697,932
EMNIST and 12,000 synthetic, 116,323 EMNIST test samples, 2,400 synthetic
holdout samples) produced:

| Epoch | Train loss | EMNIST top-1 | EMNIST top-5 | Synthetic top-1 | Synthetic top-5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.0054 | 84.22% | 99.39% | 85.00% | 99.00% |
| 2 | 0.8636 | 86.31% | 99.71% | 88.88% | 100.00% |
| 3 | 0.8321 | 86.39% | 99.74% | 90.38% | 100.00% |
| 4 | 0.8128 | 86.63% | 99.73% | 92.12% | 100.00% |
| 5 | 0.7985 | 85.93% | 99.74% | 90.62% | 100.00% |
| 6 | 0.7878 | 86.63% | 99.76% | 93.29% | 100.00% |
| 7 | 0.7795 | 86.74% | 99.77% | 92.04% | 100.00% |
| 8 | 0.7747 | **86.77%** | **99.75%** | **92.71%** | **100.00%** |

Train loss uses label smoothing `0.05`, so its scale is not directly
comparable to the earlier cross-entropy-only table. Best checkpoint: epoch 8,
selected on EMNIST test top-1 (the report's `best_test` equals `final_test`
here; the trainer always stores the selected epoch's full metrics in
`best_test` and its top-5 in `best_test_top5`). Metrics for that checkpoint
were verified directly from the saved checkpoint:

- **EMNIST ByClass (62 classes, 116,323 samples):** top-1 86.77%, top-5
  99.75%, macro precision 78.78%, macro recall 73.97%, macro F1 73.52%,
  weighted F1 85.63%. The 32 non-space punctuation/symbol classes plus space
  are unseen in this test split.
- **Synthetic holdout (94 non-space classes, 2,400 samples):** top-1 92.71%,
  top-5 100.00%, macro precision 94.28%, macro recall 92.65%, macro F1 91.47%,
  weighted F1 91.51%. Space remains geometry-only and unseen.
- **Top EMNIST confusions:** `O→0` (1,798), `1→l` (1,466), `l→1` (1,102),
  `0→O` (1,025), `I→1` (764), `u→U` (441), `c→C` (420), `m→M` (408), `s→S`
  (401), `f→F` (363). Case mismatches and narrow look-alikes dominate errors.
- **Top synthetic holdout confusions:** case pairs on the rendered fonts
  (`x→X` 25, `o→O` 21, `c→C` 18, `v→V` 18, `z→Z` 17, `w→W` 14, `s→S` 13)
  plus `.→u` (8), `I→l` (8), `I→|` (8), `l→/` (8), and `-→_` (6).

Training took about 46m27s on MPS; the report is written next to the
checkpoint as `inknet_attention_v4_8ep.report.json` (or
`inknet_byclass.report.json` with the default output name) and is ignored by
git. For comparison, the Beta 0.28 attention model's 8-epoch reference run
reached EMNIST top-1 86.68%, top-5 99.79%, macro precision 80.12%, macro recall
73.66%, macro F1 73.05%, weighted F1 85.41%, and synthetic top-1 91.79%,
macro F1 90.13%. Beta 0.39's residual blocks and label-smoothed training raise
EMNIST top-1 by 0.09 points (top-5 slips 0.04 points) while improving macro F1
by 0.47 points, weighted F1 by 0.22 points, synthetic holdout top-1 by 0.92
points, and synthetic macro F1 by 1.34 points; macro precision is 1.34 points
lower (80.12% to 78.78%) as macro recall rises 0.31 points. Remaining EMNIST
errors are dominated by tight-fit case ambiguity and look-alike pairs. The earlier
4-epoch attention-free Beta 0.27 baseline reached EMNIST top-1 86.60% and
macro F1 72.65%, and synthetic top-1 90.79% and macro F1 88.80% (synthetic
top-5 100.00%). A word-level simulation of the soft line-relative geometry
prior on 400 random 3-8 letter words built from EMNIST test glyph top-5
candidates and font-derived glyph heights raised lowercase word character
accuracy from 92.0% to 95.6% on the Beta 0.27 model and from 91.4% to 94.4% on
the Beta 0.28 model, while all-caps lines stayed unchanged; that simulation
uses rendered font heights, not real handwriting drawings.

The synthetic holdout measures rendered-font generalisation, not real
handwritten punctuation or end-to-end multi-character accuracy. Sequence
character error rate, spacing, and line breaks are measured end-to-end by the
local evaluation harness (`python -m ink2text.evaluation`; see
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
  Beta 0.40's round-cap rendering, quote-pair grouping, tiny-mark separation,
  punctuation shape cues, and raw-supported punctuation rescue reduce common
  period/comma/quote failures, but they cannot invent a punctuation class the
  raw model does not predict. Characters outside printable ASCII (including
  `≤`, `≥`, and `±`) remain outside the 95-class contract.
- **Handwriting variability:** accuracy depends on handwriting style, stroke
  thickness, letter spacing, and canvas zoom. Training augmentation covers only
  modest affine and stroke-weight variation.
- **Ambiguity:** characters such as `O/0`, `l/1/I`, `S/5`, and `Z/2` are
  inherently ambiguous in isolation. The mixed baseline additionally confuses
  lowercase and uppercase forms (`u/U`, `c/C`, `m/M`, `v/V`, `s/S`, and
  similar pairs), with very low lowercase recall for several letters because
  EMNIST uppercase classes dominate and tight-fit framing removes relative
  glyph height; Beta 0.39 still has near-zero `o` recall and single-digit
  recall for `s`, `c`, `u`, and `f` on the EMNIST test split. Beta 0.27's soft
  context model counters that bias with a large lowercase word list, prefix
  guidance, sentence-aware capital penalties, and standalone-`I`/`1`
  separation; Beta 0.28's line-relative geometry prior adds height-based case
  cues when a line mixes short x-height and full-height clusters. Both are
  soft priors, not guarantees: isolated characters (no line-height reference),
  uniform-height lines, descender-only contrasts, unusual casing, names,
  codes, and non-dictionary words can still be mis-cased or misread as digits.
  Geometry adjustments do not rewrite raw candidate confidences or automatic
  locks. Model-supported case, look-alike, and punctuation rescue requires the
  raw 95-class prediction to contain the partner or target; it never invents
  candidates.
- **Geometry thresholds:** spaces, line breaks, and character merging depend on
  gap ratios tuned to the renderer's coordinate system and need validation on
  real drawings.
- **No published weights:** the repository does not ship a trained checkpoint;
  run the training command to create one locally, or train your own and compare
  with the fresh mixed reference metrics above.
- **Beta status:** interfaces, segmentation, and accuracy can change between
  0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.28.1, 0.29, 0.30, 0.31,
  0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.40, and later versions.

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
  font files at training time (candidates include macOS print and
  handwriting-style families such as Arial, Helvetica, Verdana, Georgia,
  Times New Roman, Courier New, Menlo, Monaco, Noteworthy, Marker Felt,
  Chalkboard, Chalkduster, Bradley Hand, and Comic Sans, plus Windows
  Arial/Consolas/Times/Courier/Comic/Segoe Print and Linux DejaVu,
  Liberation, and GNU FreeFont fallbacks). Font files are not redistributed,
  but their licences differ (platform fonts, Bitstream Vera/DejaVu terms, SIL
  Open Font License, GPL with font exception, Microsoft font licences), so
  record the fonts actually used and review rasterised-glyph/weight
  licensing before publishing a checkpoint or `.mlpackage`.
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

This card describes the InkNet baseline shipped with Beta 0.40 (the Beta
0.39 residual attention architecture with 841,972 parameters and
label-smoothed training, building on the Beta 0.28 three-stage attention
model added to the Beta 0.22 4x4-pooled head, with Beta 0.28.1 decoder,
geometry, settled-lock, and Model-view fixes and Beta 0.40 decoder-only
look-alike candidate rescue plus punctuation rendering, segmentation, and
raw-supported rescue; the 64x64-to-95 contract and wire schema remain
unchanged, but checkpoints from Beta 0.38 and earlier must be retrained).
Beta 0.29 added local `.ink2text` drawing files, Beta 0.30
added local evaluation-fixture export, Beta 0.31 saved explicit manual
character locks in `.ink2text` files, Beta 0.32 added a local File > Open
Recent list of those drawings, Beta 0.33 accepts dropped `.ink2text` files on
the app window, Beta 0.34 adds the unsaved-changes prompt when closing that
window, Beta 0.35 adds File > Revert to Saved, Beta 0.36 adds File > Save a
Copy, Beta 0.37 adds File > Export Text, and Beta 0.38 maps in-place
character/range text edits to saved manual locks and local correction memory
while keeping free-form whole-text overrides distinct. Those app features do
not change the wire contract; Beta 0.39 updates the classifier architecture
and training recipe, and Beta 0.40 extends raw-supported candidate rescue to
look-alike groups and punctuation plus round-cap rendering, quote grouping,
and tiny-mark separation. Update the evaluation section with concrete mixed-class
metrics whenever a checkpoint distribution process exists, and record font
and dataset licence/provenance details in `docs/RELEASE.md` before shipping
trained weights.
