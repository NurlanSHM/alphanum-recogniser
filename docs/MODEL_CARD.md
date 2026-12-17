# Model Card: InkNet (Beta 0.18 baseline)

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
  stages, channels 32 -> 64 -> 128, batch norm, ReLU) followed by dropout,
  a 256-unit hidden layer, and the 95-class linear output. About 2.26 million
  parameters.
- **Framework:** PyTorch for training and local inference; ONNX export with
  normalisation and softmax in the graph (opset 17, input `image_0_1`
  `[N, 1, 64, 64]`, output `probabilities` `[N, 95]`).
- **Source:** [`ink2text/inknet/model.py`](../ink2text/inknet/model.py) and
  [`ink2text/inknet/train.py`](../ink2text/inknet/train.py).

The deployment contract is whole-canvas. Canvas strokes are segmented by
`ink2text/recognition/segment.py` into lines and character clusters, each
cluster is rendered to a centred 64x64 crop by
`ink2text/recognition/render.py`, and the classifier scores those crops. Space
is inferred from horizontal gaps and newlines from separate line bands; neither
is a model class. `ink2text/recognition/decode.py` combines candidate
probabilities with context priors and locks stable characters at or above 95%
confidence.

## Training data

- **Dataset:** EMNIST ByClass (IDX files downloaded at training time into
  `data/EMNIST/raw/`; not committed).
- **Supervised classes:** 62: digits, upper-case letters, and lower-case
  letters. Each label is mapped into its matching slot in the 95-character ASCII
  output space.
- **Unsupervised output slots:** 33 punctuation and symbol slots have no
  training labels in Beta 0.18, including space. They remain in the fixed
  output layer for compatibility with the 95-class contract.
- **Preprocessing:** each EMNIST glyph is cropped to its ink, scaled to fit
  with 2 px padding, resampled with Lanczos, centred by pixel mass, and
  normalised to `[0, 1]`. This mirrors the renderer's crop framing.
- **Augmentation:** random affine rotation, translation, scale, shear, and
  stroke-weight variation (max/min filter or light Gaussian blur). No
  horizontal flips.
- **Split:** EMNIST ByClass train and test splits as published.

## Training procedure

- **Optimiser:** AdamW, initial learning rate `1e-3`, weight decay `1e-4`, cosine
  learning-rate decay.
- **Loss:** cross-entropy over the 95-way output.
- **Default run:** 4 epochs, batch size 256, seed 0, on MPS on Apple silicon
  (CUDA or CPU elsewhere).
- **Checkpoint selection:** best test top-1 epoch; written atomically with model
  state, charset, and metadata. A JSON report next to the checkpoint records
  overall top-1/top-5, training loss, and per-class top-1 accuracy.

The baseline run in this repository is local only and is not committed
(`*.pth` is ignored). Train it yourself with:

```bash
python -m ink2text.inknet.train --epochs 4 --batch-size 256 --output inknet_byclass.pth
```

## Evaluation

Official metrics are computed on the EMNIST ByClass test split with test
augmentation disabled. Beta 0.18 reports top-1 and top-5 accuracy across the 62
labelled classes and per-class top-1 accuracy in the JSON report.

No checkpoint is distributed in the repository. For reference, a local 4-epoch
run (`batch_size=256`, `lr=1e-3`, `weight_decay=1e-4`, seed 0, MPS) produced:

| Epoch | Train loss | Test top-1 | Test top-5 |
| --- | --- | --- | --- |
| 1 | 0.5999 | 84.59% | 99.51% |
| 2 | 0.4560 | 85.82% | 99.62% |
| 3 | 0.4180 | **86.65%** | **99.73%** |
| 4 | 0.3921 | 86.25% | 99.73% |

Best checkpoint: epoch 3, evaluated on 116,323 test samples. Training took about
25 minutes. These numbers cover the 62 supervised classes only and are not a
claim about punctuation, symbols, or end-to-end multi-character accuracy on
real handwriting. Confusion matrices, sequence character error rate, and
symbol-class accuracy are planned for later milestones.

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

- **Partial supervision:** punctuation and symbols (33 of the 95 output slots)
  are untrained; predictions involving them are unreliable in Beta 0.18.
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
  0.18, 0.19, and later versions.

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

This card describes the Beta 0.18 InkNet baseline. Update the evaluation
section with concrete metrics whenever a checkpoint distribution process exists,
and record licence/provenance details before shipping trained weights.
