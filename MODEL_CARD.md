# Model Card: CharNet32

## Model details

- **Name:** CharNet32
- **Task:** Single-character classification
- **Architecture:** Three convolutional blocks followed by a classifier head
  with a 1024-dimensional flattened feature vector, a 128-unit hidden layer,
  and 47 output logits
- **Input:** 32x32 grayscale image, normalised with EMNIST mean/std
- **Output:** Top-5 character predictions with softmax confidences
- **Framework:** PyTorch / torchvision

## Intended use

CharNet Studio is intended as a local desktop demonstration and learning tool
for handwriting recognition. It is useful for:

- exploring how a small CNN classifies handwritten characters
- inspecting activations and learned connections
- experimenting with training settings and correction prototypes
- exporting a simple ONNX model for visualisation or prototyping

## Out-of-scope use

This model is not intended for:

- production OCR or document digitisation
- security-sensitive verification or identity decisions
- multi-character words, lines, or pages
- recognising character sets outside EMNIST Balanced
- making high-stakes decisions without human review

## Training data

The model is trained on the **EMNIST Balanced** split:

- 112,800 training images
- 18,800 test images
- 47 classes: digits, uppercase letters, and the distinguishable lowercase
  letters

EMNIST merges visually similar upper- and lowercase forms. For example, some
lowercase letters are represented by their uppercase counterparts. The model
therefore does not provide full case-sensitive recognition.

## Evaluation

The repository does not ship pretrained weights, so accuracy depends on the
training run and hardware. A locally trained checkpoint reached approximately
89.4% accuracy on the EMNIST Balanced test split.

Epoch selection currently uses test accuracy. That makes the reported number
slightly optimistic; a dedicated validation split would provide a cleaner
estimate.

## Limitations

- **Single-character input only.** The preprocessing pipeline expects one
  centred glyph.
- **Case ambiguity.** EMNIST Balanced merges several upper/lowercase forms.
- **Dataset bias.** Handwriting styles, writing instruments, and character
  distributions in EMNIST may not match real-world inputs.
- **Correction prototypes are model-specific.** They live in the feature space
  of the checkpoint that created them and may become stale after retraining or
  loading different weights.
- **Concurrency.** The desktop app can run inference while training uses the
  same accelerator; there is no explicit device lock.
- **Local demo scope.** Error handling and deployment hardening are appropriate
  for a desktop demo, not a hosted service.

## Ethical considerations

Handwriting recognition can reflect biases in its training data. Predictions
should be treated as suggestions, especially for user-generated content or
situations where a recognition error could cause harm. Do not use the model to
infer sensitive attributes about a person.

## Maintenance

The project is maintained on a best-effort basis. See
[CONTRIBUTING.md](CONTRIBUTING.md) for development and reporting guidance.
