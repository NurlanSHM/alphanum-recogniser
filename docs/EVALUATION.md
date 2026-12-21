# Local handwriting evaluation harness

`ink2text.evaluation` scores labelled local handwriting fixtures through the
same whole-canvas recognition pipeline used by the bridge and the native Core
ML app. It is fully offline: fixtures and reports stay on disk, nothing is
uploaded, and no sample data is committed.

The harness is a regression tool, not a training script. It answers three
questions on your own local drawings:

1. How accurately does the current engine transcribe a labelled set?
2. Did a change regress character error rate, spacing, or line breaks?
3. Do the Python (`Engine`) and native Core ML (`InkNativeEngine`) pipelines
   produce the same text?

## Privacy

Fixture files contain your handwriting coordinates and expected text, and
reports contain expected and recognised text. Keep both out of git: store
fixtures outside the repository or in the ignored `data/` directory, and name
reports `*.report.json` (ignored) or write them outside the repository. The
test suite generates its own synthetic fixtures in temporary directories.

## Fixture format

A fixture file is UTF-8 JSON Lines (`.jsonl`). Each non-empty line is one
whole-canvas document. Blank lines are ignored.

```json
{
  "id": "synthetic-h",
  "expected": "H",
  "document": {
    "protocol": 1,
    "canvas": {"width": 400, "height": 300},
    "brush": {"size": 6},
    "strokes": [
      {"id": "left", "width": 6, "points": [[10, 10], [10, 90]]},
      {"id": "right", "width": 6, "points": [[50, 10], [50, 90]]},
      {"id": "bar", "width": 6, "points": [[10, 50], [50, 50]]}
    ]
  },
  "tags": ["synthetic"],
  "source": "local notebook",
  "notes": "optional free-form metadata"
}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `expected` | yes | Ground-truth text: printable ASCII (`0x20`-`0x7E`) plus `\n` for line breaks. Tabs and other characters are rejected. |
| `document` | yes | One protocol-1 document object (canvas, brush, strokes), validated with the normal document limits. |
| `id` | no | Non-empty unique fixture id. Defaults to `fixture-0001`, `fixture-0002`, ... by record order. |
| `tags` | no | Array of strings copied into the report for slicing later. |
| `source` | no | Free-form provenance string for your local notes. |
| `notes` | no | Free-form notes. |

Unknown fixture fields are rejected so typos fail fast. Each fixture's
document is isolated by replacing `document_id` with the fixture id and using a
fresh, correction-free engine state; `corrections.json` is never read or
written by the harness.

Spaces are not typed in the expected string's coordinate system: write `"Hi
there"` and let segmentation infer the space between `i` and `t` from stroke
geometry. A newline in `expected` corresponds to a separate line band on the
canvas.

In the macOS app, **File > Export Evaluation Fixture…** saves the current
drawing and the text shown in the text panel (live recognition or local edit)
as one fixture line. The record carries a unique `app-…` id, the
`app-export` tag, source `Ink2Text macOS app`, and the current protocol-1
document; expected text is validated before the save panel opens. Keep the
exported `.jsonl` file and any reports outside git.

## Running an evaluation

Evaluate a checkpoint with the Python engine (torch is imported lazily only
for this path, after the fixture file is loaded):

```bash
python -m ink2text.evaluation samples.jsonl \
  --checkpoint inknet_byclass.pth \
  --report eval.report.json
```

Evaluate the exported Core ML model with the native engine:

```bash
# Build the helper once (from apps/Ink2Text)
swift build --product ink2text-native-eval

python -m ink2text.evaluation samples.jsonl \
  --native-eval auto \
  --model inknet_byclass.mlpackage \
  --report native.report.json
```

`--native-eval auto` searches the local Swift build products; pass an explicit
path instead of `auto` to run a helper built elsewhere. `--model` is required
with `--native-eval` and must point at an existing `.mlpackage`, compiled
`.mlmodelc`, or bundle directory loadable by Core ML.

Run both engines in one pass to check Python/native parity on every fixture:

```bash
python -m ink2text.evaluation samples.jsonl \
  --checkpoint inknet_byclass.pth \
  --native-eval auto \
  --model inknet_byclass.mlpackage \
  --report eval.report.json
```

Recognition options mirror the app and bridge: `--top-k`, `--lock-threshold`,
`--stable-frames`, `--context` / `--no-context`, `--space-ratio`,
`--char-gap-ratio`, and `--line-gap-ratio`. Defaults match
`RecognitionOptions` / `InkRecognitionOptions`.

The Makefile provides a shortcut:

```bash
make eval FIXTURES=/path/to/samples.jsonl \
  CHECKPOINT=inknet_byclass.pth \
  EVAL_ARGS="--native-eval auto --model inknet_byclass.mlpackage"
```

### Output and exit codes

By default the CLI prints a concise summary: whole-string exact match,
character accuracy/CER, macro and weighted F1, spacing and line-break F1,
top confusions, non-exact fixtures (with warnings), parity, and baseline
comparison. `--report PATH` writes the full JSON report atomically;
`--json` prints that JSON to stdout instead of the summary. `--show-classes`
adds per-class precision/recall/F1 for classes with support.

Exit codes:

- `0` — evaluation completed and every requested gate passed.
- `1` — a baseline regression (`--baseline`) failed, or parity mismatches
  exceeded `--max-parity-mismatches` (default `0`).
- `2` — invalid arguments, malformed fixtures, missing model/checkpoint, or a
  native helper failure.

## Report schema

Reports are versioned by `schema` (currently `1`) and include `tool`,
harness `version`, `created` UTC timestamp, `fixtures` path, `fixture_ids`,
`count`, `engine` (`python-torch` or `native-coreml`), `options`, `metrics`,
and per-fixture `results`. When the other engine runs, the report also carries
a `native` section (its engine name, model path, metrics, results) and a
`parity` section. A baseline comparison is under `baseline`.

`metrics` fields:

| Field | Meaning |
| --- | --- |
| `count` | Number of fixtures scored. |
| `characters` / `predicted_characters` | Total code points in the expected/predicted strings, including spaces and newlines. |
| `distance` | Total Levenshtein edits (substitutions, insertions, deletions) across all fixtures, including spaces and newlines. |
| `cer` | `distance / characters` (with empty-reference handling); lower is better. |
| `character_accuracy` | `1 - cer`; higher is better (not clamped, so insertions can make it negative). |
| `exact_match` / `exact_match_rate` | Fixtures whose predicted text exactly equals `expected`. |
| `classes_evaluated` / `classes_unseen` | Number/list of printable ASCII classes with zero vs. non-zero support. |
| `macro_precision`, `macro_recall`, `macro_f1` | Unweighted mean over classes with support > 0. |
| `weighted_precision`, `weighted_recall`, `weighted_f1` | Support-weighted mean over classes with support > 0. |
| `per_class` | All 95 printable ASCII classes (including space, excluding newline) with `support`, `predicted`, `matched`, `precision`, `recall`, `f1`. |
| `confusions` | Top substitutions `{expected, predicted, count}` sorted by count then pair; includes newline substitutions. |
| `spacing` | Space prediction as a binary signal: `expected`, `predicted`, `matched`, `precision`, `recall`, `f1`. |
| `line_breaks` | Newline prediction as a binary signal with the same fields. |
| `line_count_exact` / `line_count_exact_rate` | Fixtures with the same number of newlines as expected. |

Character alignment is deterministic Levenshtein alignment; a position counts
as matched only when the expected and predicted characters are identical and
aligned. Space counts as a normal printable ASCII class for per-class metrics
and as a geometry signal in `spacing`; newline is tracked only in
`line_breaks` and `line_count_exact` (not in `per_class` or macro F1).

`parity` compares per-fixture predicted text between Python and native Core ML:
`count`, `exact`, `exact_rate`, `mismatch_count`, `character_edit_distance`,
`mismatches` (`id`, `python`, `native`, `distance`, truncated to
`--parity-mismatch-limit`), and `mismatches_truncated`. The CLI fails when
`mismatch_count > --max-parity-mismatches`.

## Baseline regression checks

Save a known-good report (for example from `main`), then compare a new run:

```bash
python -m ink2text.evaluation samples.jsonl \
  --checkpoint inknet_byclass.pth \
  --report current.report.json \
  --baseline eval.report.json \
  --baseline-tolerance 0.0
```

The comparison first checks that both reports cover the exact same sorted set
of fixture ids; a changed dataset is reported as a regression rather than
silently comparing different data. It then checks these metrics:

- lower is better: `cer`
- higher is better: `character_accuracy`, `exact_match_rate`, `macro_f1`,
  `weighted_f1`, `spacing.f1`, `line_breaks.f1`

A regression is any metric worse than the baseline by more than
`--baseline-tolerance` (`0` by default). Any regression or fixture-set mismatch
marks `baseline.ok` false and makes the CLI exit `1`.

## Tests and boundaries

- `tests/test_evaluation.py` covers fixture validation, metric math (CER,
  per-class, spacing, line breaks, confusions), baseline gating, Python engine
  evaluation with a fake classifier, native-helper invocation and parity, CLI
  reports, and exit codes using synthetic fixtures only.
- `InkNativeEvaluationTests` in `apps/Ink2Text/Tests/Ink2TextNativeTests/`
  cover fixture decoding and the native evaluator's JSONL output.
- `apps/Ink2Text/Sources/Ink2TextNativeEval/` is the headless
  `ink2text-native-eval` executable; `InkNativeEvaluation` holds the shared
  Swift evaluation code.
- `ink2text/evaluation.py` is torch-free at import time; it only imports
  `TorchClassifier` lazily when `--checkpoint` is requested, so the module
  boundary tests allow it alongside recognition and bridge code.
- CI builds `ink2text-native-eval` and runs the Python and Swift test suites.

Real-handwriting samples are not bundled. Build a local fixture set from your
own drawings with **File > Export Evaluation Fixture…** in the macOS app (or a
short script that saves protocol-1 documents next to their intended text) and
keep it local.
