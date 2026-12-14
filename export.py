"""Legacy ONNX export helper.

The unified app now handles this itself:

    python charnet_studio.py --export-onnx
    python charnet_studio.py --export-onnx my_model.onnx

This file is kept as a tiny compatibility wrapper.
"""

import sys
from pathlib import Path

import torch

from charnet_studio import APP_DIR, export_onnx, load_model


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else APP_DIR / "charnet32.onnx"

    model = load_model(torch.device("cpu"))
    if model is None:
        raise SystemExit("charnet32.pth not found; train a model first.")

    export_onnx(model, output)
    print(f"Exported {output}")


if __name__ == "__main__":
    main()
