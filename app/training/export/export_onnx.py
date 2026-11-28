#!/usr/bin/env python3
"""Export a Whale-Mix checkpoint to ONNX (fp32, opset 18, dynamic batch)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
_TRAINING = Path(os.environ.get("WHALEMIX_TRAINING_SRC", _HERE.parents[1]))
_SCRIPTS = Path(os.environ.get("WHALEMIX_SCRIPTS", _TRAINING / "whale_mix"))
sys.path[:0] = [str(_SCRIPTS), str(_TRAINING)]
import train_v4 as T  # noqa: E402
from model_v2 import WhaleMixV2  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bins", type=int, default=52)
    ap.add_argument("--frames", type=int, default=100)
    args = ap.parse_args()
    model = WhaleMixV2()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    info = T.export_onnx(model, args.out, args.bins, args.frames)
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
