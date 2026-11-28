#!/usr/bin/env python3
"""Compare fp32 / fp16 / dynamic int8 ONNX against a PyTorch checkpoint on one window matrix."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

_HERE = Path(__file__).resolve()
_TRAINING = Path(os.environ.get("WHALEMIX_TRAINING_SRC", _HERE.parents[1]))
_SCRIPTS = Path(os.environ.get("WHALEMIX_SCRIPTS", _TRAINING / "whale_mix"))
sys.path[:0] = [str(_SCRIPTS), str(_TRAINING)]
from model_v2 import ProbabilityHead, WhaleMixV2  # noqa: E402


def run(path: Path, windows: np.ndarray, batch: int, threads: int = 4) -> np.ndarray:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return np.concatenate([
        session.run(None, {"spectrogram": windows[i:i + batch]})[0]
        for i in range(0, len(windows), batch)
    ]).ravel()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True, help="fp32 ONNX to compare and to quantize")
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    windows = np.load(args.windows)
    model = WhaleMixV2()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    model.eval()
    head = ProbabilityHead(model).eval()
    with torch.no_grad():
        reference = np.concatenate([
            head(torch.from_numpy(windows[i:i + 128])).numpy() for i in range(0, len(windows), 128)
        ]).ravel()
    for batch in (1, 3, 64):
        out = run(args.onnx, windows, batch)
        print("fp32 batch", batch, "max abs diff vs torch", float(np.abs(out - reference).max()))
    for name, weight in (("int8_qint8", "QInt8"), ("int8_quint8", "QUInt8")):
        dest = args.out_dir / f"whalemix_{name}.onnx"
        try:
            quantize_dynamic(str(args.onnx), str(dest), weight_type=getattr(QuantType, weight))
            out = run(dest, windows, 64)
            print(name, "max abs diff", float(np.abs(out - reference).max()), "mean", float(np.abs(out - reference).mean()))
        except Exception as exc:
            print(name, "FAILED", repr(exc)[:300])
    try:
        from onnxconverter_common import float16
        converted = float16.convert_float_to_float16(onnx.load(args.onnx), keep_io_types=True)
        dest = args.out_dir / "whalemix_fp16.onnx"
        onnx.save(converted, dest)
        out = run(dest, windows, 64)
        print("fp16 max abs diff", float(np.abs(out - reference).max()), "mean", float(np.abs(out - reference).mean()))
    except Exception as exc:
        print("fp16 FAILED", repr(exc)[:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
