#!/usr/bin/env python3
"""Build a real-window parity matrix from a few sealed files.

Writes a float32 npy of shape (N, 1, 52, 100), already normalized with (x + 11) / 2.7.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve()
_TRAINING = Path(os.environ.get("WHALEMIX_TRAINING_SRC", _HERE.parents[1]))
_SCRIPTS = Path(os.environ.get("WHALEMIX_SCRIPTS", _TRAINING / "whale_mix"))
sys.path[:0] = [str(_SCRIPTS), str(_TRAINING)]
import train_v4 as T  # noqa: E402
from whalemix_training.preprocess import window_starts  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--wav-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    spec = T.spec_from_bundle(args.bundle)
    manifest = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    chosen = (
        [row for row in manifest if "DCLDE" in row["relative_path"]][:1]
        + [row for row in manifest if "ONR" in row["relative_path"]][:1]
        + [row for row in manifest if "OOI" in row["relative_path"]][5:6]
        + [row for row in manifest if "mb01" in row["relative_path"]][::28][:3]
    )
    windows = []
    for row in chosen:
        logp = T.compute_log_spec(args.wav_root / row["relative_path"], spec, torch.device("cpu"))
        starts = window_starts(logp.shape[1], spec)
        idx = starts[::max(1, len(starts) // 400)][:400]
        for start in idx:
            windows.append(logp[:, start:start + spec.window_frames])
    matrix = ((np.stack(windows)[:, None].astype(np.float32)) - T.INPUT_MEAN) / T.INPUT_STD
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, matrix)
    print("real windows", matrix.shape, float(matrix.min()), float(matrix.max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
