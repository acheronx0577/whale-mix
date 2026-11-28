#!/usr/bin/env python3
"""Build spec-cache entries for the WAVs in a directory (train_v4.compute_log_spec).

Usage: spec_batch.py WAV_DIR CACHE_DIR BUNDLE [--device cuda|cpu]
BUNDLE is the Light v1 bundle directory. WHALEMIX_SPEC_DEVICE overrides --device.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
sys.path.insert(0, os.environ.get("WHALEMIX_TRAINING_SRC", str(THIS.parent)))

import torch
import train_v4 as T


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit("usage: spec_batch.py WAV_DIR CACHE_DIR BUNDLE [--device cuda|cpu]")
    wav_dir, cache_dir, bundle = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    device_name = os.environ.get("WHALEMIX_SPEC_DEVICE", "cuda")
    if "--device" in sys.argv:
        device_name = sys.argv[sys.argv.index("--device") + 1]
    spec = T.spec_from_bundle(bundle)
    wavs = sorted(wav_dir.glob("*.wav"))
    meta = T.precompute_specs(wavs, cache_dir, spec, torch.device(device_name), transpose=True)
    missing = [w.stem for w in wavs if w.stem not in meta]
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
