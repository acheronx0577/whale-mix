#!/usr/bin/env python3
"""Re-score ONNX variants on sealed windows whose reference score is at least --cut.

Other windows keep the reference score. Writes one predictions JSON per variant
under --out-dir. Those JSON files are score dumps and should stay out of Git.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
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
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--wav-root", type=Path, required=True)
    ap.add_argument("--onnx-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cut", type=float, default=0.05)
    ap.add_argument("--variants", default="fp32,int8_quint8,fp16")
    args = ap.parse_args()
    spec = T.spec_from_bundle(args.bundle)
    doc = json.loads(args.predictions.read_text())
    events = doc["events"]
    manifest = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    span = ((spec.window_frames - 1) * spec.hop_length + spec.n_fft) / spec.sample_rate
    del span
    selected, matrices, cursor = [], [], 0
    started = time.time()
    for index, row in enumerate(manifest, 1):
        logp = T.compute_log_spec(args.wav_root / row["relative_path"], spec, torch.device("cpu"))
        starts = window_starts(logp.shape[1], spec)
        for start in starts:
            event = events[cursor]
            if event["score"] >= args.cut:
                selected.append(cursor)
                matrices.append(np.ascontiguousarray(logp[:, start:start + spec.window_frames]))
            cursor += 1
        if index % 20 == 0:
            print("spec", index, len(manifest), cursor, len(selected), round(time.time() - started), flush=True)
    if cursor != len(events):
        raise SystemExit(f"window count {cursor} != predictions {len(events)}")
    matrix = ((np.stack(matrices)[:, None].astype(np.float32)) - T.INPUT_MEAN) / T.INPUT_STD
    print("selected", matrix.shape, flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.variants.split(","):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(args.onnx_dir / f"whalemix_{name}.onnx"), options, providers=["CPUExecutionProvider"])
        t0 = time.time()
        out = np.concatenate([
            session.run(None, {"spectrogram": matrix[i:i + 64]})[0] for i in range(0, len(matrix), 64)
        ]).ravel()
        hybrid = [dict(event) for event in events]
        for j, event_index in enumerate(selected):
            hybrid[event_index]["score"] = float(out[j])
        payload = dict(doc)
        payload["events"] = hybrid
        payload["system"] = f"whale-mix-onnx-{name}-hybrid"
        (args.out_dir / f"predictions_hybrid_{name}.json").write_text(json.dumps(payload))
        reference = np.array([events[event_index]["score"] for event_index in selected])
        print(name, "done", round(time.time() - t0), "s; max abs", float(np.abs(out - reference).max()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
