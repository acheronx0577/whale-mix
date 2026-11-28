#!/usr/bin/env python3
"""CPU microbenchmark for one ONNX file. Windows come from a float32 .npy of shape (N, 1, 52, 100)."""
import argparse
import json
import resource
import time

import numpy as np
import onnxruntime as ort


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--windows", required=True, help="npy array, shape (N, 1, 52, 100)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    windows = np.load(args.windows)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(args.model, options, providers=["CPUExecutionProvider"])
    n = 64 if args.batch == 1 else 512
    sample = windows[:n]
    for i in range(0, min(n, 8 * args.batch), args.batch):
        session.run(None, {"spectrogram": sample[i:i + args.batch]})
    started = time.perf_counter()
    counted = 0
    for i in range(0, n, args.batch):
        session.run(None, {"spectrogram": sample[i:i + args.batch]})
        counted += len(sample[i:i + args.batch])
    elapsed = time.perf_counter() - started
    print(json.dumps({
        "model": args.model,
        "batch": args.batch,
        "windows": counted,
        "sec": round(elapsed, 3),
        "win_per_s": round(counted / elapsed, 1),
        "ms_per_call": round(elapsed / (counted / args.batch) * 1000, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
