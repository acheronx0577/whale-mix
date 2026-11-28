#!/usr/bin/env python3
"""Build the human-label spec cache (frames-major float32, same layout as train_v4)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune_r1 as R


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()
    spec = R.H.T.spec_from_bundle(args.bundle)
    files = json.loads(args.labels.read_text())["files"]
    meta = R.human_cache(files, args.cache, spec, None)
    print("files", len(meta), "frames", sum(item["n_frames"] for item in meta.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
