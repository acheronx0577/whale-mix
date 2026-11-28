#!/usr/bin/env python3
"""Copy the selected Whale-Mix checkpoint aside and write FINAL.md next to it.

Weights stay out of Git. FINAL.md records the hash and the full-val numbers stored
in the checkpoint; it does not embed machine paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True, help="training run directory (checkpoints/best_full.pt)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stubs", type=Path, required=True, help="directory of stub wav names that were included")
    ap.add_argument("--train-log", type=Path, default=None, help="optional training log to name in FINAL.md")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    now = time.strftime("%F %T %Z")
    src = args.run_dir / "checkpoints" / "best_full.pt"
    if not src.is_file():
        (args.out_dir / "DONE_FAILED").write_text(f"{now}: no best_full.pt in {src.parent}\n")
        raise SystemExit(1)
    payload = torch.load(src, map_location="cpu", weights_only=False)
    full_val = payload["full_val"]
    dest = args.out_dir / "final.pt"
    dest.write_bytes(src.read_bytes())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    stems = sorted(p.stem for p in args.stubs.glob("*.wav"))
    by_year: dict[str, int] = {}
    for stem in stems:
        parts = stem.split("-")
        year = parts[1][:4] if len(parts) > 1 else "unknown"
        by_year[year] = by_year.get(year, 0) + 1
    index_path = args.run_dir / "index-stats.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {}
    log_note = args.train_log.name if args.train_log else "not recorded"
    lines = [
        "# Whale-Mix",
        "",
        f"Generated: {now}",
        "",
        f"- Checkpoint: `final.pt` (from `best_full.pt`, selected {payload.get('selected_from')} @ update {payload.get('update')})",
        (
            f"- Full-val (all val-day windows of every included file, n={full_val['n']:,}, "
            f"silver positives {full_val['silver_pos']:,}): "
            f"**PR-AUC {full_val['pr_auc_silver_0.7']:.4f}, ROC {full_val['roc_auc_silver_0.7']:.4f}**, "
            f"best F1 {full_val['thresholds']['best_f1']['f1']:.4f}"
        ),
        f"- sha256: `{digest}`",
        "",
        "## Config",
        "- ConvNeXt + BiGRU student (18.27M params), distilled from MBARI Blue A soft scores",
        "- +7.5 s label offset, SpecAugment mean-fill, (x+11)/2.7 input norm; soft targets, pos_weight 1; bf16 + channels_last",
        "- Trained on 2015-2026 data. 90,000 updates max (cosine), batch 128, lr 3e-4, val every 2,500 on a fixed 120k subset",
        f"- Train log name: {log_note}",
        "",
        "## Data",
        f"- Files included: {len(stems)} (2015 plus an evenly spread sample of later years): per year {dict(sorted(by_year.items()))}",
        f"- Index: {index}",
        "- Val split = day-of-month % 7 == 0. Light v1 hard-negative mining only exists for 2015.",
        "",
        "Weights are published as a GitHub Release asset (see Releases), not committed here.",
        "",
    ]
    (args.out_dir / "FINAL.md").write_text("\n".join(lines))
    (args.out_dir / "DONE").write_text(f"{now}\n")
    print("Whale-Mix final ok", digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
