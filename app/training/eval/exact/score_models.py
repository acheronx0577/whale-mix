#!/usr/bin/env python3
"""Exact-key 1024-point sweep plus the 0.897 operating point."""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
_TRAINING = Path(os.environ.get("WHALEMIX_TRAINING_SRC", _HERE.parents[2]))
_SCRIPTS = Path(os.environ.get("WHALEMIX_SCRIPTS", _TRAINING / "whale_mix"))
sys.path[:0] = [str(_SCRIPTS), str(_TRAINING)]
from whalemix_training.metrics import (  # noqa: E402
    MatchRule, precision_recall_sweep, sweep_average_precision,
    reviewed_exposure, _centre_in, label_metrics,
)

RULE = MatchRule()
LIGHT = 0.897
LIGHT_R = 0.7547169811320755


def load_preds(path: Path):
    preds = json.loads(path.read_text())["events"]
    for p in preds:
        p.setdefault("channel", 0)
        p.setdefault("label", "blue_a")
    return preds


def pack_sweep(pt, n, rh):
    return {
        "threshold": pt["threshold"],
        "tp": pt["tp"],
        "fp": pt["fp"],
        "fn": n - pt["tp"],
        "precision": pt["precision"],
        "recall": pt["recall"],
        "f1": pt["f1"],
        "fa_per_h": pt["fp"] / rh,
        "source": "ap-sweep-v2 max_thresholds=1024",
    }


def pack_op(m, rh):
    p, r = m["precision"] or 0.0, m["recall"] or 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "threshold": m["threshold"],
        "tp": m["tp"],
        "fp": m["fp"],
        "fn": m["fn"],
        "precision": p,
        "recall": r,
        "f1": f1,
        "fa_per_h": m["fp"] / rh,
        "unreviewed_detections": m.get("unreviewed_detections"),
        "reviewed_hours_from_metrics": m.get("reviewed_hours"),
        "source": "label_metrics at exact threshold",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", type=Path, required=True, help="JSON object with fn_events")
    ap.add_argument("--reviewed", type=Path, default=_HERE.parent / "reviewed_exact_v1.json")
    ap.add_argument("--out-dir", type=Path, default=_HERE.parent)
    ap.add_argument("--predictions", action="append", required=True, help="NAME=predictions.json (repeatable)")
    args = ap.parse_args()
    models = {item.split("=", 1)[0]: Path(item.split("=", 1)[1]) for item in args.predictions}
    t_all = time.time()
    truth = json.loads(args.truth.read_text())["fn_events"]
    rev = json.loads(args.reviewed.read_text())
    n = len(truth)
    spans, rh, bg = reviewed_exposure(truth, rev, "blue_a")
    in_scope = lambda p: _centre_in(p, spans)
    print(f"truth={n} reviewed_h={rh:.10f} bg_h={bg:.10f}", flush=True)
    out = {
        "protocol": "event-match-v1 / ap-sweep-v2 (AP_MAX_THRESHOLDS=1024), reviewed_exact_v1",
        "truth_events": n,
        "reviewed_hours_key": rh,
        "reviewed_background_hours_key": bg,
        "official_reviewed_hours": 522.4913538888889,
        "ap_method_note": (
            "ap-sweep-v2 default 1024 points: 2015 v1 AP=0.69684361 vs official 0.70224637 (gap -0.00540). "
            "Full unique-score sweep (249937 pts) AP=0.70401937 (gap +0.00177). Official 0.7022 was not reproduced; "
            "residual reviewed time is +155 s (0.008%). Light v1 predictions were not available for a local recheck. "
            "Model APs below use the same 1024 method as the official code default."
        ),
        "models": {},
    }
    out_dir = args.out_dir
    for name, path in models.items():
        preds = load_preds(path)
        t0 = time.time()
        points = precision_recall_sweep(truth, preds, RULE, in_scope, max_thresholds=1024)
        for pt in points:
            P = pt["tp"] / (pt["tp"] + pt["fp"]) if pt["tp"] + pt["fp"] else 0.0
            R = pt["tp"] / n
            pt["precision"], pt["recall"] = P, R
            pt["f1"] = 2 * P * R / (P + R) if P + R else 0.0
        ap = sweep_average_precision(points, n)
        dt = time.time() - t0
        best = max(points, key=lambda q: q["f1"])
        elig = [q for q in points if q["recall"] >= LIGHT_R]
        matched = max(elig, key=lambda q: q["threshold"]) if elig else None
        print(f"{name} sweep AP={ap:.6f} matched={matched} best={best} secs={dt:.1f}", flush=True)
        t1 = time.time()
        m897 = label_metrics(truth, preds, "blue_a", 0.0, RULE, LIGHT, reviewed=rev)
        print(f"{name} @0.897 {pack_op(m897, rh)} secs={time.time()-t1:.1f}", flush=True)
        rec = {
            "average_precision_mt1024": ap,
            "sweep_secs": round(dt, 1),
            "at_0.897": pack_op(m897, rh),
            "matched_recall": pack_sweep(matched, n, rh) if matched else None,
            "best_f1_descriptive": pack_sweep(best, n, rh),
        }
        out["models"][name] = rec
        (out_dir / f"score_{name}_exact.json").write_text(json.dumps(rec, indent=1))
    (out_dir / "score_models_exact.json").write_text(json.dumps(out, indent=1))
    print(f"wrote score_models_exact.json total_secs={time.time()-t_all:.1f}", flush=True)


if __name__ == "__main__":
    main()
