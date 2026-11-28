#!/usr/bin/env python3
"""Apply the LORO-chosen threshold once to sealed Whale-Mix predictions. Do not use this run to pick the threshold."""
from __future__ import annotations
import json, sys, time
from pathlib import Path

import os
_HERE = Path(__file__).resolve()
sys.path.insert(0, os.environ.get("WHALEMIX_TRAINING_SRC", str(_HERE.parents[2])))
from whalemix_training.metrics import MatchRule, label_metrics, reviewed_exposure

RULE = MatchRule()
THR_CHOSEN = 0.16977974772453308  # macro_min_R75 on all 3 calib recorders (fixed norm, full data)
THR_REF = 0.37799978256225586      # Whale-Mix sealed matched-recall point (comparison only)
LIGHT_R = 0.7547169811320755

def pack(m, rh, thr, note):
    p, r = m["precision"] or 0.0, m["recall"] or 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "note": note,
        "threshold": thr,
        "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
        "precision": p, "recall": r, "f1": f1,
        "fa_per_h": m["fp"] / rh,
        "unreviewed_detections": m.get("unreviewed_detections"),
        "reviewed_hours_from_metrics": m.get("reviewed_hours", rh),
        "source": "label_metrics at exact threshold, reviewed_exact_v1",
    }

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--reviewed", type=Path, default=_HERE.parents[2] / "eval" / "exact" / "reviewed_exact_v1.json")
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=_HERE / "sealed_chosen_macro_min_R75.json")
    args = ap.parse_args()
    t0 = time.time()
    truth = json.loads(args.truth.read_text())["fn_events"]
    rev = json.loads(args.reviewed.read_text())
    preds = json.loads(args.predictions.read_text())["events"]
    for p in preds:
        p.setdefault("channel", 0)
        p.setdefault("label", "blue_a")
    n = len(truth)
    spans, rh, bg = reviewed_exposure(truth, rev, "blue_a")
    print(f"truth={n} reviewed_h={rh:.10f} preds={len(preds)}", flush=True)
    out = {
        "protocol": "event-match-v1, reviewed_exact_v1; threshold locked on calib LORO, applied once",
        "chosen": {
            "input_norm": "fixed (x+11)/2.7",
            "rule": "macro_min_R75",
            "threshold": THR_CHOSEN,
            "calib_r75": {
                "CCES_1208791071": 0.35425713658332825,
                "HYDBBA106": 0.16977974772453308,
                "CINMS18B": 0.21480801701545715,
            },
            "target_recall": LIGHT_R,
        },
        "truth_events": n,
        "reviewed_hours_key": rh,
        "ops": {},
    }
    for thr, note in (
        (THR_CHOSEN, "chosen macro_min_R75 locked on 3 calib recorders"),
        (THR_REF, "reference only: Whale-Mix sealed matched-recall OP, not re-selected"),
        (0.897, "reference only: Light v1 locked threshold"),
    ):
        t1 = time.time()
        m = label_metrics(truth, preds, "blue_a", 0.0, RULE, thr, reviewed=rev)
        rec = pack(m, rh, thr, note)
        rec["secs"] = round(time.time() - t1, 2)
        out["ops"][note.split(":")[0][:40]] = rec
        print(f"thr={thr:.6f} P={rec['precision']*100:.2f} R={rec['recall']*100:.2f} F1={rec['f1']*100:.2f} FA/h={rec['fa_per_h']:.3f} tp={rec['tp']} fp={rec['fp']} fn={rec['fn']} unrev={rec['unreviewed_detections']} secs={rec['secs']}", flush=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out} total_secs={time.time()-t0:.1f}", flush=True)

if __name__ == "__main__":
    main()
