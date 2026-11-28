#!/usr/bin/env python3
"""AP method search on the 2015 v1 predictions, then an exact-key score."""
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
    MatchRule, precision_recall_sweep, sweep_average_precision, reviewed_exposure, _centre_in,
)

RULE = MatchRule()
LIGHT = 0.897
LIGHT_R = 0.7547169811320755
OFFICIAL_AP = 0.702246373512584
OFFICIAL_LIGHT_AP = 0.7831158855224181


def load_preds(path: Path) -> list[dict]:
    doc = json.loads(path.read_text())
    preds = doc["events"] if isinstance(doc, dict) and "events" in doc else doc
    for p in preds:
        p.setdefault("channel", 0)
        p.setdefault("label", "blue_a")
    return preds


def enrich(points, n):
    for pt in points:
        P = pt["tp"] / (pt["tp"] + pt["fp"]) if pt["tp"] + pt["fp"] else 0.0
        R = pt["tp"] / n
        pt["precision"] = P
        pt["recall"] = R
        pt["f1"] = 2 * P * R / (P + R) if P + R else 0.0
    return points


def summarize(points, n, bg_hours, reviewed_hours, ap):
    best = max(points, key=lambda q: q["f1"])
    elig = [q for q in points if q["recall"] >= LIGHT_R]
    matched = max(elig, key=lambda q: q["threshold"]) if elig else None
    at = None
    # closest swept threshold at or below 0.897 is not necessarily 0.897;
    # pick the point whose threshold is the lowest still >= 0.897 if present, else nearest above via score>=
    ge = [q for q in points if q["threshold"] >= LIGHT - 1e-15]
    if ge:
        at = min(ge, key=lambda q: q["threshold"])
        # If 0.897 itself is a score, this is exact; otherwise this is the next higher unique score
        # (same operating set as threshold 0.897, because score >= 0.897 includes scores in (0.897, next]).
        # Actually: sweeping threshold T includes preds with score >= T.
        # Official OP is score >= 0.897. The swept point with the smallest T >= 0.897 includes
        # only scores >= that T, missing scores in [0.897, T). The swept point with the largest
        # T <= 0.897 includes scores >= that T, which is a SUPERSET of score >= 0.897.
        # So neither may equal the official 0.897 OP unless 0.897 is a swept threshold.
        # We therefore also keep a dedicated note; caller may supply an exact 0.897 point.
    def pack(pt):
        if pt is None:
            return None
        fp = pt["fp"]
        return {
            "threshold": pt["threshold"],
            "tp": pt["tp"],
            "fp": fp,
            "fn": n - pt["tp"],
            "precision": pt["precision"],
            "recall": pt["recall"],
            "f1": pt["f1"],
            "fa_per_h": fp / reviewed_hours if reviewed_hours else None,
        }
    return {
        "average_precision": ap,
        "n_points": len(points),
        "at_0.897_from_sweep": pack(at),
        "matched_recall": pack(matched),
        "best_f1_descriptive": pack(best),
    }


def sweep(truth, preds, in_scope, n, max_thr):
    t0 = time.time()
    points = precision_recall_sweep(truth, preds, RULE, in_scope, max_thresholds=max_thr)
    enrich(points, n)
    ap = sweep_average_precision(points, n)
    return points, ap, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", type=Path, required=True, help="JSON object with fn_events")
    ap.add_argument("--reviewed", type=Path, default=_HERE.parent / "reviewed_exact_v1.json")
    ap.add_argument("--out-dir", type=Path, default=_HERE.parent)
    ap.add_argument("--predictions", action="append", required=True, help="NAME=predictions.json (repeatable)")
    args = ap.parse_args()
    models = {item.split("=", 1)[0]: Path(item.split("=", 1)[1]) for item in args.predictions}
    out_dir = args.out_dir
    t_all = time.time()
    truth = json.loads(args.truth.read_text())["fn_events"]
    rev = json.loads(args.reviewed.read_text())
    n = len(truth)
    spans, rh, bg = reviewed_exposure(truth, rev, "blue_a")
    in_scope = lambda p: _centre_in(p, spans)
    print(f"truth={n} reviewed_h={rh:.10f} bg_h={bg:.10f} official_h=522.4913538889", flush=True)

    ap_search = []
    if "2015_v1" in models:
        preds_2015 = load_preds(models["2015_v1"])
    else:
        preds_2015 = None
    for mt in (1024, 2048, 4096, 8192):
        if preds_2015 is None:
            break
        pts, ap, dt = sweep(truth, preds_2015, in_scope, n, mt)
        gap = ap - OFFICIAL_AP
        rec = {"max_thresholds": mt, "n_points": len(pts), "AP": ap, "official": OFFICIAL_AP, "gap": gap, "secs": round(dt, 1)}
        rec.update(summarize(pts, n, bg, rh, ap))
        ap_search.append(rec)
        print(f"AP search mt={mt} npts={len(pts)} AP={ap:.12f} official={OFFICIAL_AP:.12f} gap={gap:+.6f} bestF1={rec['best_f1_descriptive']} secs={dt:.1f}", flush=True)
        # save 1024 points summary for 2015 as reproduction
        if mt == 1024:
            (out_dir / "score_2015_v1_mt1024.json").write_text(json.dumps(rec, indent=1))

    results = {"reviewed_hours_key": rh, "reviewed_background_hours_key": bg, "official_reviewed_hours": 522.4913538888889, "truth_events": n, "ap_search_2015_v1": ap_search}
    for name in models:
        if name == "2015_v1":
            continue
        preds = load_preds(models[name])
        results[name] = {}
        for mt in (1024, 8192):
            pts, ap, dt = sweep(truth, preds, in_scope, n, mt)
            rec = {"max_thresholds": mt, "n_points": len(pts), "AP": ap, "secs": round(dt, 1)}
            rec.update(summarize(pts, n, bg, rh, ap))
            results[name][f"mt{mt}"] = rec
            print(f"{name} mt={mt} AP={ap:.6f} at_sweep_0.897={rec['at_0.897_from_sweep']} matched={rec['matched_recall']} best={rec['best_f1_descriptive']} secs={dt:.1f}", flush=True)
        # exact OPs at 0.897 are already known to need label_metrics if 0.897 is not a swept score.
        # We compute them from the 8192 (or 1024) curve only if a point has threshold==0.897;
        # otherwise we'll run a dedicated single-threshold later if needed.

    out = out_dir / "score_exact_results.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out} total_secs={time.time()-t_all:.1f}", flush=True)


if __name__ == "__main__":
    main()
