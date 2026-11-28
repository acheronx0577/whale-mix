#!/usr/bin/env python3
"""Official-style sealed metrics (event-match-v1 / ap-sweep-v2, reviewed exposure) for a predictions.json.
Uses whalemix_training.metrics from the whale-mix repo (same module the official compute_head_to_head wraps).
Truth/reviewed come from --eval-set when present; otherwise from a reconstruction (see --truth-from / --reviewed-from)."""
from __future__ import annotations
import argparse, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
_HERE = Path(__file__).resolve()
_TRAINING = Path(os.environ.get("WHALEMIX_TRAINING_SRC", _HERE.parents[2]))
_SCRIPTS = Path(os.environ.get("WHALEMIX_SCRIPTS", _TRAINING / "whale_mix"))
sys.path[:0] = [str(_SCRIPTS), str(_TRAINING)]
from whalemix_training.metrics import MatchRule, label_metrics, precision_recall_sweep, sweep_average_precision, reviewed_exposure, _centre_in


def roc_auc_score(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); npos = y.sum(); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def average_precision_score(y, s):
    o = np.argsort(-s, kind="mergesort"); ys = y[o]; ss = s[o]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    last = np.r_[np.diff(ss) != 0, True]  # thresholds at distinct scores
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp); rec = tp / ys.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))

RULE = MatchRule()
LIGHT = 0.897
LIGHT_R = 0.7547169811320755


def load_truth(a):
    if a.eval_set and Path(a.eval_set).is_file():
        ev = json.loads(Path(a.eval_set).read_text())
        return ev["truth"], ev["reviewed"]
    truth = json.loads(Path(a.truth_from).read_text())["fn_events"]
    reviewed = json.loads(Path(a.reviewed_from).read_text())
    return truth, reviewed


def op(truth, reviewed, preds, thr):
    m = label_metrics(truth, preds, "blue_a", 0.0, RULE, thr, reviewed=reviewed)
    p, r = m["precision"] or 0.0, m["recall"] or 0.0
    m["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    m.pop("recall_ci95", None)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--eval-set")
    ap.add_argument("--truth-from")
    ap.add_argument("--reviewed-from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=None, help="extra locked threshold (e.g. from held-out human val)")
    a = ap.parse_args()
    truth, reviewed = load_truth(a)
    preds = json.loads(Path(a.predictions).read_text())["events"]
    for p in preds:
        p.setdefault("channel", 0)
    spans, rh, bg = reviewed_exposure(truth, reviewed, "blue_a")
    in_scope = lambda p: _centre_in(p, spans)
    points = precision_recall_sweep(truth, preds, RULE, in_scope)
    n = len(truth)
    ap_ = sweep_average_precision(points, n)
    for pt in points:
        P = pt["tp"] / (pt["tp"] + pt["fp"]) if pt["tp"] + pt["fp"] else 0.0
        R = pt["tp"] / n
        pt["f1"] = 2 * P * R / (P + R) if P + R else 0.0
        pt["recall"] = R
    best = max(points, key=lambda q: q["f1"])
    elig = [q for q in points if q["recall"] >= LIGHT_R]
    matched = max(elig, key=lambda q: q["threshold"]) if elig else None
    res = {"protocol": "event-match-v1 / ap-sweep-v2, reviewed exposure", "truth_events": n,
           "reviewed_hours": rh, "reviewed_background_hours": bg, "average_precision": ap_,
           "at_light_v1_0.897": op(truth, reviewed, preds, LIGHT)}
    if a.thr is not None:
        res["at_locked_threshold"] = op(truth, reviewed, preds, a.thr)
    res["matched_recall"] = op(truth, reviewed, preds, matched["threshold"]) if matched else None
    res["best_f1_descriptive"] = op(truth, reviewed, preds, best["threshold"])
    # window level: positive if native window overlaps any truth interval
    tb = defaultdict(list)
    for t in truth:
        tb[t["recording_id"]].append((t["start_s"], t["end_s"]))
    y = np.array([any(min(p["end_s"], e) > max(p["start_s"], s) for s, e in tb.get(p["recording_id"], ())) for p in preds], dtype=int)
    s = np.array([p["score"] for p in preds])
    res["window"] = {"n": int(len(y)), "pos": int(y.sum()), "roc_auc": float(roc_auc_score(y, s)),
                     "pr_auc_ap": float(average_precision_score(y, s))}
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    for k in [k for k in ("at_locked_threshold", "at_light_v1_0.897", "matched_recall", "best_f1_descriptive") if k in res]:
        m = res[k]
        print(f"{k:22s} thr={m['threshold']:.4f} P={m['precision']*100:.2f}% R={m['recall']*100:.2f}% F1={m['f1']*100:.2f}% FA/h={m['false_alarms_per_hour']:.3f} TP/FP/FN={m['tp']}/{m['fp']}/{m['fn']} unrev={m.get('unreviewed_detections')}")
    print(f"AP={ap_:.4f} window ROC={res['window']['roc_auc']:.4f} PR-AUC={res['window']['pr_auc_ap']:.4f} n={res['window']['n']} pos={res['window']['pos']} reviewed_h={rh:.4f}")


if __name__ == "__main__":
    main()
