"""Shared helpers: load human-labelled scores into event-level (truth, preds, reviewed spans) per recorder; sweeps via the
official whalemix_training.metrics code (event-match-v1 / ap-sweep-v2 machinery)."""
import json, os, sys
from pathlib import Path
import numpy as np
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
_TRAINING = Path(os.environ.get("WHALEMIX_TRAINING_SRC", HERE.parents[2]))
sys.path.insert(0, str(HERE.parent / "finetune-r1"))
sys.path.insert(0, str(_TRAINING))
from whalemix_training.metrics import MatchRule, precision_recall_sweep, _union, _centre_in, match, merge_predictions
RULE = MatchRule()
SPAN = 10.156
MARGIN = 5.0
D = Path(os.environ.get("WHALEMIX_CALIB_DIR", HERE))
LABELS = Path(os.environ.get("WHALEMIX_LABELS", HERE.parent / "finetune-r1" / "human_labels.json"))

def load_human(recorders=("CCES_1208791071", "HYDBBA106", "CINMS18B"), sdir="scores", subset=False):
    import glob
    from hl_common_stub import scope_for, scope_Aonly
    files = json.load(open(LABELS))["files"]
    out = {r: dict(truth=[], preds=[], rev=[], hours=0.0, nfiles=0, scores=[], n_pos_windows=0) for r in recorders}
    for f in files:
        r = f["recorder"]
        if r not in out: continue
        if subset and r == "CCES_1208791071" and int(f["start_utc"][8:10]) % 2 != 1: continue
        key = f["rel"].replace("/", "__")
        ps = sorted(glob.glob(str(D / sdir / (key + "*.npz")))) if r == "CINMS18B" else [str(D / sdir / (key + ".npz"))]
        ps = [p for p in ps if Path(p).is_file()]
        if not ps: continue
        zs = [np.load(p) for p in ps]
        z = dict(t0=np.concatenate([q["t0"] for q in zs]), score=np.concatenate([q["score"] for q in zs])); rid = f["rel"]; o = out[r]
        if subset and r == "CINMS18B":
            sc_ = scope_Aonly(f); t_ = z["t0"]
            m_ = np.zeros(len(t_), bool)
            for a_, b_ in sc_: m_ |= (t_ >= a_) & (t_ + SPAN <= b_)
            z = dict(t0=t_[m_], score=z["score"][m_])
        o["nfiles"] += 1
        calls = _union([(s, e) for s, e in f["blue_a"]])
        for s, e in f["blue_a"]:
            o["truth"].append(dict(recording_id=rid, channel=0, label="blue_a", start_s=s, end_s=e))
        for t, sc in zip(z["t0"], z["score"]):
            o["preds"].append(dict(recording_id=rid, channel=0, label="blue_a", start_s=float(t), end_s=float(t) + SPAN, score=float(sc)))
        # reviewed span: scope minus (A call +-5 s margins), calls themselves stay reviewed
        base = scope_Aonly(f) if (subset and r == 'CINMS18B') else scope_for(f)
        ex = _union([(s - MARGIN, s) for s, e in calls] + [(e, e + MARGIN) for s, e in calls])
        keep = []
        for a, b in base:
            cur = a
            for xa, xb in ex:
                if xb <= cur or xa >= b: continue
                if xa > cur: keep.append((cur, xa))
                cur = max(cur, xb)
            if cur < b: keep.append((cur, b))
        sp = _union(keep + [c for c in calls])
        for a, b in sp:
            o["rev"].append(dict(recording_id=rid, channel=0, label="blue_a", start_s=a, end_s=b)); o["hours"] += (b - a) / 3600
    return out

def sweep(truth, preds, rev, max_thr=2048):
    from whalemix_training.metrics import reviewed_exposure
    spans, rh, bg = reviewed_exposure(truth, rev, "blue_a")
    pts = precision_recall_sweep(truth, preds, RULE, lambda p: _centre_in(p, spans), max_thresholds=max_thr)
    n = len(truth)
    for q in pts:
        q["recall"] = q["tp"] / n if n else 0.0
        q["precision"] = q["tp"] / (q["tp"] + q["fp"]) if q["tp"] + q["fp"] else 1.0
        q["f1"] = 2 * q["precision"] * q["recall"] / (q["precision"] + q["recall"]) if q["precision"] + q["recall"] else 0.0
        q["fa_h"] = q["fp"] / rh
    return pts, rh

def at_threshold(truth, preds, rev, thr):
    """exact event-level operating point at score >= thr."""
    from whalemix_training.metrics import reviewed_exposure
    spans, rh, bg = reviewed_exposure(truth, rev, "blue_a")
    res = match(truth, [p for p in preds if p["score"] >= thr], RULE)
    tp = sum(1 for o in res["outcomes"] if o["truth_index"] is not None)
    fp = sum(1 for o in res["outcomes"] if o["truth_index"] is None and _centre_in(o["prediction"], spans))
    n = len(truth)
    P = tp / (tp + fp) if tp + fp else 1.0; R = tp / n if n else 0.0
    return dict(thr=thr, tp=tp, fp=fp, fn=n - tp, P=P, R=R, F1=2 * P * R / (P + R) if P + R else 0.0, fa_h=fp / rh, hours=rh, n=n)
