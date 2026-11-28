#!/usr/bin/env python3
"""Hard-negative mining with a Whale-Mix checkpoint on the human-labelled TRAIN split (never val, never sealed).
Writes per-file window scores (scores/<rel>.npz) and hardneg.json: windows with no Blue A overlap (and >=5 s from any
A box, inside the negative scope) whose final.pt score is high. CPU or GPU."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_common as H
T = H.T
from model_v2 import WhaleMixV2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--top-frac", type=float, default=0.02)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=7)
    a = ap.parse_args()
    if a.out is None: a.out = Path(__file__).resolve().parent / "mining"
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = T.spec_from_bundle(a.bundle)
    span = ((spec.window_frames - 1) * spec.hop_length + spec.n_fft) / spec.sample_rate
    m = WhaleMixV2(); m.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model"])
    m = m.to(dev).eval()
    if dev.type == "cuda":
        m = m.to(memory_format=torch.channels_last)
    files = [f for f in json.loads(a.labels.read_text())["files"] if not H.human_val(f)]
    (a.out / "scores").mkdir(parents=True, exist_ok=True)
    cands, t0, nwin = [], time.time(), 0
    for i, f in enumerate(files, 1):
        sp = a.out / "scores" / (f["rel"].replace("/", "__") + ".npz")
        if sp.is_file():
            d = np.load(sp); starts, sc, lab = d["starts"], d["score"], d["label"]
        else:
            logp = H.compute_log_spec_any(Path(f["path"]), spec, dev if dev.type == "cuda" else None)
            starts, lab = H.label_windows(logp.shape[1], spec, f["blue_a"], spec.window_hop_frames, span)
            x = (torch.from_numpy(logp) - T.INPUT_MEAN) / T.INPUT_STD
            out = []
            with torch.no_grad():
                for j in range(0, len(starts), a.batch):
                    xb = torch.stack([x[:, s:s + spec.window_frames] for s in starts[j:j + a.batch]])[:, None].to(dev)
                    if dev.type == "cuda":
                        xb = xb.contiguous(memory_format=torch.channels_last)
                    with torch.autocast(dev.type, dtype=torch.bfloat16):
                        out.append(torch.sigmoid(m(xb).float()).squeeze(1).cpu())
            sc = torch.cat(out).numpy() if out else np.zeros(0, np.float32)
            np.savez(sp, starts=starts, score=sc, label=lab)
        t = starts * spec.hop_length / spec.sample_rate
        far = np.ones(len(t), bool)
        for s, e in f["blue_a"]:
            far &= (t + span < s - 5) | (t > e + 5)
        scope = H.negative_scope(f)
        if scope is not None:
            ins = np.zeros(len(t), bool)
            for s, e in scope:
                ins |= (t >= s) & (t + span <= e)
            far &= ins
        for k in np.nonzero((lab == 0) & far)[0]:
            cands.append((float(sc[k]), f["rel"], int(starts[k])))
        nwin += len(starts)
        if i % 100 == 0 or i == len(files):
            print(f"{i}/{len(files)} windows={nwin} {time.time()-t0:.0f}s", flush=True)
    cands.sort(reverse=True)
    k = max(int(len(cands) * a.top_frac), sum(1 for c in cands if c[0] >= a.min_score))
    hard = cands[:k]
    doc = {"checkpoint": str(a.checkpoint), "n_negative_windows": len(cands), "n_hard": len(hard),
           "rule": f"label 0, >=5 s from any Blue A box, in negative scope; top {a.top_frac:.0%} or score>={a.min_score}",
           "score_hist_neg": np.histogram([c[0] for c in cands], bins=[0, .1, .2, .3, .5, .7, .9, 1.0])[0].tolist(),
           "hard": [{"rel": r, "frame0": s, "score": sc} for sc, r, s in hard]}
    (a.out / "hardneg.json").write_text(json.dumps(doc))
    print("negatives", len(cands), "hard", len(hard), "hist", doc["score_hist_neg"], flush=True)


if __name__ == "__main__":
    main()
