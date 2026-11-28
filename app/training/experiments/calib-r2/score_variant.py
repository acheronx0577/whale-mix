#!/usr/bin/env python3
"""Input-normalisation variants for the Whale-Mix ONNX model on human-labelled recorders.
python score_variant.py cache --shard i/n          -> spec-cache/<key>.npy (fp16 log-spec [52,frames]) for the subset
python score_variant.py stats                       -> stats.json (per-file / per-recorder mean, sd, median, mad over cached frames)
python score_variant.py score VARIANT --shard i/n   -> scores_<VARIANT>/<key>.npz
Variants: fixed | rec_shift | rec_z | file_shift | file_z   (model input = (x - mu)/sd with mu,sd per recorder or per file;
shift variants keep sd=2.7; fixed = (x+11)/2.7).  Subset: CCES UTC day odd, all OOI106, CINMS18B A-call +-10 min spans."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
import os
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "finetune-r1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_common as H
T = H.T
D = Path(__file__).resolve().parent; (D / "spec-cache").mkdir(exist_ok=True)
spec = T.spec_from_bundle(Path(os.environ["WHALEMIX_BUNDLE"]))
FR = spec.sample_rate / spec.hop_length
SPAN = ((spec.window_frames - 1) * spec.hop_length + spec.n_fft) / spec.sample_rate
files = json.load(open(os.environ["WHALEMIX_LABELS"]))["files"]

def in_subset(f):
    if f["recorder"] == "CCES_1208791071": return int(f["start_utc"][8:10]) % 2 == 1
    return f["recorder"] in ("HYDBBA106", "CINMS18B")

def spans_for(f):
    """list of (r0,s,e): read start (multiple of 5 s), scored-window start range [s,e-SPAN]"""
    if f["recorder"] != "CINMS18B": return [(0.0, 0.0, f["dur_s"])]
    sp = sorted((max(0, s - 600), min(f["dur_s"], e + 600)) for s, e in f["blue_a"])
    m = []
    for s, e in sp:
        if m and s <= m[-1][1]: m[-1][1] = max(m[-1][1], e)
        else: m.append([s, e])
    return [(max(0.0, np.floor((s - 30) / 5) * 5), s, e) for s, e in m]

def seg_logp(f, r0, r1):
    with sf.SoundFile(f["path"]) as s:
        s.seek(int(r0 * f["sr"])); x = s.read(int((r1 - r0) * f["sr"]), dtype="float32", always_2d=True)[:, 0]
    return H.log_spec_np(H.resample_np(x, f["sr"], spec.sample_rate, spec), spec)

def key_of(f, i=None): return f["rel"].replace("/", "__") + (f"@{i}" if i is not None else "")

ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("variant", nargs="?", default="fixed")
ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args(); si, sn = map(int, a.shard.split("/"))
sub = [f for f in files if in_subset(f) and f["recorder"] in ("CCES_1208791071", "HYDBBA106", "CINMS18B")]

if a.cmd == "cache":
    for j, f in enumerate(sub):
        if j % sn != si: continue
        for i, (r0, s, e) in enumerate(spans_for(f)):
            p = D / "spec-cache" / (key_of(f, i if f["recorder"] == "CINMS18B" else None) + ".npy")
            if p.is_file(): continue
            r1 = f["dur_s"] if f["recorder"] != "CINMS18B" else min(f["dur_s"], e + 30)
            np.save(p, seg_logp(f, r0, r1).astype(np.float16))
    print("cache done", si, flush=True)

elif a.cmd == "stats":
    rec, per = {}, {}
    for f in sub:
        for i in range(len(spans_for(f))):
            p = D / "spec-cache" / (key_of(f, i if f["recorder"] == "CINMS18B" else None) + ".npy")
            L = np.load(p).astype(np.float32)
            n = L.size; per[p.stem] = dict(mean=float(L.mean()), sd=float(L.std()), median=float(np.median(L)), n=n, rec=f["recorder"])
            r = rec.setdefault(f["recorder"], dict(s1=0.0, s2=0.0, n=0, meds=[]))
            r["s1"] += float(L.sum(dtype=np.float64)); r["s2"] += float((L.astype(np.float64) ** 2).sum()); r["n"] += n; r["meds"].append(per[p.stem]["median"])
    out = {"per_file": per, "per_recorder": {}}
    for k, r in rec.items():
        m = r["s1"] / r["n"]; out["per_recorder"][k] = dict(mean=m, sd=float(np.sqrt(r["s2"] / r["n"] - m * m)), median_of_file_medians=float(np.median(r["meds"])))
    json.dump(out, open(D / "stats.json", "w"), indent=1); print(json.dumps(out["per_recorder"], indent=1))

elif a.cmd == "score":
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(os.environ["WHALEMIX_ONNX"], so, providers=["CPUExecutionProvider"])
    st = json.load(open(D / "stats.json")); out = D / f"scores_{a.variant}"; out.mkdir(exist_ok=True)
    t0 = time.time(); n = 0
    for j, f in enumerate(sub):
        if j % sn != si: continue
        for i, (r0, s, e) in enumerate(spans_for(f)):
            k = key_of(f, i if f["recorder"] == "CINMS18B" else None); op = out / (k + ".npz")
            if op.is_file(): continue
            L = np.load(D / "spec-cache" / (k + ".npy")).astype(np.float32)
            pr, pf = st["per_recorder"][f["recorder"]], st["per_file"][k]
            v = a.variant
            if v == "fixed": x = (L + 11.0) / 2.7
            elif v == "rec_shift": x = (L - pr["mean"]) / 2.7
            elif v == "rec_z": x = (L - pr["mean"]) / pr["sd"]
            elif v == "file_shift": x = (L - pf["mean"]) / 2.7
            elif v == "file_z": x = (L - pf["mean"]) / pf["sd"]
            else: raise SystemExit("variant?")
            starts = np.arange(0, x.shape[1] - spec.window_frames + 1, spec.window_hop_frames)
            sc = []
            for q in range(0, len(starts), 64):
                xb = np.stack([x[:, s0:s0 + spec.window_frames] for s0 in starts[q:q + 64]])[:, None].astype(np.float32)
                sc.append(sess.run(None, {"spectrogram": xb})[0].reshape(-1))
            sc = np.concatenate(sc) if sc else np.zeros(0, np.float32)
            t = r0 + starts / FR
            if f["recorder"] == "CINMS18B":
                keep = (t >= s) & (t + SPAN <= e); t, sc = t[keep], sc[keep]
            np.savez(op, t0=t.astype(np.float64), score=sc.astype(np.float32)); n += 1
            if n % 100 == 0: print(a.variant, si, n, f"{time.time()-t0:.0f}s", flush=True)
    print("score done", a.variant, si, n, time.time() - t0, flush=True)
