#!/usr/bin/env python3
"""ONNX fp32 scoring of human-labelled Dryad training files with Whale-Mix.
Output: scores/<key>.npz {t0 (window start s), score}. Shard with --shard i/n. Resumable."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, onnxruntime as ort
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "finetune-r1"))
import hl_common as H
T = H.T
ap = argparse.ArgumentParser(); ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args(); si, sn = map(int, a.shard.split("/"))
OUT = Path(__file__).resolve().parent / "scores"; OUT.mkdir(exist_ok=True)
spec = T.spec_from_bundle(Path(os.environ["WHALEMIX_BUNDLE"]))
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
sess = ort.InferenceSession(os.environ["WHALEMIX_ONNX"], so, providers=["CPUExecutionProvider"])
SPAN = ((spec.window_frames - 1) * spec.hop_length + spec.n_fft) / spec.sample_rate
FR = spec.sample_rate / spec.hop_length  # frames per second
files = json.load(open(os.environ["WHALEMIX_LABELS"]))["files"]

def score_logp(logp, batch=64):
    x = ((logp - T.INPUT_MEAN) / T.INPUT_STD).astype(np.float32)
    starts = np.arange(0, x.shape[1] - spec.window_frames + 1, spec.window_hop_frames)
    sc = []
    for j in range(0, len(starts), batch):
        xb = np.stack([x[:, s:s + spec.window_frames] for s in starts[j:j + batch]])[:, None]
        sc.append(sess.run(None, {"spectrogram": xb})[0].reshape(-1))
    return starts, (np.concatenate(sc) if sc else np.zeros(0, np.float32))

def seg_logp(path, r0, r1, sr):
    """log-spec of audio [r0,r1) seconds (r0 multiple of 5 s) via chunked-equivalent resample path."""
    with sf.SoundFile(str(path)) as f:
        f.seek(int(r0 * sr)); x = f.read(int((r1 - r0) * sr), dtype="float32", always_2d=True)[:, 0]
    y = H.resample_np(x, sr, spec.sample_rate, spec)
    return H.log_spec_np(y, spec)

t0 = time.time(); n = 0
for i, f in enumerate(files):
    if i % sn != si: continue
    key = f["rel"].replace("/", "__")
    outp = OUT / (key + ".npz")
    if outp.is_file(): continue
    scope = H.negative_scope(f)
    if scope is None:
        logp = seg_logp(f["path"], 0, f["dur_s"], f["sr"])
        st, sc = score_logp(logp)
        t = st / FR
    else:  # DCLDE: only +-10 min around annotated calls (negatives) -- score merged spans with 30 s margin
        sp = sorted((max(0, s), min(f["dur_s"], e)) for s, e in scope)
        merged = []
        for s, e in sp:
            if merged and s <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], e)
            else: merged.append([s, e])
        ts, scs = [], []
        for s, e in merged:
            r0 = max(0.0, np.floor((s - 30) / 5) * 5); r1 = min(f["dur_s"], e + 30)
            logp = seg_logp(f["path"], r0, r1, f["sr"])
            st, sc = score_logp(logp)
            tt = r0 + st / FR
            keep = (tt >= s) & (tt + SPAN <= e)
            ts.append(tt[keep]); scs.append(sc[keep])
        t = np.concatenate(ts); sc = np.concatenate(scs)
    np.savez(outp, t0=t.astype(np.float64), score=sc.astype(np.float32))
    n += 1
    if n % 50 == 0: print(f"shard {si}: {n} files {time.time()-t0:.0f}s", flush=True)
print("done", si, n, time.time() - t0, flush=True)
