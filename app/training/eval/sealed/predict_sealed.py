#!/usr/bin/env python3
"""Sealed 163-file inference for a Whale-Mix checkpoint. Eval-only; it never trains.

Preprocessing reuses train_v4.compute_log_spec (same GPU resample + STFT + log as the spec cache),
then F3 input norm (x - INPUT_MEAN) / INPUT_STD, channels_last, bf16 autocast exactly like train_v4.evaluate.
No SpecAugment (train only). Each prediction is the model's own 10.156 s window [st, st+span) on a 5 s hop
(window_starts from the bundle spec), the same native-window mapping Light v1 / v2 used. The +7.5 s label
offset only moved which MBARI 25 s window labelled a student window (it centres the student window inside it);
it does not shift the student's own window in time.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch

_HERE = Path(__file__).resolve()
_TRAINING = Path(os.environ.get("WHALEMIX_TRAINING_SRC", _HERE.parents[2]))
_SCRIPTS = Path(os.environ.get("WHALEMIX_SCRIPTS", _TRAINING / "whale_mix"))
sys.path[:0] = [str(_SCRIPTS), str(_TRAINING)]
import train_v4 as T  # noqa: E402
from model_v2 import WhaleMixV2  # noqa: E402
from whalemix_training.preprocess import window_starts  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True, help="Light v1 bundle directory")
    ap.add_argument("--wav-root", type=Path, default=None, help="joined with relative_path when path is not a local file")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()
    dev = torch.device("cuda")
    spec = T.spec_from_bundle(a.bundle)
    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = WhaleMixV2()
    model.load_state_dict(payload["model"])
    model = model.to(dev).to(memory_format=torch.channels_last).eval()
    items = [json.loads(l) for l in a.manifest.read_text().splitlines() if l.strip()]
    span = ((spec.window_frames - 1) * spec.hop_length + spec.n_fft) / spec.sample_rate
    events, t0, nwin, hours = [], time.time(), 0, 0.0
    srs = {}
    with torch.no_grad():
        for i, rec in enumerate(items, 1):
            rel = rec.get("relative_path") or rec.get("path")
            path = Path(rel)
            if not path.is_file():
                if a.wav_root is None:
                    raise SystemExit(f"audio not found for {rel}; pass --wav-root")
                path = a.wav_root / rel
            info = sf.info(str(path)); srs[info.samplerate] = srs.get(info.samplerate, 0) + 1
            hours += info.frames / info.samplerate / 3600
            logp = T.compute_log_spec(path, spec, dev)
            starts = window_starts(logp.shape[1], spec)
            x = torch.from_numpy(logp).to(dev)
            x = (x - T.INPUT_MEAN) / T.INPUT_STD
            win = torch.stack([x[:, s:s + spec.window_frames] for s in starts])[:, None]
            out = []
            for j in range(0, win.size(0), a.batch):
                xb = win[j:j + a.batch].contiguous(memory_format=torch.channels_last)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(xb)
                out.append(torch.sigmoid(lg.float()).squeeze(1).cpu())
            sc = torch.cat(out).numpy()
            rid = rec.get("source_id") or path.stem
            for st, s in zip(starts, sc):
                st_s = st * spec.hop_length / spec.sample_rate
                events.append({"recording_id": rid, "channel": 0, "label": "blue_a",
                               "start_s": float(st_s), "end_s": float(st_s + span), "score": float(s)})
            nwin += len(starts)
            if i % 20 == 0 or i == len(items):
                print(f"{a.name} {i}/{len(items)} windows={nwin} {time.time()-t0:.1f}s", flush=True)
    doc = {"schema": "whalemix-predictions-v1", "system": a.name, "split": "test",
           "checkpoint": str(a.checkpoint), "weights_sha256": sha(a.checkpoint),
           "checkpoint_update": payload.get("update"), "best_update": payload.get("best_update"),
           "preprocessing": "train_v4.compute_log_spec + (x+11)/2.7 + channels_last + bf16; native window, 5 s hop",
           "span_s": span, "sample_rates": srs, "events": events,
           "resources": {"seconds": time.time() - t0, "windows": nwin, "hours": hours, "n_files": len(items)}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp"); tmp.write_text(json.dumps(doc)); os.replace(tmp, a.out)
    print(f"wrote {a.out} windows={nwin} hours={hours:.3f} srs={srs} {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
