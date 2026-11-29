#!/usr/bin/env python3
"""Compare the app inference worker to the Whale-Mix training reference.

The worker is ``whale-mix-engine`` with the bundle from ``fetch_whale_mix.py``.
The reference is ``train_v4.compute_log_spec`` plus ``(x + 11) / 2.7``, scored with
the release ONNX and, when the checkpoint is present, the PyTorch module.

Writes a JSON report. Does not download weights and does not commit audio.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
TRAINING = REPO / "app" / "training"
SCRIPTS = TRAINING / "whale_mix"
sys.path[:0] = [str(SCRIPTS), str(TRAINING)]

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import train_v4 as T  # noqa: E402
from model_v2 import WhaleMixV2  # noqa: E402
from whalemix_training.preprocess import PreprocessingSpec, window_starts  # noqa: E402

THRESHOLD = 0.378


def reference_spec() -> PreprocessingSpec:
    """Same front end as training: log spectrogram only. The norm is applied after, as in train_v4."""
    return PreprocessingSpec(fmax_hz=200.0)


def list_wavs(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.wav") if p.is_file())


def wav_info(path: Path) -> tuple[int, int]:
    info = sf.info(str(path))
    return int(info.samplerate), int(info.frames)


def build_clips(sources: list[Path], dest: Path, count: int, clip_s: float) -> dict:
    """Write ``count`` clips of ``clip_s`` seconds. Hop shrinks so short corpora still fill the count."""
    dest.mkdir(parents=True, exist_ok=True)
    usable = []
    for path in sources:
        sr, frames = wav_info(path)
        dur = frames / sr
        if dur + 1e-6 >= clip_s:
            usable.append((path, sr, frames, dur))
    if not usable:
        raise SystemExit(f"no source longer than {clip_s} s")
    span = sum(dur - clip_s for _, _, _, dur in usable)
    # n clips from a file is floor((dur - clip_s) / hop) + 1. Solve a shared hop.
    hop = span / max(count - len(usable), 1)
    hop = max(hop, 0.05)
    written = []
    for path, sr, frames, dur in usable:
        if len(written) >= count:
            break
        n = int((dur - clip_s) / hop) + 1
        audio, file_sr = sf.read(str(path), always_2d=True, dtype="float32")
        if file_sr != sr:
            sr = file_sr
        channel = np.ascontiguousarray(audio[:, 0])
        clip_n = int(round(clip_s * sr))
        for i in range(n):
            if len(written) >= count:
                break
            start = int(round(i * hop * sr))
            if start + clip_n > channel.size:
                start = channel.size - clip_n
            piece = channel[start : start + clip_n]
            out = dest / f"clip-{len(written):05d}.wav"
            sf.write(str(out), piece, sr, subtype="PCM_16")
            written.append(out)
    return {
        "clips": len(written),
        "clip_s": clip_s,
        "hop_s": hop,
        "sources": len(usable),
        "dir": str(dest),
    }


def reference_windows(path: Path, spec: PreprocessingSpec, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    logp = T.compute_log_spec(path, spec, device)
    norm = (logp - T.INPUT_MEAN) / T.INPUT_STD
    starts = window_starts(int(logp.shape[1]), spec)
    width = spec.window_frames
    batch = np.stack([norm[:, s : s + width] for s in starts]).astype(np.float32)[:, None, :, :]
    span = ((spec.window_frames - 1) * spec.hop_length + spec.n_fft) / spec.sample_rate
    start_s = np.array([s * spec.hop_length / spec.sample_rate for s in starts], dtype=np.float64)
    end_s = start_s + span
    return batch, np.stack([start_s, end_s], axis=1)


def score_onnx(session, batch: np.ndarray, step: int = 32) -> np.ndarray:
    out = []
    for i in range(0, batch.shape[0], step):
        got = session.run(None, {"spectrogram": batch[i : i + step]})[0].reshape(-1)
        out.append(got.astype(np.float64))
    return np.concatenate(out) if out else np.zeros(0)


def score_torch(model: torch.nn.Module, batch: np.ndarray, step: int = 32) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, batch.shape[0], step):
            x = torch.from_numpy(batch[i : i + step])
            out.append(torch.sigmoid(model(x)).reshape(-1).cpu().numpy().astype(np.float64))
    return np.concatenate(out) if out else np.zeros(0)


def run_engine(engine: Path, bundle: Path, inputs: Path, out_dir: Path, threads: int, batch: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(engine),
        "--inputs",
        str(inputs),
        "--out",
        str(out_dir),
        "--model-bundle",
        str(bundle),
        "--threads",
        str(threads),
        "--batch",
        str(batch),
        "--device",
        "cpu",
        "--run-id",
        "parity",
    ]
    started = time.perf_counter()
    proc = subprocess.run(cmd, text=True, capture_output=True)
    wall = time.perf_counter() - started
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise SystemExit(f"engine exit {proc.returncode}\n{tail}")
    rows = []
    partial = out_dir / "results.partial.jsonl"
    for line in partial.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    run["wall_s_parent"] = wall
    return {"rows": rows, "run": run}


def write_manifest(paths: list[Path], dest: Path) -> None:
    lines = [json.dumps({"source_id": f"src-{i}", "path": str(p.resolve())}) for i, p in enumerate(paths)]
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pair_scores(engine_rows: list[dict], ref_by_key: dict[tuple[str, float], float]) -> tuple[np.ndarray, np.ndarray, int]:
    eng = []
    ref = []
    missed = 0
    for row in engine_rows:
        score = row["scores"].get("blue_a")
        if score is None:
            missed += 1
            continue
        key = (str(Path(row["path"]).resolve()), round(float(row["start_s"]), 4))
        if key not in ref_by_key:
            missed += 1
            continue
        eng.append(float(score))
        ref.append(ref_by_key[key])
    return np.array(eng), np.array(ref), missed


def summarize(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    if a.size == 0:
        return {"name": name, "n": 0}
    diff = np.abs(a - b)
    corr = float(np.corrcoef(a, b)[0, 1]) if a.size > 1 else 1.0
    call_a = a >= THRESHOLD
    call_b = b >= THRESHOLD
    agree = int(np.sum(call_a == call_b))
    return {
        "name": name,
        "n": int(a.size),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "correlation": corr,
        "detection_agreement": agree / int(a.size),
        "detections_engine_or_left": int(call_a.sum()),
        "detections_reference_or_right": int(call_b.sum()),
        "detection_mismatches": int(a.size - agree),
        "score_min": float(a.min()),
        "score_max": float(a.max()),
        "reference_min": float(b.min()),
        "reference_max": float(b.max()),
    }


def load_torch(checkpoint: Path) -> torch.nn.Module:
    model = WhaleMixV2()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="whalemix-final.pt for the PyTorch reference")
    parser.add_argument("--audio", type=Path, action="append", required=True, help="file or directory; repeatable")
    parser.add_argument("--stress-count", type=int, default=0, help="build this many clips and score all of them")
    parser.add_argument("--clip-s", type=float, default=12.0)
    parser.add_argument("--stress-dir", type=Path, default=Path("/tmp/whale-mix-stress"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/whale-mix-parity"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--report", type=Path, default=Path("/tmp/whale-mix-parity.json"))
    args = parser.parse_args()

    sources: list[Path] = []
    for item in args.audio:
        if item.is_dir():
            sources.extend(list_wavs(item))
        elif item.is_file():
            sources.append(item)
    if not sources:
        raise SystemExit("no wav files")

    spec = reference_spec()
    if spec.n_bins != 52 or spec.window_frames != 100:
        raise SystemExit("reference spec is not 52 x 100")
    device = torch.device("cpu")
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.bundle / "model.onnx"), so, providers=["CPUExecutionProvider"])
    torch_model = load_torch(args.checkpoint) if args.checkpoint and args.checkpoint.is_file() else None

    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    report: dict = {"threshold": THRESHOLD, "sources": [str(p) for p in sources]}

    def evaluate(paths: list[Path], tag: str) -> dict:
        manifest = work / f"{tag}-inputs.jsonl"
        write_manifest(paths, manifest)
        engine_out = work / tag
        if engine_out.exists():
            for child in engine_out.iterdir():
                child.unlink()
        else:
            engine_out.mkdir(parents=True)
        t0 = time.perf_counter()
        ref_scores = []
        ref_keys = {}
        torch_scores = []
        onnx_scores = []
        failures = []
        for i, path in enumerate(paths):
            if i % 250 == 0:
                print(f"{tag} reference {i}/{len(paths)}", flush=True)
            try:
                batch, times = reference_windows(path, spec, device)
                onnx_s = score_onnx(session, batch)
                ref_scores.append(onnx_s)
                onnx_scores.append(onnx_s)
                if torch_model is not None:
                    torch_scores.append(score_torch(torch_model, batch))
                for (start_s, _), score in zip(times, onnx_s):
                    ref_keys[(str(path.resolve()), round(float(start_s), 4))] = float(score)
            except Exception as exc:  # one bad file must be counted, not swallowed silently
                failures.append({"path": str(path), "error": str(exc)})
        ref_wall = time.perf_counter() - t0
        ran = run_engine(args.engine, args.bundle, manifest, engine_out, args.threads, args.batch)
        eng, ref, missed = pair_scores(ran["rows"], ref_keys)
        onnx_cat = np.concatenate(onnx_scores) if onnx_scores else np.zeros(0)
        summary = {
            "files": len(paths),
            "engine_rows": len(ran["rows"]),
            "reference_failures": failures,
            "unpaired_engine_rows": missed,
            "engine_vs_onnx": summarize("engine_vs_training_onnx", eng, ref),
            "engine_run": ran["run"],
            "reference_wall_s": ref_wall,
        }
        if torch_scores:
            torch_cat = np.concatenate(torch_scores)
            # ONNX and PyTorch see the same windows, in path order, which matches onnx_cat.
            n = min(onnx_cat.size, torch_cat.size)
            summary["onnx_vs_pytorch"] = summarize("onnx_vs_pytorch", onnx_cat[:n], torch_cat[:n])
        calls = summary["engine_vs_onnx"]
        print(
            f"{tag}: files={len(paths)} rows={len(ran['rows'])} failures={len(failures)} "
            f"unpaired={missed} max_abs={calls.get('max_abs_diff')} corr={calls.get('correlation')} "
            f"detect_agree={calls.get('detection_agreement')} mismatches={calls.get('detection_mismatches')}",
            flush=True,
        )
        return summary

    pilot_paths = sources[:1]
    report["pilot"] = evaluate(pilot_paths, "pilot")
    pilot_diff = report["pilot"]["engine_vs_onnx"].get("max_abs_diff", 1.0)
    if pilot_diff is None or pilot_diff > 1e-2:
        report["stress_skipped"] = f"pilot max abs diff {pilot_diff} is above 0.01"
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.report}", flush=True)
        return 1

    if args.stress_count:
        clip_info = build_clips(sources, args.stress_dir, args.stress_count, args.clip_s)
        report["clips"] = clip_info
        clips = sorted(args.stress_dir.glob("clip-*.wav"))
        report["stress"] = evaluate(clips, "stress")
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    raise SystemExit(main())
