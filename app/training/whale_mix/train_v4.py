#!/usr/bin/env python3
"""Train Whale-Mix (ConvNeXt + BiGRU) with MBARI soft distillation and Light v1 hard negatives.

The recipe used for the model trained on 2015-2026 data is config C: soft targets,
a +7.5 s label offset, SpecAugment mean-fill, and (x + 11) / 2.7 input norm.

Supervision:
  - Soft BCEWithLogits against p_mbari (never hard-thresholded at 0.897)
  - Natural sampling (no 25% positive oversampling, no pos_weight prior shift)
  - Upweight hard negatives: p_light >= 0.897 and p_mbari < 0.2
  - SpecAugment, gain jitter, mild mixup with interpolated soft targets

Validation is an internal Year 2015 day hold-out (day-of-month % 7 == 0), strictly
disjoint from the 163 sealed eval files. Checkpoint and operating threshold are
chosen on this val split only. Sealed files are never loaded here.
"""
from __future__ import annotations

# train_v3 = train_v2 + FIXES.md (F1-F6). Every fix is a flag; defaults are the fixed values.

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
sys.path.insert(0, os.environ.get("WHALEMIX_TRAINING_SRC", str(THIS.parent)))

from model_v2 import ProbabilityHead, WhaleMixV2, describe, parameter_count  # noqa: E402
from whalemix_training.preprocess import (  # noqa: E402
    PreprocessingSpec,
    resample,
    resample_filter,
    resample_ratio,
    resampled_length,
)

TZ = ZoneInfo("America/Los_Angeles")
HARD_NEG_LIGHT = 0.897
HARD_NEG_MBARI = 0.2
HARD_NEG_WEIGHT = 4.0
LIGHT_V1_RECALL = 0.7547169811320755
MASK_FILL_MEAN = True
INPUT_MEAN, INPUT_STD = -11.0, 2.7  # F3: measured on the 2015 spec-cache (mean -10.9..-11.7, std 2.7)
NORM_INPUT = True
AMP_DTYPE = torch.float16  # F10: --amp fp16 (old default) | bf16 | fp32
AMP_ON = True
CHANNELS_LAST = False


def now_pt() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S PT (America/Los_Angeles)")


def log(msg: str) -> None:
    print(f"[{now_pt()}] {msg}", flush=True)


def gpu_util() -> str:
    try:
        import subprocess

        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,power.draw",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
    except Exception as exc:
        return str(exc)


def spec_from_bundle(bundle: Path) -> PreprocessingSpec:
    raw = json.loads((bundle / "bundle.json").read_text())["preprocessing"]
    fields = set(PreprocessingSpec.__dataclass_fields__)
    spec = PreprocessingSpec.from_config({k: v for k, v in raw.items() if k in fields})
    expected = json.loads((bundle / "bundle.json").read_text()).get("preprocessing_hash")
    if expected and spec.hash != expected:
        raise SystemExit(f"preprocessing hash mismatch: {spec.hash} != {expected}")
    return spec


def gpu_resample(x: torch.Tensor, src_sr: int, dst_sr: int, spec: PreprocessingSpec) -> torch.Tensor:
    up, down = resample_ratio(src_sr, dst_sr)
    if up == down:
        return x.to(dtype=torch.float32)
    taps = torch.tensor(
        resample_filter(up, down, spec.resample_half_taps_per_phase, spec.resample_kaiser_beta),
        device=x.device,
        dtype=torch.float32,
    )
    n_in = x.numel()
    n_out = resampled_length(n_in, up, down)
    half = (taps.numel() - 1) // 2
    if up > 1:
        z = x.new_zeros(n_in * up)
        z[::up] = x
    else:
        z = x
    y = torch.nn.functional.conv1d(z.view(1, 1, -1), taps.flip(0).view(1, 1, -1), padding=half).view(-1)
    if y.numel() >= n_out:
        y = y[:n_out]
    else:
        y = torch.nn.functional.pad(y, (0, n_out - y.numel()))
    if down > 1:
        y = y[::down][:n_out]
    return y


def compute_log_spec(path: Path, spec: PreprocessingSpec, device: torch.device) -> np.ndarray:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
    samples = torch.from_numpy(np.ascontiguousarray(audio[:, 0])).to(device)
    y = gpu_resample(samples, sr, spec.sample_rate, spec)
    window = torch.hann_window(spec.n_fft, periodic=True, device=device, dtype=y.dtype)
    stft = torch.stft(
        y,
        n_fft=spec.n_fft,
        hop_length=spec.hop_length,
        window=window,
        center=False,
        return_complex=True,
        onesided=True,
    )
    lo, hi = spec.bin_range
    power = (stft.real.pow(2) + stft.imag.pow(2))[lo:hi, :]
    logp = torch.log(power + spec.log_floor)
    return logp.detach().float().cpu().numpy()


def precompute_specs(wavs: list[Path], cache_dir: Path, spec: PreprocessingSpec, device: torch.device, transpose: bool = False) -> dict[str, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict] = {}
    t0 = time.time()
    for i, wav in enumerate(wavs, start=1):
        stem = wav.stem
        bin_path = cache_dir / f"{stem}.spec.f32"
        js_path = cache_dir / f"{stem}.spec.json"
        if bin_path.is_file() and js_path.is_file():
            info = json.loads(js_path.read_text())
            meta[stem] = info
            continue
        t1 = time.time()
        arr = compute_log_spec(wav, spec, device)
        tmp = bin_path.with_suffix(".tmp")
        if transpose:  # v4: frames-major layout so a 10 s window is one contiguous ~20 KB read (cache >> RAM for 12y)
            np.ascontiguousarray(arr.astype(np.float32, copy=False).T).tofile(tmp)
        else:
            arr.astype(np.float32, copy=False).tofile(tmp)
        os.replace(tmp, bin_path)
        info = {
            "file": wav.name,
            "stem": stem,
            "n_bins": int(arr.shape[0]),
            "n_frames": int(arr.shape[1]),
            "dtype": "float32",
            "path": str(bin_path),
        }
        if transpose:
            info["layout"] = "frames_bins"
        js_path.write_text(json.dumps(info) + "\n")
        meta[stem] = info
        log(f"spec [{i}/{len(wavs)}] {wav.name} frames={arr.shape[1]} {time.time()-t1:.1f}s")
        if i % 10 == 0:
            torch.cuda.empty_cache()
    log(f"spec cache ready for {len(meta)} files in {time.time()-t0:.1f}s")
    return meta


def is_val_day(stem: str) -> bool:
    # MARS-20150728T000000Z-2kHz -> 28
    try:
        ymd = stem.split("-")[1][:8]
        day = int(ymd[6:8])
    except Exception:
        day = abs(hash(stem)) % 7
    return (day % 7) == 0


_COLS: dict = {}
_STEMS: list = []


class Row:
    """Compact index row (v4): one int; columns live in module-level numpy arrays (fork-shared, tiny RAM)."""
    __slots__ = ("i",)

    def __init__(self, i: int) -> None:
        self.i = i

    def __getitem__(self, k: str):
        c = _COLS
        if k == "stem":
            return _STEMS[int(c["stem"][self.i])]
        if k == "val":
            return bool(c["val"][self.i])
        if k == "hard_neg":
            return bool(c["hard"][self.i])
        if k == "frame0":
            return int(c["frame0"][self.i])
        return float(c[k][self.i])


def build_index(
    teacher_dir: Path,
    spec_meta: dict[str, dict],
    spec: PreprocessingSpec,
    label_offset_s: float = 0.0,
    stems: set[str] | None = None,
) -> tuple[list, dict]:
    stats = {
        "train": 0,
        "val": 0,
        "hard_neg_train": 0,
        "skipped_no_spec": 0,
        "skipped_short": 0,
        "skipped_no_mbari": 0,
    }
    acc = {k: [] for k in ("stem", "frame0", "start_s", "p_mbari", "p_light", "val", "hard")}
    _STEMS.clear()
    for npz in sorted(teacher_dir.glob("*.npz")):
        stem = npz.stem
        if stems is not None and stem not in stems:
            continue
        if stem not in spec_meta:
            stats["skipped_no_spec"] += 1
            continue
        data = np.load(npz)
        starts = np.asarray(data["starts"], dtype=np.float64)
        pm = np.asarray(data["p_mbari"], dtype=np.float32)
        pl = np.asarray(data["p_light"], dtype=np.float32)
        n_frames = int(spec_meta[stem]["n_frames"])
        val = is_val_day(stem)
        ok_m = np.isfinite(pm)
        stats["skipped_no_mbari"] += int((~ok_m).sum())
        # F1: MBARI scores a 25 s window [st, st+25); centre the 10 s student window inside it.
        frame0 = np.rint((starts + label_offset_s) * spec.sample_rate / spec.hop_length).astype(np.int64)
        ok_s = (frame0 >= 0) & (frame0 + spec.window_frames <= n_frames)
        stats["skipped_short"] += int((ok_m & ~ok_s).sum())
        keep = ok_m & ok_s
        n = int(keep.sum())
        if n == 0:
            continue
        pmk, plk = pm[keep], pl[keep]
        hard = np.isfinite(plk) & (plk >= HARD_NEG_LIGHT) & (pmk < HARD_NEG_MBARI)
        sid = len(_STEMS)
        _STEMS.append(stem)
        acc["stem"].append(np.full(n, sid, dtype=np.int32))
        acc["frame0"].append(frame0[keep].astype(np.int32))
        acc["start_s"].append(starts[keep].astype(np.float64))
        acc["p_mbari"].append(pmk)
        acc["p_light"].append(plk)
        acc["val"].append(np.full(n, val, dtype=bool))
        acc["hard"].append(hard)
        if val:
            stats["val"] += n
        else:
            stats["train"] += n
            stats["hard_neg_train"] += int(hard.sum())
    _COLS.clear()
    for k, v in acc.items():
        _COLS[k] = np.concatenate(v) if v else np.zeros(0)
    n_rows = int(len(_COLS["frame0"]))
    rows = [Row(i) for i in range(n_rows)]
    stats["n_index"] = n_rows
    return rows, stats


class WindowMMAP:
    def __init__(self, spec_meta: dict[str, dict]) -> None:
        self.maps: dict[str, np.memmap] = {}
        self.fb: set[str] = set()
        for stem, info in spec_meta.items():
            if info.get("layout") == "frames_bins":
                self.fb.add(stem)
                shape = (int(info["n_frames"]), int(info["n_bins"]))
            else:
                shape = (int(info["n_bins"]), int(info["n_frames"]))
            self.maps[stem] = np.memmap(info["path"], dtype=np.float32, mode="r", shape=shape)

    def window(self, stem: str, frame0: int, width: int) -> np.ndarray:
        if stem in self.fb:
            return np.ascontiguousarray(self.maps[stem][frame0 : frame0 + width, :].T)
        return np.ascontiguousarray(self.maps[stem][:, frame0 : frame0 + width])


class Year2015Dataset(Dataset):
    def __init__(self, rows: list[dict], mmap: WindowMMAP, width: int, training: bool, seed: int) -> None:
        self.rows = rows
        self.mmap = mmap
        self.width = width
        self.training = training
        self.rng = np.random.RandomState(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        arr = self.mmap.window(row["stem"], row["frame0"], self.width)
        x = torch.from_numpy(arr).unsqueeze(0)  # [1, F, T]
        if NORM_INPUT:
            x = (x - INPUT_MEAN) / INPUT_STD  # F3
        return {
            "x": x,
            "p_mbari": torch.tensor([row["p_mbari"]], dtype=torch.float32),
            "hard_neg": torch.tensor([1.0 if row["hard_neg"] else 0.0], dtype=torch.float32),
        }


def spec_augment(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """x: [B, 1, F, T] log-power. Freq/time masks + gain jitter.

    `rng` must be a CPU generator — PyTorch rejects CUDA generators for these ops.
    """
    b, _, f, t = x.shape
    gain = (torch.randn(b, 1, 1, 1, generator=rng) * 0.4).to(x.device)
    x = x + gain
    fill = x.mean(dim=(2, 3), keepdim=True) if MASK_FILL_MEAN else 0.0  # F2
    for _ in range(2):
        w = int(torch.randint(0, 9, (1,), generator=rng))
        if w == 0:
            continue
        lo = int(torch.randint(0, max(1, f - w + 1), (1,), generator=rng))
        x = x.clone()
        x[:, :, lo : lo + w, :] = fill if not MASK_FILL_MEAN else fill.expand(-1, -1, w, x.shape[3])
    for _ in range(2):
        w = int(torch.randint(0, 17, (1,), generator=rng))
        if w == 0:
            continue
        lo = int(torch.randint(0, max(1, t - w + 1), (1,), generator=rng))
        x = x.clone()
        x[:, :, :, lo : lo + w] = fill if not MASK_FILL_MEAN else fill.expand(-1, -1, x.shape[2], w)
    return x


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(np.int32)
    if y.min() == y.max():
        return float("nan")
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(int(y.sum()), 1)
    # prepend origin
    rec = np.concatenate([[0.0], rec])
    prec = np.concatenate([[1.0], prec])
    trapz = getattr(np, 'trapezoid', None) or np.trapz  # env fix: np.trapz removed in newer numpy
    return float(trapz(prec, rec))


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(np.int32)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Mann-Whitney
    ranks = np.argsort(np.argsort(s))
    # simpler pairwise via sorting
    order = np.argsort(s)
    y_sorted = y[order]
    n_neg = 0
    good = 0.0
    for label in y_sorted:
        if label == 0:
            n_neg += 1
        else:
            good += n_neg
    return float(good / (pos.size * neg.size))


def binary_f1(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = s >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"threshold": float(thr), "precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def pick_thresholds(y: np.ndarray, s: np.ndarray) -> dict:
    # unique-ish grid from scores plus a dense linspace
    qs = np.quantile(s, np.linspace(0.0, 1.0, 401))
    grid = np.unique(np.concatenate([qs, np.linspace(0.0, 1.0, 201)]))
    points = [binary_f1(y, s, float(t)) for t in grid]
    best = max(points, key=lambda p: (p["f1"], p["threshold"]))
    cands = [p for p in points if p["recall"] + 1e-15 >= LIGHT_V1_RECALL]
    matched = max(cands, key=lambda p: (p["threshold"], p["f1"])) if cands else min(points, key=lambda p: abs(p["recall"] - LIGHT_V1_RECALL))
    return {"best_f1": best, "matched_recall": matched, "n_grid": len(grid)}


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * base * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model: WhaleMixV2, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    logits_all = []
    targets = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        if CHANNELS_LAST:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=device.type == "cuda" and AMP_ON):  # F7/F10
            logits = model(x)
        logits_all.append(logits.squeeze(1).float().cpu().numpy())
        targets.append(batch["p_mbari"].squeeze(1).numpy())
    s = 1 / (1 + np.exp(-np.concatenate(logits_all)))
    p = np.concatenate(targets)
    y = (p >= 0.7).astype(np.int32)
    bce = float(np.mean(-(p * np.log(s + 1e-8) + (1 - p) * np.log(1 - s + 1e-8))))
    metrics = {
        "n": int(len(s)),
        "silver_pos": int(y.sum()),
        "bce_soft": bce,
        "pr_auc_silver_0.7": pr_auc(y, s),
        "roc_auc_silver_0.7": roc_auc(y, s),
        "thresholds": pick_thresholds(y, s),
        "score_mean": float(s.mean()),
        "score_p50": float(np.median(s)),
        "score_p99": float(np.quantile(s, 0.99)),
    }
    return metrics


def export_onnx(model: WhaleMixV2, path: Path, n_bins: int, n_frames: int) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = ProbabilityHead(model).eval().cpu()
    x = torch.zeros(1, 1, n_bins, n_frames)
    torch.onnx.export(
        wrapped,
        x,
        str(path),
        input_names=["spectrogram"],
        output_names=["probabilities"],
        dynamic_axes={"spectrogram": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path)}


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--teacher-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True, help="Light v1 bundle directory (bundle.json)")
    parser.add_argument("--sealed-names", type=Path, required=True)
    parser.add_argument("--max-updates", type=int, default=40000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--mixup-p", type=float, default=0.3)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--early-stop-vals", type=int, default=8)
    parser.add_argument("--label-offset-s", type=float, default=7.5, help="F1; 0 = old v2 behaviour")
    parser.add_argument("--mask-fill", choices=["mean", "zero"], default="mean", help="F2; zero = old")
    parser.add_argument("--no-input-norm", action="store_true", help="F3 off = old")
    parser.add_argument("--target", choices=["soft", "hard"], default="soft", help="F4")
    parser.add_argument("--hard-thr", type=float, default=0.7)
    parser.add_argument("--pos-weight", type=float, default=1.0, help="F4")
    parser.add_argument("--no-augment", action="store_true", help="disable SpecAugment+mixup (overfit test)")
    parser.add_argument("--files", type=str, default="", help="comma list of stems to use (overfit test)")
    parser.add_argument("--val-on-train", action="store_true", help="validate on the training rows (overfit test)")
    parser.add_argument("--init-from", type=Path, default=None, help="F6: load model weights only (fresh optimizer)")
    parser.add_argument("--val-stride", type=int, default=1, help="F8: use every Nth val window (1 = full val)")
    parser.add_argument("--amp", choices=["fp16", "bf16", "fp32"], default="fp16", help="F10 (fp16 = old behaviour)")
    parser.add_argument("--channels-last", action="store_true", help="F10")
    parser.add_argument("--val-sub", type=int, default=0, help="F9: fixed val subsample size for in-run checks (all silver positives kept + fixed-seed negatives); full val is scored at the end")
    parser.add_argument("--val-sub-seed", type=int, default=12345)
    parser.add_argument("--fresh", action="store_true", help="ignore an existing latest.pt in --out-dir")
    args = parser.parse_args()
    global MASK_FILL_MEAN, NORM_INPUT, AMP_DTYPE, AMP_ON, CHANNELS_LAST
    AMP_ON = args.amp != "fp32"
    AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else torch.float16
    CHANNELS_LAST = args.channels_last
    MASK_FILL_MEAN = args.mask_fill == "mean"
    NORM_INPUT = not args.no_input_norm
    if args.no_augment:
        args.mixup_p = 0.0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"train_v2 device={device} gpu={gpu_util()} torch={torch.__version__}")

    sealed = set()
    if args.sealed_names.is_file():
        for line in args.sealed_names.read_text().splitlines():
            s = line.strip()
            if s:
                sealed.add(s)
                sealed.add(Path(s).name)
                sealed.add(Path(s).stem)
    wavs = sorted(p for p in args.wav_dir.glob("*.wav") if p.name not in sealed and p.stem not in sealed)
    only = {s.strip() for s in args.files.split(",") if s.strip()} or None
    if only:
        wavs = [p for p in wavs if p.stem in only]
    leak = [p for p in args.wav_dir.glob("*.wav") if p.name in sealed or p.stem in sealed]
    if leak:
        log(f"REFUSING: sealed overlap { [p.name for p in leak] }")
        return 2
    log(f"train wavs={len(wavs)} sealed_excluded={len(sealed)}")

    spec = spec_from_bundle(args.bundle)
    log(f"preprocessing hash={spec.hash} bins={spec.n_bins} frames={spec.window_frames}")
    cache_dir = args.out_dir / "spec-cache"
    spec_meta = precompute_specs(wavs, cache_dir, spec, device)

    rows, index_stats = build_index(args.teacher_dir, spec_meta, spec, args.label_offset_s, only)
    log(f"fixes: label_offset_s={args.label_offset_s} mask_fill={args.mask_fill} input_norm={NORM_INPUT} target={args.target} pos_weight={args.pos_weight} augment={not args.no_augment} init_from={args.init_from}")
    log(f"index {index_stats}")
    train_rows = [r for r in rows if not r["val"]]
    val_rows = [r for r in rows if r["val"]]
    full_val_rows = None
    if args.val_sub and len(val_rows) > args.val_sub:  # F9
        full_val_rows = list(val_rows)
        pos = [r for r in val_rows if r["p_mbari"] >= 0.7]
        neg = [r for r in val_rows if r["p_mbari"] < 0.7]
        k = max(0, args.val_sub - len(pos))
        pick = np.random.RandomState(args.val_sub_seed).choice(len(neg), size=min(k, len(neg)), replace=False)
        val_rows = sorted(pos + [neg[i] for i in pick], key=lambda r: (r["stem"], r["frame0"]))
        log(f"F9: in-run val subsample {len(val_rows)} rows ({len(pos)} silver positives, all kept; seed {args.val_sub_seed}); full val {len(full_val_rows)} at the end")
    if args.val_stride > 1:  # F8: deterministic val subsample for quick experiments (full val = stride 1)
        val_rows = val_rows[:: args.val_stride]
    if args.val_on_train:  # overfit test: train AND score on every selected row
        train_rows = list(rows)
        val_rows = list(rows)
    if not train_rows or not val_rows:
        log("empty train or val index")
        return 2
    (args.out_dir / "index-stats.json").write_text(json.dumps(index_stats, indent=2) + "\n")

    mmap = WindowMMAP(spec_meta)
    train_ds = Year2015Dataset(train_rows, mmap, spec.window_frames, True, args.seed)
    val_ds = Year2015Dataset(val_rows, mmap, spec.window_frames, False, args.seed + 1)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=max(2, args.workers // 2),
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    model = WhaleMixV2().to(device)
    if CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last)
    arch = describe(model)
    log(f"architecture {arch}")
    (args.out_dir / "architecture.json").write_text(json.dumps(arch, indent=2) + "\n")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # GradScaler only for fp16 (bf16/fp32 do not need loss scaling)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and AMP_ON and AMP_DTYPE == torch.float16)
    rng = torch.Generator()
    rng.manual_seed(args.seed)

    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_update = 0
    best_score = -1.0
    best_update = 0
    vals_since_best = 0
    latest = ckpt_dir / "latest.pt"
    if args.init_from is not None and not latest.is_file():
        model.load_state_dict(torch.load(args.init_from, map_location=device, weights_only=False)["model"])
        log(f"F6: initialised model weights from {args.init_from}")
    if latest.is_file() and not args.fresh:
        payload = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])
        start_update = int(payload.get("update") or 0)
        best_score = float(payload.get("best_score") or -1)
        best_update = int(payload.get("best_update") or 0)
        log(f"resumed latest.pt at update={start_update} best={best_score:.4f}@{best_update}")

    t0 = time.time()
    model.train()
    update = start_update
    iterator = iter(train_loader)
    last_log = time.time()
    running = 0.0
    running_n = 0

    def save(reason: str, upd: int, val_metrics: dict | None = None, best: bool = False) -> None:
        payload = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "update": upd,
            "best_score": best_score,
            "best_update": best_update,
            "architecture": arch,
            "reason": reason,
            "val": val_metrics,
            "saved_at": now_pt(),
        }
        atomic_save(payload, ckpt_dir / "latest.pt")
        if best:
            atomic_save(payload, ckpt_dir / "best.pt")
        (ckpt_dir / "resume_state.json").write_text(
            json.dumps(
                {
                    "update": upd,
                    "best_score": best_score,
                    "best_update": best_update,
                    "reason": reason,
                    "saved_at": now_pt(),
                    "parameters": arch["parameters"],
                },
                indent=2,
            )
            + "\n"
        )

    log(f"starting session from update {update} max={args.max_updates} batch={args.batch} gpu={gpu_util()}")
    while update < args.max_updates:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        x = batch["x"].to(device, non_blocking=True)
        target = batch["p_mbari"].to(device, non_blocking=True)
        hard = batch["hard_neg"].to(device, non_blocking=True)
        if args.mixup_p > 0 and torch.rand(1, generator=rng).item() < args.mixup_p:
            lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
            lam = max(lam, 1.0 - lam)
            idx = torch.randperm(x.size(0), generator=rng).to(device)
            x = lam * x + (1 - lam) * x[idx]
            target = lam * target + (1 - lam) * target[idx]
            hard = torch.maximum(hard, hard[idx])  # keep emphasis if either is hard-neg
        if not args.no_augment:
            x = spec_augment(x, rng)
        w = torch.where(hard > 0.5, torch.full_like(hard, HARD_NEG_WEIGHT), torch.ones_like(hard))
        opt.zero_grad(set_to_none=True)
        if CHANNELS_LAST:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=device.type == "cuda" and AMP_ON):
            logits = model(x)
            tgt = (target >= args.hard_thr).float() if args.target == "hard" else target  # F4
            pw = torch.tensor([args.pos_weight], device=device) if args.pos_weight != 1.0 else None
            per = F.binary_cross_entropy_with_logits(logits.float(), tgt, reduction="none", pos_weight=pw)
            loss = (per * w).sum() / w.sum().clamp(min=1.0)
        if not torch.isfinite(loss):
            log(f"non-finite loss at update {update}; skipping")
            opt.zero_grad(set_to_none=True)
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = lr_at(update, args.lr, args.warmup, args.max_updates)
        for group in opt.param_groups:
            group["lr"] = lr
        scaler.step(opt)
        scaler.update()
        update += 1
        running += float(loss.detach().cpu())
        running_n += 1
        if update <= 30 or update % 20 == 0 or time.time() - last_log >= 5:
            avg = running / max(running_n, 1)
            ups = update / max(time.time() - t0, 1e-6)
            log(
                f"update {update}/{args.max_updates} loss={avg:.4f} lr={lr:.2e} "
                f"{ups:.2f} u/s gpu={gpu_util()}"
            )
            running = 0.0
            running_n = 0
            last_log = time.time()
            if update <= 30 and "0 %" in gpu_util() and update >= 8:
                log("WARNING: GPU util still 0% after several updates")

        do_val = update % args.val_every == 0 or update == args.max_updates
        do_ckpt = update % args.ckpt_every == 0 or update == args.max_updates
        if do_val:
            metrics = evaluate(model, val_loader, device)
            score = metrics["pr_auc_silver_0.7"]
            improved = score > best_score + 1e-5
            if improved:
                best_score = float(score)
                best_update = update
                vals_since_best = 0
            else:
                vals_since_best += 1
            log(
                f"VAL update={update} PR-AUC={score:.4f} ROC={metrics['roc_auc_silver_0.7']:.4f} "
                f"BCE={metrics['bce_soft']:.4f} best={best_score:.4f}@{best_update} "
                f"thr_best={metrics['thresholds']['best_f1']} "
                f"thr_matched={metrics['thresholds']['matched_recall']}"
            )
            (args.out_dir / "val-latest.json").write_text(json.dumps({"update": update, **metrics}, indent=2) + "\n")
            save("val", update, metrics, best=improved)
            model.train()
            if vals_since_best >= args.early_stop_vals:
                log(f"early stop after {vals_since_best} vals without PR-AUC improvement")
                break
        elif do_ckpt:
            save("periodic", update)

    # Reload best for export
    best_path = ckpt_dir / "best.pt"
    if best_path.is_file():
        payload = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
        log(f"loaded best.pt update={payload.get('update')} score={payload.get('best_score')}")
        val_metrics = payload.get("val") or evaluate(model, val_loader, device)
        if full_val_rows is not None:  # F9: score the FULL val set at the end; keep best_full.pt by full-val PR-AUC
            full_loader = DataLoader(Year2015Dataset(full_val_rows, mmap, spec.window_frames, False, args.seed + 1),
                                     batch_size=args.batch, shuffle=False, num_workers=max(2, args.workers // 2), pin_memory=True)
            cands = {"best": payload}
            last_p = ckpt_dir / "latest.pt"
            if last_p.is_file():
                lp = torch.load(last_p, map_location=device, weights_only=False)
                if lp.get("update") != payload.get("update"):
                    cands["latest"] = lp
            full = {}
            for name, pl in cands.items():
                model.load_state_dict(pl["model"])
                full[name] = evaluate(model, full_loader, device)
                log(f"FULL-VAL {name} update={pl.get('update')} PR-AUC={full[name]['pr_auc_silver_0.7']:.4f} ROC={full[name]['roc_auc_silver_0.7']:.4f} best_f1={full[name]['thresholds']['best_f1']['f1']:.4f}")
            win = max(full, key=lambda k: full[k]["pr_auc_silver_0.7"])
            model.load_state_dict(cands[win]["model"])
            atomic_save({**cands[win], "full_val": full[win], "selected_from": win}, ckpt_dir / "best_full.pt")
            (args.out_dir / "full-val.json").write_text(json.dumps({k: {"update": cands[k].get("update"), **v} for k, v in full.items()}, indent=2) + "\n")
            log(f"FULL-VAL selected {win} -> checkpoints/best_full.pt")
            val_metrics = full[win]
    else:
        val_metrics = evaluate(model, val_loader, device)
        save("final", update, val_metrics, best=True)

    onnx_path = args.out_dir / "export" / "model.onnx"
    try:
        onnx_info = export_onnx(model, onnx_path, spec.n_bins, spec.window_frames)
        log(f"exported ONNX {onnx_info}")
    except Exception as exc:
        onnx_info = {"error": str(exc)}
        log(f"ONNX export failed: {exc}")

    summary = {
        "architecture": arch,
        "index": index_stats,
        "updates": update,
        "best_update": best_update,
        "best_val_pr_auc_silver_0.7": best_score,
        "val": val_metrics,
        "val_selected_thresholds": (val_metrics or {}).get("thresholds"),
        "note": "Thresholds were selected on the internal Year 2015 val split (silver MBARI 0.7 labels). Not fitted on the sealed 163-file set.",
        "onnx": onnx_info,
        "hard_neg": {"light": HARD_NEG_LIGHT, "mbari": HARD_NEG_MBARI, "weight": HARD_NEG_WEIGHT},
        "preprocessing_hash": spec.hash,
        "elapsed_s": time.time() - t0,
        "finished_at": now_pt(),
    }
    (args.out_dir / "training-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"done {json.dumps({k: summary[k] for k in ('updates','best_update','best_val_pr_auc_silver_0.7','elapsed_s')})}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
