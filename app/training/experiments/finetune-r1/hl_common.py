"""Shared helpers for fine-tune round 1: chunked spectrogram identical to train_v4.compute_log_spec (works for
112-h DCLDE files), human-label window labelling, and val split rules."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
from scipy.signal import upfirdn

HERE = Path(__file__).resolve().parent
_TRAINING = Path(os.environ.get("WHALEMIX_TRAINING_SRC", HERE.parents[2]))
_SCRIPTS = Path(os.environ.get("WHALEMIX_SCRIPTS", _TRAINING / "whale_mix"))
for p in (str(_SCRIPTS), str(_TRAINING)):
    if p not in sys.path:
        sys.path.insert(0, p)
import train_v4 as T  # noqa: E402
from whalemix_training.preprocess import resample_ratio, resample_filter, resampled_length  # noqa: E402


def resample_np(x: np.ndarray, src: int, dst: int, spec) -> np.ndarray:
    """Polyphase equivalent of train_v4.gpu_resample (same taps, same centring and length)."""
    up, down = resample_ratio(src, dst)
    if up == down:
        return x.astype(np.float32)
    taps = np.asarray(resample_filter(up, down, spec.resample_half_taps_per_phase, spec.resample_kaiser_beta), dtype=np.float64)
    half = (len(taps) - 1) // 2
    n_out = resampled_length(len(x), up, down)
    y = upfirdn(taps, x.astype(np.float64), up=up, down=1)[half:half + len(x) * up]
    if len(y) < len(x) * up:
        y = np.pad(y, (0, len(x) * up - len(y)))
    if down > 1:
        y = y[::down]
    return y[:n_out].astype(np.float32)


def log_spec_np(y: np.ndarray, spec) -> np.ndarray:
    t = torch.from_numpy(y)
    win = torch.hann_window(spec.n_fft, periodic=True, dtype=t.dtype)
    st = torch.stft(t, n_fft=spec.n_fft, hop_length=spec.hop_length, window=win, center=False, return_complex=True, onesided=True)
    lo, hi = spec.bin_range
    p = (st.real.pow(2) + st.imag.pow(2))[lo:hi, :]
    return torch.log(p + spec.log_floor).float().numpy()


def compute_log_spec_any(path: Path, spec, device=None, chunk_s: float = 1800.0) -> np.ndarray:
    """[bins, frames]. Short files: train_v4.compute_log_spec on `device` (identical to training). Long files: chunked
    CPU path with a 30 s resample margin; frames are cut on the hop grid so the result equals the whole-file transform."""
    info = sf.info(str(path))
    if info.duration <= 6 * 3600 and device is not None:
        return T.compute_log_spec(path, spec, device)
    sr = info.samplerate
    up, down = resample_ratio(sr, spec.sample_rate)
    hop_in = spec.hop_length * down / up  # input samples per frame
    assert abs(hop_in - round(hop_in)) < 1e-9, "hop must map to whole input samples"
    hop_in = int(round(hop_in))
    nfft_in = int(np.ceil(spec.n_fft * down / up))
    n = info.frames
    n_out = resampled_length(n, up, down)
    n_frames = 1 + (n_out - spec.n_fft) // spec.hop_length
    margin = int(30 * sr) // hop_in * hop_in
    step = int(chunk_s * sr) // hop_in * hop_in
    out = []
    with sf.SoundFile(str(path)) as f:
        for a in range(0, n_frames * hop_in, step):
            f0 = a // hop_in
            f1 = min(n_frames, (a + step) // hop_in)
            lo = max(0, a - margin)
            hi = min(n, (f1 - 1) * hop_in + nfft_in + margin)
            f.seek(lo)
            x = f.read(hi - lo, dtype="float32", always_2d=True)[:, 0]
            y = resample_np(x, sr, spec.sample_rate, spec)
            off = (a - lo) * up // down
            need = (f1 - f0 - 1) * spec.hop_length + spec.n_fft
            seg = y[off:off + need]
            if len(seg) < need:  # file end: match whole-file zero tail behaviour of the resampler
                seg = np.pad(seg, (0, need - len(seg)))
            out.append(log_spec_np(seg, spec))
    return np.concatenate(out, axis=1)


def label_windows(n_frames: int, spec, blue_a, hop_frames: int, span_s: float, pos_min_s: float = 3.0):
    """Student native windows (offset 0: human boxes are aligned to the student's own window, unlike MBARI's
    25 s window that needed +7.5 s). label 1 if overlap with a Blue A box >= min(pos_min_s, 0.5*call), 0 if no
    overlap at all, -1 (ignored) otherwise."""
    starts = np.arange(0, n_frames - spec.window_frames + 1, hop_frames)
    t0 = starts * spec.hop_length / spec.sample_rate
    t1 = t0 + span_s
    lab = np.zeros(len(starts), dtype=np.int8)
    for s, e in blue_a:
        ov = np.clip(np.minimum(t1, e) - np.maximum(t0, s), 0, None)
        need = min(pos_min_s, 0.5 * max(e - s, 1e-3))
        lab = np.where(ov >= need, 1, np.where((ov > 0) & (lab != 1), -1, lab))
    return starts, lab


def human_val(f: dict) -> bool:
    """Held-out human val (grouped by recorder-day / annotated period; never random windows)."""
    g = f["group"]
    if g.startswith("02_OOI"):
        return "HYDBBA106_20170120" in f["rel"]
    if g.startswith("03_DCLDE"):
        return "120626" in f["rel"]
    if g.startswith("01_CCES") and f["start_utc"]:
        return int(f["start_utc"][8:10]) % 4 == 0  # CCES drift 007: every 4th UTC day
    return False


def negative_scope(f: dict):
    """CCES/OOI: whole file reviewed (README: all potential calls annotated). DCLDE 112-h files: only within 10 min of
    any annotated call (A/B/D), since sparse A labels in 224 h are not trusted as exhaustive."""
    if f["group"].startswith("03_DCLDE"):
        spans = [(s - 600, e + 600) for s, e in f["blue_a"]] + [(c[0] - 600, c[1] + 600) for c in f["other_calls"]]
        return spans
    return None
