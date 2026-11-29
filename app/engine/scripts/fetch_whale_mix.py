#!/usr/bin/env python3
"""Install the Whale-Mix bundle the desktop worker runs.

The worker never downloads weights. This script fetches ``whalemix_fp32.onnx`` from the
public GitHub release ``v1.0-whale-mix``, checks the size and SHA-256 published in
``SHA256SUMS.txt``, and writes ``model.onnx`` plus ``bundle.json``.

Preprocessing is the training contract (``whalemix_training.preprocess.PreprocessingSpec``)
with the 0–200 Hz crop Whale-Mix was trained on, then ``(x + 11) / 2.7`` as
``global_standardize`` mean -11, std 2.7. The +7.5 s label offset is a training shift
and is not part of inference. The decision threshold is 0.378.

The download uses the public release URL. No GitHub token is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

RELEASE = "v1.0-whale-mix"
REPO = "acheronx0577/whale-mix"
ASSET = "whalemix_fp32.onnx"
RELEASE_BASE = f"https://github.com/{REPO}/releases/download/{RELEASE}"
ONNX_SHA256 = "5898d6671e29a3d50c2e03c9664371a26e6f1e702ff77e440ba569becea1277b"
ONNX_SIZE = 73_183_775
CHECKPOINT_SHA256 = "106b3567e974f673fee0d351c75d07604ec97b8aa44bd626b6460f829c804602"
THRESHOLD = 0.378
INPUT_MEAN = -11.0
INPUT_STD = 2.7

# Canonical document from PreprocessingSpec.to_json() for fmax_hz=200 and the
# Whale-Mix input norm. ``--self-check`` recomputes it from the training module.
PREPROCESSING = {
    "sample_rate": 4000,
    "n_fft": 1024,
    "hop_length": 400,
    "window": "hann_periodic",
    "fmin_hz": 0.0,
    "fmax_hz": 200.0,
    "compression": "log",
    "log_floor": 1e-6,
    "pcen": {"time_constant_s": 2.0, "gain": 0.98, "bias": 2.0, "power": 0.5, "eps": 1e-6},
    "window_seconds": 10.0,
    "window_hop_seconds": 5.0,
    "resample_half_taps_per_phase": 16,
    "resample_kaiser_beta": 8.6,
    "normalization": {"kind": "global_standardize", "mean": INPUT_MEAN, "std": INPUT_STD},
    "channel_policy": "independent",
    "dtype": "float32",
    "layout": "NCFT",
    "contract_version": 1,
    "window_frames": 100,
    "window_hop_frames": 50,
    "bin_start": 0,
    "bin_end": 52,
}

LABEL_MAP = {
    "version": "whale-mix-1",
    "whale_targets": ["blue_a"],
    "context_targets": [],
    "outputs": ["blue_a"],
}

PROFILES = {
    "profiles_version": "whale-mix-1",
    "profiles": [
        {
            "id": "blue_whale",
            "status": "required",
            "outputs": ["blue_a"],
            "required_max_hz": 100,
        }
    ],
    "context_required_max_hz": {},
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def training_src() -> Path:
    return repo_root() / "app" / "training"


def canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_hash(obj: object) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def training_spec_json() -> dict:
    src = str(training_src())
    if src not in sys.path:
        sys.path.insert(0, src)
    from whalemix_training.preprocess import PreprocessingSpec

    spec = PreprocessingSpec(
        fmax_hz=200.0,
        normalization={"kind": "global_standardize", "mean": INPUT_MEAN, "std": INPUT_STD},
    )
    return spec.to_json()


def self_check() -> None:
    live = training_spec_json()
    if canonical_hash(live) != canonical_hash(PREPROCESSING):
        raise SystemExit("embedded preprocessing JSON does not match PreprocessingSpec.to_json()")
    if live["bin_end"] - live["bin_start"] != 52 or live["window_frames"] != 100:
        raise SystemExit("Whale-Mix spec is not 52 x 100")
    span = ((live["window_frames"] - 1) * live["hop_length"] + live["n_fft"]) / live["sample_rate"]
    if abs(span - 10.156) > 1e-12:
        raise SystemExit(f"window span is {span}, expected 10.156 s")
    if live["window_hop_frames"] != 50:
        raise SystemExit("window hop is not 5 s")
    norm = live["normalization"]
    if norm["kind"] != "global_standardize" or norm["mean"] != -11.0 or norm["std"] != 2.7:
        raise SystemExit("input norm is not (x + 11) / 2.7")
    print(f"self-check ok preprocessing_hash={canonical_hash(live)}")


def parse_sums(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        digest, name = parts[0], parts[-1].lstrip("*")
        found[Path(name).name] = digest.lower()
    return found


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "whale-mix-fetch"})
    try:
        with urllib.request.urlopen(request) as response, tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"download failed for {url}: {exc}") from exc
    tmp.replace(dest)


def download_release(dest: Path) -> None:
    """Fetch the public release assets. No token."""
    dest.mkdir(parents=True, exist_ok=True)
    download_file(f"{RELEASE_BASE}/SHA256SUMS.txt", dest / "SHA256SUMS.txt")
    download_file(f"{RELEASE_BASE}/{ASSET}", dest / ASSET)


def verify_onnx(path: Path, sums_text: str | None) -> str:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != ONNX_SIZE or digest != ONNX_SHA256:
        raise SystemExit(
            f"{path.name} failed the pinned check: size {size} sha256 {digest} "
            f"(expected {ONNX_SIZE} {ONNX_SHA256})"
        )
    if sums_text is not None:
        published = parse_sums(sums_text).get(ASSET)
        if published != ONNX_SHA256:
            raise SystemExit(f"SHA256SUMS.txt entry for {ASSET} is {published}, expected {ONNX_SHA256}")
    return digest


def write_bundle(model_path: Path, bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    target = bundle_dir / "model.onnx"
    if model_path.resolve() != target.resolve():
        shutil.copyfile(model_path, target)
    digest = verify_onnx(target, None)
    preprocessing = PREPROCESSING
    try:
        preprocessing = training_spec_json()
    except Exception:
        preprocessing = PREPROCESSING
    if canonical_hash(preprocessing) != canonical_hash(PREPROCESSING):
        raise SystemExit("training spec drifted from the embedded Whale-Mix contract")
    label_hash = canonical_hash(LABEL_MAP)
    pre_hash = canonical_hash(preprocessing)
    manifest = {
        "schema": "whalemix-model-bundle/1",
        "artifact_kind": "selected",
        "model": {
            "file": "model.onnx",
            "sha256": digest,
            "size_bytes": ONNX_SIZE,
            "format": "onnx",
            "opset": 18,
            "precision": "fp32",
            "input": {"name": "spectrogram", "shape": ["batch", 1, 52, 100]},
            "output": {"name": "probabilities", "shape": ["batch", 1], "activation": "sigmoid"},
        },
        "label_map": LABEL_MAP,
        "label_map_hash": label_hash,
        "profiles": PROFILES,
        "preprocessing": preprocessing,
        "preprocessing_hash": pre_hash,
        "thresholds": {"blue_a": THRESHOLD},
        "threshold_status": "validation-calibrated",
        "lineage": {
            "model_name": "Whale-Mix",
            "architecture": "whalemix_v2_pro_convnext_bigru",
            "parameters": "18.27M",
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "onnx_asset": ASSET,
            "release": RELEASE,
        },
        "qualification": {
            "status": "qualified",
            "model": "Whale-Mix",
            "decision_threshold": THRESHOLD,
            "precision": 0.863,
            "recall": 0.755,
            "sealed_test": {
                "files": 163,
                "hours": 527.6,
                "calls": 1537,
                "f1": 80.54,
                "average_precision": 0.8723,
                "false_alarms_per_hour": 0.354,
            },
            "note": "Light v1 is not this bundle. Threshold 0.378 is the sealed matched-recall operating point.",
        },
    }
    manifest["manifest_hash"] = canonical_hash({k: v for k, v in manifest.items() if k != "created_unix"})
    text = json.dumps(manifest, indent=2) + "\n"
    (bundle_dir / "bundle.json").write_text(text, encoding="utf-8")
    evidence = {
        "model": "Whale-Mix",
        "release": RELEASE,
        "onnx_sha256": digest,
        "onnx_size_bytes": ONNX_SIZE,
        "threshold": THRESHOLD,
        "preprocessing_hash": pre_hash,
        "input_norm": "(x + 11) / 2.7",
        "window_s": 10.156,
        "hop_s": 5.0,
        "sealed_f1": 80.54,
        "sealed_average_precision": 0.8723,
        "sealed_false_alarms_per_hour": 0.354,
        "retired": "Light v1 is not loaded by this bundle.",
    }
    (bundle_dir / "qualification-evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {bundle_dir} model sha256 {digest} threshold {THRESHOLD}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=repo_root() / "models" / "whale-mix",
        help="bundle directory (default: <repo>/models/whale-mix)",
    )
    parser.add_argument("--onnx", type=Path, help="use this ONNX file instead of downloading")
    parser.add_argument("--self-check", action="store_true", help="check the spec against the training module and exit")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return 0
    dest = args.dest
    if args.onnx:
        sums = None
        model = args.onnx
    else:
        download_release(dest)
        model = dest / ASSET
        sums_path = dest / "SHA256SUMS.txt"
        sums = sums_path.read_text(encoding="utf-8") if sums_path.is_file() else None
        if sums is None:
            raise SystemExit("release download did not include SHA256SUMS.txt")
    verify_onnx(model, sums)
    write_bundle(model, dest)
    if not args.onnx:
        extra = dest / ASSET
        if extra.is_file() and extra.resolve() != (dest / "model.onnx").resolve():
            extra.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
