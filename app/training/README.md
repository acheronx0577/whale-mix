# WhaleMix training

Development-side code. The desktop app never imports it, never trains, and never runs Laya. It runs
the Whale-Mix bundle installed by `app/engine/scripts/fetch_whale_mix.py`. Weights stay out of Git.
See release `v1.0-whale-mix`.

## Whale-Mix

Whale-Mix is the ConvNeXt + BiGRU detector in `whale_mix/`, distilled from MBARI soft scores and
trained on 2015-2026 data (1,138 files, 17.09 M training windows). That is a subset of the growing
Pacific Sound 2 kHz archive, which gains a new day of audio each day. As of Nov 30, 2026 the archive
held 3,817 daily files, about 91,600 hours, or about 33 million 10-second windows.
Including the noise-filtering data, Whale-Mix was trained on about 36 million 10-second windows in all.
If you want to, Whale-Mix can be trained on up to 40 million 10-second windows as the archive grows.
Refresh the dated count with `python app/training/whale_mix/count_pacific_sound.py`.
It is not the EfficientNet package below.

![Whale-Mix sealed-test summary](../../docs/readme/whalemix-summary.png)

Sealed test, exact reviewed-span key (163 files, 527.6 h, 1,537 calls), matched to Light v1's recall:

| Model | F1 | AP | False alarms / hour |
|---|---:|---:|---:|
| Light v1 | 75.18% | 0.7831 | 0.745 |
| MBARI | 80.70% | 0.8389 | 0.341 |
| Whale-Mix | 80.54% | 0.8723 | 0.354 |

18.27M parameters. Input 52×100 log spectrogram, 10.156 s windows, 5 s hop, norm `(x + 11) / 2.7`,
+7.5 s label offset during training. Default threshold 0.378 (precision 86.3%, recall 75.5%).
Window ROC-AUC 0.940. AP is ±0.005 against the official sweep. Checkpoint sha256
`106b3567e974f673fee0d351c75d07604ec97b8aa44bd626b6460f829c804602` (219.5 MB).

ONNX fp32 is 70 MB. CPU, 4 threads: 19 ms/window, about 14 s per audio hour, 243 MB peak RAM.
PyTorch CPU: 32 ms/window, 0.5 GB. RTX 5090: 527.6 h in 97 s.

Round-1 fine-tune (`experiments/finetune-r1`) scored 80.14 and is not the keeper. Per-recorder
thresholds span 0.17–0.35 (`experiments/calib-r2`); check a new recorder on a few labelled hours.
The lab record is `whale_mix/PROGRESS.md` and `whale_mix/FINAL.md`.

```text
python app/training/whale_mix/download_mars_year.py --year 2015 --dest /path/to/wavs
python app/training/whale_mix/pipeline12y.py --root /path/to/work --tsv listing.tsv \
    --sealed-names sealed.txt --bundle /path/to/light-v1-bundle --teacher-script /path/to/score_teachers.py
python app/training/whale_mix/train_v4.py --wav-dir ... --teacher-dir ... --out-dir ... \
    --bundle ... --sealed-names ...
```

`WHALEMIX_TRAINING_SRC` defaults to `app/training`. Raw audio, spec caches, teacher scores, prediction
dumps, and `*.pt` / `*.onnx` stay untracked.

The exact key and sealed scorer are `eval/exact/` and `eval/sealed/`. ONNX export is `export/`.

## Acoustic v1 package

`whalemix_training` is the Acoustic v1 trainer (EfficientNet-B0). Light v1 is the earlier bundle
from that trainer. It is retired: the desktop app does not load it. The app runs the Whale-Mix
bundle described in `app/engine/README.md`. The tests use short synthetic tones to check interfaces.
They say nothing about Whale-Mix accuracy.

## Install (isolated environment)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
pip install -e "app/training[model,dev]"
```

Exact versions verified for this package are in `requirements-lock.txt`.

## Entry point

`python -m whalemix_training <command> --config <run-config.json>`

| Command | Slice | What it does |
|---|---|---|
| `inventory` | data | Hash and probe recordings into `source-catalog.jsonl` (read-only, incremental) |
| `validate-labels` | data | Check annotations against the catalog; write the coverage matrix |
| `split` | data | Deterministic grouped 70/15/15 split, leakage check, locked split hash |
| `train` | model | Random-init EfficientNet-B0 session; with `training.max_updates = 0` (this build) it only builds, checks shapes/loss and writes `train-plan.json` |
| `finetune` | model | Continue a recorded project checkpoint with replay (`--parent`, `paths.replay_manifest`); fixture checkpoints are refused |
| `evaluate` | eval | Event matching (`event-match-v1`), per-label/slice metrics, retention, gate, optional `--select`, Laya advice |
| `export` | export | `--checkpoint` (selected only) or `--fixture` (untrained plumbing model) to an ONNX bundle + `bundle.json`; `--parity-wav` writes a Rust parity reference |
| `quantize` | export | Returns `SETUP_REQUIRED` until real calibration windows and a selected checkpoint exist |
| `benchmark` | export | Session load, warm batch-8 latency and Python preprocessing speed, labelled `fixture` |

`scripts/reproduce-acoustic-v1.py --config <cfg>` runs these stages in order: inventory, validate-labels,
split, train, then optional finetune (`--parent`), evaluate (`--eval-set --predictions [--select]`) and
export (`--export-checkpoint`). It stops at the first non-zero exit and appends each stage to
`<output_dir>/reproduce-ledger.jsonl`. `--dry-run` prints the plan.

Gates are deterministic: `PASS_ELIGIBLE`, `FAIL`, `INCONCLUSIVE`, `SETUP_REQUIRED`. Only `PASS_ELIGIBLE`
moves `selection/selected.json` (atomic); every attempt is appended to `improvement-ledger.jsonl`.
Selection needs a per-label policy in the config: `selection.min_recall` and
`selection.min_background_hours` (for example `{"blue_a": 0.5}`). An undeclared label is
`SETUP_REQUIRED`, recall below the minimum is `FAIL`, and too little reviewed background is
`INCONCLUSIVE`. `score` keeps only recordings with reviewed rows (attributable) and writes their merged
reviewed intervals into `eval-set.json`. False alarms are counted only inside reviewed assessable time
and divided by those hours; other detections are reported as `unreviewed_detections`.
The test split is sealed: `score --split test` accepts only `selection/selected.pt`, uses the selected
thresholds and writes `selection/test-seal.json`; a re-tuned model cannot be scored on it afterwards,
and `evaluate --select` refuses test-split reports. `evaluation.purpose = "dev-pilot"` marks reports as
development results; `qualify` accepts only `release` reports.
The Laya 0.4.6 adapter (`laya --questions --batch --batch-size --json --device cpu --model`) is advisory
and falls back to the deterministic ranking on any failure. It never runs in the desktop app.

### Preprocessing contract (v1)

Per channel, never averaged: Kaiser-sinc polyphase resampling (taps computed by formula), periodic-Hann
power spectra on a global frame grid, a frequency crop, then fixed-length model windows with an
end-aligned tail window. `log` or per-window `pcen` compression; optional train-only global
standardisation. Tensor `float32 [N, 1, bins, frames]`. The full definition and its hash go into every
checkpoint and bundle. The Rust engine implements the same contract (parity tested).

Paths come only from the config file or `WHALEMIX_RECORDINGS_ROOT`, `WHALEMIX_METADATA_CSV`,
`WHALEMIX_ANNOTATIONS_CSV` and `WHALEMIX_OUTPUT_DIR`. Outputs inside the recording root are refused.

`paths.feature_cache_dir` (or `WHALEMIX_FEATURE_CACHE_DIR`) turns on a private feature cache for
training. It is off by default. Each window is stored exactly as live preprocessing produces it, keyed by
the source SHA-256, channel, window start and preprocessing hash. Damaged or mismatched entries are
rejected and recomputed, and a source that changed since inventory stops the run. Sampling, resume and
weights are identical with and without the cache.
`training.loader_workers` (default 0, at most 32) reads the windows of each micro-batch on that many
threads. Results keep the requested order, and the setting can change between sessions without breaking
an exact resume. On the RTX 3070 laptop, 4 threads were the useful maximum.

Exit codes: `0` success, `1` a check or gate failed, `2` invalid configuration or input.

## Checks

```powershell
cd app/training
ruff check . ; ruff format --check . ; mypy whalemix_training ; pytest -q
```

`ruff` and `mypy` cover `whalemix_training`. The Whale-Mix research scripts (`whale_mix`, `eval`,
`export`, `experiments`) are excluded from that gate.

## Credits and citations

- Team: original implementation, data curation and annotations, evaluation, profiles, the analysis
  controller and the Rust/Qt integration.
- Architecture: EfficientNet-B0 (Tan and Le, 2019) via torchvision, instantiated with `weights=None`.
- Libraries: PyTorch, torchvision, NumPy, SciPy, soundfile/libsndfile, ONNX, ONNX Runtime.
- Comparison baseline: MBARI Blue A (attributed, kept separate; its weights are never relabelled).
