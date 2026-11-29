# Local model wiring (Whale-Mix)

How the desktop app turns dropped audio into Blue A detections on your own machine. Nothing is uploaded.
The worker does not download weights. Install them once with the fetch script below.

## Pieces

| Piece | What it is | Where it lives |
|---|---|---|
| `whale-mix` | Qt 6 desktop app (C++20) | build output, next to the worker |
| `whale-mix-engine` | Rust inference worker, one process per analysis run | next to `whale-mix` (or `WHALEMIX_ENGINE`) |
| Model bundle | `model.onnx` + `bundle.json` (+ `qualification-evidence.json`) | `<app>/models/whale-mix/` (or `WHALEMIX_MODEL_BUNDLE`) |

The bundle is **not** in Git. It is published as GitHub Release `v1.0-whale-mix`. `.gitignore` blocks `*.onnx`,
`*.pt`, `bundles/` and `models/`.

Light v1 is retired. The app does not look in `models/acoustic-v1/` and does not load `whalemix-light-v1.onnx`.

## Whale-Mix bundle

- ConvNeXt + BiGRU, 18.27M parameters, distilled from MBARI soft scores. Checkpoint SHA-256
  `106b3567e974f673fee0d351c75d07604ec97b8aa44bd626b6460f829c804602` (`whalemix-final.pt` on the same release).
- `model.onnx`: fp32, opset 18, 73,183,775 bytes, SHA-256
  `5898d6671e29a3d50c2e03c9664371a26e6f1e702ff77e440ba569becea1277b`.
- Input `spectrogram` `[batch, 1, 52, 100]`. Output `probabilities` `[batch, 1]` (sigmoid, Blue A only).
- Log spectrogram: 4000 Hz, periodic Hann, `n_fft` 1024, hop 400, bins 0–200 Hz, then `(x + 11) / 2.7`.
  Window 10.156 s (100 frames), hop 5 s. The +7.5 s label offset is training-only.
- Blue A threshold `0.378` (sealed precision 86.3%, recall 75.5%). Sealed exact key: F1 80.54, AP 0.8723,
  0.354 false alarms per hour.

## Install

From the repo root. The script uses the public release URL and does not need a token:

```sh
python app/engine/scripts/fetch_whale_mix.py
```

The script downloads `whalemix_fp32.onnx` and `SHA256SUMS.txt`, refuses the file if the size or SHA-256
does not match, and writes `<repo>/models/whale-mix/`. Copy that directory to
`<folder with whale-mix>/models/whale-mix/`, or set `WHALEMIX_MODEL_BUNDLE=<folder>`.

Check: `whale-mix-engine --check-bundle --model-bundle <folder>` prints a `model_ready` event. The worker
re-checks the model SHA-256 and refuses unqualified or fixture bundles.

`python app/engine/scripts/fetch_whale_mix.py --self-check` rebuilds the preprocessing document from
`whalemix_training.preprocess.PreprocessingSpec` and checks the 52×100 window and the `(x + 11) / 2.7` norm.

## Drop audio → results

1. Drop WAV files or a folder on the window (or use New source → Raw audio). Files are discovered off the UI
   thread and listed in `inputs.jsonl` under the run folder (`<AppLocalData>/runs/<run-id>/`).
2. The app starts `whale-mix-engine` with `QProcess` (no shell). The worker streams `progress` and
   `results_batch` events on stdout and appends every row to `out/results.partial.jsonl` before announcing it.
3. The table fills while the run goes: rows are kept as they arrive and the views refresh at most four times
   a second, appending only new rows, so a 10,000-file drop stays responsive.
4. Selecting a row shows its Blue A score, the engine's reason and a 0–250 Hz spectrogram of that window,
   drawn from the WAV. A window is a call when the score is at least 0.378.
5. When the run completes the worker writes `out/results.csv` and `out/run.json`. Export report writes
   `decisions.csv`, `decisions.json` and the report for every row, including hand-set labels.

## Tests

```bash
cd app/training && python -m pytest -q
cd app/engine && cargo test --release
ctest --test-dir build/linux --output-on-failure             # GUI smoke + engine bridge tests
# Score parity against the training reference (weights installed, not run in CI):
python app/engine/scripts/parity_whale_mix.py --bundle models/whale-mix --stress-count 10000
```
