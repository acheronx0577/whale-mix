# Whale-Mix ONNX export

Use the fp32 ONNX for CPU deployment. fp16 and int8 are smaller and lose score parity, and on the CPU that was measured they are also slower. A full-set variant eval was stopped once it was clear it would run past half an hour; the recommendation is from a 1,776-window parity set (6 files) plus the microbenchmarks in `bench_results.jsonl`.

| File | Size | SHA-256 |
|---|---:|---|
| `whalemix_12y_fp32.onnx` | 69.79 MiB (73,183,775 B) | `5898d6671e29a3d50c2e03c9664371a26e6f1e702ff77e440ba569becea1277b` |
| `whalemix_12y_fp16.onnx` | 34.99 MiB (36,685,468 B) | `50e41deee00ea1e72ebbde928699c017608e79232acf6bcb2958c349cbf87b34` |
| `whalemix_12y_int8_quint8.onnx` | 23.40 MiB (24,537,355 B) | `4ca60afd149ed669b3027494e99442aa9e67757542caa6da49b93d95b5732bcc` |
| `whalemix_12y_int8_qint8.onnx` | 23.40 MiB (24,537,325 B) | `29a04631276aefc94f67a284e2c3be84563602d5e7708f9e10867224ef39044e` |

Source checkpoint sha256 `106b3567e974f673fee0d351c75d07604ec97b8aa44bd626b6460f829c804602`. Export with `export_onnx.py` (`ProbabilityHead`, opset 18, dynamic batch). The files themselves ship as a GitHub Release asset (see Releases), not in Git.

## Inputs

- Input `spectrogram`: float32 `(B, 1, 52, 100)`, already log-scaled and normalized.
- Output `probabilities`: per-window Blue A probability, `(B, 1)`.

Build the spectrogram with `train_v4.compute_log_spec` and the Light v1 bundle:

- resample to 4000 Hz, periodic Hann, `n_fft=1024`, `hop_length=400`, 52 log-power bins, 0–200 Hz
- then normalize `(x + 11) / 2.7`
- native window 100 frames = 10.156 s, hop 5 s
- training used a +7.5 s label offset; inference scores these native windows

The bundle's own `normalization.kind` is `none`. Whale-Mix applies `(x + 11) / 2.7` on top. Do not skip it.

## Threshold

Exact-key matched recall (R ≥ Light v1's 75.47%) on the sealed 163-file set is **0.378**. That is the operating point against Light v1 and MBARI. Light v1's locked 0.897 is not this model's operating point (sealed recall about 20%). Best-F1 on the sealed set is 0.301 and is descriptive only.

## Parity vs PyTorch (1,776 windows)

| Variant | max abs diff vs torch fp32 |
|---|---:|
| fp32, batch 1 / 3 / 64 | 3.2×10⁻⁶ |
| fp16 (I/O kept fp32) | 4.1×10⁻⁴ |
| int8 dynamic QUInt8 | 0.0147 |
| int8 dynamic QInt8 | 0.0147 |

## CPU speed and RAM

ONNX Runtime CPU, 4 intra-op threads, 1 inter-op. One hour of audio is 720 hop-5 s windows. Numbers are from `bench_results.jsonl`.

| Model | batch | windows/s | ms / call | peak RSS | time / hour of audio |
|---|---:|---:|---:|---:|---:|
| fp32 | 1 | 52.6 | 19.0 | 243 MB | ~14 s |
| fp32 | 64 | 59.5 | 1075 | 1649 MB | ~12 s |
| fp16 | 1 | 41.8 | 23.9 | 278 MB | ~17 s |
| fp16 | 64 | 38.3 | 1673 | 2235 MB | ~19 s |
| int8 quint8 | 1 | 19.5 | 51.3 | 142 MB | ~37 s |
| int8 quint8 | 64 | 16.7 | 3825 | 1546 MB | ~43 s |
| int8 qint8 | 1 | 6.0 | 166.5 | 144 MB | ~2.0 min |
| int8 qint8 | 64 | 5.8 | 11110 | 1546 MB | ~2.1 min |

fp32 is the accurate and the fast choice on this CPU. A separate PyTorch CPU check (4 threads, one clip at a time) used about 0.5 GB peak RSS and ~32 ms/window. An RTX 5090 scored all 527.6 h of sealed audio in 97 s.
