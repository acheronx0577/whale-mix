# Whale-Mix progress

Updated 2026-11-28. Official sealed protocol: event-match-v1 / ap-sweep-v2, reviewed exposure. 163 files, 1,537 truth events, 379,759 windows (7,908 positives), 522.491 reviewed hours (515.805 reviewed-background hours). `dataset_hash` `8026ca36cb2300f9771a89ae8491bba146556b329e264b84bc8ba452f768d138`, `split_hash` `803fa982ce0b2ef984797c5c4a00d7efbb8f51587a1d6c627371c3b6fa9b11e9`.

Matched recall means the highest threshold with recall at least Light v1's 75.47%. Best-F1 on the sealed set is descriptive only.

## Earlier models on the same sealed set

| Model | Operating point | P | R | F1 | AP | FA/h |
|---|---|---:|---:|---:|---:|---:|
| Light v1 @ 0.897 | locked before training | 74.89% | 75.47% | 75.18% | 0.7831 | 0.745 |
| MBARI Blue A | matched recall, thr 0.475 | 86.70% | 75.47% | 80.70% | 0.8389 | 0.341 |
| 2015 v1 finetune @ 0.897 | 3,000 updates from Light v1 | 32.80% | 78.01% | 46.19% | 0.7022 | 4.701 |
| 2015 v2 distill | matched recall | 4.62% | 75.54% | 8.71% | 0.1287 | 45.85 |

Light v1 window ROC-AUC 0.926. The 2015 v1 finetune and the v2 distill did not beat Light v1 or MBARI at a fair point. v2 scores clustered near 0.05, so 0.897 fired nothing. That is why the later student used a label offset, input norm, and soft targets.

## Whale-Mix

ConvNeXt + BiGRU, 18,270,722 parameters, distilled from MBARI soft scores on 1,138 files from 2015-2026 (17.09 M training windows). Checkpoint sha256 `106b3567e974f673fee0d351c75d07604ec97b8aa44bd626b6460f829c804602`.

Sealed audio was re-downloaded from Dryad doi:10.5061/dryad.x0k6djj2d. 163 files, 527.6231 audio hours, all 400 Hz mono, 379,759 windows. An RTX 5090 scored them in 97 s.

The first score used a full-file reviewed approximation (527.62 h). Rule v1 (`eval/exact/reviewed_exact_v1.json`) replaced it: margin 5 s, last SanctSound file cut at 18,606 s, UNID boxes excluded ±5 s. Reviewed hours 522.5346 vs official 522.4914 (+155 s, 0.008%). The 2015 v1 predictions reproduce the official operating points on this key, including best-F1 threshold 0.996456. AP at the official 1,024-point sweep is 0.6968 vs official 0.7022 (gap −0.0054); a full unique-score sweep is 0.7040 (gap +0.0018). Read AP as ±0.005. Event counts at a fixed threshold are exact.

Exact-key scores:

| Model | Operating point | Thr | P | R | F1 | AP | FA/h | TP/FP/FN |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Whale-Mix | matched recall | 0.378 | 86.26% | 75.54% | **80.54%** | 0.8723 | 0.354 | 1161/185/376 |
| Whale-Mix | best F1 (descriptive) | 0.301 | 81.28% | 81.07% | 81.17% | 0.8723 | 0.549 | 1246/287/291 |
| Whale-Mix | Light v1's 0.897 | 0.897 | 99.68% | 20.23% | 33.64% | 0.8723 | 0.002 | 311/1/1226 |
| Round-1 fine-tune | matched recall | 0.534 | 85.42% | 75.47% | **80.14%** | 0.8716 | 0.379 | 1160/198/377 |
| Light v1 | official @ 0.897 | 0.897 | 74.89% | 75.47% | 75.18% | 0.7831 | 0.745 | 1160/389/377 |
| MBARI | official matched recall | | | | 80.70% | 0.8389 | 0.341 | |

Window ROC-AUC for Whale-Mix is 0.940. Against the approximate key, matched F1 was already 80.54; FA/h moved 0.351 → 0.354 and AP 0.8721 → 0.8723 once the hours matched the official key. Whale-Mix ties MBARI on F1, with higher AP and almost the same false-alarm rate. 0.897 is not its operating point.

## Round-1 fine-tune

Human Blue A labels from the Dryad training zip (626 train events, 216 val events), 2,324 mined hard negatives, and MBARI distillation on 42 MARS 2015 days. The sealed set was not used for training, mining, selection, or the threshold. Early stop at 6,500 updates; best checkpoint at 3,500. The human-val threshold 0.976 recalls about 25% on the sealed mix. Matched-recall F1 80.14 is no gain. Checkpoint sha256 `959e200c87e59a682e1133ca443203576da12d57041f225b1bc3d10539adbf0b`.

## ONNX

fp32 ONNX, 69.79 MiB, sha256 `5898d6671e29a3d50c2e03c9664371a26e6f1e702ff77e440ba569becea1277b`. Input `(B, 1, 52, 100)` after `compute_log_spec` and `(x + 11) / 2.7`. Parity vs PyTorch max abs 3.2×10⁻⁶. CPU, 4 threads, batch 1: 19 ms/window, 243 MB peak RSS, about 14 s per audio hour. PyTorch CPU is about 32 ms/window and 0.5 GB. fp16 and int8 are smaller and, on this CPU, slower and less accurate. Details in `export/NOTES.md`.

## Cross-recorder thresholds

On CCES, HYDBBA106, and CINMS18B, the 75.5% recall thresholds are 0.354, 0.170, and 0.215. A single locked threshold does not transfer to HYDBBA106. The recommendation is a short per-recorder threshold check on a few labelled hours. The calib-only lock 0.170, applied once to the sealed set, recalls 89.8% at 1.351 false alarms per hour (F1 76.18). The 80.54% / 0.354 figure remains the matched-recall comparison.
