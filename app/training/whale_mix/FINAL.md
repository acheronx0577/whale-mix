# Whale-Mix

Trained on 2015-2026 data. Checkpoint sha256 `106b3567e974f673fee0d351c75d07604ec97b8aa44bd626b6460f829c804602`, selected latest at update 90,000 (best validation update 75,000). The weights are a GitHub Release asset (see Releases), not a file in this repository. The checkpoint file is 219.5 MB.

- Full validation (every val-day window of the included files, n=2,574,124, silver positives 20,618): PR-AUC 0.8991, ROC 0.9964, best F1 0.8237.
- ConvNeXt + BiGRU, 18.27M parameters, distilled from MBARI Blue A soft scores.
- +7.5 s label offset, SpecAugment mean-fill, input norm `(x + 11) / 2.7`. Soft targets, pos_weight 1, bf16, channels_last.
- 90,000 updates max (cosine), batch 128, lr 3e-4. Validation every 2,500 steps on a fixed 120k subset. Early stop 8. Full validation at the end.
- 1,138 files: all 154 from 2015, plus an evenly spread sample of 2016-2026 (about 90 files a year). Index: 17,085,964 train windows and 2,574,124 val windows. The card's 17.09 M is the training-window count.
- Val split is day-of-month % 7 == 0, the same rule as 2015. Light v1 hard-negative mining exists only for 2015.

The 2015-only full validation is a different set, so those PR-AUC numbers are not comparable to this one.
