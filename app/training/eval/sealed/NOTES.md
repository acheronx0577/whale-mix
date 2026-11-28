# Sealed 163-file scoring

`predict_sealed.py` scores a Whale-Mix checkpoint on the sealed manifest. Pass `--wav-root` for the local audio directory; the committed `sealed-manifest.jsonl` stores `source_id` and `relative_path` only. Preprocessing is `train_v4.compute_log_spec`, then `(x + 11) / 2.7`, on the native 10.156 s window with a 5 s hop. The +7.5 s label offset is a training label shift, not an inference shift.

`score_sealed.py` applies event-match-v1 / ap-sweep-v2 with reviewed exposure (`whalemix_training.metrics`).

`sealed_eval_approx_key.json` is the first score, when reviewed spans were approximated as the whole file (527.62 h against the official 522.49 h). Matched-recall F1 was already 80.54. False alarms per hour and AP moved slightly once `../exact/reviewed_exact_v1.json` replaced that approximation (0.351 → 0.354 FA/h, AP 0.8721 → 0.8723). Use the exact-key numbers.

`val_year2015_approx_key.json` is the same approximate key applied to the 2015 v1 predictions: true positives and false negatives match the official count; false positives are off by 5, which is the official unreviewed count.
