# Exact reviewed-span key (rule v1)

The sealed test is 163 files, 1,537 Blue A calls, 527.6 h of audio. Official scoring uses reviewed exposure, not the whole file. `reviewed_exact_v1.json` is that key.

Rule v1, margin 5 s:

- Start from each file's `[0, duration]`.
- Cut the last SanctSound file (`…201027184954.wav`) at 18,606 s (Oct 27 24:00 UTC).
- Remove the 5 s before and after each Blue A call. The call itself stays reviewed.
- Remove each UNID box expanded by 5 s.

Reviewed hours are 522.5346 against the official 522.4914 (residual +155 s, 0.008%). On the 2015 v1 predictions this key matches the official operating points: at 0.897, P 32.80 / R 78.01 / F1 46.19 / FP 2456 / FA/h 4.700 / 5 unreviewed; best-F1 threshold 0.996456 matches tp 921 / fp 273 / F1 67.45 / 1 unreviewed. FA/h differs only in the fourth decimal because of the 155 s residual.

Average precision is not exact. The official default 1,024-point sweep gives 0.6968 against the official 0.7022 (gap −0.0054). A full unique-score sweep gives 0.7040 (gap +0.0018). Reported Whale-Mix and MBARI average precision should be read as ±0.005. Event precision, recall, F1, and false-positive counts at a fixed threshold are exact.

`build_key.py` rebuilds the key from `files.json`, a truth JSON (`fn_events`), and the ONR UNID table. The margin-search scripts that found this rule were one-offs and are not in the tree.

`score_models_exact.json` is the exact-key score. Whale-Mix at matched recall (R ≥ 75.47%) is threshold 0.378, F1 80.54, AP 0.8723, 0.354 false alarms per hour. Round-1 fine-tune is F1 80.14.
