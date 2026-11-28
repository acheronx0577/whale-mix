#!/usr/bin/env python3
"""Rebuild the exact reviewed-span answer key (rule v1).

reviewed = file span [0, duration], minus the margin around each Blue A call,
minus each UNID box expanded by the same margin. The call interval itself stays
reviewed. The last SanctSound file (name ending 201027184954.wav) is cut at
--tail-s (default 18606 s, Oct 27 24:00 UTC).

This reproduces the committed reviewed_exact_v1.json at margin 5 s. Scratch
fitters that searched the margin (fit/model one-offs) are not kept; the rule
above is the one that matches the official 2015 v1 operating points.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve()
_TRAINING = Path(os.environ.get("WHALEMIX_TRAINING_SRC", _HERE.parents[2]))
sys.path.insert(0, str(_TRAINING))
from whalemix_training.metrics import _union  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--files", type=Path, default=_HERE.parent / "files.json", help="sealed file rows with rid, rel, dur")
    ap.add_argument("--truth", type=Path, required=True, help="JSON object whose fn_events are the call intervals")
    ap.add_argument("--unid", type=Path, default=None, help="optional Raven TSV; UNID rows are excluded ± margin")
    ap.add_argument("--margin", type=float, default=5.0)
    ap.add_argument("--tail-s", type=float, default=18606.0)
    ap.add_argument("--out", type=Path, default=_HERE.parent / "reviewed_exact_v1.json")
    args = ap.parse_args()
    rows = json.loads(args.files.read_text())
    ids = {row["rel"].split("/")[-1]: row for row in rows}
    events = json.loads(args.truth.read_text())["fn_events"]
    per = defaultdict(list)
    for event in events:
        per[event["recording_id"]].append((event["start_s"], event["end_s"]))
    unid = defaultdict(list)
    if args.unid is not None:
        with args.unid.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row.get("Annotation") != "UNID" or row.get("Begin File") not in ids:
                    continue
                start = float(row["File Offset (s)"])
                unid[ids[row["Begin File"]]["rid"]].append((start, start + float(row["Delta Time (s)"])))
    reviewed = []
    total = 0.0
    for row in rows:
        dur = args.tail_s if row["rel"].endswith("201027184954.wav") else row["dur"]
        calls = _union(per.get(row["rid"], []))
        excluded = [(start - args.margin, start) for start, _end in calls]
        excluded += [(end, end + args.margin) for _start, end in calls]
        excluded += [(start - args.margin, end + args.margin) for start, end in unid.get(row["rid"], [])]
        excluded = _union(excluded)
        kept = []
        cursor = 0.0
        for start, end in excluded:
            start = max(start, 0.0)
            if start > cursor:
                kept.append((cursor, min(start, dur)))
            cursor = max(cursor, end)
        if cursor < dur:
            kept.append((cursor, dur))
        spans = _union([(start, end) for start, end in kept if end > start] + list(calls))
        for start, end in spans:
            reviewed.append({
                "recording_id": row["rid"],
                "channel": 0,
                "label": "blue_a",
                "start_s": start,
                "end_s": end,
            })
            total += end - start
    args.out.write_text(json.dumps(reviewed))
    official = 522.4913538888889 * 3600
    print(f"spans {len(reviewed)} reviewed h {total / 3600:.6f} diff s {total - official:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
