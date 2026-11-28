#!/usr/bin/env python3
"""Inventory Dryad doi:10.5061/dryad.x0k6djj2d TRAINING annotations (Blue A) and build a human-label index.
Excludes: Fin_Only folders (blue not annotated -> not usable as negatives), WAKE (no blue annotated, blue absent),
and any file that overlaps the sealed 163-file set by name or by recorder+UTC day (+-1 day buffer).
Output: human_labels.json  {files:[{path, rel, source, recorder, start_utc, dur_s, sr, group, blue_a:[[s,e],...], other_calls:[[s,e,type]], usable_as_negative}]}"""
import csv, glob, json, os, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import soundfile as sf

if len(sys.argv) != 4:
    raise SystemExit("usage: inventory_dryad.py ROOT OUT SEALED_MANIFEST")
ROOT, OUT, MANIFEST = sys.argv[1], sys.argv[2], sys.argv[3]
BUF = int(os.environ.get("SEALED_BUFFER_DAYS", "7"))

def parse_time(name):
    b = os.path.basename(name)
    for pat, fmt in [(r"(\d{8}-\d{6})", "%Y%m%d-%H%M%S"), (r"_(\d{6}-\d{6})", "%y%m%d-%H%M%S"),
                     (r"_(\d{6}_\d{6})", "%y%m%d_%H%M%S"), (r"\.(\d{12})\.", "%y%m%d%H%M%S"), (r"_(\d{12})\.wav", "%y%m%d%H%M%S")]:
        m = re.search(pat, b)
        if m:
            try: return datetime.strptime(m.group(1), fmt)
            except ValueError: pass
    return None

def recorder(name):
    b = os.path.basename(name).upper()
    for k in ("HYDDBA105", "HYDBBA105", "HYDBBA106", "SP_1010", "CINMS18B", "CINMS19B", "SANCTSOUND_MB01"):
        if k in b: return k.replace("HYDDBA", "HYDBBA")
    m = re.match(r"(\d{6,})\.", b)
    return "CCES_" + m.group(1) if m else b.split("_")[0]

sealed = [json.loads(l) for l in open(MANIFEST)]
sealed_names = {os.path.basename(x["relative_path"]) for x in sealed}
sealed_days = defaultdict(set)
for x in sealed:
    t = parse_time(x["relative_path"]); r = recorder(x["relative_path"])
    if t: sealed_days[r].add(t.date())
# DCLDE eval file names have suffixes; CINMS19B 2012-11-04 per README
sealed_days["CINMS19B"].add(datetime(2012, 11, 4).date())

def near_sealed(r, t, dur):
    if t is None: return False
    days = sealed_days.get(r, set())
    d0, d1 = (t - timedelta(days=BUF)).date(), (t + timedelta(seconds=dur) + timedelta(days=BUF)).date()
    return any(d0 <= d <= d1 for d in days)

files, excluded = [], Counter()
folders = defaultdict(list)
for ann in sorted(glob.glob(f"{ROOT}/**/Annotations_Train_*.txt", recursive=True)):
    folders[os.path.dirname(ann)].append(ann)
for folder, anns in sorted(folders.items()):
    group = os.path.relpath(folder, ROOT)
    if "Fin_Only" in group or "Wake" in group:
        excluded["fin_only_or_wake_folder"] += 1
        continue
    rows = [r for ann in anns for r in csv.DictReader(open(ann, encoding="utf-8", errors="replace"), delimiter="\t")]
    ann = ";".join(os.path.relpath(a, ROOT) for a in anns)
    by_file = defaultdict(list)
    for r in rows:
        try:
            s = float(r["File Offset (s)"]); d = float(r["Delta Time (s)"])
        except (KeyError, ValueError):
            continue
        by_file[r["Begin File"].strip()].append((s, s + d, r["Annotation"].strip()))
    for wav in sorted(glob.glob(f"{folder}/*.wav")):
        b = os.path.basename(wav)
        info = sf.info(wav); dur = info.frames / info.samplerate
        t = parse_time(b); rec = recorder(b)
        if b in sealed_names: excluded["sealed_name"] += 1; continue
        if near_sealed(rec, t, dur): excluded["sealed_recorder_within_buffer_days"] += 1; continue
        calls = by_file.get(b, [])
        # calls that run past the end of a file belong partly to the next file; keep the part inside
        files.append({"path": wav, "rel": os.path.relpath(wav, ROOT), "group": group, "annotation_file": ann,
                      "recorder": rec, "start_utc": t.isoformat() if t else None, "dur_s": dur, "sr": info.samplerate,
                      "blue_a": [[s, min(e, dur)] for s, e, a in calls if a == "A"],
                      "other_calls": [[s, min(e, dur), a] for s, e, a in calls if a != "A"],
                      "usable_as_negative": True})
doc = {"source": "Dryad doi:10.5061/dryad.x0k6djj2d 01_Training_Data_w_Annotations.zip (Raven tables, fully annotated per README)",
       "excluded": dict(excluded), "files": files}
json.dump(doc, open(OUT, "w"), indent=0)
c = Counter(); h = Counter(); a = Counter(); yrs = Counter(); srs = Counter()
for f in files:
    k = f["group"].split("/")[0]
    c[k] += 1; h[k] += f["dur_s"] / 3600; a[k] += len(f["blue_a"]); srs[f["sr"]] += 1
    if f["start_utc"]: yrs[(k, f["start_utc"][:4])] += 1
for k in c: print(f"{k:22s} files={c[k]:5d} hours={h[k]:7.2f} blueA={a[k]}")
print("TOTAL files", len(files), "hours %.2f" % sum(h.values()), "blueA", sum(a.values()))
print("years", dict(yrs)); print("sr", dict(srs)); print("excluded", dict(excluded))
print("sealed recorder-days:", {k: sorted(map(str, v)) for k, v in sealed_days.items()})
