#!/usr/bin/env python3
"""Standalone unsigned download of one year of MARS 2 kHz WAVs from the public AWS Open Data
bucket s3://pacific-sound-2khz (no AWS account or credentials). Skips complete files, retries
failures. Replaces the old download_year_parallel.py, which imported a helper that is not in the vault.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://pacific-sound-2khz.s3.us-west-2.amazonaws.com/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_year(year: int) -> list[dict]:
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": f"{year}/"}
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(BASE + "?" + urllib.parse.urlencode(q), timeout=60) as r:
            root = ET.fromstring(r.read())
        for c in root.findall("s3:Contents", NS):
            key = c.find("s3:Key", NS).text
            size = int(c.find("s3:Size", NS).text)
            if key.lower().endswith(".wav"):
                out.append({"key": key, "bytes": size, "url": BASE + urllib.parse.quote(key)})
        if root.findtext("s3:IsTruncated", namespaces=NS) == "true":
            token = root.findtext("s3:NextContinuationToken", namespaces=NS)
        else:
            return sorted(out, key=lambda o: o["key"])


def fetch_one(obj: dict, dest: Path) -> str:
    if dest.is_file() and dest.stat().st_size == obj["bytes"]:
        return f"skip {dest.name}"
    tmp = dest.with_suffix(".wav.part")
    req = urllib.request.Request(obj["url"], headers={"User-Agent": "Whale-Mix/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
        while chunk := resp.read(8 * 1024 * 1024):
            fh.write(chunk)
    if tmp.stat().st_size != obj["bytes"]:
        got = tmp.stat().st_size
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"size mismatch {dest.name}: got {got} want {obj['bytes']}")
    os.replace(tmp, dest)
    return f"got  {dest.name}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, default=2015)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--list-only", action="store_true")
    a = p.parse_args()
    objs = list_year(a.year)
    total = sum(o["bytes"] for o in objs)
    print(f"year {a.year}: {len(objs)} files, {total/1e9:.2f} GB -> {a.dest}", flush=True)
    if a.list_only:
        return 0
    a.dest.mkdir(parents=True, exist_ok=True)
    pending = objs
    for attempt in range(1, a.retries + 1):
        failed = []
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = {pool.submit(fetch_one, o, a.dest / Path(o["key"]).name): o for o in pending}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    msg = f.result()
                    if msg.startswith("got") and i % 5 == 0:
                        print(f"[attempt {attempt}] {i}/{len(pending)} {msg}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    failed.append(futs[f])
                    print(f"FAIL {futs[f]['key']}: {exc}", flush=True)
        if not failed:
            print(f"DONE ok={len(objs)} fail=0", flush=True)
            return 0
        pending = failed
        time.sleep(5)
    print(f"DONE ok={len(objs)-len(pending)} fail={len(pending)}", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
