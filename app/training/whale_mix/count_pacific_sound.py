#!/usr/bin/env python3
"""Print the current size of the public Pacific Sound 2 kHz archive.

Lists .wav keys under s3://pacific-sound-2khz over HTTPS with no AWS credentials
(the same unsigned listing as download_mars_year.py). Hour and window figures
assume each daily file is 24 hours; they are rounded estimates for README use,
not a sample-accurate inventory.

Example:
    python app/training/whale_mix/count_pacific_sound.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BASE = "https://pacific-sound-2khz.s3.us-west-2.amazonaws.com/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_year(year: int) -> list[str]:
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": f"{year}/"}
        if token:
            q["continuation-token"] = token
        req = urllib.request.Request(
            BASE + "?" + urllib.parse.urlencode(q),
            headers={"User-Agent": "Whale-Mix/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            root = ET.fromstring(resp.read())
        for item in root.findall("s3:Contents", NS):
            key = item.find("s3:Key", NS).text
            if key and key.lower().endswith(".wav"):
                out.append(key)
        if root.findtext("s3:IsTruncated", namespaces=NS) == "true":
            token = root.findtext("s3:NextContinuationToken", namespaces=NS)
        else:
            return sorted(out)


def main() -> int:
    today = dt.date.today()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=today.year)
    args = parser.parse_args()

    keys: list[str] = []
    for year in range(args.start_year, args.end_year + 1):
        year_keys = list_year(year)
        keys.extend(year_keys)
        last = year_keys[-1] if year_keys else "-"
        print(f"{year}: {len(year_keys):,}  last {last}")

    n = len(keys)
    hours = n * 24
    hop10 = hours * 3600 / 10
    hop5 = hours * 3600 / 5
    print()
    print(f"files: {n:,} daily WAVs")
    print(f"first: {keys[0] if keys else '-'}")
    print(f"last:  {keys[-1] if keys else '-'}")
    print(f"hours (n x 24): {hours:,}  (~{round(hours, -2):,} for prose)")
    print(f"non-overlapping 10 s windows: {hop10:,.0f}  (~{hop10/1e6:.1f} million)")
    print(f"5 s step windows: {hop5:,.0f}  (~{hop5/1e6:.0f} million)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
