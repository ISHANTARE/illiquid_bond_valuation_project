"""Download FBIL daily G-Sec price / par-yield files from FBIL's public archive.

Usage: python tools/fetch_fbil.py 2026-06-01 2026-12-04 data/raw/fbil

Uses the same public endpoints the FBIL archive page calls (list of published
dates, then one file per date). Rate-limited to be polite; skips files already
on disk so it can be re-run safely.
"""
from __future__ import annotations

import datetime as dt
import pathlib
import sys
import time

import requests

from bondval.data.fbil import read_fbil_file

BASE = "https://www.fbil.org.in/wasdm/gsec"
HEADERS = {
    "User-Agent": "yubi-challenge-data-fetch/0.1 (academic project)",
    "Referer": "https://www.fbil.org.in/",
}
DELAY_S = 1.5


def published_dates(start: dt.date, end: dt.date) -> list[str]:
    """Return published processRunDate strings (YYYY-MM-DD), chunked by month."""
    out: set[str] = set()
    cur = start
    while cur <= end:
        chunk_end = min(cur + dt.timedelta(days=30), end)
        r = requests.get(
            f"{BASE}/fetchfiltered",
            params={"fromDate": cur.isoformat(), "toDate": chunk_end.isoformat(), "authenticated": "false"},
            headers=HEADERS,
            timeout=40,
        )
        r.raise_for_status()
        out.update(item["processRunDate"] for item in r.json())
        cur = chunk_end + dt.timedelta(days=1)
        time.sleep(DELAY_S)
    return sorted(out)


def main() -> None:
    start, end = (dt.date.fromisoformat(a) for a in sys.argv[1:3])
    dest = pathlib.Path(sys.argv[3])
    dest.mkdir(parents=True, exist_ok=True)
    dates = published_dates(start, end)
    print(f"{len(dates)} published dates between {start} and {end}")
    # The public date list lags the files by about a week: also try the weekdays after the last
    # listed date, and keep a file only if the date printed inside it is the one requested.
    last = dt.date.fromisoformat(dates[-1]) if dates else start - dt.timedelta(days=1)
    probe = [last + dt.timedelta(days=k) for k in range(1, (end - last).days + 1)]
    probe = [d.isoformat() for d in probe if d.weekday() < 5]
    ok = skipped = failed = 0
    for d in dates + probe:
        existing = [p for p in dest.glob(f"fbil_gsec_{d}.xls*") if p.stat().st_size > 0]
        if existing:
            skipped += 1
            continue
        try:
            r = requests.get(f"{BASE}/downloadPublished", params={"date": d}, headers=HEADERS, timeout=60)
            r.raise_for_status()
            # FBIL serves OOXML (.xlsx) for recent dates and legacy OLE2 (.xls) for older ones.
            if r.content.startswith(b"PK"):
                ext = "xlsx"
            elif r.content.startswith(b"\xd0\xcf\x11\xe0"):
                ext = "xls"
            else:
                raise ValueError("response is neither an xlsx nor an xls file")
            path = dest / f"fbil_gsec_{d}.{ext}"
            path.write_bytes(r.content)
            if d in probe and {row[0].isoformat() for row in read_fbil_file(path)} != {d}:
                path.unlink()  # not published for that date (holiday): FBIL served another day's file
                raise ValueError("file is dated differently (holiday or not yet published)")
            ok += 1
        except Exception as exc:  # keep going; report at the end
            failed += 1
            print(f"FAILED {d}: {exc}")
        time.sleep(DELAY_S)
    print(f"downloaded={ok} skipped={skipped} failed={failed}")


if __name__ == "__main__":
    main()
