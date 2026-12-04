"""FBIL daily G-Sec par-yield curves (``fbil_gsec_YYYY-MM-DD.xlsx|.xls``).

The par-yield sheet is named "Par Yield" or "Par-Yield" depending on the year. Rows below
the "Tenor (Year)" header hold: tenor, YTM semi-annual %, YTM annualised %. We use the
annualised column (third), because NSE corporate yields are annualised.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd
from python_calamine import CalamineWorkbook

_NAME = re.compile(r"fbil_gsec_(\d{4})-(\d{2})-(\d{2})\.xlsx?$")


def _par_sheet(wb: CalamineWorkbook) -> str:
    for name in wb.sheet_names:
        if re.sub(r"[^a-z]", "", name.lower()) == "paryield":
            return name
    raise ValueError(f"no par-yield sheet in {wb.sheet_names}")


def read_fbil_file(path: Path) -> list[tuple[date, float, float]]:
    m = _NAME.search(path.name)
    if not m:
        raise ValueError(f"unexpected FBIL file name {path.name}")
    d = date(int(m[1]), int(m[2]), int(m[3]))
    wb = CalamineWorkbook.from_path(str(path))
    rows = wb.get_sheet_by_name(_par_sheet(wb)).to_python()
    out = []
    for r in rows:
        if len(r) < 3:
            continue
        t, ann = r[0], r[2]
        if isinstance(t, (int, float)) and isinstance(ann, (int, float)) and t > 0 and ann > 0:
            out.append((d, float(t), float(ann) / 100.0))
    return out


def load_fbil_par_curves(raw_dir: Path) -> pd.DataFrame:
    rows: list[tuple[date, float, float]] = []
    for p in sorted(Path(raw_dir).glob("fbil_gsec_*.xls*")):
        rows.extend(read_fbil_file(p))
    df = pd.DataFrame(rows, columns=["date", "tenor_years", "par_yield"])
    return df.drop_duplicates(["date", "tenor_years"]).sort_values(["date", "tenor_years"]).reset_index(drop=True)
