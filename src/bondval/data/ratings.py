"""Credit ratings: parsing, NSE CF-CRD dated events, and a point-in-time RatingBook.

Policy (spec §6.3), for a valuation as of day d:
1. latest CF-CRD events with rating_date < d for the bond  -> source "pit_bond"
2. else the same for the issuer (ISIN chars 4-7)           -> "pit_issuer"
3. else the NSDL current snapshot for the bond             -> "snapshot_bond" (possible leakage)
4. else the issuer's snapshot (median sibling notch, rounded to the worse grade) -> "snapshot_issuer"
5. else "unknown".
When several agencies are current, the worst grade wins.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from bondval.core.daycount import to_ords

RATING_SCALE = ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-", "B+", "B", "B-", "C", "D")
_NOTCH = {g: i + 1 for i, g in enumerate(RATING_SCALE)}

_AGENCY_TOKENS = re.compile(r"\[?\b(CRISIL|ICRA|CARE|IND|INDIA RATINGS|FITCH|BWR|BRICKWORK|ACUITE|ACUTE|INFOMERICS|IVR)\b\]?|^\[?(CRISIL|ICRA|CARE|IND|BWR|ACUITE)\]?")
_MLD = re.compile(r"PP[\s-]*MLD")
_GRADE = re.compile(r"(?<![A-Z0-9])(AAA|AA|A|BBB|BB|B|C|D)([+-]?)(?![A-Z0-9])")
_SKIP_PART = ("WITHDRAW", "SUSPEND")

Source = Literal["pit_bond", "pit_issuer", "snapshot_bond", "snapshot_issuer", "unknown"]
_ACTION_PRIORITY = {"Downgrade": 0, "Upgrade": 1, "New": 2, "Reaffirm": 3}


def issuer_key(isin: str) -> str:
    return isin[3:7]


def _missing(x) -> bool:
    return x is None or x is pd.NA or (isinstance(x, float) and math.isnan(x))


def notch(grade: str | None) -> int | None:
    return None if _missing(grade) else _NOTCH.get(grade)


def _strip_agency(s: str) -> str:
    # literal newline/tab escape remnants: "BWRnBBB-", "CRISIL tAA-"
    s = re.sub(r"^(CRISIL|ICRA|CARE|BWR|ACUITE|IND)\s*[NT](?=(AAA|AA|A|BBB|BB|B|C|D)([+-]|/|\s|$))", " ", s)
    s = re.sub(r"^(CRISIL|ICRA|CARE|BWR|ACUITE)(?=[A-Z])", " ", s)  # "CRISILAAA"
    s = s.replace("[ICRA]", " ")
    return _AGENCY_TOKENS.sub(" ", s)


def parse_grade(raw: str | None) -> str | None:
    """Long-term grade from a free-text rating string; worst grade across ';'-separated agencies."""
    if _missing(raw):
        return None
    worst: str | None = None
    for part in str(raw).upper().split(";"):
        if any(k in part for k in _SKIP_PART):
            continue
        part = _strip_agency(_MLD.sub(" ", part.strip()))
        for base, sign in _GRADE.findall(part):
            g = base + sign
            if g in _NOTCH and (worst is None or _NOTCH[g] > _NOTCH[worst]):
                worst = g
    return worst


_AGENCY_NAMES = [
    ("CRISIL", "CRISIL"),
    ("ICRA", "ICRA"),
    ("CARE", "CARE"),
    ("INDIA RATINGS", "IND"),
    ("BRICKWORK", "BWR"),
    ("INFOMERICS", "INFOMERICS"),
    ("ACUITE", "ACUITE"),
    ("ACUTE", "ACUITE"),
]


def _agency(name: str | None) -> str:
    u = str(name or "").upper()
    for k, v in _AGENCY_NAMES:
        if k in u:
            return v
    return u.strip() or "UNKNOWN"


def load_crd_events(paths: list[Path]) -> pd.DataFrame:
    """Dated rating events from NSE CF-CRD exports; rows without a parseable grade/date are dropped."""
    frames = []
    for p in sorted(paths):
        df = pd.read_csv(p, encoding="utf-8-sig", dtype=str)
        df.columns = [" ".join(str(c).split()) for c in df.columns]
        if df.empty:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "isin": df["ISIN"].str.strip(),
                    "agency": df["NAME OF CREDIT RATING AGENCY"].map(_agency),
                    "grade": df["CREDIT RATING"].map(parse_grade),
                    "action": df["RATING ACTION"].str.strip().replace({"Others": "Other"}),
                    "rating_date": pd.to_datetime(df["DATE OF CREDIT RATING"], format="%d-%m-%Y", errors="coerce"),
                }
            )
        )
    cols = ["isin", "issuer_key", "agency", "grade", "notch", "action", "rating_date"]
    if not frames:  # CF-CRD files are optional: a typed empty table keeps every later join valid
        return pd.DataFrame({c: pd.Series(dtype="int64" if c == "notch" else object) for c in cols})
    ev = pd.concat(frames, ignore_index=True)
    ev = ev[ev["isin"].str.len().eq(12) & ev["grade"].notna() & ev["rating_date"].notna()].copy()
    ev["rating_date"] = ev["rating_date"].dt.date
    ev["issuer_key"] = ev["isin"].map(issuer_key)
    ev["notch"] = ev["grade"].map(notch).astype("int64")
    ev = ev.drop_duplicates(["isin", "agency", "rating_date", "grade"])
    return ev[cols].sort_values(["isin", "rating_date", "agency"]).reset_index(drop=True)


@dataclass(frozen=True)
class RatingInfo:
    grade: str | None
    notch: int | None
    source: Source
    days_since_action: int | None
    last_action: str | None


def _pick_action(actions) -> str:
    return min(actions, key=lambda a: _ACTION_PRIORITY.get(a, 9))


def _state(evs: pd.DataFrame) -> tuple[int, date, str]:
    """Worst current notch over agencies (each agency's latest date, worst grade that day)."""
    worst = 0
    for _, g in evs.groupby("agency"):
        latest = g["rating_date"].max()
        worst = max(worst, int(g.loc[g["rating_date"] == latest, "notch"].max()))
    last = evs["rating_date"].max()
    return worst, last, _pick_action(evs.loc[evs["rating_date"] == last, "action"])


def _timeline(events: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per key, the rating state effective from each event date (inclusive), vectorised.

    For every (key, event date) the state is the worst over agencies of each agency's latest grade
    on/before that date (worst grade if an agency filed several on one day).
    """
    if events.empty:  # typed, so merge_asof on "ord" works when there are no dated events
        return pd.DataFrame({key: pd.Series(dtype="str"), "ord": pd.Series(dtype="int64"), "notch": pd.Series(dtype="int64"),
                             "last_date": pd.Series(dtype=object), "last_action": pd.Series(dtype=object)})
    e = pd.DataFrame({"k": events[key].astype(str).to_numpy(), "agency": events["agency"].astype(str).to_numpy(),
                      "ord": to_ords(events["rating_date"]), "notch": events["notch"].to_numpy(dtype=np.int64),
                      "pri": events["action"].map(lambda a: _ACTION_PRIORITY.get(a, 9)).to_numpy(), "action": events["action"].to_numpy(dtype=object)})
    per_agency = e.groupby(["k", "agency", "ord"], sort=True)["notch"].max().reset_index().sort_values("ord", kind="stable")
    days = e.sort_values(["k", "ord", "pri"], kind="stable").drop_duplicates(["k", "ord"])[["k", "ord", "action"]]
    grid = days[["k", "ord"]].merge(per_agency[["k", "agency"]].drop_duplicates(), on="k").sort_values("ord", kind="stable")
    asof = pd.merge_asof(grid, per_agency.rename(columns={"ord": "o2"}), left_on="ord", right_on="o2", by=["k", "agency"], direction="backward")
    state = asof.groupby(["k", "ord"], sort=True)["notch"].max().reset_index()
    tl = state.merge(days, on=["k", "ord"])
    out = pd.DataFrame({key: tl["k"].to_numpy(), "ord": tl["ord"].to_numpy(dtype=np.int64), "notch": tl["notch"].to_numpy(dtype=np.int64),
                        "last_date": [date.fromordinal(int(o)) for o in tl["ord"]], "last_action": tl["action"].to_numpy()})
    return out.sort_values("ord", kind="stable").reset_index(drop=True)


class RatingBook:
    def __init__(self, events: pd.DataFrame, securities: pd.DataFrame) -> None:
        self.events = events.copy()
        self._by_isin = {k: g for k, g in self.events.groupby("isin")}
        self._by_issuer = {k: g for k, g in self.events.groupby("issuer_key")}
        sec = securities[["isin", "issuer_key", "grade"]].copy()
        sec["notch"] = sec["grade"].map(notch)
        self._snap_bond = sec.dropna(subset=["notch"]).set_index("isin")["notch"].astype(int).to_dict()
        med = sec.dropna(subset=["notch"]).groupby("issuer_key")["notch"].median()
        self._snap_issuer = {k: int(math.ceil(v)) for k, v in med.items()}
        self._tl_bond = _timeline(self.events, "isin")
        self._tl_issuer = _timeline(self.events, "issuer_key")

    @staticmethod
    def _info(n: int | None, source: Source, days: int | None = None, action: str | None = None) -> RatingInfo:
        g = RATING_SCALE[n - 1] if n else None
        return RatingInfo(g, n if n else None, source, days, action)

    def rating_as_of(self, isin: str, d: date) -> RatingInfo:
        for table, key, source in ((self._by_isin, isin, "pit_bond"), (self._by_issuer, issuer_key(isin), "pit_issuer")):
            g = table.get(key)
            if g is not None:
                past = g[g["rating_date"] < d]
                if len(past):
                    n, last, action = _state(past)
                    return self._info(n, source, (d - last).days, action)
        if isin in self._snap_bond:
            return self._info(self._snap_bond[isin], "snapshot_bond")
        k = issuer_key(isin)
        if k in self._snap_issuer:
            return self._info(self._snap_issuer[k], "snapshot_issuer")
        return self._info(None, "unknown")

    def ratings_as_of(self, queries: pd.DataFrame) -> pd.DataFrame:
        """Vectorised ``rating_as_of`` over ``queries[isin, date]``; result is row-aligned."""
        q = pd.DataFrame(
            {
                "isin": queries["isin"].astype(str).to_numpy(),
                "ord": to_ords(queries["date"]),
                "_row": np.arange(len(queries)),
            }
        )
        q["issuer_key"] = q["isin"].str.slice(3, 7)
        q = q.sort_values("ord")
        out = q
        for key, tl, tag in (("isin", self._tl_bond, "b"), ("issuer_key", self._tl_issuer, "i")):
            t = tl.rename(columns={"notch": f"n_{tag}", "last_date": f"ld_{tag}", "last_action": f"la_{tag}", "ord": f"ord_{tag}"})
            out = pd.merge_asof(out, t, left_on="ord", right_on=f"ord_{tag}", by=key, allow_exact_matches=False, direction="backward")
        out = out.sort_values("_row").reset_index(drop=True)
        n = np.full(len(out), np.nan)
        src = np.full(len(out), "unknown", dtype=object)
        days = np.full(len(out), np.nan)
        act = np.full(len(out), None, dtype=object)
        for tag, name in (("i", "pit_issuer"), ("b", "pit_bond")):  # bond overrides issuer
            m = out[f"n_{tag}"].notna().to_numpy()
            n[m] = out.loc[m, f"n_{tag}"]
            src[m] = name
            days[m] = out.loc[m, "ord"].to_numpy() - out.loc[m, f"ord_{tag}"].to_numpy()
            act[m] = out.loc[m, f"la_{tag}"].to_numpy()
        pit = out["n_b"].notna() | out["n_i"].notna()
        sb = out["isin"].map(self._snap_bond)
        si = out["issuer_key"].map(self._snap_issuer)
        m = (~pit & sb.notna()).to_numpy()
        n[m], src[m] = sb[m], "snapshot_bond"
        m = (~pit & sb.isna() & si.notna()).to_numpy()
        n[m], src[m] = si[m], "snapshot_issuer"
        grade = np.array([RATING_SCALE[int(x) - 1] if not np.isnan(x) else None for x in n], dtype=object)
        return pd.DataFrame(
            {
                "grade": grade,
                "rating_notch": pd.array(np.where(np.isnan(n), pd.NA, n), dtype="Int64"),
                "rating_source": src,
                "days_since_action": pd.array(np.where(np.isnan(days), pd.NA, days), dtype="Int64"),
                "last_action": act,
            }
        )
