"""NSDL debt-instrument reference data (``List_of_securitites*.xlsx``) and ISIN restructuring map."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from bondval.data.ratings import issuer_key, parse_grade

_FREQ = {
    "once a year": 1,
    "twice a year": 2,
    "quarterly": 4,
    "four times a year": 4,
    "twelve times a year": 12,
    "on maturity": 0,
}
_COUPON = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*%?\s*(\(.*\))?\s*$")

_COLS = {
    "ISIN": "isin",
    "Name of Issuer": "issuer_name",
    "Security Description": "description",
    "Type of Instrument": "instrument_type",
    "Face Value(in Rs.)": "face_value",
    "Issue Size(in Rs.)": "issue_size",
    "Date of Allotment": "allotment_date",
    "Date of Redemption/Conversion": "maturity_date",
    "Coupon Rate (%)": "coupon_raw",
    "Coupon Type": "coupon_type",
    "Frequency of Interest Payment": "frequency_raw",
    "Credit Rating": "rating_raw",
    "Business Sector": "sector",
    "Type of Issuer-Ownership": "ownership",
    "Type of Issuer-Nature": "issuer_nature",
    "Instrument Status": "status",
}


def parse_frequency(raw: str | None) -> int | None:
    if not isinstance(raw, str):
        return None
    return _FREQ.get(raw.strip().lower())


def parse_coupon(raw: str | None) -> float | None:
    if not isinstance(raw, str):
        return None
    m = _COUPON.match(raw)
    return float(m.group(1)) if m else None


def _clean_str(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().replace("", pd.NA)


def parse_psu(ownership) -> bool:
    """NSDL "Type of Issuer-Ownership": only "Public Sector Undertaking (PSU)" is public sector ("Non PSU" also contains "PSU")."""
    if not isinstance(ownership, str):
        return False
    u = ownership.strip().upper()
    return "PSU" in u and not u.startswith("NON")


def load_nsdl_securities(nsdl_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(Path(nsdl_dir).glob("List_of_securitites*.xlsx")):
        df = pd.read_excel(p, engine="calamine", dtype=str)
        frames.append(df[[c for c in _COLS if c in df.columns]].rename(columns=_COLS))
    if not frames:
        raise FileNotFoundError(f"no NSDL List_of_securitites*.xlsx in {nsdl_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["isin"] = df["isin"].str.strip()
    df = df[df["isin"].str.len().eq(12)].drop_duplicates("isin", keep="first").reset_index(drop=True)
    out = pd.DataFrame({"isin": df["isin"].astype("string"), "issuer_key": df["isin"].map(issuer_key).astype("string")})
    for c in ("issuer_name", "description", "instrument_type", "coupon_type", "rating_raw", "status"):
        out[c] = _clean_str(df[c])
    out["face_value"] = pd.to_numeric(df["face_value"], errors="coerce")
    out["issue_size"] = pd.to_numeric(df["issue_size"], errors="coerce")
    for c in ("allotment_date", "maturity_date"):
        out[c] = pd.to_datetime(df[c], format="%d-%m-%Y", errors="coerce")
    out["coupon_pct"] = pd.to_numeric(df["coupon_raw"].map(parse_coupon), errors="coerce")
    out["frequency"] = pd.array(df["frequency_raw"].map(parse_frequency), dtype="Int64")
    out["grade"] = df["rating_raw"].map(parse_grade).astype("string")
    out["sector"] = _clean_str(df["sector"].str.replace(r"\s*\(IN\d+\)\s*$", "", regex=True))
    out["is_psu"] = df["ownership"].map(parse_psu).astype(bool)
    out["issuer_nature"] = _clean_str(df["issuer_nature"])
    return out


def load_restructuring(nsdl_dir: Path) -> dict[str, str]:
    """Old ISIN -> new ISIN, from ``RestructuringDetails_*.xlsx`` (header row found by name)."""
    mapping: dict[str, str] = {}
    for p in sorted(Path(nsdl_dir).glob("RestructuringDetails_*.xlsx")):
        raw = pd.read_excel(p, engine="calamine", header=None, dtype=str)
        hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("New ISIN")]
        if not len(hdr):
            continue
        body = raw.iloc[hdr[0] + 1 :, :2].dropna()
        for new, old in body.itertuples(index=False):
            new, old = str(new).strip(), str(old).strip()
            if len(new) == 12 and len(old) == 12 and new != old:
                mapping[old] = new
    return mapping
