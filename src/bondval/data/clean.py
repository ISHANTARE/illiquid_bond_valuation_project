"""Trade cleaning and instrument-scope rules. Every dropped row is counted by reason."""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

_FLOATING = re.compile(r"FLOATING|\bFLOAT\b|\bFRB\b|\bMIBOR\b|\bREPO\b|T-?BILL LINKED")
_MLD = re.compile(r"\bMLD\b|MARKET LINKED")
_MLD_RATING = re.compile(r"PP[\s-]*MLD")
_NONCONV = re.compile(r"NON[\s-]*CONVERTIBLE")
_CONV = re.compile(r"CONVERTIBLE|\bOCD\b|\bCCD\b|\bFCD\b|\bOCRPS\b|\bCCPS\b")
_MONTHS = {"JN": 1, "FB": 2, "MR": 3, "AP": 4, "MY": 5, "JU": 6, "JL": 7, "AG": 8, "SP": 9, "OT": 10, "NV": 11, "DC": 12}
_MAT = re.compile(r"(?<![0-9A-Z])(\d{2})(JN|FB|MR|AP|MY|JU|JL|AG|SP|OT|NV|DC)(\d{2})(?![0-9A-Z])")
EXCLUDED_DEAL_TYPES = {"Inter Scheme Transfer", "BuyBack"}


def scope_reason(description: str | None, rating_raw: str | None, coupon_type: str | None) -> str | None:
    """Why an instrument is out of scope ("floating", "mld", "convertible", "partly_paid"), else None."""
    d = str(description or "").upper()
    r = str(rating_raw or "").upper() if isinstance(rating_raw, str) else ""
    if _FLOATING.search(d):
        return "floating"
    if _MLD.search(d) or _MLD_RATING.search(r):
        return "mld"
    if _CONV.search(_NONCONV.sub(" ", d)):
        return "convertible"
    if "PARTLY PAID" in d:
        return "partly_paid"
    return None


def parse_maturity_from_description(desc: str | None) -> date | None:
    """First ``DDMMMYY`` token with NSE month codes, e.g. ``18MR27`` -> 2027-03-18."""
    m = _MAT.search(str(desc or "").upper())
    if not m:
        return None
    try:
        return date(2000 + int(m[3]), _MONTHS[m[2]], int(m[1]))
    except ValueError:
        return None


def clean_trades(trades: pd.DataFrame, securities: pd.DataFrame, restructuring: dict[str, str]) -> tuple[pd.DataFrame, dict[str, int]]:
    counts: dict[str, int] = {"input": len(trades)}
    t = trades.copy()
    isin = t["isin"].astype(str)
    remap = isin.map(restructuring)
    counts["remapped_isin"] = int(remap.notna().sum())
    t["isin"] = remap.fillna(isin)

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal t
        counts[reason] = counts.get(reason, 0) + int(mask.sum())
        t = t[~mask.to_numpy()]

    drop(t["settlement_status"].astype(str).ne("Settled"), "not_settled")
    drop(t["seller_deal_type"].isin(EXCLUDED_DEAL_TYPES) | t.get("buyer_deal_type", pd.Series(index=t.index, dtype=object)).isin(EXCLUDED_DEAL_TYPES), "deal_type")
    drop(~(t["price"] > 0), "price_nonpositive")
    drop(~((t["yield_pct"] > 0) & (t["yield_pct"] <= 50)), "yield_out_of_range")

    sec = securities.set_index("isin")[["rating_raw", "coupon_type"]]
    keys = t[["isin", "description"]].drop_duplicates()
    ref = sec.reindex(keys["isin"].to_numpy())
    keys = keys.assign(
        _scope=[
            scope_reason(d, r, c)
            for d, r, c in zip(keys["description"], ref["rating_raw"].to_numpy(dtype=object), ref["coupon_type"].to_numpy(dtype=object))
        ]
    )
    scope = t[["isin", "description"]].merge(keys, on=["isin", "description"], how="left")["_scope"].to_numpy()
    for reason in sorted({s for s in scope if isinstance(s, str)}):
        mask = pd.Series(scope == reason, index=t.index)
        counts[f"scope_{reason}"] = int(mask.sum())
        t, scope = t[~mask.to_numpy()], scope[~mask.to_numpy()]
    counts["output"] = len(t)
    return t.reset_index(drop=True), counts
