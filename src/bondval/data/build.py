"""Raw files -> processed store: ingest, clean, convention inference, prints, ratings, DQ report."""

from __future__ import annotations

import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bondval.core.curve import CurveBook
from bondval.data.clean import clean_trades
from bondval.data.conventions import infer_all
from bondval.data.fbil import load_fbil_par_curves
from bondval.data.nse import load_cbrics_dir
from bondval.data.nsdl import load_nsdl_securities, load_restructuring
from bondval.data.prints import build_prints
from bondval.data.ratings import RatingBook, issuer_key, load_crd_events, notch
from bondval.data.store import MarketStore


def _bonds(securities: pd.DataFrame, conv: pd.DataFrame) -> pd.DataFrame:
    c = conv.rename(columns={"status": "conv_status"})
    s = securities.rename(columns={"frequency": "nsdl_frequency"})  # conv's inferred frequency wins
    b = s.merge(c, on="isin", how="outer")
    b["issuer_key"] = b["isin"].map(issuer_key)
    return b.sort_values("isin").set_index("isin", drop=False)


def rating_audit(prints: pd.DataFrame, bonds: pd.DataFrame, ratings: RatingBook) -> dict:
    """Rating-source mix and the snapshot-vs-point-in-time leakage audit, per year."""
    r = ratings.ratings_as_of(prints[["isin", "date"]])
    year = pd.to_datetime(prints["date"]).dt.year.to_numpy()
    mix = pd.crosstab(year, r["rating_source"].to_numpy(), normalize="index").round(4)
    snap = prints["isin"].map(bonds["grade"].map(notch) if len(bonds) else {}).to_numpy(dtype=float)
    pit = r["rating_source"].str.startswith("pit").to_numpy()
    both = pit & ~np.isnan(snap)
    diff = both & (snap != r["rating_notch"].to_numpy(dtype=float, na_value=np.nan))
    audit = {}
    for y in sorted(set(year.tolist())):
        m = year == y
        n = int(both[m].sum())
        audit[str(y)] = {"prints_with_both": n, "snapshot_differs_share": round(float(diff[m].sum() / n), 4) if n else None}
    return {"source_mix_by_year": {str(k): v for k, v in mix.to_dict(orient="index").items()}, "snapshot_vs_pit": audit}


def build_store(nse_dir: Path, fbil_dir: Path, nsdl_dir: Path, crd_paths: list[Path], out_dir: Path, workers: int | None = None) -> MarketStore:
    t0 = time.time()
    trades = load_cbrics_dir(Path(nse_dir), workers=workers)
    securities = load_nsdl_securities(Path(nsdl_dir))
    restructuring = load_restructuring(Path(nsdl_dir))
    events = load_crd_events([Path(p) for p in crd_paths])
    curves = CurveBook(load_fbil_par_curves(Path(fbil_dir)))

    clean, clean_counts = clean_trades(trades, securities, restructuring)
    conv = infer_all(clean, securities, workers=workers)
    prints, print_counts = build_prints(clean, conv, curves)
    bonds = _bonds(securities, conv)
    ratings = RatingBook(events, bonds)

    n_by_isin = clean.groupby("isin").size()
    tw = conv.set_index("isin")["status"].to_frame().join(n_by_isin.rename("n")).fillna({"n": 0})
    dq = {
        "nse": {"files": trades.attrs.get("files"), "raw_rows": trades.attrs.get("raw_rows"), "rejected_rows": trades.attrs.get("rejected_rows"),
                "deduped_trades": len(trades), "isins": int(trades["isin"].nunique()),
                "first_trade": str(trades["trade_ts"].min()), "last_trade": str(trades["trade_ts"].max())},
        "clean": clean_counts,
        "conventions": {"isins": len(conv), "status": conv["status"].value_counts().to_dict(),
                        "trade_weighted": {k: round(float(v), 4) for k, v in (tw.groupby("status")["n"].sum() / max(tw["n"].sum(), 1)).items()},
                        "yield_basis": conv.loc[conv["status"].isin(["ok", "approx"]), "yield_basis"].value_counts().to_dict()},
        "prints": print_counts | {"isins": int(prints["isin"].nunique()) if len(prints) else 0,
                                  "by_bucket": prints["bucket"].value_counts().to_dict() if len(prints) else {}},
        "curves": {"dates": len(curves.dates), "first": str(curves.dates[0]) if curves.dates else None, "last": str(curves.dates[-1]) if curves.dates else None},
        "ratings": {"events": len(events), "isins_with_events": int(events["isin"].nunique()) if len(events) else 0,
                    **(rating_audit(prints, bonds, ratings) if len(prints) else {})},
        "build_seconds": round(time.time() - t0, 1),
    }
    store = MarketStore(prints, bonds, ratings, curves, dq)
    store.save(Path(out_dir))
    return store


def expand_glob(pattern: str) -> list[Path]:
    return [Path(p) for p in sorted(glob.glob(pattern))]
