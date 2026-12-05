"""Independent verification of the data pipeline and the calculations on the REAL data.

Each check recomputes a result through a different code path (raw text, SciPy, plain pandas)
and compares it with what bondval produced. Needs the raw files under data/raw/ and a built
data/processed store; writes docs/verification.md (or the file given with --out).

    uv run python tools/verify.py [--out docs/verification.md]
"""

from __future__ import annotations

import glob
import random
import sys
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from python_calamine import CalamineWorkbook
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from bondval.core.kernels import pack_cashflows, simple_flag, yield_batch
from bondval.core.pricing import accrued, clean_price, dirty_price, yield_from_clean
from bondval.core.schedule import BondTerms, cashflows
from bondval.data.clean import clean_trades
from bondval.data.nse import load_cbrics_dir
from bondval.data.nsdl import load_nsdl_securities, load_restructuring
from bondval.data.ratings import RATING_SCALE, parse_grade
from bondval.data.store import MarketStore

RAW, PROC, SAMPLE = Path("data/raw"), Path("data/processed"), Path("data/sample")
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def info(name: str, detail: str) -> None:
    results.append((name, "MEASURED", detail))
    print(f"[MEASURED] {name}: {detail}", flush=True)


def terms_of(b: pd.Series) -> BondTerms:
    return BondTerms(b["isin"], float(b["coupon"]), int(b["frequency"]), pd.Timestamp(b["maturity"]).date(), float(b["redemption"]),
                     str(b["coupon_daycount"]), bool(b["perpetual"]), str(b["yield_basis"]))


def v_ingest(trades: pd.DataFrame) -> None:
    files = sorted(glob.glob(str(RAW / "nse" / "*.csv")))
    per_file = []
    for f in files:
        lines = [ln.strip() for ln in Path(f).read_bytes().decode("utf-8", "replace").lstrip("﻿").splitlines() if ln.strip()]
        # whitespace around separators is not part of a trade's identity: normalise it independently
        norm = (",".join(f.strip() for f in ln.split(",")) for ln in lines[1:] if not ln.startswith("Seller Deal Type"))
        per_file.append(Counter(norm))
    raw_rows = sum(sum(c.values()) for c in per_file)
    check("ingest: raw row count (plain line count)", raw_rows == trades.attrs["raw_rows"] and trades.attrs["rejected_rows"] == 0,
          f"line count {raw_rows:,} vs reader {trades.attrs['raw_rows']:,}; rejected {trades.attrs['rejected_rows']}")
    best: Counter = Counter()
    for c in per_file:
        for k, n in c.items():
            if n > best[k]:
                best[k] = n
    expect = sum(best.values())
    check("ingest: dedupe = max multiplicity of identical raw lines within a file", expect == len(trades),
          f"string-level re-derivation {expect:,} vs reader {len(trades):,}")


def v_pricing_vs_nse(clean: pd.DataFrame, bonds: pd.DataFrame, n: int = 12000) -> None:
    """Price NSE trades from NSE's printed yield with the inferred conventions. Conventions were inferred
    from each bond's latest 20 trades: those are in-sample; older trades are a genuine out-of-sample test."""
    from bondval.core.pricing import modified_duration

    ok = bonds[bonds["conv_status"] == "ok"]
    t = clean[clean["isin"].isin(ok.index) & (clean["yield_type"] == "YTM")].sort_values("trade_ts")
    t = t.assign(rank=t.groupby("isin").cumcount(ascending=False)).sample(min(n, len(t)), random_state=1)
    rows = []
    for r in t.itertuples(index=False):
        terms = terms_of(ok.loc[r.isin])
        settle = r.settle_date.date()
        if pd.isna(r.yield_decimals) or terms.maturity <= settle or terms.perpetual:
            continue
        try:
            model = clean_price(terms, settle, r.yield_pct / 100.0)
            md = modified_duration(terms, settle, r.yield_pct / 100.0)
        except ValueError:
            continue
        tol = max(0.002, 1.05 * md * r.price * 0.5 * 10.0 ** (-int(r.yield_decimals)) / 100)
        rows.append((r.rank < 20, terms.frequency, abs(model - r.price) <= tol, abs(model - r.price)))
    d = pd.DataFrame(rows, columns=["in_sample", "freq", "ok", "err"])
    ins, oos = d[d["in_sample"]], d[~d["in_sample"]]
    check("pricing: NSE price reproduced from NSE yield, trades used for inference (latest 20 per bond)", ins["ok"].mean() >= 0.9,
          f"{len(ins):,} trades; within yield-rounding tolerance {ins['ok'].mean():.1%}; median abs. error ₹{ins['err'].median():.4f}")
    by_f = ", ".join(f"freq {f}: {g['ok'].mean():.0%} (n={len(g):,})" for f, g in oos.groupby("freq"))
    info("pricing: same check on OLDER trades not used for inference (out of sample)",
         f"{len(oos):,} trades; within tolerance {oos['ok'].mean():.1%}; median abs. error ₹{oos['err'].median():.4f}; by coupon frequency: {by_f}. "
         "Where conventions don't fit, prints keep NSE's own yield (yield_source=nse).")


def v_solver(n: int = 3000) -> None:
    rng = np.random.default_rng(3)
    settle = date(2026, 6, 15)
    worst_s = worst_k = 0.0
    rows, ts, ps, ys = [], [], [], []
    for i in range(n):
        f = int(rng.choice([0, 1, 2, 4, 12]))
        mat = settle + timedelta(days=int(rng.integers(20, 365 * 20)))
        basis = str(rng.choice(["auto", "compound", "simple"])) if (mat - settle).days <= 365 else str(rng.choice(["auto", "compound"]))
        t = BondTerms(f"B{i}", 0.0 if f == 0 else float(rng.uniform(0.03, 0.15)), f, mat, redemption=float(rng.uniform(100, 140)) if f == 0 else 100.0,
                      coupon_daycount=str(rng.choice(["fixed", "act365"])), yield_basis=basis)
        y = float(rng.uniform(0.01, 0.4))
        p = clean_price(t, settle, y)
        ref = brentq(lambda yy: clean_price(t, settle, yy) - p, -0.49, 1.99, xtol=1e-14)
        worst_s = max(worst_s, abs(yield_from_clean(t, settle, p) - ref))
        r = [((d - settle).days / 365.0, a) for d, a in cashflows(t, settle)]
        rows.append(r)
        ts.append(simple_flag(t.yield_basis, r))
        ps.append(dirty_price(t, settle, y))
        ys.append(ref)
    T, CF, _ = pack_cashflows(rows)
    yk = yield_batch(T, CF, np.array(ts), np.array(ps))
    worst_k = float(np.max(np.abs(yk - np.array(ys))))
    check("solver: Newton (scalar) and Numba batch vs SciPy brentq", worst_s < 1e-9 and worst_k < 1e-9,
          f"{n:,} random bonds (all frequencies, day counts, bases); max abs. Δy scalar {worst_s:.1e}, Numba {worst_k:.1e}")


def v_fbil(store: MarketStore) -> None:
    files = sorted(glob.glob(str(RAW / "fbil" / "fbil_gsec_*.xls*")))
    random.Random(5).shuffle(files)
    worst = 0.0
    for f in files[:120]:
        wb = CalamineWorkbook.from_path(f)
        name = next(n for n in wb.sheet_names if "".join(ch for ch in n.lower() if ch.isalpha()) == "paryield")
        for row in wb.get_sheet_by_name(name).to_python():
            if len(row) >= 3 and all(isinstance(x, (int, float)) for x in row[:3]) and row[0] > 0:
                semi, ann = row[1] / 100, row[2] / 100
                worst = max(worst, abs(((1 + semi / 2) ** 2 - 1) - ann) * 1e4)
    check("FBIL: annualised column = (1 + semi/2)^2 - 1 (right column, internally consistent)", worst < 1.5,
          f"120 random daily files; max deviation {worst:.2f} bp (both columns are published rounded to 0.01%, i.e. ±0.5 bp each)")
    d = pd.Series(store.curves.dates)
    gaps = (pd.to_datetime(d).diff().dt.days.dropna())
    check("FBIL: no gap between published curves longer than the 7-day lookup window", int(gaps.max()) <= 7,
          f"{len(d):,} curve dates {d.iloc[0]} → {d.iloc[-1]}; longest gap {int(gaps.max())} days")


def v_prints(clean: pd.DataFrame, store: MarketStore, n: int = 300) -> None:
    p = store.prints.sample(n, random_state=7).rename(columns={"yield": "y_print"})  # "yield" is a keyword
    bonds = store.bonds
    curves = store.curves.df
    worst_px = worst_y = worst_s = 0.0
    unbracketed: list = []
    for r in p.itertuples(index=False):
        tr = clean[(clean["isin"] == r.isin) & (clean["trade_ts"].dt.date == r.date)]
        v = tr["value_lakh"]
        bucket = np.where(v >= 100, "inst", np.where(v >= 10, "mid", "retail"))
        tr = tr[bucket == r.bucket]
        tr = tr[(tr["yield_type"] == r.yield_type)]
        if r.yield_type != "YTM":  # a print keeps one workout (the call/put date with most value that day)
            pcd = tr["put_call_date"]
            m = (pcd.dt.date == r.workout).to_numpy()
            if not m.any():  # perpetual quoted to call with no (or a sentinel) date: workout = inferred call date
                m = (pcd.isna() | (pcd.dt.year >= 2100)).to_numpy()
            tr = tr[m]
        px = float(np.average(tr["price"], weights=tr["value_lakh"].clip(lower=1e-9)))
        worst_px = max(worst_px, abs(px - r.price))
        t = terms_of(bonds.loc[r.isin])
        wk = None if r.workout == t.maturity else r.workout
        if r.yield_source != "price":  # NSE's own yield kept: nothing to re-derive from the price
            continue
        f = lambda yy: clean_price(t, r.settle, yy, wk) - r.price  # noqa: E731
        lo, hi = r.y_print - 0.2, r.y_print + 0.2  # bracket around the stored yield (simple-basis bonds go negative at -49%)
        if f(lo) * f(hi) > 0:
            unbracketed.append((r.isin, r.date, r.price, r.y_print))
            continue
        y = brentq(f, lo, hi, xtol=1e-14)
        worst_y = max(worst_y, abs(y - r.y_print))
        cd = max(x for x in store.curves.dates if x <= r.date)
        c = curves[curves["date"] == cd].sort_values("tenor_years")
        rate = float(PchipInterpolator(c["tenor_years"], c["par_yield"], extrapolate=False)(np.clip(r.tenor_years, c["tenor_years"].min(), c["tenor_years"].max())))
        worst_s = max(worst_s, abs((y - rate) * 1e4 - r.spread_bp))
    check("prints: value-weighted price, implied yield and spread recomputed from clean trades (SciPy)", worst_px < 1e-9 and worst_y < 1e-8 and worst_s < 1e-4,
          f"{n} random prints; max abs. Δprice {worst_px:.1e}, abs. Δyield {worst_y:.1e}, abs. Δspread {worst_s:.1e} bp; no SciPy bracket: {unbracketed}")


def v_ratings(store: MarketStore, n: int = 400) -> None:
    fr = []
    for f in sorted(glob.glob(str(RAW / "crd" / "CF-CRD-*.csv"))):
        df = pd.read_csv(f, encoding="utf-8-sig", dtype=str)
        df.columns = [" ".join(c.split()) for c in df.columns]
        fr.append(df)
    raw = pd.concat(fr)
    raw["d"] = pd.to_datetime(raw["DATE OF CREDIT RATING"], format="%d-%m-%Y", errors="coerce").dt.date
    raw["g"] = raw["CREDIT RATING"].map(parse_grade)
    raw["ag"] = raw["NAME OF CREDIT RATING AGENCY"].str.upper().str.replace("ACUTE", "ACUITE").str.extract(r"(CRISIL|ICRA|CARE|INDIA RATINGS|BRICKWORK|INFOMERICS|ACUITE)", expand=False)
    raw = raw.dropna(subset=["d", "g"])
    rated = raw["ISIN"].dropna().unique()
    p = store.prints[store.prints["isin"].isin(rated)].sample(n, random_state=11)
    bad = 0
    for r in p.itertuples(index=False):
        ev = raw[(raw["ISIN"] == r.isin) & (raw["d"] < r.date)]
        if ev.empty:
            continue
        latest = ev[ev["d"] == ev.groupby("ag")["d"].transform("max")]
        want = RATING_SCALE[max(RATING_SCALE.index(g) for g in latest["g"])]
        got = store.ratings.rating_as_of(r.isin, r.date)
        bad += not (got.source == "pit_bond" and got.grade == want)
    check("ratings: point-in-time bond grade recomputed from the raw CF-CRD CSVs", bad == 0, f"{n} random (bond, date) pairs with dated events; mismatches {bad}")


def v_leakage_real() -> None:
    from bondval.engine import Engine
    from bondval.model.peer import PeerIndex, peer_inputs

    art = Path("reports/fast/artifacts")
    if not art.exists():
        check("look-ahead: poisoning the real sample store", False, "run `make run` first (needs reports/fast/artifacts)")
        return
    D = date(2026, 10, 15)
    clean = MarketStore.load(SAMPLE)
    dirty = MarketStore.load(SAMPLE)
    m = dirty.prints["date"] >= D
    dirty.prints.loc[m, ["spread_bp", "yield", "price"]] = [9999.0, 0.99, 1.0]
    c = dirty.curves.df
    c.loc[pd.to_datetime(c["date"]) >= pd.Timestamp(D), "par_yield"] = 0.5
    dirty.curves.__init__(c)
    isins = sorted(clean.prints.loc[clean.prints["date"] < D, "isin"].unique())[:150]
    vals = []
    for s in (clean, dirty):
        e = Engine.from_artifacts(art, s)
        e.peer = PeerIndex.build(peer_inputs(s))
        vals.append([e.value(i, D, 5.0) for i in isins])
    same = sum(a == b for a, b in zip(*vals))
    later = Engine.from_artifacts(art, dirty).value(isins[0], D + timedelta(days=10), 5.0) != Engine.from_artifacts(art, clean).value(isins[0], D + timedelta(days=10), 5.0)
    check("look-ahead: valuations as of d unchanged when all real data dated >= d is poisoned", same == len(isins) and later,
          f"{len(isins)} bonds on the real sample store as of {D}: {same} identical; poison visible after d: {later}")


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="independent re-derivation of data and calculations on the real data")
    ap.add_argument("--out", default="docs/verification.md", help="markdown file to write")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    store = MarketStore.load(PROC)
    trades = load_cbrics_dir(RAW / "nse")
    v_ingest(trades)
    sec = load_nsdl_securities(RAW / "nsdl")
    clean, _ = clean_trades(trades, sec, load_restructuring(RAW / "nsdl"))
    v_pricing_vs_nse(clean, store.bonds)
    v_solver()
    v_fbil(store)
    v_prints(clean, store)
    v_ratings(store)
    v_leakage_real()
    lines = ["# Independent verification on real data", "",
             "Produced by `uv run python tools/verify.py` (needs the raw files under `data/raw/` and `data/processed`). Each check recomputes",
             "a result through a different code path (raw text, SciPy, plain pandas) and compares it with bondval's output.", "",
             "| check | result | detail |", "|---|---|---|"]
    lines += [f"| {n} | {st} | {d} |" for n, st, d in results]
    lines += ["", f"Run time {time.time() - t0:.0f} s, {date.today()}."]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if all(st != "FAIL" for _, st, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
