"""Backtest report: markdown tables + calibration / PIT / group-coverage / error plots."""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import asdict
from datetime import date, datetime
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bondval.engine import MAX_RANGE_BP  # noqa: E402
from bondval.eval.metrics import crps_from_quantiles, day_bootstrap, mae, pit_values, rmse, wilson_ci  # noqa: E402
from bondval.model.gbm import QUANTILES  # noqa: E402

QCOLS = [f"q_spread_{a:.2f}" for a in QUANTILES]
STALENESS = [(7, 30, "7-30d"), (30, 90, "30-90d"), (90, 180, "90-180d"), (180, 10**9, "180d+")]


def _fmt(x, nd=2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _table(rows: list[dict]) -> str:
    if not rows:
        return "_no rows_\n"
    cols = list(rows[0])
    out = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    for r in rows:
        nd = {c: 3 if ("₹" in c or "price" in str(r.get("metric", ""))) else 2 for c in cols}
        out += "| " + " | ".join(_fmt(r[c], nd[c]) for c in cols) + " |\n"
    return out


def _cov(df: pd.DataFrame, col: str) -> str:
    k, n = int(df[col].sum()), len(df)
    lo, hi = wilson_ci(k, n)
    return f"{k / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else "–"


def common_rows(r: pd.DataFrame) -> pd.DataFrame:
    """Rows where every baseline has a prediction (bonds with a previous print), for fair comparison."""
    return r[np.isfinite(r["base_last_spread_bp"]) & np.isfinite(r["base_peer_bp"]) & np.isfinite(r["base_last_price_yield"])]


def _slice(r: pd.DataFrame, key: str, values=None) -> list[dict]:
    rows = []
    for k, g in r.groupby(key, sort=True):
        if values is not None and k not in values:
            continue
        c = common_rows(g)
        rows.append({key: k, "n": len(g), "model MAE bp": mae(g["pred_spread_bp"] - g["actual_spread_bp"]),
                     "n common": len(c), "model MAE bp (common)": mae(c["pred_spread_bp"] - c["actual_spread_bp"]),
                     "last-spread MAE bp (common)": mae(c["base_last_spread_bp"] - c["actual_spread_bp"]),
                     "90% cov": _cov(g, "covered_90"), "90% cov ACI": _cov(g, "covered_90_aci")})
    return rows


def _staleness_label(s: float) -> str:
    if not np.isfinite(s):
        return "never traded"
    for lo, hi, lab in STALENESS:
        if lo <= s < hi:
            return lab
    return "<7d"


def headline(r: pd.DataFrame) -> dict:
    y = r["actual_spread_bp"].to_numpy()
    Q = r[QCOLS].to_numpy()
    c = common_rows(r)
    days = r["date"].astype(str).to_numpy()
    lo, hi = day_bootstrap(days, r["covered_90"].to_numpy(dtype=float))
    gain = np.abs(c["pred_spread_bp"] - c["actual_spread_bp"]) - np.abs(c["base_last_spread_bp"] - c["actual_spread_bp"])
    glo, ghi = day_bootstrap(c["date"].astype(str).to_numpy(), gain.to_numpy()) if len(c) else (float("nan"), float("nan"))
    width = Q[:, 6] - Q[:, 0]
    served = r[width <= MAX_RANGE_BP]
    retail = r[r["bucket"].astype(str) == "retail"]
    return {
        "test_prints": len(r), "bonds": int(r["isin"].nunique()),
        # the served policy (CQR, alpha frozen per month from the ACI path): what a user of the API/UI gets
        "cov50": _cov(r, "covered_50"), "cov80": _cov(r, "covered_80"), "cov90": _cov(r, "covered_90"),
        "cov90_cqr": _cov(r, "covered_90_cqr") if "covered_90_cqr" in r else "–",  # plain CQR, no alpha adjustment
        "cov90_aci": _cov(r, "covered_90_aci"),  # online ACI: a diagnostic, its long-run coverage is ~guaranteed by construction
        "share_refused_range_too_wide": float((width > MAX_RANGE_BP).mean()),
        "cov90_where_served": _cov(served, "covered_90") if len(served) else "–",
        "cov90_price": _cov(r, "covered_price_90") if "covered_price_90" in r else "–",
        "cov90_price_where_conventions_fit": _cov(r[r["yield_source"] == "price"], "covered_price_90") if "yield_source" in r else "–",
        "cov90_price_retail": _cov(retail, "covered_price_90") if len(retail) and "covered_price_90" in r else "–",
        "share_convention_mismatch": float((r["yield_source"] == "nse").mean()) if "yield_source" in r else float("nan"),
        "cov90_day_bootstrap": f"[{lo:.3f}, {hi:.3f}]",
        "mae_model_bp_all_rows": mae(r["pred_spread_bp"] - r["actual_spread_bp"]),
        "median_abs_err_bp_all_rows": float(np.nanmedian(np.abs(r["pred_spread_bp"] - r["actual_spread_bp"]))),
        "mae_gain_vs_last_spread_bp": f"{float(gain.mean()):.2f} [{glo:.2f}, {ghi:.2f}]" if len(c) else "–",
        "win_rate_vs_last_spread": float((gain < 0).mean()) if len(c) else float("nan"),
        "width90_median_bp": float(np.median(Q[:, 6] - Q[:, 0])), "crps_bp": crps_from_quantiles(Q, y),
        "common_rows": len(c),
        "mae_model_bp": mae(c["pred_spread_bp"] - c["actual_spread_bp"]), "rmse_model_bp": rmse(c["pred_spread_bp"] - c["actual_spread_bp"]),
        "mae_last_spread_bp": mae(c["base_last_spread_bp"] - c["actual_spread_bp"]), "mae_peer_bp": mae(c["base_peer_bp"] - c["actual_spread_bp"]),
        "mae_last_price_yield_bp": mae((c["base_last_price_yield"] - c["actual_yield"]) * 1e4),
        "mae_model_price": mae(c["pred_price"] - c["actual_price"]), "mae_last_price": mae(c["base_last_price"] - c["actual_price"]),
        "mae_last_spread_price": mae(c["base_last_spread_price"] - c["actual_price"]), "mae_peer_price": mae(c["base_peer_price"] - c["actual_price"]),
    }


def _plots(r: pd.DataFrame, out: Path) -> None:
    y = r["actual_spread_bp"].to_numpy()
    # calibration
    fig, ax = plt.subplots(figsize=(5, 5))
    lv = [0.5, 0.8, 0.9]
    emp = [r[f"covered_{int(x * 100)}"].mean() for x in lv]
    err = [wilson_ci(int(r[f"covered_{int(x * 100)}"].sum()), len(r)) for x in lv]
    ax.plot([0.4, 1], [0.4, 1], color="#999", lw=1, label="perfect calibration")
    ax.errorbar(lv, emp, yerr=[[e - lo for e, (lo, _) in zip(emp, err)], [hi - e for e, (_, hi) in zip(emp, err)]], fmt="o", color="#1f5fa6",
                label="served: CQR, alpha frozen monthly (Wilson 95% CI)")
    if "covered_90_cqr" in r:
        ax.plot(lv, [r[f"covered_{int(x * 100)}_cqr"].mean() for x in lv], "x", color="#555", label="plain CQR")
    ax.plot(lv, [r[f"covered_{int(x * 100)}_aci"].mean() if f"covered_{int(x * 100)}_aci" in r else np.nan for x in lv], "s", color="#d9822b",
            ms=4, label="online ACI (diagnostic)")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage on illiquid test prints")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=120)
    plt.close(fig)
    # PIT
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(pit_values(r[QCOLS].to_numpy(), y), bins=20, range=(0, 1), color="#1f5fa6", edgecolor="white")
    ax.axhline(len(r) / 20, color="#999", lw=1)
    ax.set_xlabel("PIT (flat = calibrated distribution)")
    fig.tight_layout()
    fig.savefig(out / "pit.png", dpi=120)
    plt.close(fig)
    # coverage by Mondrian group
    g = r.groupby(["rating_bucket", "staleness_bucket"])["covered_90"].agg(["sum", "size"]).reset_index()
    g = g[g["size"] >= 30].reset_index(drop=True)
    ci = np.array([wilson_ci(int(k), int(n)) for k, n in zip(g["sum"], g["size"])]).reshape(-1, 2)
    mean = (g["sum"] / g["size"]).to_numpy()
    fig, ax = plt.subplots(figsize=(max(6, 0.38 * len(g)), 4.4))
    ax.bar(range(len(g)), mean, color="#1f5fa6", yerr=[mean - ci[:, 0], ci[:, 1] - mean], ecolor="#555", capsize=2)
    ax.axhline(0.9, color="#d9822b", lw=1)
    for i, n in enumerate(g["size"]):
        ax.text(i, 0.02, f"n={n}", rotation=90, fontsize=6, color="white", ha="center", va="bottom")
    ax.set_xticks(range(len(g)), [f"{a}|{b}" for a, b in zip(g["rating_bucket"], g["staleness_bucket"])], rotation=70, fontsize=7)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("90% coverage, Wilson 95% CI (groups >= 30 prints)")
    fig.tight_layout()
    fig.savefig(out / "coverage_by_group.png", dpi=120)
    plt.close(fig)
    # error by staleness (common rows)
    c = common_rows(r).assign(st=lambda d: [_staleness_label(x) for x in d["staleness_days"]])
    order = [lab for _, _, lab in STALENESS]
    m = [mae(c.loc[c.st == s, "pred_spread_bp"] - c.loc[c.st == s, "actual_spread_bp"]) for s in order]
    b = [mae(c.loc[c.st == s, "base_last_spread_bp"] - c.loc[c.st == s, "actual_spread_bp"]) for s in order]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(len(order))
    ax.bar(x - 0.2, m, 0.4, label="model", color="#1f5fa6")
    ax.bar(x + 0.2, b, 0.4, label="last spread", color="#bbb")
    ax.set_xticks(x, order)
    ax.set_ylabel("MAE, bp of yield")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "error_by_staleness.png", dpi=120)
    plt.close(fig)


def _leakage_audit(r: pd.DataFrame, store) -> list[dict]:
    snap = r["isin"].map(store.bonds["grade"]).astype("string")
    grade = r["grade"].astype("string")
    pit = r["rating_source"].astype(str).str.startswith("pit")
    both = pit & snap.notna() & grade.notna()
    differs = both & (snap.fillna("") != grade.fillna(""))
    rows = []
    for y in sorted(r["year"].unique()):
        m = (r["year"] == y).to_numpy()
        n = int(both[m].sum())
        diff = int(differs[m].sum())
        rows.append({"year": int(y), "test prints": int(m.sum()), "with PIT and snapshot": n, "snapshot != PIT": diff,
                     "share": (diff / n) if n else float("nan"),
                     "snapshot-rated share": float(r.loc[m, "rating_source"].astype(str).str.startswith("snapshot").mean())})
    return rows


def _env(r: pd.DataFrame, store, cfg) -> str:
    pk = {p: version(p) for p in ("numpy", "pandas", "lightgbm", "scipy", "numba")}
    return "\n".join([
        f"- generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- python {sys.version.split()[0]} on {platform.platform()}, {os.cpu_count()} logical CPUs ({platform.processor() or 'cpu'})",
        f"- packages: {', '.join(f'{k} {v}' for k, v in pk.items())}",
        f"- data: prints {store.first_date} → {store.last_date} ({len(store.prints):,} prints, {store.prints['isin'].nunique():,} bonds)",
        f"- config: {json.dumps(asdict(cfg), default=str)}",
        f"- test window: {r['date'].min()} → {r['date'].max()}; folds: {len(r.attrs.get('folds', []))}",
    ])


def write_report(results: pd.DataFrame, store, cfg, out_dir: Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    r = results.reset_index(drop=True)
    _plots(r, out)
    h = headline(r)
    (out / "headline.json").write_text(json.dumps(h, indent=2, default=str), encoding="utf-8")
    (out / "folds.json").write_text(json.dumps(results.attrs.get("folds", []), indent=2, default=str), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8")
    r.attrs = {}
    r.to_parquet(out / "results.parquet", index=False)

    c = common_rows(r)
    acc = [
        {"method": "model (anchor + GBM)", "MAE bp": h["mae_model_bp"], "RMSE bp": h["rmse_model_bp"], "MAE ₹/100": h["mae_model_price"]},
        {"method": "anchor only", "MAE bp": mae(c["anchor_bp"] - c["actual_spread_bp"]), "RMSE bp": rmse(c["anchor_bp"] - c["actual_spread_bp"]), "MAE ₹/100": float("nan")},
        {"method": "last spread", "MAE bp": h["mae_last_spread_bp"], "RMSE bp": rmse(c["base_last_spread_bp"] - c["actual_spread_bp"]), "MAE ₹/100": h["mae_last_spread_price"]},
        {"method": "last price", "MAE bp": h["mae_last_price_yield_bp"], "RMSE bp": rmse((c["base_last_price_yield"] - c["actual_yield"]) * 1e4), "MAE ₹/100": h["mae_last_price"]},
        {"method": "peer median", "MAE bp": h["mae_peer_bp"], "RMSE bp": rmse(c["base_peer_bp"] - c["actual_spread_bp"]), "MAE ₹/100": h["mae_peer_price"]},
    ]
    rr = r.assign(staleness=[_staleness_label(x) for x in r["staleness_days"]])
    tb = []
    for k, g in r.groupby("bucket"):
        tb.append({"bucket": k, "n": len(g), "mean actual spread bp": float(g["actual_spread_bp"].mean()), "mean predicted bp": float(g["pred_spread_bp"].mean()),
                   "model MAE bp": mae(g["pred_spread_bp"] - g["actual_spread_bp"]), "90% cov": _cov(g, "covered_90"),
                   "90% ₹ cov": _cov(g, "covered_price_90")})
    rupee = []
    cr = c.assign(fit=np.where(c["yield_source"].astype(str) == "price", "conventions fit NSE", "conventions don't fit"),
                  tenor=np.where(c["tenor_years"] >= 1, ">= 1 year", "< 1 year"))
    for keys, g in cr.groupby(["fit", "bucket", "tenor"], sort=True):
        if len(g) < 30:
            continue
        rupee.append({"conventions": keys[0], "ticket": keys[1], "tenor": keys[2], "n": len(g),
                      "model MAE ₹/100": mae(g["pred_price"] - g["actual_price"]), "last price MAE ₹/100": mae(g["base_last_price"] - g["actual_price"]),
                      "90% ₹ cov": _cov(g, "covered_price_90")})
    md = f"""# Walk-forward backtest report

Test set: prints of bonds that had not traded for ≥ {cfg.illiquid_min_days} days (or never), valued as of the start of their trade
date with only earlier data. Errors are in basis points of yield against the curve known before that day; ₹ errors are per ₹100
face value (clean). Coverage figures carry Wilson 95% confidence intervals.

## Headline

{_table([{"metric": k, "value": v} for k, v in h.items()])}
![calibration](calibration.png) ![pit](pit.png)

## Accuracy vs baselines

On the {len(c):,} test prints where every baseline exists (the bond had traded before):

{_table(acc)}
## By year

{_table(_slice(r, "year"))}
## By rating source

`snapshot_*` ratings come from today's NSDL snapshot and may leak future rating changes into older years; `pit_*` are dated NSE CF-CRD events.

{_table(_slice(r, "rating_source"))}
## Rating-leakage audit

Share of test prints whose snapshot grade differs from the point-in-time grade, where both exist (an upper bound on leakage; agencies also disagree).

{_table(_leakage_audit(r, store))}
## By staleness

{_table(_slice(rr, "staleness"))}
![error by staleness](error_by_staleness.png)

## By anchor kind

{_table(_slice(r, "anchor_kind"))}
## By ticket bucket

{_table(tb)}
![coverage by group](coverage_by_group.png)

## Rupee accuracy by convention fit and ticket size

On common rows. Where our inferred coupon schedule doesn't reproduce NSE's own price for the bond ("don't fit"), the model's
yield is converted to ₹ with that schedule and loses to the bond's last traded price; where it fits, the model wins.
Valuations of bonds whose latest print doesn't fit are flagged `price_conventions_unverified`; treat their ₹ figures with care.

{_table(rupee)}

## Environment

{_env(results, store, cfg)}
"""
    path = out / "report.md"
    path.write_text(md, encoding="utf-8")
    return path



def regenerate(results_dir: Path, store) -> Path:
    """Rebuild report.md and plots from a saved results.parquet / folds.json / config.json."""
    from bondval.eval.backtest import BacktestConfig

    d = Path(results_dir)
    res = pd.read_parquet(d / "results.parquet")
    for c in ("date",):
        res[c] = [pd.Timestamp(x).date() for x in res[c]]
    res.attrs["folds"] = json.loads((d / "folds.json").read_text(encoding="utf-8"))
    cfg = BacktestConfig()
    if (d / "config.json").exists():
        for k, v in json.loads((d / "config.json").read_text(encoding="utf-8")).items():
            setattr(cfg, k, (date.fromisoformat(v) if v else None) if k in ("test_start", "test_end") else v)
    return write_report(res, store, cfg, d)
