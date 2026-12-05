"""Walk-forward backtest on real prints ("hide the trade, then predict it").

For each test month M: the residual model is the latest retrain (every ``retrain_months``),
trained only on prints dated before M - calib_months; Mondrian CQR is fitted on the calibration
prints in [M - calib_months, M); the test set is every print in M of a bond that had not traded
for ``illiquid_min_days`` (or never). Features for every print are computed once, each from data
strictly before its own date, which is equivalent to recomputing them inside each fold.

Three interval policies are scored on every test print: plain CQR (``covered_*_cqr``), online ACI
run day by day for each band (``covered_*_aci``, a diagnostic: its long-run coverage is close to
guaranteed by the update rule itself), and the policy that is actually served (``covered_*`` and the
quantile columns): CQR with each band's miscoverage frozen for the month at ``served_alphas`` of the
ACI path before the month. Serving uses the same rule on the path at the end of the data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

import numpy as np
import pandas as pd

from bondval.core.daycount import to_ords

from bondval.core.daycount import add_months
from bondval.core.kernels import row_pricer
from bondval.core.schedule import BondTerms
from bondval.data.conventions import USABLE, widen_price_quantiles
from bondval.data.store import MarketStore
from bondval.engine import asof_curve_rates, cqr_groups
from bondval.eval.baselines import last_daily
from bondval.model.anchor import compute_anchors
from bondval.model.conformal import LEVELS, AdaptiveAlpha, MondrianCQR, served_alphas
from bondval.model.features import add_ratings, build_features, queries_from_prints
from bondval.model.gbm import QUANTILES, GbmBundle
from bondval.model.peer import PeerIndex, peer_inputs, tenor_buckets


@dataclass
class BacktestConfig:
    test_start: date | None = None  # None: first month after a warm-up of min(12, half the data span) months
    test_end: date | None = None  # None: the last print date
    test_months: int | None = None  # instead of test_start: the last N calendar months of the data (works on any date range)
    retrain_months: int = 3
    calib_months: int = 3
    illiquid_min_days: int = 7
    fast: bool = False
    max_train_rows: int | None = None
    aci: bool = True


def month_starts(a: date, b: date) -> list[date]:
    out, m = [], date(a.year, a.month, 1)
    while m <= b:
        out.append(m)
        m = add_months(m, 1)
    return out


def resolve_window(store: MarketStore, cfg: BacktestConfig) -> tuple[date, date]:
    """Test window: explicit dates, else derived from the data so any date range works out of the box."""
    first = date(store.first_date.year, store.first_date.month, 1)
    span = (store.last_date.year - first.year) * 12 + store.last_date.month - first.month + 1
    if cfg.test_start:
        start = cfg.test_start
    elif cfg.test_months:
        start = add_months(date(store.last_date.year, store.last_date.month, 1), -(cfg.test_months - 1))
    else:
        start = add_months(first, min(12, span // 2))
    return start, cfg.test_end or store.last_date


def _terms_table(store: MarketStore) -> dict[str, BondTerms]:
    b = store.bonds[store.bonds["conv_status"].isin(USABLE)]
    return {
        r.isin: BondTerms(r.isin, float(r.coupon), int(r.frequency), pd.Timestamp(r.maturity).date(), float(r.redemption),
                          str(r.coupon_daycount), bool(r.perpetual), str(r.yield_basis))
        for r in b.itertuples(index=False)
    }


def prepare(store: MarketStore, peer: PeerIndex) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Features for every print (row-aligned with store.prints), target with NaN where unusable."""
    p = store.prints
    q = add_ratings(store, queries_from_prints(p))
    a = compute_anchors(store, peer, q)
    X = build_features(store, peer, q, a)
    curve_asof = asof_curve_rates(store, p["date"], p["tenor_years"].to_numpy(dtype=float))
    actual_spread = (p["yield"].to_numpy(dtype=float) - curve_asof) * 1e4
    y = actual_spread - a["anchor_bp"].to_numpy(dtype=float)
    ords = to_ords(p["date"])
    last = last_daily(p, p["isin"].to_numpy(), ords)
    info = pd.DataFrame(
        {
            "curve_asof": curve_asof, "actual_spread_bp": actual_spread,
            "staleness_days": np.where(last["t_last"].notna(), ords - last["t_last"].to_numpy(dtype=float, na_value=np.nan), np.nan),
            "base_last_spread_bp": last["s_last"].to_numpy(), "base_last_price": last["p_last"].to_numpy(),
            "base_peer_bp": peer.levels(q["rb"].to_numpy(), tenor_buckets(p["tenor_years"].to_numpy(dtype=float)), p["date"].to_numpy()),
        }
    )
    return X, q, y, a, info


def run_backtest(store: MarketStore, cfg: BacktestConfig, peer: PeerIndex | None = None, keep: dict | None = None) -> pd.DataFrame:
    """``keep``, if given, receives the last fold's fitted model under "gbm" (reused for fast serving)."""
    peer = peer or PeerIndex.build(peer_inputs(store))
    X, q, y, a, info = prepare(store, peer)
    p = store.prints
    dates = p["date"].to_numpy()
    ords = to_ords(dates)
    finite = np.isfinite(y)
    groups = cqr_groups(q, a)
    terms = _terms_table(store)
    illiquid = (info["staleness_days"].isna() | (info["staleness_days"] >= cfg.illiquid_min_days)).to_numpy()

    acis = {lvl: AdaptiveAlpha(lvl) for lvl in LEVELS}
    paths: dict[float, list[float]] = {lvl: [] for lvl in LEVELS}  # end-of-day online alpha per band
    gbm: GbmBundle | None = None
    folds, parts = [], []
    max_train_date = None
    test_start, test_end = resolve_window(store, cfg)
    for k, M in enumerate(month_starts(test_start, test_end)):
        calib_start = add_months(M, -cfg.calib_months)
        next_m = add_months(M, 1)
        retrained = gbm is None or k % cfg.retrain_months == 0
        if retrained:
            tr = np.flatnonzero(finite & (ords < calib_start.toordinal()))
            if cfg.max_train_rows:
                tr = tr[-cfg.max_train_rows:]
            if len(tr) == 0:
                continue
            gbm = GbmBundle()
            gbm.fit(X.iloc[tr], y[tr], fast=cfg.fast)
            max_train_date = dates[tr].max()
        cal = np.flatnonzero(finite & (ords >= calib_start.toordinal()) & (ords < M.toordinal()))
        test = np.flatnonzero(finite & illiquid & (ords >= M.toordinal()) & (ords < next_m.toordinal()) & (ords <= test_end.toordinal()))
        if len(cal) == 0 or len(test) == 0:
            continue
        cqr = MondrianCQR()
        cqr.fit(gbm.predict_quantiles(X.iloc[cal]), y[cal], groups.iloc[cal])
        Xt = X.iloc[test]
        q_raw = gbm.predict_quantiles(Xt)
        served = served_alphas(paths)  # frozen for the month, from the ACI path before it
        qa, flags = cqr.apply(q_raw, groups.iloc[test], alphas=served)
        q_cqr, _ = cqr.apply(q_raw, groups.iloc[test])
        point = gbm.predict_point(Xt)
        anchor_t = a["anchor_bp"].to_numpy()[test]
        actual_t = info["actual_spread_bp"].to_numpy()[test]
        cov_cqr = {lvl: (anchor_t + q_cqr[:, lo] <= actual_t) & (actual_t <= anchor_t + q_cqr[:, hi]) for lvl, (lo, hi) in LEVELS.items()}

        # online ACI, sequential over test days, one state per band; alpha for day d is set before d's outcomes
        cov_aci = {lvl: np.zeros(len(test), dtype=bool) for lvl in LEVELS}
        for d in np.unique(ords[test]):
            m = np.flatnonzero(ords[test] == d)
            qd, _ = cqr.apply(q_raw[m], groups.iloc[test[m]], alphas={lvl: acis[lvl].alpha for lvl in LEVELS})
            for lvl, (lo, hi) in LEVELS.items():
                c = (anchor_t[m] + qd[:, lo] <= actual_t[m]) & (actual_t[m] <= anchor_t[m] + qd[:, hi])
                cov_aci[lvl][m] = c
                for ci in c:
                    acis[lvl].update(bool(ci))
                paths[lvl].append(acis[lvl].alpha)

        folds.append({"test_month": M, "train_end": calib_start, "calib_start": calib_start, "calib_end": M, "retrained": retrained,
                      "max_train_date": max_train_date, "max_calib_date": dates[cal].max(), "n_train_rows": int(len(tr)) if retrained else None,
                      "n_calib": int(len(cal)), "n_test": int(len(test)), "served_alphas": {str(k): v for k, v in served.items()}})
        parts.append(_fold_frame(store, test, q, a, info, groups, anchor_t, point, qa, flags, cov_aci, cov_cqr, terms, M))

    if keep is not None and gbm is not None:
        keep["gbm"] = gbm
        keep["served_alphas"] = served_alphas(paths)
    if not parts:
        raise ValueError(f"no test prints between {test_start} and {test_end} (data covers {store.first_date} to {store.last_date}): "
                         "choose a test window inside the data, with at least one month of earlier prints for calibration")
    res = pd.concat(parts, ignore_index=True)
    res.attrs["folds"] = folds
    res.attrs["config"] = asdict(cfg)
    return res


def _fold_frame(store, test, q, a, info, groups, anchor_t, point, qa, flags, cov_aci, cov_cqr, terms, M) -> pd.DataFrame:
    p = store.prints.iloc[test]
    inf = info.iloc[test]
    curve = inf["curve_asof"].to_numpy()
    spread_q = anchor_t[:, None] + qa
    pred_spread = anchor_t + point
    actual = inf["actual_spread_bp"].to_numpy()
    df = pd.DataFrame(
        {
            "fold": str(M), "isin": p["isin"].to_numpy(), "date": p["date"].to_numpy(), "year": [d.year for d in p["date"]],
            "bucket": p["bucket"].to_numpy(), "rating_bucket": q["rb"].to_numpy()[test], "grade": q["grade"].to_numpy()[test],
            "rating_source": q["rating_source"].to_numpy()[test], "staleness_days": inf["staleness_days"].to_numpy(),
            "staleness_bucket": groups["staleness"].to_numpy()[test], "anchor_kind": a["anchor_kind"].to_numpy()[test],
            "anchor_age": a["anchor_age"].to_numpy(dtype=float, na_value=np.nan)[test], "anchor_bp": anchor_t, "cqr_flag": flags,
            "price_status": p["price_status"].to_numpy(), "tenor_years": p["tenor_years"].to_numpy(), "curve_asof": curve,
            "yield_source": p["yield_source"].to_numpy() if "yield_source" in p else "price",
            "actual_spread_bp": actual, "actual_yield": p["yield"].to_numpy(), "actual_price": p["price"].to_numpy(),
            "pred_spread_bp": pred_spread, "pred_yield": curve + pred_spread / 1e4,
            "base_last_spread_bp": inf["base_last_spread_bp"].to_numpy(), "base_last_price": inf["base_last_price"].to_numpy(),
            "base_peer_bp": inf["base_peer_bp"].to_numpy(),
        }
    )
    for j, al in enumerate(QUANTILES):
        df[f"q_spread_{al:.2f}"] = spread_q[:, j]
    for lvl, (lo, hi) in LEVELS.items():
        df[f"covered_{int(round(lvl * 100))}"] = (spread_q[:, lo] <= actual) & (actual <= spread_q[:, hi])
    for lvl in LEVELS:
        df[f"covered_{int(round(lvl * 100))}_aci"] = cov_aci[lvl]
        df[f"covered_{int(round(lvl * 100))}_cqr"] = cov_cqr[lvl]

    # prices: model, quantiles (mirrored), and baselines in both price and yield terms; cash flows are
    # packed once per row and every yield vector is priced with the Numba kernels used for serving
    settle, workout, isins = p["settle"].to_numpy(), p["workout"].to_numpy(), df["isin"].to_numpy()
    price_at, solve = row_pricer([terms.get(i) for i in isins], settle, workout)
    pred_price = price_at(df["pred_yield"].to_numpy(dtype=float))
    base_ls_price = price_at(curve + df["base_last_spread_bp"].to_numpy(dtype=float) / 1e4)
    base_peer_price = price_at(curve + df["base_peer_bp"].to_numpy(dtype=float) / 1e4)
    base_lp_yield = solve(df["base_last_price"].to_numpy(dtype=float))
    qp = np.column_stack([price_at(curve + spread_q[:, j] / 1e4) for j in range(len(QUANTILES))[::-1]])
    status = df["price_status"].to_numpy()
    for st in set(status):
        m = status == st
        qp[m] = widen_price_quantiles(QUANTILES, qp[m], st)  # (rows, quantiles): tolerance added per quantile column
    df["pred_price"] = pred_price
    df["base_last_spread_price"] = base_ls_price
    df["base_peer_price"] = base_peer_price
    df["base_last_price_yield"] = base_lp_yield
    for j, al in enumerate(QUANTILES):
        df[f"q_price_{al:.2f}"] = qp[:, j]
    df["covered_price_90"] = (df["q_price_0.05"] <= df["actual_price"]) & (df["actual_price"] <= df["q_price_0.95"])
    return df


def train_serving(store: MarketStore, cfg: BacktestConfig, out_dir, peer: PeerIndex | None = None, gbm: GbmBundle | None = None,
                  served_alphas: dict[float, float] | None = None):
    """Serving artifacts: GBM on all prints before the last calibration window, CQR on that window
    (the most recent ``calib_months`` of data). Saved for ``value``, ``bench`` and ``serve``.
    With ``gbm`` given (fast mode), that model is reused and only the CQR is refitted on the latest
    window, which keeps the one-command demo inside its time budget."""
    from datetime import timedelta

    from bondval.engine import Engine, train_models

    peer = peer or PeerIndex.build(peer_inputs(store))
    calib_end = store.last_date + timedelta(days=1)
    calib_start = add_months(calib_end, -cfg.calib_months)
    if gbm is None:
        gbm, cqr = train_models(store, peer, calib_start, calib_start, calib_end, fast=cfg.fast, max_train_rows=cfg.max_train_rows)
    else:
        from bondval.engine import cqr_groups, training_frame

        p = store.prints
        Xc, yc, qc, ac = training_frame(store, peer, p[(p["date"] >= calib_start) & (p["date"] < calib_end)])
        cqr = MondrianCQR()
        cqr.fit(gbm.predict_quantiles(Xc), yc, cqr_groups(qc, ac))
    engine = Engine(store, peer, gbm, cqr)
    engine.served_alphas = served_alphas  # per band, from the walk-forward ACI path at the end of the backtest
    engine.fitted_through = store.last_date  # the CQR (and ACI path) saw trades up to here
    engine.save(out_dir)
    return engine
