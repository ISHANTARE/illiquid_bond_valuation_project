"""Valuation engine: anchor -> LightGBM correction -> conformal quantiles -> exact pricing.

``Engine.value(isin, as_of, ticket_lakh)`` returns a ``Valuation`` or a typed ``Unpriceable``
for any input; it never raises on bad input and never returns NaN or an unflagged guess.
Valuation clock: "as of d" uses market data dated before d; settlement is the next weekday.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from bondval.core.curve import NoCurveError
from bondval.core.daycount import next_weekday
from bondval.core.pricing import accrued, clean_price
from bondval.core.schedule import BondTerms
from bondval.data.clean import scope_reason
from bondval.data.conventions import CONVERSION_TOL, USABLE, widen_price_quantiles
from bondval.data.prints import size_bucket
from bondval.data.ratings import RatingInfo
from bondval.data.store import MarketStore
from bondval.model.anchor import Anchor, compute_anchor, compute_anchors, daily_spreads
from bondval.model.conformal import MondrianCQR, staleness_bucket
from bondval.model.features import FEATURES, add_ratings, build_features, queries_from_prints
from bondval.model.gbm import QUANTILES, GbmBundle
from bondval.model.peer import PeerIndex, peer_inputs, rating_bucket

MAX_DATA_AGE_DAYS = 31  # refuse to value further than this past the last data date


@dataclass(frozen=True)
class Unpriceable:
    reason: str


@dataclass(frozen=True)
class Valuation:
    isin: str
    as_of: date
    ticket_lakh: float
    bucket: str
    settle: date
    workout: date
    curve_date: date
    clean_price: float
    dirty_price: float
    accrued: float
    yield_: float
    spread_bp: float
    curve_rate: float
    quantiles: dict[str, dict[float, float]]
    anchor: Anchor
    correction_bp: float
    top_drivers: list[tuple[str, float]]
    comparables: list[dict]
    rating: RatingInfo
    flags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- training (shared with backtest)
def asof_curve_rates(store: MarketStore, dates, tenors: np.ndarray) -> np.ndarray:
    """FBIL par yield at each tenor from the latest curve dated before each date (NaN if none within 7 days)."""
    out = np.full(len(tenors), np.nan)
    d = pd.Series([pd.Timestamp(x).date() for x in dates])
    for day, idx in d.groupby(d).groups.items():
        try:
            curve = store.curves.on_or_before(day - timedelta(days=1))
        except NoCurveError:
            continue
        out[np.asarray(idx)] = curve.rate(np.asarray(tenors, dtype=float)[np.asarray(idx)])
    return out


def asof_spreads(store: MarketStore, prints: pd.DataFrame) -> np.ndarray:
    """Realised spread of each print against the curve known before its date (bp)."""
    return (prints["yield"].to_numpy(dtype=float) - asof_curve_rates(store, prints["date"], prints["tenor_years"].to_numpy(dtype=float))) * 1e4


def training_frame(store: MarketStore, peer: PeerIndex, prints: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Features X, residual target y, the queries and anchors; rows with no anchor or curve dropped.

    y = (print yield - curve known before the print date) - anchor: exactly what a valuation made at
    the start of that day has to predict, so training, calibration, testing and serving agree.
    """
    q = add_ratings(store, queries_from_prints(prints))
    a = compute_anchors(store, peer, q)
    y = asof_spreads(store, prints) - a["anchor_bp"].to_numpy(dtype=float)
    ok = np.isfinite(y)
    q, a = q[ok].reset_index(drop=True), a[ok].reset_index(drop=True)
    return build_features(store, peer, q, a), y[ok], q, a


def cqr_groups(q: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"rating_bucket": q["rb"].to_numpy(), "staleness": [staleness_bucket(None if pd.isna(x) else int(x)) for x in a["anchor_age"]]})


def train_models(store: MarketStore, peer: PeerIndex, train_end: date, calib_start: date, calib_end: date,
                 fast: bool = False, max_train_rows: int | None = None) -> tuple[GbmBundle, MondrianCQR]:
    p = store.prints
    tr = p[p["date"] < train_end]
    if max_train_rows:
        tr = tr.iloc[-max_train_rows:]
    X, y, _, _ = training_frame(store, peer, tr)
    if len(X) == 0:
        raise ValueError(f"no training prints before {train_end}")
    gbm = GbmBundle()
    gbm.fit(X, y, fast=fast)
    cal = p[(p["date"] >= calib_start) & (p["date"] < calib_end)]
    Xc, yc, qc, ac = training_frame(store, peer, cal)
    if len(Xc) == 0:
        raise ValueError(f"no calibration prints in [{calib_start}, {calib_end})")
    cqr = MondrianCQR()
    cqr.fit(gbm.predict_quantiles(Xc), yc, cqr_groups(qc, ac))
    return gbm, cqr


# ---------------------------------------------------------------- engine
def _finite_positive(x) -> bool:
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
    except TypeError:
        return False


def _na(x) -> bool:
    try:
        return x is None or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


class Engine:
    def __init__(self, store: MarketStore, peer: PeerIndex, gbm: GbmBundle, cqr: MondrianCQR) -> None:
        self.store, self.peer, self.gbm, self.cqr = store, peer, gbm, cqr
        self.aci_alpha: float | None = None  # adaptive miscoverage for the 90% band, carried over from the backtest

    # -- persistence
    def save(self, artifacts_dir: Path) -> None:
        d = Path(artifacts_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.gbm.save(d / "gbm")
        self.cqr.save(d / "cqr.json")
        (d / "meta.json").write_text(json.dumps({"peer_halflife_days": self.peer.halflife_days, "data_through": str(self.store.last_date),
                                                "aci_alpha": self.aci_alpha}), encoding="utf-8")

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path, store: MarketStore) -> Engine:
        d = Path(artifacts_dir)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        peer = PeerIndex.build(peer_inputs(store), halflife_days=meta["peer_halflife_days"])
        e = cls(store, peer, GbmBundle.load(d / "gbm"), MondrianCQR.load(d / "cqr.json"))
        e.aci_alpha = meta.get("aci_alpha")
        return e

    def _alphas(self) -> dict[float, float] | None:
        return None if self.aci_alpha is None else {0.90: float(self.aci_alpha)}

    @classmethod
    def load(cls, artifacts_dir: Path, data_dir: Path) -> Engine:
        return cls.from_artifacts(artifacts_dir, MarketStore.load(Path(data_dir)))

    # -- terms
    def terms(self, isin: str) -> BondTerms | None:
        return self._terms(isin)[0]

    def _terms(self, isin: str) -> tuple[BondTerms | None, list[str]]:
        b = self.store.bonds.loc[isin]
        status = b.get("conv_status")
        if isinstance(status, str) and status in USABLE:
            t = BondTerms(isin, float(b["coupon"]), int(b["frequency"]), pd.Timestamp(b["maturity"]).date(), float(b["redemption"]),
                          str(b["coupon_daycount"]), bool(b["perpetual"]), str(b["yield_basis"]))
            return t, ({"approx": ["approx_conventions"], "rough": ["rough_conventions"]}.get(status, []))
        if isinstance(status, str) and status == "unreconciled":
            return None, []
        freq, cpn, mat = b.get("nsdl_frequency"), b.get("coupon_pct"), b.get("maturity_date")
        if _na(freq) or _na(cpn) or _na(mat) or int(freq) < 0 or pd.Timestamp(mat).year >= 2100:
            return None, []
        if int(freq) > 0 and float(cpn) <= 0:
            return None, []
        return BondTerms(isin, float(cpn) / 100.0, int(freq), pd.Timestamp(mat).date()), ["terms_from_nsdl"]

    # -- valuation
    def _context(self, isin, as_of, ticket_lakh, view=None, last_prints: pd.DataFrame | None = None):
        """Input checks shared by ``value`` and ``value_batch``: an Unpriceable or the pricing context."""
        if not _finite_positive(ticket_lakh):
            return Unpriceable("invalid_ticket")
        if isinstance(as_of, datetime):
            as_of = as_of.date()
        if not isinstance(as_of, date):
            return Unpriceable("as_of_out_of_range")
        if not isinstance(isin, str) or len(isin) != 12 or isin not in self.store.bonds.index:
            return Unpriceable("unknown_isin")
        b = self.store.bonds.loc[isin]
        reason = scope_reason(b.get("description") if not _na(b.get("description")) else "", b.get("rating_raw") if not _na(b.get("rating_raw")) else None, None)
        if reason:
            return Unpriceable(f"out_of_scope:{reason}")
        terms, flags = self._terms(isin)
        if terms is None:
            return Unpriceable("unreconciled_conventions")
        settle = next_weekday(as_of)
        if terms.maturity <= settle:
            return Unpriceable("matured")
        if as_of <= self.store.first_date or as_of > self.store.last_date + timedelta(days=MAX_DATA_AGE_DAYS):
            return Unpriceable("as_of_out_of_range")
        view = view or self.store.as_of(as_of)
        try:
            curve = view.curve
        except NoCurveError:
            return Unpriceable("no_curve")
        workout, workout_type = terms.maturity, "YTC" if terms.perpetual else "YTM"
        if last_prints is None:
            own = view.prints[view.prints["isin"] == isin]
            last = own.iloc[-1] if len(own) else None
        else:
            last = last_prints.loc[isin] if isin in last_prints.index else None
        if last is not None and "yield_source" in last.index and last["yield_source"] == "nse":
            flags.append("price_conventions_unverified")  # our inferred conventions did not reproduce NSE's latest print
        if last is not None and last["yield_type"] in ("YTC", "YTP") and settle < last["workout"] < terms.maturity:
            workout, workout_type = last["workout"], str(last["yield_type"])
            flags.append("call_workout")
        return dict(as_of=as_of, terms=terms, flags=flags, settle=settle, workout=workout, workout_type=workout_type, view=view, curve=curve)

    def value_batch(self, isins, as_of: date, ticket_lakh: float) -> pd.DataFrame:
        """Vectorised valuation of many bonds (see ``_value_batch``)."""
        return _value_batch(self, list(isins), as_of, ticket_lakh)

    def value(self, isin, as_of, ticket_lakh) -> Valuation | Unpriceable:
        ctx = self._context(isin, as_of, ticket_lakh)
        if isinstance(ctx, Unpriceable):
            return ctx
        as_of, terms, flags, settle, workout, workout_type, view, curve = (ctx[k] for k in ("as_of", "terms", "flags", "settle", "workout", "workout_type", "view", "curve"))
        tenor = (workout - settle).days / 365.25
        curve_rate = float(curve.rate(tenor))
        rating = view.rating(isin)
        rb = rating_bucket(rating.grade)
        bucket = size_bucket(float(ticket_lakh))

        anchor = compute_anchor(view, self.peer, isin, bucket, tenor, rb)
        if not math.isfinite(anchor.spread_bp):
            return Unpriceable("no_peer_data")

        q = pd.DataFrame([dict(isin=isin, date=as_of, bucket=bucket, tenor_years=tenor, workout_type=workout_type, ticket_lakh=float(ticket_lakh))])
        q = q.assign(grade=[rating.grade], rating_notch=pd.array([rating.notch], dtype="Int64"), rating_source=[rating.source],
                     days_since_action=pd.array([rating.days_since_action], dtype="Int64"), last_action=[rating.last_action], rb=[rb])
        a = pd.DataFrame({"anchor_kind": [anchor.kind], "anchor_bp": [anchor.spread_bp],
                          "anchor_age": pd.array([anchor.age_days], dtype="Int64"), "anchor_n_sources": [len(anchor.sources)],
                          "anchor_move_bp": [anchor.move_bp], "anchor_same_bucket": [np.nan if anchor.same_bucket is None else float(anchor.same_bucket)]})
        X = build_features(self.store, self.peer, q, a)
        correction = float(self.gbm.predict_point(X)[0])
        qa, cqr_flags = self.cqr.apply(self.gbm.predict_quantiles(X), pd.DataFrame({"rating_bucket": [rb], "staleness": [staleness_bucket(anchor.age_days)]}),
                                        alphas=self._alphas())
        spread_q = anchor.spread_bp + qa[0]
        spread = anchor.spread_bp + correction
        yield_q = curve_rate + spread_q / 1e4
        y = curve_rate + spread / 1e4
        wk = None if workout == terms.maturity else workout
        price_at = [clean_price(terms, settle, float(yy), wk) for yy in yield_q]
        price_q = widen_price_quantiles(QUANTILES, price_at[::-1], self.store.bonds.at[isin, "conv_status"])  # price falls as yield rises
        quantiles = {
            "spread_bp": {a_: float(s) for a_, s in zip(QUANTILES, spread_q)},
            "yield": {a_: float(yy) for a_, yy in zip(QUANTILES, yield_q)},
            "price": {a_: float(p) for a_, p in zip(QUANTILES, price_q)},
        }
        cp = clean_price(terms, settle, y, wk)
        acc = accrued(terms, settle)
        contrib = self.gbm.contributions(X)[0][:-1]
        top = sorted(zip(FEATURES, contrib.tolist()), key=lambda t: -abs(t[1]))[:5]

        flags += [f"anchor:{anchor.kind}", cqr_flags[0]]
        if anchor.kind == "peer":
            flags.append("low_confidence")  # no trades of this bond or issuer: the range is wide by design
        if rating.source.startswith("snapshot"):
            flags.append("rating_snapshot")
        elif rating.source == "unknown":
            flags.append("rating_unknown")
        return Valuation(
            isin=isin, as_of=as_of, ticket_lakh=float(ticket_lakh), bucket=bucket, settle=settle, workout=workout, curve_date=curve.date,
            clean_price=float(cp), dirty_price=float(cp + acc), accrued=float(acc), yield_=float(y), spread_bp=float(spread), curve_rate=curve_rate,
            quantiles=quantiles, anchor=anchor, correction_bp=correction, top_drivers=[(n, float(v)) for n, v in top],
            comparables=self._comparables(view, anchor), rating=rating, flags=flags,
        )

    @staticmethod
    def _comparables(view, anchor: Anchor) -> list[dict]:
        out = []
        p = view.prints
        for isin, d, bucket in anchor.sources:
            rows = p[(p["isin"] == isin) & (p["date"] == d)]
            if bucket != "day":
                rows = rows[rows["bucket"] == bucket]
                s = float(rows["spread_bp"].iloc[-1])
            else:
                s = float(daily_spreads(rows)["spread_bp"].iloc[-1])
            out.append({"isin": isin, "date": d, "bucket": bucket, "spread_bp": s})
        return out


def to_jsonable(v: Valuation | Unpriceable) -> dict:
    """JSON-safe dict: ISO dates, quantile levels as "0.05"-style string keys."""
    if isinstance(v, Unpriceable):
        return {"unpriceable": v.reason}

    def conv(x):
        if isinstance(x, (date, datetime)):
            return x.isoformat()
        if isinstance(x, dict):
            return {(f"{k:.2f}" if isinstance(k, float) else k): conv(val) for k, val in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(i) for i in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x

    a = v.anchor
    out = {k: conv(getattr(v, k)) for k in v.__dataclass_fields__ if k not in ("anchor", "rating")}
    out["yield"] = out.pop("yield_")
    out["anchor"] = {"kind": a.kind, "spread_bp": a.spread_bp, "age_days": a.age_days, "sources": conv([list(s) for s in a.sources])}
    out["rating"] = {"grade": v.rating.grade, "notch": v.rating.notch, "source": v.rating.source,
                     "days_since_action": v.rating.days_since_action, "last_action": v.rating.last_action}
    return out


def _simple_flag(terms: BondTerms, rows: list[tuple[float, float]]) -> bool:
    from bondval.core.kernels import simple_flag

    return simple_flag(terms.yield_basis, rows)


def _value_batch(self: Engine, isins, as_of: date, ticket_lakh: float) -> pd.DataFrame:
    """Vectorised valuation of many bonds as of one date for one ticket size (Numba pricing).

    Same rules as ``Engine.value``; returns one row per ISIN with ``status`` "ok" or the refusal
    reason, plus spread/yield/clean price, the 5%/95% price quantiles and the anchor kind.
    """
    from bondval.core.kernels import dirty_price_batch, pack_cashflows
    from bondval.core.schedule import cashflows

    view = self.store.as_of(as_of)
    last = view.prints.groupby("isin", sort=False).tail(1).set_index("isin")[["yield_type", "workout"]]
    ctxs = [self._context(i, as_of, ticket_lakh, view=view, last_prints=last) for i in isins]
    out = pd.DataFrame({"isin": list(isins), "status": [c.reason if isinstance(c, Unpriceable) else "ok" for c in ctxs]})
    ok = [k for k, c in enumerate(ctxs) if not isinstance(c, Unpriceable)]
    for col in ("spread_bp", "yield", "clean_price", "price_q05", "price_q95", "anchor_bp"):
        out[col] = np.nan
    out["anchor_kind"] = None
    if not ok:
        return out
    C = [ctxs[k] for k in ok]
    settle = C[0]["settle"]
    tenors = np.array([(c["workout"] - settle).days / 365.25 for c in C])
    curve_rate = np.asarray(C[0]["curve"].rate(tenors), dtype=float)
    bucket = size_bucket(float(ticket_lakh))
    q = pd.DataFrame({"isin": [isins[k] for k in ok], "date": [C[0]["as_of"]] * len(ok), "bucket": bucket, "tenor_years": tenors,
                      "workout_type": [c["workout_type"] for c in C], "ticket_lakh": float(ticket_lakh)})
    q = add_ratings(self.store, q)
    a = compute_anchors(self.store, self.peer, q)
    X = build_features(self.store, self.peer, q, a)
    qa, _ = self.cqr.apply(self.gbm.predict_quantiles(X), cqr_groups(q, a), alphas=self._alphas())
    anchor = a["anchor_bp"].to_numpy(dtype=float)
    spread = anchor + self.gbm.predict_point(X)
    y = curve_rate + spread / 1e4
    y05, y95 = curve_rate + (anchor + qa[:, 0]) / 1e4, curve_rate + (anchor + qa[:, 6]) / 1e4

    rows, acc, simple = [], np.zeros(len(C)), np.zeros(len(C), dtype=bool)
    for j, c in enumerate(C):
        t = c["terms"]
        wk = None if c["workout"] == t.maturity else c["workout"]
        r = [((d - settle).days / 365.0, amt) for d, amt in cashflows(t, settle, wk)]
        rows.append(r)
        simple[j] = _simple_flag(t, r)
        acc[j] = accrued(t, settle)
    T, CF, _ = pack_cashflows(rows)
    price = lambda yy: dirty_price_batch(T, CF, simple, np.ascontiguousarray(yy, dtype=float)) - acc  # noqa: E731
    finite = np.isfinite(anchor)
    idx = np.asarray(ok)
    out.loc[idx[~finite], "status"] = "no_peer_data"
    out.loc[idx, "spread_bp"] = np.where(finite, spread, np.nan)
    out.loc[idx, "yield"] = np.where(finite, y, np.nan)
    out.loc[idx, "clean_price"] = np.where(finite, price(np.nan_to_num(y)), np.nan)
    tol = self.store.bonds["conv_status"].reindex([isins[k] for k in ok]).map(CONVERSION_TOL).fillna(0.0).to_numpy(dtype=float)
    out.loc[idx, "price_q05"] = np.where(finite, price(np.nan_to_num(y95)) - tol, np.nan)  # same widening as widen_price_quantiles
    out.loc[idx, "price_q95"] = np.where(finite, price(np.nan_to_num(y05)) + tol, np.nan)
    out.loc[idx, "anchor_bp"] = anchor
    out.loc[idx, "anchor_kind"] = a["anchor_kind"].to_numpy()
    return out

