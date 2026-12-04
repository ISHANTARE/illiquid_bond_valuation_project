"""Feature matrix for the residual model (realised spread - anchor spread).

Every market-derived feature is computed strictly from data dated before the query date:
ratings via the point-in-time RatingBook, liquidity counts over [d-30, d), and peer statistics
from the causal PeerIndex. Static reference fields (coupon, frequency, sector, issue size...)
come from NSDL and the inferred conventions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondval.core.daycount import to_ords

from bondval.data.store import MarketStore
from bondval.model.peer import RATING_BUCKETS, PeerIndex, rating_bucket, tenor_buckets

FEATURES: tuple[str, ...] = (
    "anchor_kind", "anchor_age", "anchor_n_sources", "anchor_move_bp", "anchor_same_bucket", "anchor_minus_peer_bp",
    "own_last_change_bp", "own_vol_90d_bp",
    "rating_notch", "rating_source", "days_since_rating_action", "last_action_down", "rating_bucket",
    "tenor_years", "coupon_pct", "frequency", "is_zero_coupon", "workout_type",
    "sector", "is_psu", "issuer_nature", "log_issue_size", "face_value",
    "bucket", "log_value_lakh", "bond_trades_30d", "issuer_trades_30d",
    "peer_dispersion", "peer_delta_30d", "days_since_issue",
)
FIXED_CATEGORIES: dict[str, list[str]] = {
    "anchor_kind": ["own", "issuer", "peer"],
    "rating_source": ["pit_bond", "pit_issuer", "snapshot_bond", "snapshot_issuer", "unknown"],
    "rating_bucket": list(RATING_BUCKETS),
    "workout_type": ["YTM", "YTC", "YTP"],
    "bucket": ["retail", "mid", "inst"],
}
CATEGORICAL = ("anchor_kind", "rating_source", "rating_bucket", "workout_type", "sector", "issuer_nature", "bucket")
WINDOW_DAYS = 30
VOL_WINDOW_DAYS = 90
SMALL = 32  # queries up to this size use per-key array lookups instead of merge_asof (single valuations)


def queries_from_prints(prints: pd.DataFrame) -> pd.DataFrame:
    """Training/evaluation queries: one per print; the ticket is the print's average trade size."""
    return pd.DataFrame(
        {
            "isin": prints["isin"].astype(str).to_numpy(),
            "date": prints["date"].to_numpy(),
            "bucket": prints["bucket"].astype(str).to_numpy(),
            "tenor_years": prints["tenor_years"].to_numpy(dtype=float),
            "workout_type": prints["yield_type"].astype(str).to_numpy(),
            "ticket_lakh": (prints["value_lakh"] / prints["n_trades"]).to_numpy(dtype=float),
        }
    )


def add_ratings(store: MarketStore, queries: pd.DataFrame) -> pd.DataFrame:
    r = store.ratings.ratings_as_of(queries[["isin", "date"]])
    q = queries.reset_index(drop=True).copy()
    for c in ("grade", "rating_notch", "rating_source", "days_since_action", "last_action"):
        q[c] = r[c].to_numpy()
    q["rb"] = [rating_bucket(g) for g in q["grade"].to_numpy(dtype=object)]
    return q


def _ords(dates) -> np.ndarray:
    return to_ords(dates)


def _keyed(store: MarketStore, name: str, table: pd.DataFrame, keycol: str, cols: list[str]) -> dict:
    """Cached {key: (sorted ords, {col: values})} view of a lookup table, for small queries."""
    ck = (name, "keyed")
    d = store.cache.get(ck)
    if d is None:
        t = table.sort_values([keycol, "ord"], kind="stable")
        d = {k: (g["ord"].to_numpy(), {c: g[c].to_numpy(dtype=float) for c in cols}) for k, g in t.groupby(keycol, sort=False)}
        store.cache[ck] = d
    return d


def _asof_small(d: dict, keys, ords: np.ndarray, cols: list[str]) -> dict[str, np.ndarray]:
    """Latest row strictly before each ord, per key (same semantics as merge_asof(allow_exact_matches=False))."""
    out = {c: np.full(len(ords), np.nan) for c in cols}
    for j, (k, o) in enumerate(zip(keys, ords)):
        e = d.get(k)
        if e is None:
            continue
        i = int(np.searchsorted(e[0], o, side="left")) - 1
        if i >= 0:
            for c in cols:
                out[c][j] = e[1][c][i]
    return out


def _window_counts(store: MarketStore, keys_q: np.ndarray, ords_q: np.ndarray, by_issuer: bool) -> np.ndarray:
    """Sum of n_trades over prints with date in [d - WINDOW_DAYS, d) for each query key."""
    ck = ("window_counts", by_issuer)
    right = store.cache.get(ck)
    if right is None:
        p = store.prints
        key = p["isin"].str.slice(3, 7) if by_issuer else p["isin"]
        daily = pd.DataFrame({"k": key.to_numpy(), "ord": _ords(p["date"]), "n": p["n_trades"].to_numpy(dtype=float)})
        daily = daily.groupby(["k", "ord"], sort=True)["n"].sum().reset_index()
        daily["cum"] = daily.groupby("k")["n"].cumsum()
        right = daily[["k", "ord", "cum"]].sort_values("ord", kind="stable")
        store.cache[ck] = right

    if len(keys_q) <= SMALL:
        d = _keyed(store, f"window_counts_{by_issuer}", right, "k", ["cum"])
        now = np.nan_to_num(_asof_small(d, keys_q, ords_q, ["cum"])["cum"])
        then = np.nan_to_num(_asof_small(d, keys_q, ords_q - WINDOW_DAYS, ["cum"])["cum"])
        return now - then

    def cum_before(o: np.ndarray) -> np.ndarray:
        left = pd.DataFrame({"k": keys_q, "ord": o, "row": np.arange(len(o))}).sort_values("ord", kind="stable")
        m = pd.merge_asof(left, right.rename(columns={"ord": "o2"}), left_on="ord", right_on="o2", by="k", allow_exact_matches=False)
        return m.sort_values("row")["cum"].fillna(0.0).to_numpy()

    return cum_before(ords_q) - cum_before(ords_q - WINDOW_DAYS)


def _daily_table(store: MarketStore) -> pd.DataFrame:
    """Per (isin, day) value-weighted spread with per-isin cumulative sums (cached on the store)."""
    D = store.cache.get("daily_spread_table")
    if D is None:
        p = store.prints
        w = p["value_lakh"].clip(lower=1e-9)
        t = pd.DataFrame({"isin": p["isin"].to_numpy(), "ord": _ords(p["date"]), "_w": w.to_numpy(), "_s": (w * p["spread_bp"]).to_numpy()})
        g = t.groupby(["isin", "ord"], sort=True).sum().reset_index()
        D = pd.DataFrame({"isin": g["isin"], "ord": g["ord"], "s": g["_s"] / g["_w"]})
        D["prev_s"] = D.groupby("isin")["s"].shift(1)
        D["c1"] = D.groupby("isin").cumcount() + 1.0
        D["cs"] = D.groupby("isin")["s"].cumsum()
        D["cs2"] = (D["s"] ** 2).groupby(D["isin"]).cumsum()
        D = D.sort_values("ord", kind="stable").reset_index(drop=True)
        store.cache["daily_spread_table"] = D
    return D


def _asof(D: pd.DataFrame, isins: np.ndarray, ords: np.ndarray, cols: list[str]) -> pd.DataFrame:
    left = pd.DataFrame({"isin": isins, "ord": ords, "row": np.arange(len(ords))}).sort_values("ord", kind="stable")
    m = pd.merge_asof(left, D[["isin", "ord"] + cols].rename(columns={"ord": "o2"}), left_on="ord", right_on="o2", by="isin", allow_exact_matches=False)
    return m.sort_values("row").reset_index(drop=True)


def _own_history(store: MarketStore, isins: np.ndarray, ords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Last daily spread change and the std of daily spreads over [d-90, d), both strictly before d."""
    D = _daily_table(store)
    cols = ["s", "prev_s", "c1", "cs", "cs2"]
    if len(isins) <= SMALL:
        d = _keyed(store, "daily_spread_table", D, "isin", cols)
        now = _asof_small(d, isins, ords, cols)
        then = _asof_small(d, isins, ords - VOL_WINDOW_DAYS, cols)
    else:
        now = {c: v.to_numpy(dtype=float) for c, v in _asof(D, isins, ords, cols)[cols].items()}
        then = {c: v.to_numpy(dtype=float) for c, v in _asof(D, isins, ords - VOL_WINDOW_DAYS, cols)[cols].items()}
    change = now["s"] - now["prev_s"]
    n = np.nan_to_num(now["c1"]) - np.nan_to_num(then["c1"])
    sm = np.nan_to_num(now["cs"]) - np.nan_to_num(then["cs"])
    s2 = np.nan_to_num(now["cs2"]) - np.nan_to_num(then["cs2"])
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.where(n >= 2, s2 / n - (sm / n) ** 2, np.nan)
    return change, np.sqrt(np.clip(var, 0.0, None))


def _cat(values, categories: list[str]) -> pd.Categorical:
    return pd.Categorical(values, categories=categories)


def build_features(store: MarketStore, peer: PeerIndex, queries: pd.DataFrame, anchors: pd.DataFrame) -> pd.DataFrame:
    """``queries`` must already carry rating columns (``add_ratings``); row-aligned with ``anchors``."""
    q = queries.reset_index(drop=True)
    n = len(q)
    b = store.bonds.reindex(q["isin"].to_numpy())
    dates = q["date"].to_numpy()
    ords = _ords(dates)
    tb = tenor_buckets(q["tenor_years"].to_numpy(dtype=float))
    rb = q["rb"].to_numpy(dtype=object)
    d30 = [pd.Timestamp(x).date() - pd.Timedelta(days=WINDOW_DAYS) for x in dates]

    coupon = (b["coupon"].to_numpy(dtype=float) * 100.0) if "coupon" in b else np.full(n, np.nan)
    coupon = np.where(np.isnan(coupon), b["coupon_pct"].to_numpy(dtype=float), coupon)
    freq = b["frequency"].to_numpy(dtype=float, na_value=np.nan) if "frequency" in b else np.full(n, np.nan)
    freq = np.where(freq < 0, np.nan, freq)
    if "nsdl_frequency" in b:  # bonds without inferred conventions (new issues): NSDL's frequency
        freq = np.where(np.isnan(freq), b["nsdl_frequency"].to_numpy(dtype=float, na_value=np.nan), freq)
    allot = pd.to_datetime(b["allotment_date"]).to_numpy()
    days_issue = (pd.to_datetime(pd.Series(dates)).to_numpy() - allot) / np.timedelta64(1, "D")

    last_change, vol90 = _own_history(store, q["isin"].to_numpy(), ords)
    peer_level = peer.levels(rb, tb, dates)
    cats = store.cache.get("feature_categories")
    if cats is None:
        cats = (sorted(set(store.bonds["sector"].dropna().astype(str))) + ["UNKNOWN"],
                sorted(set(store.bonds["issuer_nature"].dropna().astype(str))) + ["UNKNOWN"])
        store.cache["feature_categories"] = cats
    sectors, natures = cats

    X = pd.DataFrame(
        {
            "anchor_kind": _cat(anchors["anchor_kind"].to_numpy(), FIXED_CATEGORIES["anchor_kind"]),
            "anchor_age": anchors["anchor_age"].to_numpy(dtype=float, na_value=np.nan),
            "anchor_n_sources": anchors["anchor_n_sources"].to_numpy(dtype=float),
            "anchor_move_bp": anchors["anchor_move_bp"].to_numpy(dtype=float),
            "anchor_same_bucket": anchors["anchor_same_bucket"].to_numpy(dtype=float),
            "anchor_minus_peer_bp": anchors["anchor_bp"].to_numpy(dtype=float) - peer_level,
            "own_last_change_bp": last_change,
            "own_vol_90d_bp": vol90,
            "rating_notch": q["rating_notch"].to_numpy(dtype=float, na_value=np.nan),
            "rating_source": _cat(q["rating_source"].to_numpy(), FIXED_CATEGORIES["rating_source"]),
            "days_since_rating_action": q["days_since_action"].to_numpy(dtype=float, na_value=np.nan),
            "last_action_down": (q["last_action"].to_numpy(dtype=object) == "Downgrade").astype(float),
            "rating_bucket": _cat(rb, FIXED_CATEGORIES["rating_bucket"]),
            "tenor_years": q["tenor_years"].to_numpy(dtype=float),
            "coupon_pct": coupon,
            "frequency": freq,
            "is_zero_coupon": (freq == 0).astype(float),
            "workout_type": _cat(q["workout_type"].to_numpy(), FIXED_CATEGORIES["workout_type"]),
            "sector": _cat(b["sector"].astype(object).fillna("UNKNOWN").to_numpy(), sectors),
            "is_psu": b["is_psu"].astype(float).to_numpy(),
            "issuer_nature": _cat(b["issuer_nature"].astype(object).fillna("UNKNOWN").to_numpy(), natures),
            "log_issue_size": np.log10(b["issue_size"].to_numpy(dtype=float).clip(min=1.0)),
            "face_value": b["face_value"].to_numpy(dtype=float),
            "bucket": _cat(q["bucket"].to_numpy(), FIXED_CATEGORIES["bucket"]),
            "log_value_lakh": np.log(np.clip(q["ticket_lakh"].to_numpy(dtype=float), 1e-6, None)),
            "bond_trades_30d": _window_counts(store, q["isin"].to_numpy(), ords, by_issuer=False),
            "issuer_trades_30d": _window_counts(store, q["isin"].str.slice(3, 7).to_numpy(), ords, by_issuer=True),
            "peer_dispersion": peer.dispersions(rb, tb, dates),
            "peer_delta_30d": peer.deltas(rb, tb, d30, dates),
            "days_since_issue": days_issue.astype(float),
        }
    )
    return X[list(FEATURES)]
