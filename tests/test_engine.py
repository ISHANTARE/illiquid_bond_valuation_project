from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from bondval.core.pricing import clean_price
from bondval.engine import Engine, Unpriceable, Valuation, train_models
from bondval.model.gbm import QUANTILES
from bondval.model.peer import PeerIndex, peer_inputs

AS_OF = date(2025, 6, 11)  # a Wednesday


@pytest.fixture(scope="module")
def engine(tiny_store):
    peer = PeerIndex.build(peer_inputs(tiny_store))
    gbm, cqr = train_models(tiny_store, peer, train_end=date(2025, 5, 1), calib_start=date(2025, 5, 1), calib_end=date(2025, 6, 1), fast=True)
    return Engine(tiny_store, peer, gbm, cqr)


def check_invariants(v: Valuation) -> None:
    for kind in ("spread_bp", "yield", "price"):
        qs = [v.quantiles[kind][a] for a in QUANTILES]
        assert all(np.isfinite(qs)), kind
        assert all(a <= b for a, b in zip(qs, qs[1:])), kind  # monotone
        med = v.quantiles[kind][0.5]
        for lo, hi in ((0.05, 0.95), (0.10, 0.90), (0.25, 0.75)):
            assert v.quantiles[kind][lo] <= med <= v.quantiles[kind][hi]
    assert all(p > 0 for p in v.quantiles["price"].values())
    assert np.isfinite(v.clean_price) and v.clean_price > 0
    assert v.dirty_price == pytest.approx(v.clean_price + v.accrued)


def test_valuation_fields_and_invariants(engine):
    v = engine.value("INE001A07011", AS_OF, 5.0)
    assert isinstance(v, Valuation)
    check_invariants(v)
    assert v.bucket == "retail" and v.settle == date(2025, 6, 12) and v.anchor.kind == "own"
    terms = engine.terms("INE001A07011")
    # price quantiles are the mirrored yield quantiles, exactly
    for a in QUANTILES:
        assert v.quantiles["price"][a] == clean_price(terms, v.settle, v.quantiles["yield"][round(1 - a, 2)], None)
    assert v.spread_bp == pytest.approx(v.anchor.spread_bp + v.correction_bp)
    assert v.yield_ == pytest.approx(v.curve_rate + v.spread_bp / 1e4)
    assert len(v.top_drivers) == 5 and len(v.comparables) == 1


def test_matured(engine, tiny_store):
    # a bond that matures inside the data window is refused after its maturity, and dates past the data are out of range
    from bondval.data.store import MarketStore

    bonds = tiny_store.bonds.copy()
    bonds.loc["INE003C07011", "maturity"] = bonds.loc["INE003C07011", "maturity_date"] = pd.Timestamp("2025-05-30")
    store = MarketStore(tiny_store.prints, bonds, tiny_store.ratings, tiny_store.curves, tiny_store.dq)
    e = Engine(store, engine.peer, engine.gbm, engine.cqr)
    assert e.value("INE003C07011", date(2025, 6, 11), 5.0) == Unpriceable("matured")
    assert engine.value("INE003C07011", date(2026, 12, 31), 5.0) == Unpriceable("as_of_out_of_range")


def test_unknown_isin(engine):
    assert engine.value("INE999Z07999", AS_OF, 5.0) == Unpriceable("unknown_isin")
    assert engine.value("garbage", AS_OF, 5.0) == Unpriceable("unknown_isin")


def test_out_of_scope_floating(tiny_store, engine):
    tiny_store.bonds.loc["INE002B07029", "description"] = "TINY FLOATING RATE NCD"
    try:
        assert engine.value("INE002B07029", AS_OF, 5.0) == Unpriceable("out_of_scope:floating")
    finally:
        tiny_store.bonds.loc["INE002B07029", "description"] = "TINY 10.8 NCD"


@pytest.mark.parametrize("ticket", [0.0, -1.0, float("nan"), float("inf"), 1e12, 1e-300])  # ticket in rupees lakh: Rs 100 to Rs 10,000 crore
def test_invalid_ticket(engine, ticket):
    assert engine.value("INE001A07011", AS_OF, ticket) == Unpriceable("invalid_ticket")


def test_weekend_as_of_uses_friday_curve(engine):
    sat = engine.value("INE001A07011", date(2025, 6, 14), 5.0)
    sun = engine.value("INE001A07011", date(2025, 6, 15), 5.0)
    assert sat.curve_date == sun.curve_date == date(2025, 6, 13)
    assert sat.settle == sun.settle == date(2025, 6, 16)


def test_no_curve_far_past(engine):
    assert engine.value("INE001A07011", date(2019, 1, 1), 5.0) == Unpriceable("as_of_out_of_range")


def test_retail_vs_inst_differ(engine):
    r, i = engine.value("INE001A07011", AS_OF, 1.0), engine.value("INE001A07011", AS_OF, 500.0)
    assert (r.bucket, i.bucket) == ("retail", "inst")
    assert r.anchor.sources != i.anchor.sources


def test_new_issue_gets_peer_anchor(engine):
    v = engine.value("INE004D07011", AS_OF, 5.0)
    assert isinstance(v, Valuation) and v.anchor.kind == "peer" and "terms_from_nsdl" in v.flags
    check_invariants(v)


def test_deterministic(engine):
    assert engine.value("INE002B07011", AS_OF, 25.0) == engine.value("INE002B07011", AS_OF, 25.0)


def test_save_load(engine, tiny_store, tmp_path):
    engine.save(tmp_path / "artifacts")
    e2 = Engine.from_artifacts(tmp_path / "artifacts", tiny_store)
    assert e2.value("INE002B07011", AS_OF, 25.0) == engine.value("INE002B07011", AS_OF, 25.0)


def test_cli_value_prints_json(engine, tiny_store, tmp_path, capsys):
    import json

    from bondval.cli import main

    tiny_store.save(tmp_path / "data")
    engine.save(tmp_path / "art")
    rc = main(["value", "INE002B07011", "--as-of", "2025-06-11", "--ticket", "25", "--data", str(tmp_path / "data"), "--artifacts", str(tmp_path / "art")])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["isin"] == "INE002B07011" and out["bucket"] == "mid"
    assert set(out["quantiles"]["price"]) == {f"{a:.2f}" for a in QUANTILES}
    assert out["anchor"]["kind"] in ("own", "issuer", "peer")
    rc = main(["value", "INE999Z07999", "--as-of", "2025-06-11", "--ticket", "25", "--data", str(tmp_path / "data"), "--artifacts", str(tmp_path / "art")])
    assert rc == 1 and json.loads(capsys.readouterr().out) == {"unpriceable": "unknown_isin"}


def test_training_target_uses_as_of_curve(tiny_store):
    """Residual target = (print yield - curve known before the print date) - anchor: what a start-of-day valuation must predict."""
    from datetime import timedelta

    from bondval.engine import training_frame

    peer = PeerIndex.build(peer_inputs(tiny_store))
    p = tiny_store.prints[tiny_store.prints["date"] >= date(2025, 3, 3)].iloc[:40]
    X, y, q, a = training_frame(tiny_store, peer, p)
    r = p.iloc[0]
    curve = tiny_store.curves.on_or_before(r["date"] - timedelta(days=1))
    expect = (r["yield"] - curve.rate(r["tenor_years"])) * 1e4 - a["anchor_bp"].iloc[0]
    assert y[0] == pytest.approx(expect, abs=1e-9)


def test_cli_value_many_isins(engine, tiny_store, tmp_path, capsys):
    import json

    from bondval.cli import main

    tiny_store.save(tmp_path / "data")
    engine.save(tmp_path / "art")
    rc = main(["value", "INE002B07011", "INE001A07011", "--as-of", "2025-06-11", "--ticket", "5", "--data", str(tmp_path / "data"), "--artifacts", str(tmp_path / "art")])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and [o["isin"] for o in out] == ["INE002B07011", "INE001A07011"]


def test_value_batch_equals_scalar(engine, tiny_store):
    isins = list(tiny_store.bonds.index) + ["INE999Z07999"]
    df = engine.value_batch(isins, AS_OF, 25.0)
    assert list(df["isin"]) == isins
    for r in df.itertuples(index=False):
        v = engine.value(r.isin, AS_OF, 25.0)
        if isinstance(v, Unpriceable):
            assert r.status == v.reason
            continue
        assert r.status == "ok"
        assert r.spread_bp == pytest.approx(v.spread_bp, abs=1e-9)
        assert r.clean_price == pytest.approx(v.clean_price, abs=1e-8)
        assert r.price_q05 == pytest.approx(v.quantiles["price"][0.05], abs=1e-8)
        assert r.price_q95 == pytest.approx(v.quantiles["price"][0.95], abs=1e-8)
        assert r.anchor_kind == v.anchor.kind


def test_served_alphas_change_every_band(engine):
    base = engine.value("INE001A07011", AS_OF, 5.0)
    try:
        engine.served_alphas = {0.90: 0.02, 0.80: 0.05, 0.50: 0.2}
        wide = engine.value("INE001A07011", AS_OF, 5.0)
    finally:
        engine.served_alphas = None
    for lo, hi in ((0.05, 0.95), (0.10, 0.90), (0.25, 0.75)):
        assert wide.quantiles["yield"][hi] - wide.quantiles["yield"][lo] > base.quantiles["yield"][hi] - base.quantiles["yield"][lo]


def test_served_alphas_persist_with_artifacts(engine, tiny_store, tmp_path):
    engine.served_alphas = {0.90: 0.07, 0.80: 0.15, 0.50: 0.45}
    try:
        engine.save(tmp_path / "a")
        assert Engine.from_artifacts(tmp_path / "a", tiny_store).served_alphas == {0.90: 0.07, 0.80: 0.15, 0.50: 0.45}
    finally:
        engine.served_alphas = None


def test_legacy_artifacts_with_one_aci_alpha_still_load(engine, tiny_store, tmp_path):
    import json

    engine.save(tmp_path / "a")
    meta = json.loads((tmp_path / "a" / "meta.json").read_text(encoding="utf-8"))
    meta.pop("served_alphas", None)
    meta["aci_alpha"] = 0.08
    (tmp_path / "a" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert Engine.from_artifacts(tmp_path / "a", tiny_store).served_alphas == {0.90: 0.08}


def test_flags_price_when_latest_print_did_not_fit_conventions(engine, tiny_store):
    p = tiny_store.prints
    p["yield_source"] = "price"
    last = p.index[(p["isin"] == "INE001A07011") & (p["date"] < AS_OF)][-1]
    p.loc[last, "yield_source"] = "nse"
    try:
        assert "price_conventions_unverified" in engine.value("INE001A07011", AS_OF, 5.0).flags
        assert "price_conventions_unverified" not in engine.value("INE002B07011", AS_OF, 5.0).flags
    finally:
        del p["yield_source"]


def test_peer_only_valuation_is_flagged_low_confidence(engine):
    assert "low_confidence" in engine.value("INE004D07011", AS_OF, 5.0).flags
    assert "low_confidence" not in engine.value("INE001A07011", AS_OF, 5.0).flags


def test_rough_conventions_are_priced_and_flagged(engine, tiny_store):
    b = tiny_store.bonds
    old = b.loc["INE001A07011", "conv_status"]
    b.loc["INE001A07011", "conv_status"] = "rough"
    engine.clear_caches()
    try:
        v = engine.value("INE001A07011", AS_OF, 5.0)
        assert not isinstance(v, Unpriceable) and "rough_conventions" in v.flags
    finally:
        b.loc["INE001A07011", "conv_status"] = old
        engine.clear_caches()


def test_rough_conventions_widen_the_rupee_range_only(engine, tiny_store):
    b = tiny_store.bonds
    old = b.loc["INE001A07011", "conv_status"]
    base = engine.value("INE001A07011", AS_OF, 5.0)
    b.loc["INE001A07011", "conv_status"] = "rough"
    engine.clear_caches()
    try:
        v = engine.value("INE001A07011", AS_OF, 5.0)
        assert v.quantiles["price"][0.05] == pytest.approx(base.quantiles["price"][0.05] - 0.5)
        assert v.quantiles["price"][0.95] == pytest.approx(base.quantiles["price"][0.95] + 0.5)
        assert v.quantiles["spread_bp"] == base.quantiles["spread_bp"] and v.clean_price == base.clean_price
        r = engine.value_batch(["INE001A07011"], AS_OF, 5.0).iloc[0]
        assert r.price_q05 == pytest.approx(v.quantiles["price"][0.05]) and r.price_q95 == pytest.approx(v.quantiles["price"][0.95])
    finally:
        b.loc["INE001A07011", "conv_status"] = old
        engine.clear_caches()


def test_value_history_equals_daily_scalar_valuations(engine):
    days = [AS_OF - timedelta(days=k) for k in range(0, 15)]
    h = engine.value_history("INE001A07011", days, 5.0)
    assert len(h) == len(days)
    for r in h.itertuples(index=False):
        v = engine.value("INE001A07011", r.date, 5.0)
        if isinstance(v, Unpriceable):
            assert r.status == v.reason
            continue
        assert r.status == "ok"
        assert r.spread_bp == pytest.approx(v.spread_bp, abs=1e-9) and r.clean_price == pytest.approx(v.clean_price, abs=1e-8)
        for a_, col in zip(QUANTILES, ("price_q05", "price_q10", "price_q25", "price_q50", "price_q75", "price_q90", "price_q95")):
            assert getattr(r, col) == pytest.approx(v.quantiles["price"][a_], abs=1e-8)


@pytest.mark.parametrize("d", [date(9999, 12, 31), date(1, 1, 1), date(9999, 12, 30)])
def test_extreme_dates_are_typed_refusals(engine, d):
    v = engine.value("INE001A07011", d, 5)
    assert isinstance(v, Unpriceable) and v.reason == "as_of_out_of_range"


@pytest.mark.parametrize("ctype,expected", [("Compounding", lambda c, t: 100 * (1 + c) ** t), ("Simple", lambda c, t: 100 * (1 + c * t))])
def test_untraded_pay_at_maturity_bond_keeps_its_coupon(engine, tiny_store, ctype, expected):
    # NSDL "On Maturity" bonds (frequency 0) with a coupon pay the accumulated interest at maturity; the fallback used
    # to repay only 100 and dropped the coupon (Sri Chamundeswari 10.50% CUM priced near 93 instead of ~125)
    from bondval.data.store import MarketStore

    isin = "INE004D07011"  # reference data only, never traded
    bonds = tiny_store.bonds.copy()
    bonds["coupon_type"] = None
    bonds.loc[isin, ["nsdl_frequency", "coupon_pct", "coupon_type"]] = [0, 10.0, ctype]
    store = MarketStore(tiny_store.prints, bonds, tiny_store.ratings, tiny_store.curves, tiny_store.dq)
    e = Engine(store, engine.peer, engine.gbm, engine.cqr)
    t = e.terms(isin)
    years = (bonds.loc[isin, "maturity_date"] - bonds.loc[isin, "allotment_date"]).days / 365.0
    assert t.frequency == 0 and t.redemption == pytest.approx(expected(0.10, years), rel=1e-9)


def test_untraded_pay_at_maturity_bond_without_coupon_type_is_refused(engine, tiny_store):
    from bondval.data.store import MarketStore

    isin = "INE004D07011"
    bonds = tiny_store.bonds.copy()
    bonds.loc[isin, ["nsdl_frequency", "coupon_pct"]] = [0, 10.0]
    store = MarketStore(tiny_store.prints, bonds, tiny_store.ratings, tiny_store.curves, tiny_store.dq)
    e = Engine(store, engine.peer, engine.gbm, engine.cqr)
    assert e.value(isin, AS_OF, 5.0) == Unpriceable("unreconciled_conventions")


def _engine_with(engine, tiny_store, isin, **cols):
    from bondval.data.store import MarketStore

    bonds = tiny_store.bonds.copy()
    for k, v in cols.items():
        bonds.loc[isin, k] = v
    return Engine(MarketStore(tiny_store.prints, bonds, tiny_store.ratings, tiny_store.curves, tiny_store.dq), engine.peer, engine.gbm, engine.cqr)


def test_isin_missing_from_nsdl_and_not_traded_for_long_is_refused(engine, tiny_store, monkeypatch):
    # Real case: HDFC Ltd's INE001A07TP5 became HDFC Bank's INE040A08773 in July 2023; the old ISIN kept being priced
    import bondval.engine as eng_mod

    monkeypatch.setattr(eng_mod, "INACTIVE_AFTER_DAYS", 0)  # the tiny store spans months, not years
    gone = _engine_with(engine, tiny_store, "INE001A07029", status=None)
    assert gone.value("INE001A07029", AS_OF, 5.0) == Unpriceable("inactive_isin")
    assert gone.value_batch(["INE001A07029"], AS_OF, 5.0)["status"].iloc[0] == "inactive_isin"
    assert isinstance(engine.value("INE001A07029", AS_OF, 5.0), Valuation)  # NSDL lists it as active: priced


def test_meaninglessly_wide_ranges_are_refused(engine, monkeypatch):
    import bondval.engine as eng_mod

    monkeypatch.setattr(eng_mod, "MAX_RANGE_BP", 1.0)
    assert engine.value("INE001A07011", AS_OF, 5.0) == Unpriceable("range_too_wide")
    assert engine.value_batch(["INE001A07011"], AS_OF, 5.0)["status"].iloc[0] == "range_too_wide"


def test_valuations_inside_the_fitted_period_are_flagged_in_sample(engine, tiny_store, tmp_path):
    # the served model is calibrated on trades up to the end of the data: valuing a past date with it is not a
    # forecast (on real 2025 prints its 90% range covered 95.8% vs 90.6% walk-forward), so it must say so
    try:
        engine.fitted_through = AS_OF
        assert "in_sample_model" in engine.value("INE001A07011", AS_OF, 5.0).flags
        assert "in_sample_model" not in engine.value("INE001A07011", AS_OF + timedelta(days=1), 5.0).flags
        engine.save(tmp_path / "a")
        assert Engine.from_artifacts(tmp_path / "a", tiny_store).fitted_through == AS_OF
    finally:
        engine.fitted_through = None
