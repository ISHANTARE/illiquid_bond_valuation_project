from datetime import date, timedelta

import numpy as np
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


def test_matured(engine):
    assert engine.value("INE003C07011", date(2026, 12, 31), 5.0) == Unpriceable("matured")


def test_unknown_isin(engine):
    assert engine.value("INE999Z07999", AS_OF, 5.0) == Unpriceable("unknown_isin")
    assert engine.value("garbage", AS_OF, 5.0) == Unpriceable("unknown_isin")


def test_out_of_scope_floating(tiny_store, engine):
    tiny_store.bonds.loc["INE002B07029", "description"] = "TINY FLOATING RATE NCD"
    try:
        assert engine.value("INE002B07029", AS_OF, 5.0) == Unpriceable("out_of_scope:floating")
    finally:
        tiny_store.bonds.loc["INE002B07029", "description"] = "TINY 10.8 NCD"


@pytest.mark.parametrize("ticket", [0.0, -1.0, float("nan"), float("inf")])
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


def test_served_aci_alpha_changes_the_90_band(engine):
    base = engine.value("INE001A07011", AS_OF, 5.0)
    try:
        engine.aci_alpha = 0.02
        wide = engine.value("INE001A07011", AS_OF, 5.0)
    finally:
        engine.aci_alpha = None
    assert wide.quantiles["yield"][0.95] - wide.quantiles["yield"][0.05] > base.quantiles["yield"][0.95] - base.quantiles["yield"][0.05]


def test_aci_alpha_persists_with_artifacts(engine, tiny_store, tmp_path):
    engine.aci_alpha = 0.07
    try:
        engine.save(tmp_path / "a")
        assert Engine.from_artifacts(tmp_path / "a", tiny_store).aci_alpha == 0.07
    finally:
        engine.aci_alpha = None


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
