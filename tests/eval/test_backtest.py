from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bondval.eval.backtest import BacktestConfig, month_starts, run_backtest
from bondval.model.gbm import QUANTILES

CFG = BacktestConfig(test_start=date(2025, 4, 1), test_end=date(2025, 6, 30), retrain_months=2, calib_months=1, illiquid_min_days=3, fast=True)


@pytest.fixture(scope="module")
def results(tiny_store):
    return run_backtest(tiny_store, CFG)


def test_month_starts():
    assert month_starts(date(2025, 11, 15), date(2026, 2, 3)) == [date(2025, 11, 1), date(2025, 12, 1), date(2026, 1, 1), date(2026, 2, 1)]


def test_backtest_no_test_print_in_train(results):
    folds = results.attrs["folds"]
    assert [f["test_month"] for f in folds] == [date(2025, 4, 1), date(2025, 5, 1), date(2025, 6, 1)]
    assert [f["retrained"] for f in folds] == [True, False, True]
    for f in folds:
        assert f["max_train_date"] < f["calib_start"] <= f["max_calib_date"] < f["test_month"]
        rows = results[results["fold"] == str(f["test_month"])]
        assert (pd.to_datetime(rows["date"]) >= pd.Timestamp(f["test_month"])).all()
        assert (pd.to_datetime(rows["date"]) < pd.Timestamp(f["test_month"]) + pd.offsets.MonthBegin(1)).all()


def test_only_illiquid_events_tested(results):
    assert len(results) > 20
    s = results["staleness_days"]
    assert ((s >= CFG.illiquid_min_days) | s.isna()).all()


def test_result_columns_and_sanity(results):
    for c in ["isin", "date", "year", "bucket", "rating_bucket", "rating_source", "anchor_kind", "actual_spread_bp", "actual_yield", "actual_price",
              "pred_spread_bp", "pred_yield", "pred_price", "base_last_price", "base_last_spread_bp", "base_peer_bp",
              "covered_50", "covered_80", "covered_90", "covered_90_aci"] + [f"q_spread_{a:.2f}" for a in QUANTILES] + [f"q_price_{a:.2f}" for a in QUANTILES]:
        assert c in results.columns, c
    Q = results[[f"q_spread_{a:.2f}" for a in QUANTILES]].to_numpy()
    assert np.all(np.diff(Q, axis=1) >= 0)
    P = results[[f"q_price_{a:.2f}" for a in QUANTILES]].to_numpy()
    assert np.all(np.diff(P, axis=1) >= 0) and np.all(P > 0)
    cov = (results["q_spread_0.05"] <= results["actual_spread_bp"]) & (results["actual_spread_bp"] <= results["q_spread_0.95"])
    assert (cov == results["covered_90"]).all()


SAMPLE = Path("data/sample")


@pytest.mark.skipif(not (SAMPLE / "prints.parquet").exists(), reason="data/sample absent")
def test_fast_backtest_runs_on_sample():
    from bondval.data.store import MarketStore

    store = MarketStore.load(SAMPLE)
    res = run_backtest(store, BacktestConfig(test_start=date(2026, 9, 1), fast=True, retrain_months=12, max_train_rows=300_000))
    assert len(res) > 1000


def test_write_report(results, tiny_store, tmp_path):
    from bondval.eval.report import write_report

    path = write_report(results, tiny_store, CFG, tmp_path)
    md = path.read_text(encoding="utf-8")
    for heading in ("## Headline", "## Accuracy vs baselines", "## By year", "## By rating source", "## Rating-leakage audit",
                    "## By staleness", "## By ticket bucket", "## Environment"):
        assert heading in md, heading
    for png in ("calibration.png", "pit.png", "coverage_by_group.png", "error_by_staleness.png"):
        assert (tmp_path / png).stat().st_size > 1000, png
    assert (tmp_path / "results.parquet").exists() and (tmp_path / "folds.json").exists()


def test_cli_backtest_writes_report_and_serving_artifacts(tiny_store, tmp_path):
    from bondval.cli import main
    from bondval.engine import Engine, Valuation

    tiny_store.save(tmp_path / "data")
    rc = main(["backtest", "--data", str(tmp_path / "data"), "--out", str(tmp_path / "out"), "--fast",
               "--test-start", "2025-05-01", "--test-end", "2025-06-30", "--illiquid-min-days", "3"])
    assert rc == 0
    assert (tmp_path / "out" / "report.md").exists()
    e = Engine.load(tmp_path / "out" / "artifacts", tmp_path / "data")
    assert isinstance(e.value("INE001A07011", date(2025, 6, 11), 5.0), Valuation)


def test_cli_backtest_value_matches_separate_value_command(tiny_store, tmp_path, capsys):
    """`make run` values the demo bonds inside the backtest process; output must equal `bondval value`."""
    import json

    from bondval.cli import main

    tiny_store.save(tmp_path / "data")
    args = ["backtest", "--data", str(tmp_path / "data"), "--out", str(tmp_path / "out"), "--fast",
            "--test-start", "2025-05-01", "--test-end", "2025-06-30", "--illiquid-min-days", "3"]
    assert main(args + ["--value", "INE001A07011", "INE999Z07999", "--as-of", "2025-06-11", "--ticket", "5"]) == 0
    printed = capsys.readouterr().out
    dec, docs, i = json.JSONDecoder(), [], 0
    while i < len(printed):  # the headline object, then the list of valuations
        if printed[i].isspace():
            i += 1
            continue
        obj, i = dec.raw_decode(printed, i)
        docs.append(obj)
    inline = docs[-1]
    assert main(["value", "INE001A07011", "INE999Z07999", "--as-of", "2025-06-11", "--ticket", "5",
                 "--data", str(tmp_path / "data"), "--artifacts", str(tmp_path / "out" / "artifacts")]) == 0
    separate = json.loads(capsys.readouterr().out)
    assert inline == separate and inline[1] == {"unpriceable": "unknown_isin"}


def test_leakage_audit_handles_missing_grades(results, tiny_store):
    from bondval.eval.report import _leakage_audit

    r = results.copy()
    r["grade"] = pd.array([None] * len(r), dtype="string")
    r.loc[r.index[:3], "rating_source"] = "pit_bond"
    rows = _leakage_audit(r.reset_index(drop=True), tiny_store)
    assert sum(x["test prints"] for x in rows) == len(r)


def test_cli_report_regenerates_from_saved_results(results, tiny_store, tmp_path):
    from bondval.cli import main
    from bondval.eval.report import write_report

    tiny_store.save(tmp_path / "data")
    write_report(results, tiny_store, CFG, tmp_path / "rep")
    (tmp_path / "rep" / "report.md").unlink()
    assert main(["report", "--results", str(tmp_path / "rep"), "--data", str(tmp_path / "data")]) == 0
    md = (tmp_path / "rep" / "report.md").read_text(encoding="utf-8")
    assert "## Rating-leakage audit" in md and '"illiquid_min_days": 3' in md


def test_serving_reuses_final_fold_gbm_when_given(tiny_store, tmp_path):
    from bondval.eval.backtest import train_serving

    keep = {}
    run_backtest(tiny_store, CFG, keep=keep)
    assert "gbm" in keep
    engine = train_serving(tiny_store, CFG, tmp_path / "art", gbm=keep["gbm"])
    assert engine.gbm is keep["gbm"]
    assert (tmp_path / "art" / "cqr.json").exists()


def test_price_coverage_mirrors_spread_coverage(results):
    """Prints carry the price-implied yield, so the served ₹ range covers exactly when the spread range does."""
    assert "covered_price_90" in results.columns
    assert (results["covered_price_90"] == results["covered_90"]).all()


def test_window_defaults_to_the_data(tiny_store):
    from bondval.eval.backtest import resolve_window

    assert resolve_window(tiny_store, BacktestConfig(test_start=None, test_end=None)) == (date(2025, 4, 1), date(2025, 6, 30))
    assert resolve_window(tiny_store, BacktestConfig(test_start=date(2025, 5, 1), test_end=None)) == (date(2025, 5, 1), date(2025, 6, 30))


def test_default_calibration_window_is_three_months():
    assert BacktestConfig().calib_months == 3


def test_keep_returns_served_alphas_capped_at_nominal(tiny_store):
    keep = {}
    run_backtest(tiny_store, CFG, keep=keep)
    assert set(keep["served_alphas"]) == {0.5, 0.8, 0.9}
    assert all(0.001 <= a <= 1.0 - lvl + 1e-12 for lvl, a in keep["served_alphas"].items())


def test_headline_reports_clustered_cis_and_all_rows(results):
    from bondval.eval.report import headline

    h = headline(results.reset_index(drop=True))
    for k in ("cov90_price", "cov90_day_bootstrap", "mae_model_bp_all_rows", "mae_gain_vs_last_spread_bp", "win_rate_vs_last_spread"):
        assert k in h, k


def test_headline_splits_price_coverage_by_yield_source(results):
    from bondval.eval.report import headline

    h = headline(results.reset_index(drop=True))
    assert h["share_convention_mismatch"] == 0.0 and h["cov90_price_where_conventions_fit"] == h["cov90_price"]


def test_vectorised_staleness_buckets_match_scalar():
    from bondval.model.conformal import staleness_bucket, staleness_buckets
    ages = [None, np.nan, -3, 0, 1, 6, 7, 8, 29, 30, 31, 89, 90, 91, 400, 10**6]
    assert list(staleness_buckets(pd.array(ages, dtype="Float64"))) == [staleness_bucket(None if a is None or a != a else int(a)) for a in ages]


def test_fold_prices_match_scalar_pricing(results, tiny_store):
    """Batch (Numba) pricing in the backtest equals scalar clean_price on every row."""
    from bondval.core.pricing import clean_price, yield_from_clean
    from bondval.data.conventions import widen_price_quantiles
    from bondval.eval.backtest import _terms_table

    terms = _terms_table(tiny_store)
    p = tiny_store.prints.set_index(["isin", "date", "bucket"])
    checked = 0
    for r in results.itertuples(index=False):
        t = terms.get(r.isin)
        if t is None:
            continue
        pr = p.loc[(r.isin, r.date, r.bucket)]
        wk = None if pr["workout"] == t.maturity else pr["workout"]
        assert r.pred_price == pytest.approx(clean_price(t, pr["settle"], r.pred_yield, wk), abs=1e-9)
        assert r.base_last_spread_price == pytest.approx(clean_price(t, pr["settle"], r.curve_asof + r.base_last_spread_bp / 1e4, wk), abs=1e-9, nan_ok=True)
        if np.isfinite(r.base_last_price):
            assert r.base_last_price_yield == pytest.approx(yield_from_clean(t, pr["settle"], float(r.base_last_price), wk), abs=1e-9)
        row = results.loc[(results["isin"] == r.isin) & (results["date"] == r.date) & (results["bucket"] == r.bucket)].iloc[0]
        qs = [row[f"q_spread_{a:.2f}"] for a in QUANTILES]
        want = widen_price_quantiles(QUANTILES, [clean_price(t, pr["settle"], r.curve_asof + s / 1e4, wk) for s in qs[::-1]], r.price_status)
        got = [row[f"q_price_{a:.2f}"] for a in QUANTILES]
        assert np.allclose(got, want, atol=1e-9)
        checked += 1
        if checked >= 60:
            break
    assert checked > 10


def test_empty_test_window_raises_a_clear_error(tiny_store):
    with pytest.raises(ValueError, match="no test prints"):
        run_backtest(tiny_store, BacktestConfig(test_start=date(2030, 1, 1), fast=True))


def test_test_months_counts_back_from_the_last_print(tiny_store):
    from bondval.eval.backtest import resolve_window

    start, end = resolve_window(tiny_store, BacktestConfig(test_months=2))
    assert start == date(tiny_store.last_date.year, tiny_store.last_date.month - 1, 1)
    assert end == tiny_store.last_date


def test_all_bands_get_online_aci_and_a_capped_served_alpha(results):
    for lvl in (50, 80, 90):
        assert f"covered_{lvl}_aci" in results.columns and f"covered_{lvl}_cqr" in results.columns
    for f in results.attrs["folds"]:
        for lvl, a in f["served_alphas"].items():
            assert 0.001 <= a <= 1.0 - float(lvl) + 1e-12  # the served band is never narrower than nominal CQR


def test_report_separates_served_cqr_and_refusals(results, tiny_store, tmp_path):
    from bondval.eval.report import headline, write_report

    h = headline(results.reset_index(drop=True))
    for k in ("cov90_cqr", "cov90_aci", "share_refused_range_too_wide", "cov90_where_served", "cov90_price_retail"):
        assert k in h, k
    md = write_report(results, tiny_store, CFG, tmp_path).read_text(encoding="utf-8")
    assert "## Rupee accuracy by convention fit and ticket size" in md
    assert "last price MAE ₹/100" in md
