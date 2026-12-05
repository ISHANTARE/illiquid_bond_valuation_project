from datetime import date

import numpy as np
import pytest
import pandas as pd

from bondval.core.pricing import clean_price
from bondval.core.schedule import BondTerms
from bondval.data.conventions import infer_all, infer_conventions


def _trades(isin, desc, coupon_pct, rows):
    """rows: (settle, price, yield_str, yield_type, put_call_date)."""
    out = []
    for i, (settle, price, ystr, ytype, pc) in enumerate(rows):
        out.append(
            dict(
                isin=isin,
                description=desc,
                coupon_pct=coupon_pct,
                price=price,
                yield_pct=float(ystr),
                yield_decimals=len(ystr.partition(".")[2]),
                yield_type=ytype,
                put_call_date=pd.Timestamp(pc) if pc else pd.NaT,
                settle_date=pd.Timestamp(settle),
                trade_ts=pd.Timestamp(settle) - pd.Timedelta(hours=20) + pd.Timedelta(minutes=i),
            )
        )
    return pd.DataFrame(out)


def _ref(isin, maturity, freq, coupon_pct):
    return pd.Series(dict(isin=isin, maturity_date=pd.Timestamp(maturity) if maturity else pd.NaT, frequency=freq, coupon_pct=coupon_pct))


LIC_TRADES = _trades(
    "INE115A07RE1",
    "LIC HOUSING FINANCE LTD SR TR 7.73 NCD 18MR27 FVRS1LAC",
    7.73,
    [(date(2026, 12, 3), 99.8180, "7.94", "YTM", None), (date(2026, 12, 4), 99.8016, "8.00", "YTM", None)],
)


def test_infers_annual_for_lichf():
    inf = infer_conventions(LIC_TRADES, _ref("INE115A07RE1", None, pd.NA, None))  # frequency unknown to NSDL
    assert inf.status == "ok"
    assert inf.terms.frequency == 1
    assert inf.terms.maturity == date(2027, 3, 18)  # from the description
    assert inf.n_checked == 2


def test_zero_coupon_redemption_recovered():
    true = BondTerms("INE999Z07011", 0.0, 0, date(2029, 6, 30), redemption=121.5)
    rows = []
    for k, y in enumerate([8.15, 8.2, 8.31, 8.4, 8.25, 8.05]):
        s = date(2026, 1, 5 + k)
        rows.append((s, round(clean_price(true, s, y / 100), 4), f"{y:.2f}", "YTM", None))
    tr = _trades("INE999Z07011", "XYZ 0 NCD 30JU29", 0.0, rows)
    inf = infer_conventions(tr, _ref("INE999Z07011", "2029-06-30", 0, 0.0))
    assert inf.status == "ok"
    assert inf.terms.frequency == 0
    assert abs(inf.terms.redemption - 121.5) < 0.05


def test_unreconcilable_flagged():
    rng = np.random.default_rng(0)
    rows = [(date(2026, 1, 5 + k), float(rng.uniform(80, 120)), "8.00", "YTM", None) for k in range(10)]
    tr = _trades("INE888Y07011", "XYZ 9 NCD 30JU30", 9.0, rows)
    inf = infer_conventions(tr, _ref("INE888Y07011", "2030-06-30", 1, 9.0))
    assert inf.status == "unreconciled"


def test_no_terms_without_maturity():
    tr = _trades("INE777X07011", "XYZ 9 NCD NO DATE", 9.0, [(date(2026, 1, 5), 100.0, "9.00", "YTM", None)])
    assert infer_conventions(tr, None).status == "no_terms"


def test_perpetual_uses_call_date_as_workout():
    terms = BondTerms("INE062A08264", 0.0774, 1, date(2029, 9, 9), perpetual=True)
    rows = []
    for k, y in enumerate([7.6, 7.65, 7.7]):
        s = date(2026, 3, 2 + k)
        rows.append((s, round(clean_price(terms, s, y / 100), 4), f"{y:.2f}", "YTC", date(2029, 9, 9)))
    tr = _trades("INE062A08264", "STATE BANK OF INDIA SR I 7.74 BD PERPETUAL FVRS10LAC", 7.74, rows)
    inf = infer_conventions(tr, None)
    assert inf.status == "ok" and inf.terms.perpetual and inf.terms.frequency == 1


def test_infer_all_ordered_and_typed():
    zero = BondTerms("INE999Z07011", 0.0, 0, date(2029, 6, 30), redemption=121.5)
    zt = _trades("INE999Z07011", "XYZ 0 NCD 30JU29", 0.0, [(date(2026, 1, 5), round(clean_price(zero, date(2026, 1, 5), 0.0815), 4), "8.15", "YTM", None)])
    trades = pd.concat([zt, LIC_TRADES], ignore_index=True)
    sec = pd.DataFrame([_ref("INE999Z07011", "2029-06-30", 0, 0.0)])
    out = infer_all(trades, sec, workers=1)
    assert list(out["isin"]) == ["INE115A07RE1", "INE999Z07011"]
    assert list(out["status"]) == ["ok", "ok"]
    assert {"frequency", "coupon_daycount", "redemption", "maturity", "perpetual", "coupon", "max_err", "n_checked"} <= set(out.columns)


def test_perpetual_by_sentinel_maturity():
    """Real case INE121A08QA7: 'PDI' in the description, NSDL maturity 9999-12-31, one YTM print to 9999."""
    terms = BondTerms("INE121A08QA7", 0.0987, 1, date(2036, 9, 2), perpetual=True)
    rows = []
    for k, y in enumerate(["9.995", "9.960", "9.994"]):
        s = date(2026, 11, 9 + k)
        rows.append((s, round(clean_price(terms, s, float(y) / 100), 4), y, "YTC", date(2036, 9, 2)))
    rows.append((date(2026, 11, 19), 99.1166, "9.994", "YTM", date(9999, 12, 31)))
    tr = _trades("INE121A08QA7", "CHOLAMANDALAM SR PDI43 9.87 PP NCD FVRS1CR", 9.87, rows)
    inf = infer_conventions(tr, _ref("INE121A08QA7", "9999-12-31", 1, 9.87))
    assert inf.status == "ok" and inf.terms.perpetual and inf.terms.maturity == date(2036, 9, 2)
    assert inf.n_checked == 3  # the 9999 print is unusable


def test_single_flow_compound_bond_gets_compound_basis():
    """Real Muthoot Capital 10% 20NV26 monthly NCD: final-period trades quoted on a compound yield."""
    rows = [(date(2026, 11, 2), 99.9609, "11.33", "YTM", None), (date(2026, 11, 2), 99.8006, "15.00", "YTM", None), (date(2026, 11, 2), 99.8019, "14.97", "YTM", None)]
    tr = _trades("INE296G07218", "MUTHOOT CAPITAL SERVICES LIMITED 10 NCD 20NV26 FVRS10000", 10.0, rows)
    inf = infer_conventions(tr, _ref("INE296G07218", "2026-11-20", 12, 10.0))
    assert inf.status == "ok" and inf.terms.yield_basis == "compound" and inf.terms.frequency == 12


def test_approx_tier_for_small_consistent_errors():
    terms = BondTerms("INE555W07011", 0.105, 12, date(2028, 4, 26), coupon_daycount="act365")
    rows = [(date(2026, 6, 1 + k), round(clean_price(terms, date(2026, 6, 1 + k), y) + 0.04, 4), f"{100*y:.2f}", "YTM", None) for k, y in enumerate([0.11, 0.112, 0.115, 0.109])]
    inf = infer_conventions(_trades("INE555W07011", "XYZ 10.5 NCD 26AP28", 10.5, rows), _ref("INE555W07011", "2028-04-26", 12, 10.5))
    assert inf.status == "approx" and inf.terms is not None


def test_zero_reported_coupon_falls_back_to_nsdl_coupon():
    """Real AKME Fintrade 12 NCD 16AP28 (INE916Y07057): NSE reports coupon 0.0 on most trades; NSDL says 12%, monthly."""
    terms = BondTerms("INE916Y07057", 0.12, 12, date(2028, 4, 16))
    rows = [(date(2026, 11, 2 + k), round(clean_price(terms, date(2026, 11, 2 + k), y / 100), 4), f"{y:.2f}", "YTM", date(2028, 4, 16))
            for k, y in enumerate([12.5, 13.38, 12.9, 13.1])]
    tr = _trades("INE916Y07057", "AKME FINTRADE (INDIA) LIMITED 12 NCD 16AP28 FVRS10000", 0.0, rows)
    inf = infer_conventions(tr, _ref("INE916Y07057", "2028-04-16", 12, 12.0))
    assert inf.status == "ok" and abs(inf.terms.coupon - 0.12) < 1e-12 and inf.terms.frequency == 12


def test_maturity_from_nse_put_call_date_when_description_unparseable():
    """Real HDFC SRAA01 7.05NCD01DC31 (INE001A07TG4): no NSDL row, and the date is glued to 'NCD' in the description;
    NSE's Put/Call Date column on YTM trades carries the maturity."""
    terms = BondTerms("INE001A07TG4", 0.0705, 1, date(2031, 12, 1))
    rows = [(date(2023, 6, 1 + k), round(clean_price(terms, date(2023, 6, 1 + k), y / 100), 4), f"{y:.2f}", "YTM", date(2031, 12, 1))
            for k, y in enumerate([7.71, 7.80, 7.70, 7.69])]
    tr = _trades("INE001A07TG4", "HOUSING DEVELOPMENT FINANCE CORPORATION LTD SRAA01 7.05NCD01DC31 FVRS10LAC LOAUPTO04JN22", 7.05, rows)
    inf = infer_conventions(tr, None)
    assert inf.status == "ok" and inf.terms.maturity == date(2031, 12, 1)


def test_rough_tier_for_errors_up_to_half_a_rupee():
    """Retail NCDs whose broken-period schedules miss NSE's prices by ₹0.1–0.5 are priced (flagged), not refused."""
    terms = BondTerms("INE444V07011", 0.1125, 2, date(2028, 4, 26))
    offs = [0.3, -0.25, 0.35, -0.3]  # alternating misses: no other convention absorbs them
    rows = [(date(2026, 6, 1 + k), round(clean_price(terms, date(2026, 6, 1 + k), y) + offs[k], 4), f"{100*y:.2f}", "YTM", None) for k, y in enumerate([0.11, 0.112, 0.115, 0.109])]
    inf = infer_conventions(_trades("INE444V07011", "XYZ 11.25 NCD 26AP28", 11.25, rows), _ref("INE444V07011", "2028-04-26", 2, 11.25))
    assert inf.status == "rough" and inf.terms is not None and inf.terms.frequency == 2


def test_price_quantiles_widened_by_conversion_tolerance():
    from bondval.data.conventions import widen_price_quantiles
    levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    p = np.array([98.0, 98.5, 99.0, 99.5, 100.0, 100.5, 101.0])
    assert np.array_equal(widen_price_quantiles(levels, p, "ok"), p)
    w = widen_price_quantiles(levels, p, "rough")
    assert w[0] == pytest.approx(97.5) and w[-1] == pytest.approx(101.5) and w[3] == 99.5  # 90% band +-0.50, median kept
    assert 0 < p[2] - w[2] < 0.5 and np.all(np.diff(w) > 0)  # inner quantiles move less, order kept
    assert widen_price_quantiles(levels, p, "approx")[0] == pytest.approx(97.9)


def test_no_zero_coupon_fit_when_nsdl_says_the_bond_pays_periodically():
    # Real case: Muthoot MCRED 9.3% monthly NCD (INE101Q07CB5) was stored as a zero-coupon bond redeeming at 128.46,
    # because a solved redemption has a free parameter and the latest trades span a day. A monthly bond whose
    # unpublished schedule leaves a small consistent residual must stay monthly (approx), never become a zero.
    true = BondTerms("INE101Q07CB5", 0.093, 12, date(2028, 6, 30))
    rows = []
    for k, y in enumerate([9.80, 9.81, 9.79, 9.80, 9.82, 9.80, 9.81, 9.79]):
        s = date(2026, 3, 2 + k % 2)
        rows.append((s, round(clean_price(true, s, y / 100) + 0.05, 4), f"{y:.2f}", "YTM", None))
    tr = _trades("INE101Q07CB5", "MUTHOOT MCRED LIMITED SR 9.3 NCD 30JU28 FVRS1000", 9.3, rows)
    inf = infer_conventions(tr, _ref("INE101Q07CB5", "2028-06-30", 12, 9.3))
    assert inf.terms.frequency == 12 and inf.terms.coupon == pytest.approx(0.093)
    assert inf.status == "approx"


def test_cumulative_bond_still_fits_as_pay_at_maturity():
    # NSDL frequency 0 with a coupon = cumulative interest paid at maturity: the solved-redemption candidate stays
    true = BondTerms("INE03K307157", 0.0, 0, date(2027, 10, 28), redemption=128.0)
    rows = [(date(2026, 1, 5 + k), round(clean_price(true, date(2026, 1, 5 + k), y / 100), 4), f"{y:.2f}", "YTM", None)
            for k, y in enumerate([11.6, 11.7, 11.65, 11.8, 11.75])]
    tr = _trades("INE03K307157", "SATIN FINSERV LIMITED 11.75 NCD 28OT27 FVRS10000", 11.75, rows)
    inf = infer_conventions(tr, _ref("INE03K307157", "2027-10-28", 0, 11.75))
    assert inf.terms.frequency == 0 and inf.terms.redemption == pytest.approx(128.0, abs=0.01)
