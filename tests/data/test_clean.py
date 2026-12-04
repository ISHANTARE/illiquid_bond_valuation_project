from datetime import date

import pandas as pd
import pytest

from bondval.data.clean import clean_trades, parse_maturity_from_description, scope_reason


@pytest.mark.parametrize(
    "desc,rating,ctype,reason",
    [
        ("XYZ LTD 9.5 NCD 18MR27 FVRS1LAC", None, "Simple", None),
        ("XYZ LTD NON CONVERTIBLE DEBENTURE 18MR27", None, None, None),
        ("XYZ LTD NON-CONVERTIBLE DEBENTURES", None, None, None),
        ("XYZ LTD FLOATING RATE BOND 2030", None, None, "floating"),
        ("XYZ LTD FRB 18MR27", None, None, "floating"),
        ("XYZ LTD MIBOR LINKED NCD", None, None, "floating"),
        ("XYZ LTD T-BILL LINKED NCD", None, None, "floating"),
        ("XYZ LTD MLD 18MR27", None, None, "mld"),
        ("XYZ LTD NCD 18MR27", "CRISIL PP-MLD  A+/Stable", None, "mld"),
        ("XYZ LTD MARKET LINKED DEB", None, None, "mld"),
        ("WELSPUN OCD 31DC29 FVRS100", None, None, "convertible"),
        ("XYZ LTD OPTIONALLY CONVERTIBLE DEBENTURE", None, None, "convertible"),
        ("XYZ LTD COMPULSORILY CONVERTIBLE DEB", None, None, "convertible"),
        ("XYZ LTD PARTLY PAID NCD", None, None, "partly_paid"),
        ("RELIANCE 2028 PPD SERIES G 9.05 NCD 17OT28", None, None, None),  # PPD = private placement
        ("REPCO HOME FINANCE 9 NCD 18MR27", None, None, None),
    ],
)
def test_scope_reason(desc, rating, ctype, reason):
    assert scope_reason(desc, rating, ctype) == reason


def _trade(**kw):
    base = dict(
        seller_deal_type="Direct",
        isin="INE115A07RE1",
        description="LIC HF 7.73 NCD 18MR27",
        price=99.8,
        yield_pct=8.0,
        settlement_status="Settled",
    )
    base.update(kw)
    return base


def test_drop_counts():
    rows = [
        _trade(),
        _trade(isin="INEOLD000001"),  # restructured -> kept, remapped
        _trade(settlement_status="Not Settled"),
        _trade(settlement_status="Pending"),
        _trade(seller_deal_type="Inter Scheme Transfer"),
        _trade(seller_deal_type="BuyBack"),
        _trade(price=0.0),
        _trade(yield_pct=0.0),
        _trade(yield_pct=55.0),
        _trade(description="XYZ MLD 18MR27"),
    ]
    sec = pd.DataFrame({"isin": ["INE115A07RE1"], "rating_raw": [None], "coupon_type": ["Simple"]})
    out, counts = clean_trades(pd.DataFrame(rows), sec, {"INEOLD000001": "INE115A07RE1"})
    assert len(out) == 2 and set(out["isin"]) == {"INE115A07RE1"}
    assert counts == {
        "input": 10,
        "remapped_isin": 1,
        "not_settled": 2,
        "deal_type": 2,
        "price_nonpositive": 1,
        "yield_out_of_range": 2,
        "scope_mld": 1,
        "output": 2,
    }


def test_parse_maturity_from_description():
    assert parse_maturity_from_description("LIC HOUSING FINANCE LTD SR TR 7.73 NCD 18MR27 FV") == date(2027, 3, 18)
    assert parse_maturity_from_description("ABC 9 NCD 20JN28 FVRS1LAC") == date(2028, 1, 20)
    assert parse_maturity_from_description("IFCI 9.9 BD 05NV22 FVRS25000 LOA UPTO 04DC12") == date(2022, 11, 5)
    assert parse_maturity_from_description("SBI 7.74 BD PERPETUAL FVRS10LAC") is None
    assert parse_maturity_from_description("BAD 31FB27") is None
