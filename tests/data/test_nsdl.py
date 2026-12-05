from pathlib import Path

import pytest

from bondval.data.nsdl import load_nsdl_securities, load_restructuring, parse_coupon, parse_frequency


@pytest.mark.parametrize(
    "raw,f",
    [
        ("Once a year", 1),
        ("Twice a year", 2),
        ("QUARTERLY", 4),
        ("Four times a year", 4),
        ("Twelve times a year", 12),
        ("On Maturity", 0),
        ("Irregular Occurence", None),
        ("At Any Time", None),
        (None, None),
    ],
)
def test_frequency_mapping(raw, f):
    assert parse_frequency(raw) == f


@pytest.mark.parametrize(
    "raw,c",
    [("9.05%", 9.05), ("7.79", 7.79), ("12", 12.0), ("0% (XIRR 8.07%)", 0.0), ("10 YR G-SEC YIELD LINKED", None), ("N.A.", None), (None, None)],
)
def test_parse_coupon(raw, c):
    assert parse_coupon(raw) == c


NSDL = Path("data/raw/nsdl")


@pytest.mark.skipif(not (NSDL / "List_of_securitites.xlsx").exists(), reason="raw NSDL data absent")
def test_load_real_securities():
    df = load_nsdl_securities(NSDL)
    assert df["isin"].is_unique
    assert len(df) > 30000
    r = df.set_index("isin").loc["INE002A07809"]
    assert r["frequency"] == 1 and r["coupon_pct"] == 7.79 and r["grade"] == "AAA" and r["issuer_key"] == "002A"
    assert str(r["maturity_date"])[:10] == "2033-11-10" and r["face_value"] == 100000.0
    rs = load_restructuring(NSDL)
    assert rs["INE002A07791"] == "INE002A07809"


@pytest.mark.parametrize("raw,psu", [("Public Sector Undertaking (PSU)", True), ("Non PSU", False), ("Issuer under ILDM Regulations", False),
                                     (None, False), (float("nan"), False)])
def test_psu_flag(raw, psu):
    # "Non PSU" contains "PSU": a substring test flagged Bajaj Finance and Muthoot as public-sector issuers
    from bondval.data.nsdl import parse_psu

    assert parse_psu(raw) is psu
