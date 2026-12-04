import json
import shutil
from pathlib import Path

import pytest

from bondval.cli import main
from bondval.data.store import MarketStore

FIX = Path(__file__).parent.parent / "fixtures"
RAW = Path("data/raw")
FBIL_FILES = ["fbil_gsec_2021-01-14.xls", "fbil_gsec_2022-12-02.xls", "fbil_gsec_2026-11-27.xlsx"]
CRD_HEADER = '"ISIN","NAME OF CREDIT RATING AGENCY","CREDIT RATING","OUTLOOK","RATING ACTION","DATE OF CREDIT RATING"\n'

needs_raw = pytest.mark.skipif(
    not all((RAW / "fbil" / f).exists() for f in FBIL_FILES) or not (RAW / "nsdl" / "List_of_securitites.xlsx").exists(),
    reason="raw FBIL/NSDL data absent",
)


@needs_raw
def test_build_cli_end_to_end(tmp_path):
    nse, fbil, out = tmp_path / "nse", tmp_path / "fbil", tmp_path / "out"
    nse.mkdir(), fbil.mkdir()
    shutil.copy(FIX / "cbrics_mini.csv", nse / "a.csv")
    for f in FBIL_FILES:
        shutil.copy(RAW / "fbil" / f, fbil / f)
    (tmp_path / "CF-CRD-x.csv").write_text(CRD_HEADER + '"INE115A07RE1","CRISIL Ratings Limited","CRISIL AAA/Stable","Stable","Reaffirm","01-06-2026"\n', encoding="utf-8")
    rc = main(["build", "--nse", str(nse), "--fbil", str(fbil), "--nsdl", str(RAW / "nsdl"), "--crd", str(tmp_path / "CF-CRD-*.csv"), "--out", str(out), "--workers", "1"])
    assert rc == 0
    store = MarketStore.load(out)
    assert "INE115A07RE1" in set(store.prints["isin"])  # the LIC HF trade reconciles and prints
    dq = json.loads((out / "dq_report.json").read_text())
    for k in ("nse", "clean", "conventions", "prints", "ratings"):
        assert k in dq
    assert dq["nse"]["rejected_rows"] == 1
    assert dq["ratings"]["events"] == 1
    assert 0.0 <= dq["conventions"]["trade_weighted"]["ok"] <= 1.0


def test_bonds_columns_have_no_merge_suffixes():
    import pandas as pd

    from bondval.data.build import _bonds

    sec = pd.DataFrame({"isin": ["INE001A07011"], "issuer_key": ["001A"], "frequency": pd.array([12], dtype="Int64"), "coupon_pct": [9.0], "grade": ["AA"]})
    conv = pd.DataFrame({"isin": ["INE001A07011"], "status": ["ok"], "frequency": [1], "coupon": [0.09]})
    b = _bonds(sec, conv)
    assert not [c for c in b.columns if c.endswith(("_x", "_y"))]
    assert b.loc["INE001A07011", "frequency"] == 1 and b.loc["INE001A07011", "nsdl_frequency"] == 12
