from pathlib import Path

import pandas as pd

from bondval.data.nse import NSE_COLUMNS, load_cbrics_dir, read_cbrics_file

FIX = Path(__file__).parent.parent / "fixtures"
MINI = FIX / "cbrics_mini.csv"


def test_comma_in_description_rejoined():
    df, rejected = read_cbrics_file(MINI)
    row = df[df["isin"] == "INE540P07244"].iloc[0]
    assert row["description"].endswith("FVRS 250,000.00")
    assert row["price"] == 100.6095
    assert row["yield_pct"] == 9.8


def test_malformed_row_counted_not_swallowed():
    df, rejected = read_cbrics_file(MINI)
    assert rejected == 1
    assert "INE000000000" not in set(df["isin"])


def test_duplicate_within_file_preserved(tmp_path):
    (tmp_path / "a.csv").write_bytes(MINI.read_bytes())
    out = load_cbrics_dir(tmp_path)
    assert (out["isin"] == "INE039A09PM6").sum() == 2


def test_overlap_across_files_deduped(tmp_path):
    (tmp_path / "a.csv").write_bytes(MINI.read_bytes())
    (tmp_path / "b.csv").write_bytes((FIX / "cbrics_mini_overlap.csv").read_bytes())
    out = load_cbrics_dir(tmp_path)
    assert (out["isin"] == "INE134E08LB1").sum() == 1
    assert (out["isin"] == "INE115A07RE1").sum() == 1
    assert (out["isin"] == "INE039A09PM6").sum() == 2  # max multiplicity within one file
    assert len(out) == 5


def test_bom_and_blank_lines():
    df, _ = read_cbrics_file(MINI)
    assert list(df.columns[: len(NSE_COLUMNS)]) == list(NSE_COLUMNS.values())
    assert len(df) == 5
    assert df["isin"].notna().all()
    assert df.iloc[0]["seller_deal_type"] == "Brokered"


def test_types():
    df, _ = read_cbrics_file(MINI)
    assert pd.api.types.is_datetime64_any_dtype(df["trade_ts"])
    assert pd.api.types.is_float_dtype(df["yield_pct"])
    assert pd.api.types.is_float_dtype(df["price"])
    assert pd.api.types.is_float_dtype(df["value_lakh"])
    lic = df[df["isin"] == "INE115A07RE1"].iloc[0]
    assert lic["trade_ts"] == pd.Timestamp("2026-12-02 14:05:12")
    assert str(lic["settle_date"])[:10] == "2026-12-03"
    assert lic["yield_decimals"] == 2
    pfc = df[df["isin"] == "INE134E08LB1"].iloc[0]
    assert pfc["yield_decimals"] == 0
    upp = df[df["isin"] == "INE540P07244"].iloc[0]
    assert str(upp["put_call_date"])[:10] == "2025-10-20"
    assert pd.isna(pfc["put_call_date"])
