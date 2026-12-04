"""The committed sample snapshot used by `make run` / `docker run`."""

from pathlib import Path

import pandas as pd
import pytest

from bondval.data.store import MarketStore

SAMPLE = Path("data/sample")


def test_sample_exists_and_is_small():
    assert (SAMPLE / "prints.parquet").exists(), "run tools/build_sample.py"
    size = sum(f.stat().st_size for f in SAMPLE.rglob("*") if f.is_file())
    assert size < 50 * 1024 * 1024


def test_sample_loads_and_spans_a_year():
    s = MarketStore.load(SAMPLE)
    span = pd.Timestamp(s.last_date) - pd.Timestamp(s.first_date)
    assert span.days >= 365
    assert s.prints["isin"].nunique() > 1000
    assert s.curves.dates[0] <= s.first_date
    assert "sample" in s.dq


def test_build_sample_restricts_prints(tmp_path, tiny_store):
    import subprocess
    import sys

    tiny_store.save(tmp_path / "proc")
    out = tmp_path / "sample"
    r = subprocess.run([sys.executable, "tools/build_sample.py", "--processed", str(tmp_path / "proc"), "--out", str(out), "--from", "2025-03-01"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s = MarketStore.load(out)
    assert str(s.first_date) >= "2025-03-01"
    assert min(s.curves.dates) <= s.first_date
    assert set(s.bonds.index) == set(tiny_store.bonds.index)
    pytest.importorskip("pyarrow")
