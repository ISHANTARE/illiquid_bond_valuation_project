"""CLI behaviour on data other than the shipped window: clean errors, data-driven defaults, no tracebacks."""

import json

import pytest

from bondval.cli import main


@pytest.fixture(scope="module")
def store_dir(tiny_store, tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_store")
    tiny_store.save(d)
    return d


def test_backtest_on_an_empty_window_exits_cleanly(store_dir, tmp_path, capsys):
    rc = main(["backtest", "--data", str(store_dir), "--fast", "--test-start", "2030-01-01", "--out", str(tmp_path)])
    assert rc == 2
    assert "no test prints" in capsys.readouterr().err


def test_backtest_test_months_and_demo_pick_bonds_from_the_data(store_dir, tmp_path, capsys):
    rc = main(["backtest", "--data", str(store_dir), "--fast", "--test-months", "2", "--out", str(tmp_path), "--demo", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    vals = json.loads(out[out.index("\n[") + 1:])  # the valuations list printed after the headline
    assert vals and all("isin" in v for v in vals)


@pytest.mark.parametrize("bad", ["2026-13-01", "9999-12-31", "yesterday"])
def test_bad_dates_are_usage_errors_not_tracebacks(store_dir, bad, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["value", "INE001A07011", "--as-of", bad, "--ticket", "5", "--data", str(store_dir), "--artifacts", str(store_dir)])
    assert exc.value.code == 2
    assert "date" in capsys.readouterr().err
