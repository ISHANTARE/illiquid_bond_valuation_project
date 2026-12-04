"""Performance benchmarks: Numba price/yield kernels, whole-universe batch valuation, single-valuation
and API latency. Numbers are measured on the machine that runs them (environment recorded)."""

from __future__ import annotations

import os
import platform
import sys
import time
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np

from bondval.core.daycount import next_weekday
from bondval.core.kernels import dirty_price_batch, pack_cashflows, yield_batch
from bondval.core.schedule import cashflows
from bondval.data.conventions import USABLE
from bondval.engine import Engine, Valuation


def _pct(xs: list[float]) -> tuple[float, float, float]:
    a = np.asarray(xs) * 1000.0
    return float(np.percentile(a, 50)), float(np.percentile(a, 95)), float(np.percentile(a, 99))


def _universe(engine: Engine, as_of: date) -> list[str]:
    """Bonds with usable terms, not matured, that traded in the last year before ``as_of``."""
    p = engine.store.prints
    recent = set(p.loc[p["date"] >= as_of - timedelta(days=365), "isin"])
    b = engine.store.bonds
    ok = b[b["conv_status"].isin(USABLE) & (b["maturity"] > np.datetime64(next_weekday(as_of)))]
    return sorted(set(ok.index) & recent)


def run_bench(data_dir: Path, artifacts_dir: Path, n_kernel: int = 1_000_000, n_single: int = 1000, n_api: int = 500) -> dict:
    t0 = time.perf_counter()
    engine = Engine.load(Path(artifacts_dir), Path(data_dir))
    load_s = time.perf_counter() - t0
    as_of = engine.store.last_date + timedelta(days=1)
    universe = _universe(engine, as_of)
    res: dict = {"as_of": str(as_of), "engine_load_seconds": load_s}

    # kernels on the real universe's cash flows, tiled to n_kernel bonds
    settle = next_weekday(as_of)
    terms = [engine.terms(i) for i in universe]
    rows = [[((d - settle).days / 365.0, a) for d, a in cashflows(t, settle)] for t in terms if t is not None]
    rows = [r for r in rows if r]
    reps = int(np.ceil(n_kernel / max(len(rows), 1)))
    T, CF, simple = pack_cashflows((rows * reps)[:n_kernel])
    y = np.random.default_rng(0).uniform(0.05, 0.15, len(T))
    dirty_price_batch(T[:64], CF[:64], simple[:64], y[:64])
    yield_batch(T[:64], CF[:64], simple[:64], dirty_price_batch(T[:64], CF[:64], simple[:64], y[:64]))
    t = time.perf_counter()
    px = dirty_price_batch(T, CF, simple, y)
    res["kernel_price_per_s"] = len(T) / (time.perf_counter() - t)
    t = time.perf_counter()
    yb = yield_batch(T, CF, simple, px)
    res["kernel_yield_per_s"] = len(T) / (time.perf_counter() - t)
    res["kernel_roundtrip_max_err"] = float(np.nanmax(np.abs(yb - y)))
    res["kernel_n"] = int(len(T))

    # whole-universe batch valuation
    engine.value_batch(universe[:50], as_of, 5.0)
    t = time.perf_counter()
    vb = engine.value_batch(universe, as_of, 5.0)
    res["batch_seconds"] = time.perf_counter() - t
    res["batch_bonds"] = len(universe)
    res["batch_ok"] = int((vb["status"] == "ok").sum())
    res["batch_bonds_per_s"] = len(universe) / res["batch_seconds"]

    # single valuations
    rng = np.random.default_rng(1)
    picks = rng.choice(universe, n_single)
    tickets = rng.choice([1.0, 5.0, 25.0, 250.0], n_single)
    engine.value(str(picks[0]), as_of, 5.0)
    lat, n_ok = [], 0
    for i, tk in zip(picks, tickets):
        t = time.perf_counter()
        v = engine.value(str(i), as_of, float(tk))
        lat.append(time.perf_counter() - t)
        n_ok += isinstance(v, Valuation)
    res["single_ms_p50"], res["single_ms_p95"], res["single_ms_p99"] = _pct(lat)
    res["single_ok"] = n_ok
    res["single_n"] = n_single

    # API latency (FastAPI TestClient, in-process), when the API module is available
    if n_api:
        try:
            from fastapi.testclient import TestClient

            from bondval.api.app import create_app
        except ImportError:
            res["api"] = "skipped (bondval.api not available)"
        else:
            client = TestClient(create_app(engine))
            client.get("/value", params={"isin": universe[0], "as_of": str(as_of), "ticket": 5})
            lat = []
            for i in rng.choice(universe, n_api):
                t = time.perf_counter()
                client.get("/value", params={"isin": str(i), "as_of": str(as_of), "ticket": 5})
                lat.append(time.perf_counter() - t)
            res["api_ms_p50"], res["api_ms_p95"], res["api_ms_p99"] = _pct(lat)
            res["api_n"] = n_api

    res["env"] = {
        "python": sys.version.split()[0], "platform": platform.platform(), "cpu": platform.processor() or "cpu",
        "logical_cpus": os.cpu_count(), "numba_threads": int(os.environ.get("NUMBA_NUM_THREADS", os.cpu_count() or 1)),
        **{p: version(p) for p in ("numpy", "numba", "lightgbm", "pandas")},
        "data": str(data_dir), "prints": len(engine.store.prints),
    }
    return res


def write_benchmarks_md(r: dict, path: Path) -> Path:
    def f(x, nd=1):
        return f"{x:,.{nd}f}" if isinstance(x, (int, float)) else str(x)

    lines = [
        "# Benchmarks", "",
        f"Measured by `bondval bench` (as of {r['as_of']}). Kernels run over the real universe's cash flows tiled to {r['kernel_n']:,} bonds.", "",
        "| benchmark | result |", "|---|---|",
        f"| yield -> price (Numba, parallel) | {f(r['kernel_price_per_s'], 0)} bonds/s |",
        f"| price -> yield (Numba Newton + bisection) | {f(r['kernel_yield_per_s'], 0)} solves/s (max round-trip error {r['kernel_roundtrip_max_err']:.1e}) |",
        f"| whole-universe batch valuation | {r['batch_bonds']:,} bonds in {f(r['batch_seconds'], 2)} s ({f(r['batch_bonds_per_s'], 0)} bonds/s; {r['batch_ok']:,} priced) |",
        f"| single `Engine.value` latency p50 / p95 / p99 | {f(r['single_ms_p50'])} / {f(r['single_ms_p95'])} / {f(r['single_ms_p99'])} ms (n={r['single_n']}) |",
    ]
    if "api_ms_p50" in r:
        lines.append(f"| API `GET /value` latency p50 / p95 / p99 (in-process TestClient) | {f(r['api_ms_p50'])} / {f(r['api_ms_p95'])} / {f(r['api_ms_p99'])} ms (n={r['api_n']}) |")
    elif "api" in r:
        lines.append(f"| API latency | {r['api']} |")
    lines += [f"| engine load (store + peer index + models) | {f(r['engine_load_seconds'], 2)} s |", "", "## Environment", ""]
    lines += [f"- {k}: {v}" for k, v in r["env"].items()]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p
