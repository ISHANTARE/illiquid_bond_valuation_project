from datetime import date

from bondval.bench import run_bench, write_benchmarks_md
from bondval.engine import Engine, train_models
from bondval.model.peer import PeerIndex, peer_inputs


def test_bench_smoke(tiny_store, tmp_path):
    peer = PeerIndex.build(peer_inputs(tiny_store))
    gbm, cqr = train_models(tiny_store, peer, date(2025, 5, 1), date(2025, 5, 1), date(2025, 6, 1), fast=True)
    tiny_store.save(tmp_path / "data")
    Engine(tiny_store, peer, gbm, cqr).save(tmp_path / "art")
    r = run_bench(tmp_path / "data", tmp_path / "art", n_kernel=10_000, n_single=20, n_api=10)
    for k in ("kernel_price_per_s", "kernel_yield_per_s", "batch_bonds", "batch_seconds", "single_ms_p50", "single_ms_p95", "single_ms_p99"):
        assert r[k] > 0, k
    md = write_benchmarks_md(r, tmp_path / "bench.md").read_text(encoding="utf-8")
    assert "| price -> yield" in md and "Environment" in md
