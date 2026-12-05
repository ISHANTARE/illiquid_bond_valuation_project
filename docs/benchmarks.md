# Benchmarks

Measured by `bondval bench` (as of 2026-12-04). Kernels run over the real universe's cash flows tiled to 1,000,000 bonds.

| benchmark | result |
|---|---|
| yield -> price (Numba, parallel) | 16,259,528 bonds/s |
| price -> yield (Numba Newton + bisection) | 4,974,174 solves/s (max round-trip error 1.2e-12) |
| whole-universe batch valuation | 3,456 bonds in 3.91 s (884 bonds/s; 3,289 priced) |
| single `Engine.value` latency p50 / p95 / p99 | 59.3 / 66.5 / 72.0 ms (n=1000) |
| API `GET /value` latency p50 / p95 / p99 (in-process TestClient) | 75.1 / 83.2 / 92.3 ms (n=500) |
| engine load (store + peer index + models) | 3.77 s |

## Environment

- python: 3.12.13
- platform: Windows-11-10.0.26300-SP0
- cpu: Intel64 Family 6 Model 186 Stepping 2, GenuineIntel
- logical_cpus: 16
- numba_threads: 16
- numpy: 2.5.5
- numba: 0.68.1
- lightgbm: 4.7.0
- pandas: 3.1.2
- data: data\processed
- prints: 335539
