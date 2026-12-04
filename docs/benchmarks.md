# Benchmarks

Measured by `bondval bench` (as of 2026-12-04). Kernels run over the real universe's cash flows tiled to 1,000,000 bonds.

| benchmark | result |
|---|---|
| yield -> price (Numba, parallel) | 35,901,357 bonds/s |
| price -> yield (Numba Newton + bisection) | 9,905,256 solves/s (max round-trip error 7.7e-11) |
| whole-universe batch valuation | 3,039 bonds in 1.50 s (2,027 bonds/s; 3,039 priced) |
| single `Engine.value` latency p50 / p95 / p99 | 87.5 / 130.9 / 139.0 ms (n=1000) |
| API `GET /value` latency p50 / p95 / p99 (in-process TestClient) | 112.4 / 144.1 / 153.1 ms (n=500) |
| engine load (store + peer index + models) | 2.24 s |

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
- data: data\sample
- prints: 140926
