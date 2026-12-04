# Benchmarks

Measured by `bondval bench` (as of 2026-12-04). Kernels run over the real universe's cash flows tiled to 1,000,000 bonds.

| benchmark | result |
|---|---|
| yield -> price (Numba, parallel) | 29,733,764 bonds/s |
| price -> yield (Numba Newton + bisection) | 6,220,890 solves/s (max round-trip error 7.7e-11) |
| whole-universe batch valuation | 3,039 bonds in 2.40 s (1,266 bonds/s; 3,039 priced) |
| single `Engine.value` latency p50 / p95 / p99 | 104.9 / 115.9 / 121.9 ms (n=1000) |
| API `GET /value` latency p50 / p95 / p99 (in-process TestClient) | 120.9 / 131.8 / 141.2 ms (n=500) |
| engine load (store + peer index + models) | 3.31 s |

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
- prints: 141443
