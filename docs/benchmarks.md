# Benchmarks

Measured by `bondval bench` (as of 2026-12-04). Kernels run over the real universe's cash flows tiled to 1,000,000 bonds.

| benchmark | result |
|---|---|
| yield -> price (Numba, parallel) | 21,971,165 bonds/s |
| price -> yield (Numba Newton + bisection) | 5,563,697 solves/s (max round-trip error 7.7e-11) |
| whole-universe batch valuation | 3,546 bonds in 2.92 s (1,214 bonds/s; 3,546 priced) |
| single `Engine.value` latency p50 / p95 / p99 | 119.5 / 128.3 / 135.6 ms (n=1000) |
| API `GET /value` latency p50 / p95 / p99 (in-process TestClient) | 134.6 / 144.7 / 152.2 ms (n=500) |
| engine load (store + peer index + models) | 4.63 s |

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
- prints: 173495
