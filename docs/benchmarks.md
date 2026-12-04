# Benchmarks

Measured by `bondval bench` (as of 2026-12-04). Kernels run over the real universe's cash flows tiled to 1,000,000 bonds.

| benchmark | result |
|---|---|
| yield -> price (Numba, parallel) | 20,228,501 bonds/s |
| price -> yield (Numba Newton + bisection) | 5,830,027 solves/s (max round-trip error 7.7e-11) |
| whole-universe batch valuation | 3,039 bonds in 2.39 s (1,272 bonds/s; 3,039 priced) |
| single `Engine.value` latency p50 / p95 / p99 | 105.6 / 116.1 / 124.1 ms (n=1000) |
| engine load (store + peer index + models) | 3.68 s |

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
