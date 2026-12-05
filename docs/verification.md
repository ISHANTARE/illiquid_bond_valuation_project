# Independent verification on real data

Produced by `uv run python tools/verify.py` (needs the raw files under `data/raw/` and `data/processed`). Each check recomputes
a result through a different code path (raw text, SciPy, plain pandas) and compares it with bondval's output.

| check | result | detail |
|---|---|---|
| ingest: raw row count (plain line count) | PASS | line count 5,342,737 vs reader 5,342,737; rejected 0 |
| ingest: dedupe = max multiplicity of identical raw lines within a file | PASS | string-level re-derivation 4,511,643 vs reader 4,511,643 |
| pricing: NSE price reproduced from NSE yield, trades used for inference (latest 20 per bond) | PASS | 285 trades; within yield-rounding tolerance 97.5%; median abs. error ₹0.0000 |
| pricing: same check on OLDER trades not used for inference (out of sample) | MEASURED | 11,710 trades; within tolerance 78.5%; median abs. error ₹0.0030; by coupon frequency: freq 0: 8% (n=761), freq 1: 73% (n=1,486), freq 2: 38% (n=58), freq 4: 73% (n=1,024), freq 12: 87% (n=8,381). Where conventions don't fit, prints keep NSE's own yield (yield_source=nse). |
| solver: Newton (scalar) and Numba batch vs SciPy brentq | PASS | 3,000 random bonds (all frequencies, day counts, bases); max abs. Δy scalar 7.6e-14, Numba 7.6e-14 |
| FBIL: annualised column = (1 + semi/2)^2 - 1 (right column, internally consistent) | PASS | 120 random daily files; max deviation 1.01 bp (both columns are published rounded to 0.01%, i.e. ±0.5 bp each) |
| FBIL: no gap between published curves longer than the 7-day lookup window | PASS | 1,454 curve dates 2020-12-01 → 2026-12-04; longest gap 5 days |
| prints: value-weighted price, implied yield and spread recomputed from clean trades (SciPy) | PASS | 300 random prints; max abs. Δprice 4.3e-14, abs. Δyield 2.4e-14, abs. Δspread 2.4e-10 bp; no SciPy bracket: [] |
| ratings: point-in-time bond grade recomputed from the raw CF-CRD CSVs | PASS | 400 random (bond, date) pairs with dated events; mismatches 0 |
| look-ahead: valuations as of d unchanged when all real data dated >= d is poisoned | PASS | 150 bonds on the real sample store as of 2026-10-15: 150 identical; poison visible after d: True |

Run time 400 s, 2026-12-04.
