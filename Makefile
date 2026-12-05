# bondval: one-command targets. `make run` = end-to-end on the committed full store (< 3 min).
# DATA=data/sample runs the same steps on the smaller committed sample.
RUN ?= uv run
DATA ?= data/processed
DEMO_ISINS ?= INE115A07RE1 INE342T07635 INE002A07809
AS_OF ?= 2026-12-04

.PHONY: run full build test bench serve docker sample verify

run:  ## fast walk-forward backtest on $(DATA), report + artifacts, then value three demo bonds
	$(RUN) bondval backtest --data $(DATA) --fast --test-start 2026-09-01 --out reports/fast --value $(DEMO_ISINS) --as-of $(AS_OF) --ticket 5

build:  ## rebuild the processed store from raw files (raw data is not in git; see data/SOURCES.md)
	$(RUN) bondval build --nse data/raw/nse --fbil data/raw/fbil --nsdl data/raw/nsdl --crd "data/raw/crd/CF-CRD-*.csv" --out data/processed

full:  ## full walk-forward backtest on the full processed store (about 10 min on 16 threads)
	$(RUN) bondval backtest --data data/processed --full --out reports/full

sample:  ## cut data/sample from data/processed
	$(RUN) python tools/build_sample.py --processed data/processed --out data/sample --from 2025-07-01

verify:  ## independent re-derivation of data and calculations (needs data/raw and data/processed)
	$(RUN) python tools/verify.py

test:
	$(RUN) pytest -q

bench:
	$(RUN) bondval bench --data $(DATA) --artifacts reports/fast/artifacts

serve:
	$(RUN) bondval serve --data $(DATA) --artifacts reports/fast/artifacts

docker:
	docker build -t bondval . && docker run --rm bondval
