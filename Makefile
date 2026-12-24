.PHONY: data julia python r results bench clean-results

THREADS ?= 8
BLAS_THREADS ?= 1
BENCH_RUNS ?= 3
BENCH_SEED ?= 42
BENCH_ENV = BENCH_THREADS=$(THREADS) BENCH_BLAS_THREADS=$(BLAS_THREADS) BENCH_RUNS=$(BENCH_RUNS) BENCH_SEED=$(BENCH_SEED) OMP_NUM_THREADS=$(THREADS) OPENBLAS_NUM_THREADS=$(BLAS_THREADS)

data:
	uv run --project python python/prepare_data.py

julia:
	$(BENCH_ENV) julia --project=julia --threads=$(THREADS) julia/benchmark.jl

python:
	$(BENCH_ENV) uv run --project python python/benchmark.py

r:
	cd r && $(BENCH_ENV) uvr run --no-companion benchmark.R

results:
	uv run --project python python scripts/combine_results.py

bench: julia python r results

clean-results:
	rm -rf results/runs results/implicit.csv results/explicit.csv
