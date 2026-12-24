# Canapes.jl — ejemplo MovieLens 100k

Ejemplo reproducible y autocontenido para mostrar Canapes.jl y compararlo con
`implicit`, `scikit-surprise` y `rsparse` sobre el mismo split temporal.

## Estructura

```text
data/
  raw/ml-100k/            # MovieLens 100k original (GroupLens)
  processed/ml-100k/      # ratings.arrow, movies.arrow, manifest.json
python/                   # uv: prepare_data.py + benchmark.py (implicit/surprise)
r/                        # uvr: benchmark.R (rsparse)
julia/                    # Project/Manifest + benchmark.jl (Canapes)
notebooks/                # Project/Manifest + movielens.jl (Pluto)
scripts/combine_results.py
results/                  # resumen + runs/ crudos
```

`julia/Project.toml` y `notebooks/Project.toml` apuntan a `Canapes.jl` como
paquete local mediante `[sources]` con ruta relativa
`../../../Packages/Canapes.jl` (workspace esperado:
`Julia/Examples/Canapes` y `Julia/Packages/Canapes.jl`). Si clonas este repo
por separado, ajusta esa ruta o usa la versión registrada de Canapes.

## Flujo

Desde la raíz del repo:

```bash
make data    # valida/consolida MovieLens 100k -> data/processed/ml-100k/*.arrow
make bench   # Julia + Python + R (8 hilos, 3 corridas) -> results/
```

Requisitos: Julia ≥ 1.10, `uv` y `uvr`. La primera vez, `uv`/`uvr`/`Pkg`
instalan sus dependencias fijadas por `uv.lock`, `uvr.lock` y los `Manifest.toml`.

Por defecto `THREADS=8`, `BLAS_THREADS=1`, `BENCH_RUNS=3`, `BENCH_SEED=42`
(se pueden sobrescribir: `make bench THREADS=4 BENCH_RUNS=5`). El protocolo es:
mismo split Arrow, `Float32`, `K=10`, warm-up de JIT en Julia y
configuraciones razonables sin tuning exhaustivo. El resumen reporta medianas
de tiempos y media ± desviación estándar de métricas; los runs crudos quedan
en `results/runs/`.

Por partes:

```bash
uv run --project python python/prepare_data.py
julia --project=julia --threads=8 julia/benchmark.jl
uv run --project python python/benchmark.py
(cd r && uvr run --no-companion benchmark.R)
uv run --project python python scripts/combine_results.py
```

`python/benchmark.py` ejecuta en `implicit`: ALS, BPR, LMF, Cosine y BM25; en
`scikit-surprise`: BaselineOnly, SlopeOne, KNNWithMeans y SVD.
`r/benchmark.R` ejecuta WRMF (Cholesky y CG) de `rsparse`.
`julia/benchmark.jl` ejecuta WeightedMF (CG/Cholesky), CachedALS,
ElementwiseALS, PairwiseRanking, ShallowAutoencoder, ItemKNN (cosine/BM25),
BaselineOnly, BiasedMF, SlopeOne y PearsonKNN.

## Cuaderno Pluto

```julia
using Pluto
Pluto.run()
```

Abre `notebooks/movielens.jl`. El cuaderno activa `notebooks/Project.toml`
(vía `Pkg.activate(@__DIR__)`) y carga `ratings.arrow` y `movies.arrow` con
`Arrow.Table` + Tables.jl. Muestra la API de Canapes (modelos implícitos y
explícitos, métricas, recomendaciones con títulos, `similar_items`, callbacks,
`grid_search`, serialización) y lee las tablas comparativas de `results/`.

`example.jl` sigue siendo el ejemplo mínimo original de la API.
