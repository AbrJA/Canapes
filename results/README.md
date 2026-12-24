# Resultados del benchmark

Generados por `make bench` sobre `data/processed/ml-100k/ratings.arrow`
(split temporal 80/20 por usuario, compartido por las tres implementaciones).

## Archivos

- `runs/julia_implicit.csv`, `runs/julia_explicit.csv` — Canapes.jl
  (`julia/benchmark.jl`; paquete local vía `[sources]` en `julia/Project.toml`).
- `runs/python_implicit.csv`, `runs/python_explicit.csv` — `implicit 0.7.3` y
  `scikit-surprise 1.1.5` (`python/benchmark.py`).
- `runs/r_implicit.csv` — `rsparse 0.5.3` (`r/benchmark.R`).
- `implicit.csv` — resumen agregado de ranking implícito (MAP/NDCG/P/R@10):
  medianas de tiempo y media ± desviación estándar de métricas.
- `explicit.csv` — resumen agregado de predicción de ratings (RMSE/MAE).

Los archivos por librería en `runs/` contienen una fila por ejecución
(`run`, `seed`, `threads`, `blas_threads`) y son la entrada de
`scripts/combine_results.py`.

## Protocolo por defecto

- `THREADS=8` hilos de modelo (`Threads.nthreads()` en Julia, `num_threads` en
  `implicit`, OpenMP/`rsparse_omp_threads` en R) y `BLAS_THREADS=1` hilo BLAS.
- `BENCH_RUNS=3` ejecuciones con semillas `42, 43, 44`.
- `Float32` en todos los modelos; `K=10`; warm-up de JIT en Julia.
- Configuraciones razonables sin tuning exhaustivo; los tiempos dependen de la
  máquina. `PairwiseRanking` (SGD Hogwild sin bloqueo) puede variar entre
  corridas; por eso se reportan media ± desviación estándar.
- `ElementwiseALS` usa la formulación de He et al. (2016) (`w_obs=1`,
  `c_i = c0·freq_i^α/Σfreq^α`) con `c0=512`, rank 32, 20 iteraciones.
- `ItemKNN` se ejecuta con `normalize=false` (el default corregido).
- `PearsonKNN` usa Pearson sobre ítems co-valorados y top-k por ítem (como
  `KNNWithMeans` de Surprise); en `results/runs` se reporta el RMSE/MAE
  hold-out de cada corrida.

Puedes sobrescribir los parámetros: `make bench THREADS=4 BENCH_RUNS=5`.
