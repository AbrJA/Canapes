### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ abf4d598-521b-4fa4-8a99-866d62266c2d
begin
import Pkg
Pkg.activate(@__DIR__; io=devnull)
using Arrow
using Canapes
using Markdown
using Printf
using Random
using SparseArrays
using Statistics
using Tables
end

# ╔═╡ 48417a48-2029-467a-9303-93fe22233d52
md"""
# Canapes.jl en acción — MovieLens 100k

Este cuaderno muestra cómo usar **Canapes.jl** sobre **MovieLens 100k**
preparado como tablas **Arrow** en `data/processed/ml-100k/`. El entorno se
activa desde `notebooks/Project.toml` (`Canapes` en desarrollo vía `[sources]`;
ajusta la ruta si clonas el repo fuera de este workspace). La carga de datos
es de pocas líneas; el foco está en la API de modelos: `fit!`, `recommend`,
`predict`, `score`, `similar_items`, métricas, callbacks, búsqueda de
hiperparámetros, serialización y una comparación reproducible con `implicit`,
`scikit-surprise` y `rsparse` generada por `make bench`.

Edita cualquier celda (por ejemplo `K`, los modelos o el usuario de demo) y
Pluto recalculará las celdas dependientes.
"""

# ╔═╡ 2beea7e9-9060-4448-935b-3d6d7548c468
md"""
## 1. Datos en Arrow

`python/prepare_data.py` valida y consolida los archivos originales
de MovieLens 100k en dos tablas Arrow:

- `ratings.arrow`: `user`, `item`, `rating`, `timestamp`, `split`.
- `movies.arrow`: `item`, `title`, `genres`, `release_date`.

El split temporal 80/20 por usuario ya está en la columna `split`, así que
Julia, Python y R leen exactamente el mismo entrenamiento y test.
"""

# ╔═╡ 217861d9-b0ee-4238-a4bc-a85240d3da2e
begin
function md_table_str(headers, rows)
    io = IOBuffer()
    println(io, "| ", join(headers, " | "), " |")
    println(io, "|", repeat("---|", length(headers)))
    for row in rows
        println(io, "| ", join(row, " | "), " |")
    end
    String(take!(io))
end

md_table(headers, rows) = Markdown.parse(md_table_str(headers, rows))

f2(x) = @sprintf("%.2f", x)
f4(x) = @sprintf("%.4f", x)
fg(x) = @sprintf("%.4g", x)

function sparkline(vals)
    chars = collect("▁▂▃▄▅▆▇█")
    isempty(vals) && return ""
    lo, hi = extrema(vals)
    hi == lo && return repeat(chars[1], length(vals))
    idx = clamp.(round.(Int, 1 .+ (length(chars) - 1) .* (vals .- lo) ./ (hi - lo)),
                 1, length(chars))
    join(chars[idx])
end
end

# ╔═╡ 60145051-1964-41b6-b377-ff950adfbcc0
begin
data_dir = joinpath(@__DIR__, "..", "data", "processed", "ml-100k")
results_dir = joinpath(@__DIR__, "..", "results")
ratings_file = joinpath(data_dir, "ratings.arrow")
movies_file = joinpath(data_dir, "movies.arrow")

for path in (ratings_file, movies_file)
    isfile(path) || error("Falta $(path). Ejecuta `make data` desde la raíz del repo.")
end
end

# ╔═╡ 580b45b3-b477-44c9-b8ef-a87f3945a759
begin
raw_ratings = Tables.columntable(Arrow.Table(ratings_file))
ratings = (
    user=Int.(raw_ratings.user),
    item=Int.(raw_ratings.item),
    rating=Float32.(raw_ratings.rating),
    timestamp=Int64.(raw_ratings.timestamp),
    split=String.(raw_ratings.split),
)
raw_movies = Tables.columntable(Arrow.Table(movies_file))
titles = String.(raw_movies.title)
genres = String.(raw_movies.genres)

n_users = maximum(ratings.user)
n_items = maximum(ratings.item)
n_ratings = length(ratings.user)
n_train = count(==("train"), ratings.split)
n_test = count(==("test"), ratings.split)

md_table(["Dato", "Valor"], [
    ["Fuente", "`data/processed/ml-100k/ratings.arrow`"],
    ["Interacciones", string(n_ratings)],
    ["Train / Test", "$(n_train) / $(n_test)"],
    ["Usuarios", string(n_users)],
    ["Películas", string(n_items)],
    ["Densidad", string(round(n_ratings / (n_users * n_items), digits=4))],
    ["Rango de ratings", "$(minimum(ratings.rating))–$(maximum(ratings.rating))"],
])
end

# ╔═╡ 21350932-f2ab-43a1-966e-68ae6dca5bf2
md"""
### Del Arrow a las matrices dispersas

Con `triplets_to_sparse` pasamos de columnas Arrow a `SparseMatrixCSC` en una
llamada. Construimos dos vistas del mismo split:

- **Implícita**: cada interacción vale `1.0` (`X_train`, `X_test`) para ranking top-k.
- **Explícita**: ratings reales 1–5 (`E_train`, `E_test`) para predicción de ratings.
"""

# ╔═╡ 51af7ba5-03a0-4669-aad5-d1faa595136f
begin
train = ratings.split .== "train"
test = ratings.split .== "test"

X_train = triplets_to_sparse((user=ratings.user[train], item=ratings.item[train]);
    user_col=:user, item_col=:item, value_col=nothing,
    n_users=n_users, n_items=n_items, T=Float32)
X_test = triplets_to_sparse((user=ratings.user[test], item=ratings.item[test]);
    user_col=:user, item_col=:item, value_col=nothing,
    n_users=n_users, n_items=n_items, T=Float32)

E_train = triplets_to_sparse(
    (user=ratings.user[train], item=ratings.item[train], rating=ratings.rating[train]);
    user_col=:user, item_col=:item, value_col=:rating,
    n_users=n_users, n_items=n_items, T=Float32)
E_test = triplets_to_sparse(
    (user=ratings.user[test], item=ratings.item[test], rating=ratings.rating[test]);
    user_col=:user, item_col=:item, value_col=:rating,
    n_users=n_users, n_items=n_items, T=Float32)

# ida y vuelta Tables.jl
rt = sparse_to_triplets(X_train)
@assert length(rt.user) == nnz(X_train) && length(rt.item) == nnz(X_train)

md_table(["Conjunto", "Interacciones", "Rating medio"], [
    ["Train", string(nnz(X_train)), f4(sum(E_train) / nnz(E_train))],
    ["Test",  string(nnz(X_test)),  f4(sum(E_test) / nnz(E_test))],
])
end

# ╔═╡ 3611f492-2543-49b3-a320-da80c5d63b7d
md"""
## 2. Modelos implícitos: una API, varios algoritmos

Todos los modelos comparten `fit!(model, X; rng=...)` y
`recommend(model, X; k=K)`. `recommend` enmascara los ítems ya vistos y calcula
el top-k sin materializar la matriz densa de scores.

Evaluamos con MAP@K, NDCG@K, Precision@K y Recall@K usando `mean_*` (promedio
macro sobre usuarios).

Nota: `PairwiseRanking` usa SGD Hogwild sin bloqueo, así que sus métricas pueden
variar levemente entre corridas.
"""

# ╔═╡ 79f72964-034e-4a16-9ed2-7ed47dfbfad6
begin
K = 10
SEED = 42

implicit_models = [
    "ItemKNN cosine k=100" =>
        () -> ItemKNN(k=100, similarity=:cosine, normalize=false, verbose=false),
    "ItemKNN bm25 k=100" =>
        () -> ItemKNN(k=100, similarity=:bm25, normalize=false, verbose=false),
    "WeightedMF (rank=32)" =>
        () -> WeightedMF(rank=32, λ=0.1, α=40.0, max_iter=10, verbose=false),
    "CachedALS (rank=32)" =>
        () -> CachedALS(rank=32, λ=0.01, α=40.0, max_iter=10, verbose=false),
    "ElementwiseALS (rank=32)" =>
        () -> ElementwiseALS(rank=32, λ=0.01, unobserved_weight=512.0, max_iter=20,
                             tol=-1.0, verbose=false),
    "PairwiseRanking (rank=64)" =>
        () -> PairwiseRanking(rank=64, λ_user=0.01, λ_pos=0.01, λ_neg=0.01,
                              lr=0.05, max_iter=30, verbose=false),
    "ShallowAutoencoder (λ=200)" =>
        () -> ShallowAutoencoder(λ=200.0, verbose=false),
]
end

# ╔═╡ 87952504-902f-469c-8c41-b42e9e470103
begin
implicit_results = let
    rows = NamedTuple[]
    for (name, make_model) in implicit_models
        model = make_model()
        fit!(model, X_train; rng=MersenneTwister(SEED))
        preds_model = recommend(model, X_train; k=K)
        push!(rows, (
            model=name,
            weight_mb=Base.summarysize(model) / 2^20,
            map_at_k=mean_ap_at_k(preds_model, X_test; k=K),
            ndcg_at_k=mean_ndcg_at_k(preds_model, X_test; k=K),
            precision_at_k=mean_precision_at_k(preds_model, X_test; k=K),
            recall_at_k=mean_recall_at_k(preds_model, X_test; k=K),
        ))
    end
    sort!(rows; by=r -> r.ndcg_at_k, rev=true)
end

md_table(
    ["Modelo", "Peso (MB)", "MAP@$(K)", "NDCG@$(K)", "P@$(K)", "R@$(K)"],
    [[r.model, f2(r.weight_mb), f4(r.map_at_k), f4(r.ndcg_at_k),
      f4(r.precision_at_k), f4(r.recall_at_k)] for r in implicit_results],
)
end

# ╔═╡ d709f91d-d3f6-4540-a467-26f0c8d91ff9
md"""
## 3. Recomendaciones, títulos y vecinos

Cambia `K`, la lista de modelos o el usuario de demo y mira cómo se actualizan
las recomendaciones. Los títulos y géneros vienen de `movies.arrow`.
"""

# ╔═╡ 53c9a84c-6589-484f-a039-241ce05f8f57
begin
recommender = ShallowAutoencoder(λ=200.0, verbose=false)
fit!(recommender, X_train)
preds = recommend(recommender, X_train; k=K)
size(preds)
end

# ╔═╡ 4261b9f1-9946-414a-b146-d9ef4faef450
begin
demo_user = argmax(vec(sum(X_test; dims=2)))

seen_row = Vector(X_train[demo_user, :])
rating_row = Vector(E_train[demo_user, :])
hist_items = findall(!iszero, seen_row)
hist_order = sortperm(rating_row[hist_items]; rev=true)
top_hist = hist_items[hist_order[1:min(5, length(hist_order))]]

Markdown.parse("Usuario de demo: **$(demo_user)** (elegido por tener más interacciones en test)\n\n" *
    md_table_str(["#", "Película vista (rating)", "Géneros"],
        [["$(i)", "$(titles[item]) ($(round(Int, rating_row[item])))", genres[item]]
         for (i, item) in enumerate(top_hist)]))
end

# ╔═╡ c6ea4f59-faeb-477f-9a64-12ce6addb349
begin
rec_items = preds[demo_user, :]

Markdown.parse("Top-$(K) recomendaciones para el usuario **$(demo_user)** (`ShallowAutoencoder`, ítems vistos enmascarados)\n\n" *
    md_table_str(["#", "Película recomendada", "Géneros"],
        [["$(i)", titles[item], genres[item]]
         for (i, item) in enumerate(rec_items)]))
end

# ╔═╡ 62a460a5-3843-40ca-afd9-536c25542d52
begin
mf = WeightedMF(rank=32, λ=0.1, α=40.0, max_iter=10, verbose=false)
fit!(mf, X_train; rng=MersenneTwister(SEED))

query_id = findfirst(t -> startswith(t, "Star Wars"), titles)
vecinos, sims = similar_items(mf, query_id; k=5)

Markdown.parse("Vecinos más cercanos a **$(titles[query_id])** con `similar_items` (similitud coseno en el espacio latente)\n\n" *
    md_table_str(["Película similar", "Similitud"],
        [[titles[id], f4(sim)] for (id, sim) in zip(vecinos, sims)]))
end

# ╔═╡ 270d5d4a-6e78-49a6-9d22-47e548d7d182
md"""
## 4. Feedback explícito: predicción de ratings

Para ratings 1–5 usamos los mismos datos con sus valores reales. Los modelos
explícitos implementan `predict(model, X)` (o `score`) y se evalúan con
`rmse` y `mae` sobre las entradas observadas de `E_test`. `WeightedMF` con
`feedback=Explicit` es BiasedMF (`μ + b_u + b_i + xᵤᵀ yᵢ`).
"""

# ╔═╡ 65957095-63aa-41f8-a35e-bbabe41d69f6
begin
explicit_models = [
    "`BaselineOnly` (μ + `b_u` + `b_i`)" =>
        () -> BaselineOnly(λ=0.1, max_iter=20, verbose=false),
    "WeightedMF explícito (BiasedMF)" =>
        () -> WeightedMF(rank=16, λ=0.1, max_iter=15, feedback=Explicit,
                         solver=CholeskySolver(), verbose=false),
    "SlopeOne" =>
        () -> SlopeOne(verbose=false),
    "PearsonKNN (k=40)" =>
        () -> PearsonKNN(k=40, verbose=false),
]

explicit_results = let
    rows = NamedTuple[]
    for (name, make_model) in explicit_models
        model = make_model()
        fit!(model, E_train; rng=MersenneTwister(SEED))
        P = predict(model, E_train)
        push!(rows, (
            model=name,
            weight_mb=Base.summarysize(model) / 2^20,
            rmse=rmse(P, E_test),
            mae=mae(P, E_test),
        ))
    end
    sort!(rows; by=r -> r.rmse)
end

md_table(
    ["Modelo", "Peso (MB)", "RMSE", "MAE"],
    [[r.model, f2(r.weight_mb), f4(r.rmse), f4(r.mae)] for r in explicit_results],
)
end

# ╔═╡ f06293b4-5f07-4429-af37-db4b27938f52
md"""
## 5. Callbacks, búsqueda de hiperparámetros y persistencia

Canapes incluye `LossHistoryCallback`, `EarlyStoppingCallback`,
`CheckpointCallback` y `LearningRateCallback`, además de `grid_search` /
`random_search` y serialización atómica con `save_model` / `load_model`.
"""

# ╔═╡ ef342962-35e3-4bce-b45c-1d3da83aa864
begin
loss_cb = LossHistoryCallback()
early_cb = EarlyStoppingCallback(patience=3)
model_cb = WeightedMF(rank=16, λ=0.1, α=40.0, max_iter=30, verbose=false)
fit!(model_cb, X_train; rng=MersenneTwister(SEED), callbacks=[loss_cb, early_cb])

md_table(
    ["Iteraciones", "Pérdida inicial", "Pérdida final", "Curva"],
    [[string(length(loss_cb.losses)), fg(first(loss_cb.losses)),
      fg(last(loss_cb.losses)), "`$(sparkline(loss_cb.losses))`"]],
)
end

# ╔═╡ 44b2656d-cc46-4ae7-9d37-fc61b03fa02e
begin
best_params, best_score, search_results = grid_search(
    p -> ItemKNN(k=p.k, similarity=:cosine, verbose=false),
    X_train,
    Dict(:k => [20, 50, 100, 200]);
    k=K,
    metric=mean_ap_at_k,
    test_fraction=0.2,
    rng=MersenneTwister(SEED),
    verbose=false,
)
sort!(search_results; by=r -> r.score, rev=true)

Markdown.parse("Mejor `k = $(best_params.k)` — MAP@$(K) = $(f4(best_score)) en el holdout interno del 20%\n\n" *
    md_table_str(["k", "MAP@$(K)"],
        [[string(r.params.k), f4(r.score)] for r in search_results]))
end

# ╔═╡ 1d639c4b-aad0-4e09-892d-30bfa1f1093a
begin
model_path = joinpath(tempdir(), "canapes_ml100k_model.jls")
save_model(mf, model_path)
disk_kb = round(filesize(model_path) / 2^10; digits=1)
mf_reloaded = load_model(model_path)
same_predictions = recommend(mf_reloaded, X_train; k=K) == recommend(mf, X_train; k=K)
rm(model_path; force=true)

md_table(["Prueba", "Resultado"], [
    ["`save_model` / `load_model`", same_predictions ? "OK: predicciones idénticas" : "ERROR"],
    ["Tamaño del archivo", "$(disk_kb) KB"],
])
end

# ╔═╡ a8dbf443-0c73-4099-80aa-432d87227420
md"""
## 6. Comparación con librerías establecidas

`make bench` ejecuta tres scripts sobre **este mismo split Arrow**, con
`Float32`, `K=10`, 8 hilos de modelo, 1 hilo BLAS, 3 ejecuciones (semillas
42–44) y warm-up de JIT en Julia:

- `julia/benchmark.jl` — Canapes.jl (paquete local en desarrollo).
- `python/benchmark.py` — `implicit 0.7.3` y `scikit-surprise 1.1.5` (uv).
- `r/benchmark.R` — `rsparse 0.5.3` (uvr).

Los resultados se combinan en `results/implicit.csv` y `results/explicit.csv`:
medianas de tiempos y media ± desviación estándar de métricas sobre las 3
corridas. Son configuraciones razonables sin tuning exhaustivo; los tiempos
dependen de la máquina.
"""

# ╔═╡ c9b61b17-bd22-4bfd-b1b3-87d3161587d7
begin
function read_csv_table(path)
    isfile(path) || error("Falta $(path). Ejecuta `make bench` desde la raíz del repo.")
    lines = filter(l -> !isempty(strip(l)), readlines(path))
    header = String.(split(lines[1], ','))
    rows = [String.(split(l, ',')) for l in lines[2:end]]
    (header=header, rows=rows)
end

ms(mean_col, std_col) = "$(f4(parse(Float64, mean_col))) ± $(f4(parse(Float64, std_col)))"

imp = read_csv_table(joinpath(results_dir, "implicit.csv"))
imp_idx = Dict(name => i for (i, name) in enumerate(imp.header))
sort!(imp.rows; by=r -> parse(Float64, r[imp_idx["ndcg_at_10_mean"]]), rev=true)

md_table(
    ["Librería", "Modelo", "fit med. (s)", "recom. med. (s)", "MAP@10", "NDCG@10", "P@10", "R@10"],
    [[r[imp_idx["library"]], r[imp_idx["model"]],
      f2(parse(Float64, r[imp_idx["fit_s_median"]])),
      f2(parse(Float64, r[imp_idx["pred_s_median"]])),
      ms(r[imp_idx["map_at_10_mean"]], r[imp_idx["map_at_10_std"]]),
      ms(r[imp_idx["ndcg_at_10_mean"]], r[imp_idx["ndcg_at_10_std"]]),
      ms(r[imp_idx["precision_at_10_mean"]], r[imp_idx["precision_at_10_std"]]),
      ms(r[imp_idx["recall_at_10_mean"]], r[imp_idx["recall_at_10_std"]])]
     for r in imp.rows],
)
end

# ╔═╡ c359012c-dad2-48a5-9d0a-27b28b4097e8
begin
exp = read_csv_table(joinpath(results_dir, "explicit.csv"))
exp_idx = Dict(name => i for (i, name) in enumerate(exp.header))
sort!(exp.rows; by=r -> parse(Float64, r[exp_idx["rmse_mean"]]))

md_table(
    ["Librería", "Modelo", "fit med. (s)", "pred. med. (s)", "RMSE", "MAE"],
    [[r[exp_idx["library"]], r[exp_idx["model"]],
      f2(parse(Float64, r[exp_idx["fit_s_median"]])),
      f2(parse(Float64, r[exp_idx["pred_s_median"]])),
      ms(r[exp_idx["rmse_mean"]], r[exp_idx["rmse_std"]]),
      ms(r[exp_idx["mae_mean"]], r[exp_idx["mae_std"]])]
     for r in exp.rows],
)
end

# ╔═╡ 9da14377-6f5f-48dc-9609-517a702eeedb
md"""
### Lectura de los resultados (MovieLens 100k)

- **Ranking implícito**: `ShallowAutoencoder` (EASE) de Canapes lidera MAP@10
  (0.1034) y NDCG@10 (0.1988). `ItemKNN` de Canapes con
  `normalize=false` (el default corregido) sube a 0.0945–0.0958 MAP y
  0.1814–0.1831 NDCG, a la par de `Cosine` (0.0959 / 0.1853) y `BM25`
  (0.0913 / 0.1755) de `implicit`;   `ElementwiseALS` (0.0926 / 0.1853) y
  `PairwiseRanking` (~0.088 / ~0.173) también son competitivos. En la familia
  de factorización, `WeightedMF`, `CachedALS`, `WRMF` (rsparse) y `ALS`
  (implicit) quedan en ~0.055–0.058 MAP, mostrando paridad entre implementaciones.
- **Ratings explícitos**: `BiasedMF` de Canapes obtiene el mejor RMSE (0.9791)
  y MAE (0.7744). `PearsonKNN` corregido (similitud Pearson sobre ítems
  co-valorados y vecindario por ítem, como Surprise) logra RMSE 1.0037 /
  MAE 0.7911, superando ligeramente a `KNNWithMeans` (1.0053 / 0.7909) de
  `scikit-surprise`; `BaselineOnly` y `SlopeOne` empatan con sus referencias.
- **Velocidad de recomendación**: `recommend` de Canapes calcula el top-k sin
  materializar la matriz densa completa, mientras que el script de R evalúa
  `U * V` y un `order()` por usuario; por eso la fase de recomendación es varias
  veces más rápida en Canapes en este ejemplo. `predict` de `PearsonKNN` también
  es más rápido que el bucle de predicción de `scikit-surprise`.
- **Lectura honesta**: la comparación usa el mismo split, 8 hilos, 3 ejecuciones
  (medianas de tiempos, media ± desviación de métricas) y configuraciones
  razonables sin tuning exhaustivo. Los tiempos dependen de la máquina.
"""

# ╔═╡ 2931c252-38d7-48a2-b8e2-c1c53dc4a105
md"""
## 7. Reproducir

Desde la raíz del repo:

```bash
make data    # valida/consolida con uv + duckdb + pyarrow -> data/processed/
make bench   # Julia + Python + R -> results/runs/ y results/*.csv
```

Por defecto `THREADS=8`, `BLAS_THREADS=1`, `BENCH_RUNS=3` y `BENCH_SEED=42`;
puedes sobrescribirlos, por ejemplo `make bench THREADS=4 BENCH_RUNS=5`.

Para abrir este cuaderno:

```bash
julia -e 'using Pluto; Pluto.run()'
```

y abre `notebooks/movielens.jl`.

Datos: [MovieLens 100k](https://grouplens.org/datasets/movielens/100k/),
GroupLens Research.
"""

# ╔═╡ Cell order:
# ╟─48417a48-2029-467a-9303-93fe22233d52
# ╟─2beea7e9-9060-4448-935b-3d6d7548c468
# ╠═abf4d598-521b-4fa4-8a99-866d62266c2d
# ╠═217861d9-b0ee-4238-a4bc-a85240d3da2e
# ╠═60145051-1964-41b6-b377-ff950adfbcc0
# ╠═580b45b3-b477-44c9-b8ef-a87f3945a759
# ╟─21350932-f2ab-43a1-966e-68ae6dca5bf2
# ╠═51af7ba5-03a0-4669-aad5-d1faa595136f
# ╟─3611f492-2543-49b3-a320-da80c5d63b7d
# ╠═79f72964-034e-4a16-9ed2-7ed47dfbfad6
# ╠═87952504-902f-469c-8c41-b42e9e470103
# ╟─d709f91d-d3f6-4540-a467-26f0c8d91ff9
# ╠═53c9a84c-6589-484f-a039-241ce05f8f57
# ╠═4261b9f1-9946-414a-b146-d9ef4faef450
# ╠═c6ea4f59-faeb-477f-9a64-12ce6addb349
# ╠═62a460a5-3843-40ca-afd9-536c25542d52
# ╟─270d5d4a-6e78-49a6-9d22-47e548d7d182
# ╠═65957095-63aa-41f8-a35e-bbabe41d69f6
# ╟─f06293b4-5f07-4429-af37-db4b27938f52
# ╠═ef342962-35e3-4bce-b45c-1d3da83aa864
# ╠═44b2656d-cc46-4ae7-9d37-fc61b03fa02e
# ╠═1d639c4b-aad0-4e09-892d-30bfa1f1093a
# ╟─a8dbf443-0c73-4099-80aa-432d87227420
# ╠═c9b61b17-bd22-4bfd-b1b3-87d3161587d7
# ╠═c359012c-dad2-48a5-9d0a-27b28b4097e8
# ╟─9da14377-6f5f-48dc-9609-517a702eeedb
# ╟─2931c252-38d7-48a2-b8e2-c1c53dc4a105
