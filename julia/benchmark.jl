# MovieLens 100k benchmark — Julia / Canapes.jl side
#
# Reads the shared Arrow files in data/processed/ml-100k/ and writes raw
# per-run results to results/runs/julia_implicit.csv and
# results/runs/julia_explicit.csv. Run scripts/combine_results.py afterwards
# (or simply `make bench` from the repo root).
#
# Run from the repo root:
#   julia --project=julia --threads=8 julia/benchmark.jl

using Canapes
using Arrow
using Tables
using SparseArrays
using LinearAlgebra
using Random
using Statistics
using Printf

const REPO_ROOT = dirname(@__DIR__)
const PROCESSED_DIR = joinpath(REPO_ROOT, "data", "processed", "ml-100k")
const RUNS_DIR = joinpath(REPO_ROOT, "results", "runs")
const K = 10
const DATASET = "ml-100k"
const LIBRARY = "Canapes"
const THREADS = Threads.nthreads()
const BLAS_THREADS = parse(Int, get(ENV, "BENCH_BLAS_THREADS", "1"))
const RUNS = parse(Int, get(ENV, "BENCH_RUNS", "3"))
const SEED0 = parse(Int, get(ENV, "BENCH_SEED", "42"))

BLAS.set_num_threads(BLAS_THREADS)

function load_ratings(path::String)
    raw = Tables.columntable(Arrow.Table(path))
    user = Int.(raw.user)
    item = Int.(raw.item)
    rating = Float32.(raw.rating)
    timestamp = Int64.(raw.timestamp)
    split = String.(raw.split)
    train = split .== "train"
    test = split .== "test"
    (user=user, item=item, rating=rating, timestamp=timestamp, split=split,
     train=train, test=test)
end

function build_matrices(ratings)
    n_users = maximum(ratings.user)
    n_items = maximum(ratings.item)
    train = ratings.train
    test = ratings.test

    X_train = triplets_to_sparse(
        (user=ratings.user[train], item=ratings.item[train]);
        user_col=:user, item_col=:item, value_col=nothing,
        n_users=n_users, n_items=n_items, T=Float32,
    )
    X_test = triplets_to_sparse(
        (user=ratings.user[test], item=ratings.item[test]);
        user_col=:user, item_col=:item, value_col=nothing,
        n_users=n_users, n_items=n_items, T=Float32,
    )
    E_train = triplets_to_sparse(
        (user=ratings.user[train], item=ratings.item[train], rating=ratings.rating[train]);
        user_col=:user, item_col=:item, value_col=:rating,
        n_users=n_users, n_items=n_items, T=Float32,
    )
    E_test = triplets_to_sparse(
        (user=ratings.user[test], item=ratings.item[test], rating=ratings.rating[test]);
        user_col=:user, item_col=:item, value_col=:rating,
        n_users=n_users, n_items=n_items, T=Float32,
    )
    (X_train=X_train, X_test=X_test, E_train=E_train, E_test=E_test,
     n_users=n_users, n_items=n_items)
end

function ranking_metrics(preds::AbstractMatrix{<:Integer}, X_test::SparseMatrixCSC)
    (
        map_at_10=mean_ap_at_k(preds, X_test; k=K),
        ndcg_at_10=mean_ndcg_at_k(preds, X_test; k=K),
        precision_at_10=mean_precision_at_k(preds, X_test; k=K),
        recall_at_10=mean_recall_at_k(preds, X_test; k=K),
    )
end

function run_implicit(mk, name, X_train, X_test)
    # warm-up absorbs JIT before timing
    m0 = mk()
    fit!(m0, X_train; rng=MersenneTwister(SEED0))
    recommend(m0, X_train; k=K)

    rows = NamedTuple[]
    for run in 1:RUNS
        seed = SEED0 + run - 1
        model = mk()
        t0 = time()
        fit!(model, X_train; rng=MersenneTwister(seed))
        fit_s = time() - t0
        t0 = time()
        preds = recommend(model, X_train; k=K)
        pred_s = time() - t0
        m = ranking_metrics(preds, X_test)
        push!(rows, (
            library=LIBRARY, model=name, dataset=DATASET,
            threads=THREADS, blas_threads=BLAS_THREADS, run=run, seed=seed,
            fit_s=fit_s, pred_s=pred_s,
            map_at_10=m.map_at_10, ndcg_at_10=m.ndcg_at_10,
            precision_at_10=m.precision_at_10, recall_at_10=m.recall_at_10,
        ))
    end
    mfit = median(r.fit_s for r in rows)
    mpred = median(r.pred_s for r in rows)
    mmap = mean(r.map_at_10 for r in rows)
    mndcg = mean(r.ndcg_at_10 for r in rows)
    @printf("  %-28s fit=%6.3fs rec=%6.3fs | MAP=%.4f NDCG=%.4f (mean of %d runs)\n",
            name, mfit, mpred, mmap, mndcg, RUNS)
    rows
end

function run_explicit(mk, name, E_train, E_test)
    # warm-up absorbs JIT before timing
    m0 = mk()
    fit!(m0, E_train; rng=MersenneTwister(SEED0))
    predict(m0, E_train)

    rows = NamedTuple[]
    for run in 1:RUNS
        seed = SEED0 + run - 1
        model = mk()
        t0 = time()
        fit!(model, E_train; rng=MersenneTwister(seed))
        fit_s = time() - t0
        t0 = time()
        P = predict(model, E_train)
        pred_s = time() - t0
        r = rmse(P, E_test)
        e = mae(P, E_test)
        push!(rows, (
            library=LIBRARY, model=name, dataset=DATASET,
            threads=THREADS, blas_threads=BLAS_THREADS, run=run, seed=seed,
            fit_s=fit_s, pred_s=pred_s, rmse=r, mae=e,
        ))
    end
    @printf("  %-28s fit=%6.3fs pred=%6.3fs | RMSE=%.4f MAE=%.4f (mean of %d runs)\n",
            name, median(r.fit_s for r in rows), median(r.pred_s for r in rows),
            mean(r.rmse for r in rows), mean(r.mae for r in rows), RUNS)
    rows
end

function write_implicit_csv(rows, path::String)
    open(path, "w") do io
        println(io, "library,model,dataset,threads,blas_threads,run,seed,fit_s,pred_s,map_at_10,ndcg_at_10,precision_at_10,recall_at_10")
        for r in rows
            @printf(io, "%s,%s,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                    r.library, r.model, r.dataset, r.threads, r.blas_threads,
                    r.run, r.seed, r.fit_s, r.pred_s, r.map_at_10,
                    r.ndcg_at_10, r.precision_at_10, r.recall_at_10)
        end
    end
end

function write_explicit_csv(rows, path::String)
    open(path, "w") do io
        println(io, "library,model,dataset,threads,blas_threads,run,seed,fit_s,pred_s,rmse,mae")
        for r in rows
            @printf(io, "%s,%s,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f\n",
                    r.library, r.model, r.dataset, r.threads, r.blas_threads,
                    r.run, r.seed, r.fit_s, r.pred_s, r.rmse, r.mae)
        end
    end
end

function main()
    ratings = load_ratings(joinpath(PROCESSED_DIR, "ratings.arrow"))
    data = build_matrices(ratings)
    println("Loaded MovieLens 100k from Arrow | nnz train=$(nnz(data.X_train)) test=$(nnz(data.X_test)) | threads=$(THREADS) blas=$(BLAS_THREADS) runs=$(RUNS)")

    implicit_models = [
        "WeightedMF (CG)" => () -> WeightedMF(rank=32, λ=0.1, α=40.0, max_iter=10,
                                              solver=CGSolver(), verbose=false),
        "WeightedMF (Cholesky)" => () -> WeightedMF(rank=32, λ=0.1, α=40.0, max_iter=10,
                                                    solver=CholeskySolver(), verbose=false),
        "CachedALS" => () -> CachedALS(rank=32, λ=0.01, α=40.0, max_iter=10,
                                       verbose=false),
        "ElementwiseALS" => () -> ElementwiseALS(rank=32, λ=0.01, unobserved_weight=512.0,
                                                  max_iter=20, tol=-1.0, verbose=false),
        "PairwiseRanking" => () -> PairwiseRanking(rank=64, λ_user=0.01, λ_pos=0.01,
                                                    λ_neg=0.01, lr=0.05, max_iter=30,
                                                    verbose=false),
        "ShallowAutoencoder" => () -> ShallowAutoencoder(λ=200.0, verbose=false),
        "ItemKNN cosine k=100" => () -> ItemKNN(k=100, similarity=:cosine, verbose=false),
        "ItemKNN bm25 k=100" => () -> ItemKNN(k=100, similarity=:bm25, verbose=false),
    ]

    println("\nImplicit ranking:")
    implicit_rows = Any[]
    for (name, mk) in implicit_models
        append!(implicit_rows, run_implicit(mk, name, data.X_train, data.X_test))
    end

    explicit_models = [
        "BaselineOnly" => () -> BaselineOnly(λ=0.1, max_iter=20, verbose=false),
        "BiasedMF" => () -> WeightedMF(rank=16, λ=0.1, max_iter=15, feedback=Explicit,
                                       solver=CholeskySolver(), verbose=false),
        "SlopeOne" => () -> SlopeOne(verbose=false),
        "PearsonKNN (k=40)" => () -> PearsonKNN(k=40, verbose=false),
    ]

    println("\nExplicit rating prediction:")
    explicit_rows = Any[]
    for (name, mk) in explicit_models
        append!(explicit_rows, run_explicit(mk, name, data.E_train, data.E_test))
    end

    mkpath(RUNS_DIR)
    write_implicit_csv(implicit_rows, joinpath(RUNS_DIR, "julia_implicit.csv"))
    write_explicit_csv(explicit_rows, joinpath(RUNS_DIR, "julia_explicit.csv"))
    println("\nWrote results/runs/julia_implicit.csv and results/runs/julia_explicit.csv")
end

main()
