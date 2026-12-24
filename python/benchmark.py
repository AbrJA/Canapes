"""MovieLens 100k benchmark — Python (implicit + scikit-surprise) side.

Reads the shared Arrow files in data/processed/ml-100k/ and writes raw per-run
results to results/runs/python_implicit.csv and results/runs/python_explicit.csv.
Run scripts/combine_results.py afterwards (or simply `make bench`).

Run from the repo root:
  uv run --project python python/benchmark.py
"""

from __future__ import annotations

import csv
import os
import tempfile
import time
import warnings
from pathlib import Path

THREADS = int(os.environ.get("BENCH_THREADS", "1"))
BLAS_THREADS = int(os.environ.get("BENCH_BLAS_THREADS", "1"))
RUNS = int(os.environ.get("BENCH_RUNS", "3"))
SEED0 = int(os.environ.get("BENCH_SEED", "42"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(BLAS_THREADS))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
warnings.filterwarnings("ignore", message="Method expects CSR input.*")

import numpy as np
import pyarrow.ipc as ipc
from scipy.sparse import csr_matrix

from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking
from implicit.lmf import LogisticMatrixFactorization
from implicit.nearest_neighbours import BM25Recommender, CosineRecommender

from surprise import BaselineOnly as SurpriseBaseline
from surprise import Dataset, KNNWithMeans, Reader, SVD
from surprise import SlopeOne as SurpriseSlopeOne
from surprise import accuracy

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "ml-100k"
RUNS_DIR = REPO_ROOT / "results" / "runs"
K = 10
DATASET = "ml-100k"


def read_ratings(path: Path) -> dict[str, np.ndarray]:
    table = ipc.open_file(str(path)).read_all()
    d = table.to_pydict()
    return {
        "user": np.asarray(d["user"], dtype=np.int32),
        "item": np.asarray(d["item"], dtype=np.int32),
        "rating": np.asarray(d["rating"], dtype=np.float32),
        "split": np.asarray(d["split"]),
    }


def to_csr(users, items, values, n_users, n_items):
    return csr_matrix(
        (values.astype(np.float32), (users - 1, items - 1)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )


def map_at_k(preds, test, k=K):
    n_users = preds.shape[0]
    aps = np.zeros(n_users)
    for u in range(n_users):
        relevant = test[u]
        if not relevant:
            continue
        hits = 0
        ap = 0.0
        for rank, item in enumerate(preds[u, :k]):
            if item in relevant:
                hits += 1
                ap += hits / (rank + 1)
        if hits > 0:
            aps[u] = ap / min(len(relevant), k)
    return float(np.mean(aps))


def ndcg_at_k(preds, test, k=K):
    n_users = preds.shape[0]
    ndcgs = np.zeros(n_users)
    for u in range(n_users):
        relevant = test[u]
        if not relevant:
            continue
        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, item in enumerate(preds[u, :k])
            if item in relevant
        )
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
        if idcg > 0:
            ndcgs[u] = dcg / idcg
    return float(np.mean(ndcgs))


def precision_at_k(preds, test, k=K):
    n_users = preds.shape[0]
    ps = np.zeros(n_users)
    for u in range(n_users):
        relevant = test[u]
        if not relevant:
            continue
        ps[u] = sum(1 for item in preds[u, :k] if item in relevant) / k
    return float(np.mean(ps))


def recall_at_k(preds, test, k=K):
    n_users = preds.shape[0]
    rs = np.zeros(n_users)
    for u in range(n_users):
        relevant = test[u]
        if not relevant:
            continue
        rs[u] = sum(1 for item in preds[u, :k] if item in relevant) / len(relevant)
    return float(np.mean(rs))


def run_implicit(name, mk, X_train, X_test_sets):
    rows = []
    for run in range(1, RUNS + 1):
        seed = SEED0 + run - 1
        model = mk(seed)
        t0 = time.perf_counter()
        model.fit(X_train, show_progress=False)
        fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        preds, _ = model.recommend(
            np.arange(X_train.shape[0]), X_train, N=K,
            filter_already_liked_items=True,
        )
        pred_s = time.perf_counter() - t0

        rows.append({
            "library": "implicit",
            "model": name,
            "dataset": DATASET,
            "threads": THREADS,
            "blas_threads": BLAS_THREADS,
            "run": run,
            "seed": seed,
            "fit_s": fit_s,
            "pred_s": pred_s,
            "map_at_10": map_at_k(preds, X_test_sets, k=K),
            "ndcg_at_10": ndcg_at_k(preds, X_test_sets, k=K),
            "precision_at_10": precision_at_k(preds, X_test_sets, k=K),
            "recall_at_10": recall_at_k(preds, X_test_sets, k=K),
        })
    mean_map = float(np.mean([r["map_at_10"] for r in rows]))
    mean_ndcg = float(np.mean([r["ndcg_at_10"] for r in rows]))
    med_fit = float(np.median([r["fit_s"] for r in rows]))
    med_pred = float(np.median([r["pred_s"] for r in rows]))
    print(
        f"  {name:<24s} fit={med_fit:6.3f}s rec={med_pred:6.3f}s | "
        f"MAP={mean_map:.4f} NDCG={mean_ndcg:.4f} (mean of {RUNS} runs)"
    )
    return rows


def write_rows(path: Path, columns: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = {}
            for col in columns:
                v = row[col]
                if isinstance(v, float):
                    out[col] = f"{v:.4f}"
                else:
                    out[col] = str(v)
            writer.writerow(out)


def surprise_data(train_path: Path, test_path: Path):
    reader = Reader(line_format="user item rating", sep="\t", rating_scale=(1, 5))
    data = Dataset.load_from_file(str(train_path), reader=reader)
    trainset = data.build_full_trainset()
    test_data = Dataset.load_from_file(str(test_path), reader=reader)
    testset = test_data.build_full_trainset().build_testset()
    return trainset, testset


def run_surprise(name, mk, trainset, testset):
    rows = []
    for run in range(1, RUNS + 1):
        seed = SEED0 + run - 1
        model = mk(seed)
        t0 = time.perf_counter()
        model.fit(trainset)
        fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        predictions = model.test(testset)
        pred_s = time.perf_counter() - t0

        rows.append({
            "library": "scikit-surprise",
            "model": name,
            "dataset": DATASET,
            "threads": THREADS,
            "blas_threads": BLAS_THREADS,
            "run": run,
            "seed": seed,
            "fit_s": fit_s,
            "pred_s": pred_s,
            "rmse": float(accuracy.rmse(predictions, verbose=False)),
            "mae": float(accuracy.mae(predictions, verbose=False)),
        })
    mean_rmse = float(np.mean([r["rmse"] for r in rows]))
    mean_mae = float(np.mean([r["mae"] for r in rows]))
    med_fit = float(np.median([r["fit_s"] for r in rows]))
    med_pred = float(np.median([r["pred_s"] for r in rows]))
    print(
        f"  {name:<24s} fit={med_fit:6.3f}s pred={med_pred:6.3f}s | "
        f"RMSE={mean_rmse:.4f} MAE={mean_mae:.4f} (mean of {RUNS} runs)"
    )
    return rows


def main():
    ratings = read_ratings(PROCESSED_DIR / "ratings.arrow")
    n_users = int(ratings["user"].max())
    n_items = int(ratings["item"].max())
    train = ratings["split"] == "train"
    test = ratings["split"] == "test"

    X_train = to_csr(
        ratings["user"][train], ratings["item"][train], np.ones(train.sum()),
        n_users, n_items,
    )
    X_test = to_csr(
        ratings["user"][test], ratings["item"][test], np.ones(test.sum()),
        n_users, n_items,
    )
    X_test_sets = [set(X_test[u].indices.tolist()) for u in range(n_users)]

    print(
        f"Loaded MovieLens 100k from Arrow | nnz train={X_train.nnz} "
        f"test={X_test.nnz} | threads={THREADS} blas={BLAS_THREADS} runs={RUNS}"
    )

    implicit_models = [
        (
            "ALS",
            lambda seed: AlternatingLeastSquares(
                factors=32, regularization=0.1, alpha=40.0, iterations=10,
                use_gpu=False, random_state=seed, dtype=np.float32,
                num_threads=THREADS,
            ),
        ),
        (
            "BPR",
            lambda seed: BayesianPersonalizedRanking(
                factors=64, regularization=0.01, learning_rate=0.05, iterations=30,
                use_gpu=False, random_state=seed, dtype=np.float32,
                num_threads=THREADS,
            ),
        ),
        (
            "LMF",
            lambda seed: LogisticMatrixFactorization(
                factors=32, regularization=0.1, learning_rate=1.0, iterations=50,
                neg_prop=5, use_gpu=False, random_state=seed, dtype=np.float32,
                num_threads=THREADS,
            ),
        ),
        (
            "Cosine",
            lambda seed: CosineRecommender(K=100, num_threads=THREADS),
        ),
        (
            "BM25",
            lambda seed: BM25Recommender(K=100, K1=1.2, B=0.75, num_threads=THREADS),
        ),
    ]

    print("\nImplicit ranking:")
    implicit_rows = []
    for name, mk in implicit_models:
        implicit_rows.extend(run_implicit(name, mk, X_train, X_test_sets))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        train_path = tmp_dir / "train.tsv"
        test_path = tmp_dir / "test.tsv"
        with train_path.open("w", encoding="utf-8") as f:
            for u, i, r in zip(ratings["user"][train], ratings["item"][train], ratings["rating"][train]):
                f.write(f"{u}\t{i}\t{float(r):.1f}\n")
        with test_path.open("w", encoding="utf-8") as f:
            for u, i, r in zip(ratings["user"][test], ratings["item"][test], ratings["rating"][test]):
                f.write(f"{u}\t{i}\t{float(r):.1f}\n")
        trainset, testset = surprise_data(train_path, test_path)

        explicit_models = [
            (
                "BaselineOnly",
                lambda seed: SurpriseBaseline(
                    bsl_options={
                        "method": "als", "n_epochs": 20, "reg_u": 0.1, "reg_i": 0.1
                    },
                    verbose=False,
                ),
            ),
            ("SlopeOne", lambda seed: SurpriseSlopeOne()),
            (
                "KNNWithMeans (k=40)",
                lambda seed: KNNWithMeans(
                    k=40, min_k=1,
                    sim_options={"name": "pearson", "user_based": True},
                    verbose=False,
                ),
            ),
            (
                "SVD (rank=16)",
                lambda seed: SVD(
                    n_factors=16, n_epochs=15, reg_all=0.1,
                    random_state=seed, verbose=False,
                ),
            ),
        ]

        print("\nExplicit rating prediction:")
        explicit_rows = []
        for name, mk in explicit_models:
            explicit_rows.extend(run_surprise(name, mk, trainset, testset))

    write_rows(
        RUNS_DIR / "python_implicit.csv",
        [
            "library", "model", "dataset", "threads", "blas_threads", "run", "seed",
            "fit_s", "pred_s", "map_at_10", "ndcg_at_10", "precision_at_10",
            "recall_at_10",
        ],
        implicit_rows,
    )
    write_rows(
        RUNS_DIR / "python_explicit.csv",
        [
            "library", "model", "dataset", "threads", "blas_threads", "run", "seed",
            "fit_s", "pred_s", "rmse", "mae",
        ],
        explicit_rows,
    )
    print("\nWrote results/runs/python_implicit.csv and results/runs/python_explicit.csv")


if __name__ == "__main__":
    main()
