"""Aggregate raw benchmark runs into shared summary tables.

Raw per-run CSVs live in results/runs/, written by the Julia/Python/R scripts
(one file per language and task). This script groups rows by
(library, model, dataset, threads, blas_threads) and writes:

  results/implicit.csv
  results/explicit.csv

with median fit/predict time and mean/std accuracy metrics across runs.
"""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "results" / "runs"
RESULTS_DIR = REPO_ROOT / "results"

KEY_COLS = ["library", "model", "dataset", "threads", "blas_threads"]


def aggregate(out_name: str, inputs: list[str], metrics: list[str]) -> None:
    rows: list[dict[str, str]] = []
    raw_columns: list[str] | None = None
    for name in inputs:
        path = RUNS_DIR / name
        if not path.is_file():
            raise FileNotFoundError(
                f"missing {path} — run the corresponding benchmark first"
            )
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if raw_columns is None:
                raw_columns = reader.fieldnames
            elif reader.fieldnames != raw_columns:
                raise ValueError(
                    f"column mismatch in {path}: {reader.fieldnames} != {raw_columns}"
                )
            rows.extend(reader)

    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[k] for k in KEY_COLS)
        groups.setdefault(key, []).append(row)

    out_columns = list(KEY_COLS) + ["n_runs", "fit_s_median", "pred_s_median"]
    for metric in metrics:
        out_columns += [f"{metric}_mean", f"{metric}_std"]

    out_rows: list[dict[str, str]] = []
    for key, group in groups.items():
        out = dict(zip(KEY_COLS, key))
        out["n_runs"] = str(len(group))
        fit_vals = [float(r["fit_s"]) for r in group]
        pred_vals = [float(r["pred_s"]) for r in group]
        out["fit_s_median"] = f"{statistics.median(fit_vals):.4f}"
        out["pred_s_median"] = f"{statistics.median(pred_vals):.4f}"
        for metric in metrics:
            vals = [float(r[metric]) for r in group]
            mean = statistics.mean(vals)
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            out[f"{metric}_mean"] = f"{mean:.4f}"
            out[f"{metric}_std"] = f"{std:.4f}"
        out_rows.append(out)

    out_path = RESULTS_DIR / out_name
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=out_columns, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(out_rows)
    print(
        f"Wrote {out_path} ({len(out_rows)} models from "
        f"{len(rows)} runs / {len(inputs)} files)"
    )


def main() -> None:
    aggregate(
        "implicit.csv",
        ["julia_implicit.csv", "python_implicit.csv", "r_implicit.csv"],
        ["map_at_10", "ndcg_at_10", "precision_at_10", "recall_at_10"],
    )
    aggregate(
        "explicit.csv",
        ["julia_explicit.csv", "python_explicit.csv"],
        ["rmse", "mae"],
    )


if __name__ == "__main__":
    main()
