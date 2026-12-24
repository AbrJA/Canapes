# MovieLens 100k benchmark — R / rsparse side
#
# Reads the shared Arrow files in data/processed/ml-100k/ and writes raw
# per-run results to results/runs/r_implicit.csv. Run
# scripts/combine_results.py afterwards (or simply `make bench`).
#
# Run from the r/ directory:
#   uvr run --no-companion benchmark.R

suppressPackageStartupMessages({
  library(arrow)
  library(Matrix)
  library(rsparse)
})

THREADS <- as.integer(Sys.getenv("BENCH_THREADS", "1"))
BLAS_THREADS <- as.integer(Sys.getenv("BENCH_BLAS_THREADS", "1"))
RUNS <- as.integer(Sys.getenv("BENCH_RUNS", "3"))
SEED0 <- as.integer(Sys.getenv("BENCH_SEED", "42"))
Sys.setenv(OMP_NUM_THREADS = as.character(THREADS))
options(rsparse_omp_threads = THREADS)
if (requireNamespace("lgr", quietly = TRUE)) {
  lgr::threshold("error")
}
if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
  try(RhpcBLASctl::omp_set_num_threads(THREADS), silent = TRUE)
  try(RhpcBLASctl::blas_set_num_threads(BLAS_THREADS), silent = TRUE)
}

K <- 10L
DATASET <- "ml-100k"
LIBRARY <- "rsparse"

script_args <- commandArgs(trailingOnly = FALSE)
script_file <- sub("^--file=", "", script_args[grep("^--file=", script_args)][1])
if (!is.na(script_file) && nzchar(script_file)) {
  repo_root <- dirname(dirname(normalizePath(script_file)))
} else {
  repo_root <- normalizePath(file.path(getwd(), ".."))
}
processed_dir <- file.path(repo_root, "data", "processed", "ml-100k")
runs_dir <- file.path(repo_root, "results", "runs")

ratings <- as.data.frame(arrow::read_ipc_file(file.path(processed_dir, "ratings.arrow")))
train <- ratings[ratings$split == "train", ]
test <- ratings[ratings$split == "test", ]
n_users <- max(ratings$user)
n_items <- max(ratings$item)

X_train <- sparseMatrix(
  i = as.integer(train$user),
  j = as.integer(train$item),
  x = rep(1.0, nrow(train)),
  dims = c(n_users, n_items),
  repr = "C"
)
X_test <- sparseMatrix(
  i = as.integer(test$user),
  j = as.integer(test$item),
  x = rep(1.0, nrow(test)),
  dims = c(n_users, n_items),
  repr = "C"
)

test_items <- split(as.integer(test$item), factor(as.integer(test$user), levels = seq_len(n_users)))
train_summary <- summary(X_train)
seen_items <- split(as.integer(train_summary$j), factor(as.integer(train_summary$i), levels = seq_len(n_users)))

map_at_k <- function(preds, relevant_by_user, k) {
  n_u <- nrow(preds)
  vals <- numeric(n_u)
  for (u in seq_len(n_u)) {
    rel <- relevant_by_user[[u]]
    if (length(rel) == 0) next
    hits <- 0L
    ap <- 0.0
    for (pos in seq_len(k)) {
      if (preds[u, pos] %in% rel) {
        hits <- hits + 1L
        ap <- ap + hits / pos
      }
    }
    if (hits > 0L) vals[u] <- ap / min(length(rel), k)
  }
  mean(vals)
}

ndcg_at_k <- function(preds, relevant_by_user, k) {
  n_u <- nrow(preds)
  vals <- numeric(n_u)
  for (u in seq_len(n_u)) {
    rel <- relevant_by_user[[u]]
    if (length(rel) == 0) next
    dcg <- 0.0
    for (pos in seq_len(k)) {
      if (preds[u, pos] %in% rel) {
        dcg <- dcg + 1.0 / log2(pos + 1)
      }
    }
    kk <- min(length(rel), k)
    idcg <- sum(1.0 / log2(seq_len(kk) + 1))
    if (idcg > 0) vals[u] <- dcg / idcg
  }
  mean(vals)
}

precision_at_k <- function(preds, relevant_by_user, k) {
  n_u <- nrow(preds)
  vals <- numeric(n_u)
  for (u in seq_len(n_u)) {
    rel <- relevant_by_user[[u]]
    if (length(rel) == 0) next
    hits <- sum(preds[u, seq_len(k)] %in% rel)
    vals[u] <- hits / k
  }
  mean(vals)
}

recall_at_k <- function(preds, relevant_by_user, k) {
  n_u <- nrow(preds)
  vals <- numeric(n_u)
  for (u in seq_len(n_u)) {
    rel <- relevant_by_user[[u]]
    if (length(rel) == 0) next
    hits <- sum(preds[u, seq_len(k)] %in% rel)
    vals[u] <- hits / length(rel)
  }
  mean(vals)
}

recommend_topk <- function(U, V, seen, k) {
  scores <- as.matrix(U) %*% as.matrix(V)
  n_u <- nrow(scores)
  preds <- matrix(0L, nrow = n_u, ncol = k)
  for (u in seq_len(n_u)) {
    s <- scores[u, ]
    s[seen[[u]]] <- -Inf
    preds[u, ] <- order(s, decreasing = TRUE)[seq_len(k)]
  }
  preds
}

bench_wrmf <- function(name, solver) {
  rows <- vector("list", RUNS)
  for (run in seq_len(RUNS)) {
    seed <- SEED0 + run - 1L
    set.seed(seed)
    model <- WRMF$new(
      rank = 32L,
      lambda = 0.1,
      dynamic_lambda = FALSE,
      preprocess = function(x) {
        x@x <- 1 + 40 * x@x
        x
      },
      feedback = "implicit",
      solver = solver,
      precision = "float"
    )

    t0 <- proc.time()[["elapsed"]]
    invisible(capture.output(
      U <- model$fit_transform(
        X_train,
        n_iter = 10L,
        convergence_tol = -1,
        verbose = FALSE
      )
    ))
    fit_s <- proc.time()[["elapsed"]] - t0

    t0 <- proc.time()[["elapsed"]]
    preds <- recommend_topk(U, model$components, seen_items, K)
    pred_s <- proc.time()[["elapsed"]] - t0

    rows[[run]] <- data.frame(
      library = LIBRARY,
      model = name,
      dataset = DATASET,
      threads = THREADS,
      blas_threads = BLAS_THREADS,
      run = run,
      seed = seed,
      fit_s = round(fit_s, 4),
      pred_s = round(pred_s, 4),
      map_at_10 = round(map_at_k(preds, test_items, K), 4),
      ndcg_at_10 = round(ndcg_at_k(preds, test_items, K), 4),
      precision_at_10 = round(precision_at_k(preds, test_items, K), 4),
      recall_at_10 = round(recall_at_k(preds, test_items, K), 4),
      stringsAsFactors = FALSE
    )
  }
  res <- do.call(rbind, rows)
  cat(sprintf(
    "  %-24s fit=%6.3fs rec=%6.3fs | MAP=%.4f NDCG=%.4f (mean of %d runs)\n",
    name, median(res$fit_s), median(res$pred_s),
    mean(res$map_at_10), mean(res$ndcg_at_10), RUNS
  ))
  res
}

cat(sprintf(
  "Loaded MovieLens 100k from Arrow | nnz train=%d test=%d | threads=%d blas=%d runs=%d\n",
  length(X_train@x), length(X_test@x), THREADS, BLAS_THREADS, RUNS
))
cat("\nImplicit ranking:\n")
rows <- rbind(
  bench_wrmf("WRMF (cholesky)", "cholesky"),
  bench_wrmf("WRMF (CG)", "conjugate_gradient")
)

dir.create(runs_dir, recursive = TRUE, showWarnings = FALSE)
out_path <- file.path(runs_dir, "r_implicit.csv")
write.csv(rows, out_path, row.names = FALSE, quote = FALSE)
cat(sprintf("\nWrote %s\n", out_path))
