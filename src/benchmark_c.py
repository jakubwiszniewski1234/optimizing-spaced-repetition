import os
import gc
import time
import argparse
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, csr_matrix
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, brier_score_loss

import datasets

USE_GPU = False

try:
    import cupy as cp
    import cupyx.scipy.sparse as cps
    if cp.cuda.runtime.getDeviceCount() > 0:
        dev_props = cp.cuda.runtime.getDeviceProperties(0)
        gpu_name = dev_props["name"].decode("utf-8") if isinstance(dev_props["name"], bytes) else dev_props["name"]
        print(f"GPU detected: {gpu_name} (Chunked Full-Batch L-BFGS GPU solver enabled)")
        USE_GPU = True
except Exception as e:
    print(f"GPU unavailable ({e}); falling back to CPU solver.")
finally:
    from sklearn.linear_model import LogisticRegression as CPULogisticRegression


def build_gpu_chunks(X_csr, y, chunk_size=500_000):
    """
    Splits X_csr and y into chunks, caching as many in GPU VRAM as safely fit
    and keeping any overflow chunks in CPU RAM. Reused across all C values in a fold.
    """
    if not isinstance(X_csr, csr_matrix):
        X_csr = X_csr.tocsr()
    X_csr.sort_indices()

    n_samples, _ = X_csr.shape
    y = np.asarray(y, dtype=np.float64)

    cp.get_default_memory_pool().free_all_blocks()
    free_vram, _ = cp.cuda.runtime.memGetInfo()
    # Keep 1.2 GB free for gradients, logits temporaries, and cuSPARSE workspaces
    vram_budget = max(0, int(free_vram - 1.2 * (1024 ** 3)))

    chunks = []
    cached_bytes = 0
    total_bytes = 0
    gpu_chunk_count = 0
    allow_gpu_cache = True

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        X_slice = X_csr[start:end]
        y_slice = y[start:end]

        chunk_bytes = (
            X_slice.data.nbytes
            + X_slice.indices.nbytes
            + X_slice.indptr.nbytes
            + y_slice.nbytes
        )
        total_bytes += chunk_bytes

        if allow_gpu_cache and (cached_bytes + chunk_bytes <= vram_budget):
            try:
                X_c = cps.csr_matrix(X_slice, dtype=cp.float32)
                y_c = cp.asarray(y_slice, dtype=cp.float64)
                chunks.append((True, X_c, y_c))
                cached_bytes += chunk_bytes
                gpu_chunk_count += 1
                continue
            except cp.cuda.memory.OutOfMemoryError:
                cp.get_default_memory_pool().free_all_blocks()
                allow_gpu_cache = False

        chunks.append((False, X_slice, y_slice))

    pct_vram = 100.0 * cached_bytes / max(1, total_bytes)
    print(
        f"  [GPU Cache] {n_samples:,} rows x {X_csr.shape[1]:,} cols | "
        f"VRAM cached: {cached_bytes / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GB "
        f"({pct_vram:.1f}%, {gpu_chunk_count}/{len(chunks)} chunks in VRAM)"
    )
    return chunks


def free_gpu_chunks(chunks):
    for is_gpu, X_src, y_src in chunks:
        if is_gpu:
            del X_src, y_src
    chunks.clear()
    cp.get_default_memory_pool().free_all_blocks()


class ChunkedFullBatchGPULogisticRegression:
    """
    Exact full-batch L2-regularized Logistic Regression using SciPy L-BFGS-B (float64)
    with chunked sparse matrix-vector products on GPU (CuPy).
    """

    def __init__(self, C=1.0, max_iter=1000, chunk_size=500_000, ftol=1e-8, gtol=1e-5):
        self.C = C
        self.max_iter = max_iter
        self.chunk_size = chunk_size
        self.ftol = ftol
        self.gtol = gtol
        self.coef_ = None
        self.intercept_ = None
        self.n_iter_ = 0

    def fit_chunks(self, chunks, n_samples, n_features, y):
        y = np.asarray(y, dtype=np.float64)
        inv_n = 1.0 / n_samples
        l2_coeff = 1.0 / (self.C * n_samples)

        def loss_and_grad(theta):
            w = theta[:-1]
            b = theta[-1]

            w_gpu = cp.asarray(w, dtype=cp.float32)
            b_gpu = cp.float32(b)

            total_loss_gpu = cp.asarray(0.0, dtype=cp.float64)
            grad_w_gpu = cp.zeros(n_features, dtype=cp.float64)
            grad_b_gpu = cp.asarray(0.0, dtype=cp.float64)

            for is_gpu, X_src, y_src in chunks:
                if is_gpu:
                    X_c, y_c = X_src, y_src
                else:
                    X_c = cps.csr_matrix(X_src, dtype=cp.float32)
                    y_c = cp.asarray(y_src, dtype=cp.float64)

                logits_64 = (X_c.dot(w_gpu) + b_gpu).astype(cp.float64)
                total_loss_gpu += cp.sum(
                    cp.maximum(logits_64, 0.0)
                    - y_c * logits_64
                    + cp.log1p(cp.exp(-cp.abs(logits_64)))
                )
                probs_64 = 1.0 / (1.0 + cp.exp(-logits_64))
                residual_64 = probs_64 - y_c
                grad_w_gpu += X_c.T.dot(residual_64.astype(cp.float32)).astype(cp.float64)
                grad_b_gpu += cp.sum(residual_64)

                del logits_64, probs_64, residual_64
                if not is_gpu:
                    del X_c, y_c

            loss = float(total_loss_gpu) * inv_n + 0.5 * l2_coeff * float(np.dot(w, w))
            grad_w = cp.asnumpy(grad_w_gpu) * inv_n + l2_coeff * w
            grad_b = float(grad_b_gpu) * inv_n

            del w_gpu, b_gpu, total_loss_gpu, grad_w_gpu, grad_b_gpu
            return loss, np.append(grad_w, grad_b)

        # Initialize weights to 0 and intercept to empirical log-odds
        theta0 = np.zeros(n_features + 1, dtype=np.float64)
        p_mean = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        theta0[-1] = np.log(p_mean / (1.0 - p_mean))

        res = minimize(
            fun=loss_and_grad,
            x0=theta0,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": self.max_iter,
                "ftol": self.ftol,
                "gtol": self.gtol,
                "maxcor": 10,
            },
        )

        self.coef_ = res.x[:-1].astype(np.float32)
        self.intercept_ = np.float32(res.x[-1])
        self.n_iter_ = int(res.nit)
        cp.get_default_memory_pool().free_all_blocks()
        return self

    def predict_proba_chunks(self, chunks, n_samples):
        p1 = np.empty(n_samples, dtype=np.float64)
        w_gpu = cp.asarray(self.coef_, dtype=cp.float32)
        b_gpu = cp.float32(self.intercept_)

        offset = 0
        for is_gpu, X_src, _ in chunks:
            bsz = X_src.shape[0]
            X_c = X_src if is_gpu else cps.csr_matrix(X_src, dtype=cp.float32)
            logits_64 = (X_c.dot(w_gpu) + b_gpu).astype(cp.float64)
            p1[offset:offset + bsz] = cp.asnumpy(1.0 / (1.0 + cp.exp(-logits_64)))
            offset += bsz
            del logits_64
            if not is_gpu:
                del X_c

        del w_gpu, b_gpu
        cp.get_default_memory_pool().free_all_blocks()
        return np.column_stack([1.0 - p1, p1])

    def predict_proba(self, X_csr):
        if not isinstance(X_csr, csr_matrix):
            X_csr = X_csr.tocsr()
        X_csr.sort_indices()

        n_samples = X_csr.shape[0]
        p1 = np.empty(n_samples, dtype=np.float64)

        w_gpu = cp.asarray(self.coef_, dtype=cp.float32)
        b_gpu = cp.float32(self.intercept_)

        for start in range(0, n_samples, self.chunk_size):
            end = min(start + self.chunk_size, n_samples)
            X_c = cps.csr_matrix(X_csr[start:end], dtype=cp.float32)
            logits_64 = (X_c.dot(w_gpu) + b_gpu).astype(cp.float64)
            p1[start:end] = cp.asnumpy(1.0 / (1.0 + cp.exp(-logits_64)))
            del X_c, logits_64

        del w_gpu, b_gpu
        cp.get_default_memory_pool().free_all_blocks()
        return np.column_stack([1.0 - p1, p1])


def compute_metrics(y_pred, y):
    y_pred = np.asarray(y_pred)
    y = np.asarray(y)

    acc = accuracy_score(y, np.round(y_pred))
    auc = roc_auc_score(y, y_pred)
    nll = log_loss(y, y_pred)
    mse = brier_score_loss(y, y_pred)

    return acc, auc, nll, mse


ALGO_FEATURES = {
    "irt": ["i"],
    "pfa": ["s", "sc", "w", "a"],
    "das3h": ["i", "s", "sc", "w", "a", "tw"],
    "das3h-cj": ["i", "s", "sc", "w", "a", "tw", "cj"],
    "best-lr": ["i", "s", "ic", "sc", "tc", "w", "a"],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark regularization strength C for DAS3H-CJ.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., algebra05, assistments12, neurips2020)")
    parser.add_argument(
        "--c_values",
        type=float,
        nargs="+",
        default=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
        help="List of C values to benchmark (default: 0.01 0.05 0.1 0.25 0.5 1.0 2.0)",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Specific fold indices to run (e.g., --folds 0 for a fast check; default: all folds)",
    )
    parser.add_argument("--iter", type=int, default=1000, help="Max L-BFGS iterations")
    parser.add_argument("--chunk_size", type=int, default=500_000, help="Chunk size for GPU solver")
    parser.add_argument("--cpu", action="store_true", help="Force CPU liblinear solver")
    args = parser.parse_args()

    if args.cpu:
        USE_GPU = False

    algo = "das3h-cj"
    features_suffix = "".join(ALGO_FEATURES[algo])
    data_path = os.path.join(datasets.DATA_FOLDER, args.dataset)
    folds_path = os.path.join(data_path, "folds")

    total_folds = len([d for d in os.listdir(folds_path) if os.path.isdir(os.path.join(folds_path, d))])
    folds_to_run = args.folds if args.folds is not None else list(range(total_folds))
    c_values = sorted(args.c_values)

    print(f"Benchmarking {algo} ({features_suffix}) on '{args.dataset}' | Folds: {folds_to_run} | C grid: {c_values}")

    fold_records = []

    for fold in folds_to_run:
        fold_path = os.path.join(folds_path, f"fold{fold}")
        x_path = os.path.join(fold_path, f"X-{features_suffix}.npz")
        test_csv_path = os.path.join(fold_path, "preprocessed_data_test.csv")

        print(f"\n--- Loading Fold {fold} ({x_path}) ---")
        X = load_npz(x_path)
        if not isinstance(X, csr_matrix):
            X = X.tocsr()
        if X.dtype != np.float32:
            X = X.astype(np.float32)

        users_train = pd.read_csv(
            os.path.join(fold_path, "preprocessed_data_train.csv"),
            sep="\t",
            usecols=["user_id"],
        )["user_id"].unique()
        users_test = pd.read_csv(
            test_csv_path,
            sep="\t",
            usecols=["user_id"],
        )["user_id"].unique()

        user_ids = X[:, 0].toarray().flatten()
        y_all = X[:, 3].toarray().flatten()

        train_mask = np.isin(user_ids, users_train)
        test_mask = np.isin(user_ids, users_test)
        del users_train, users_test, user_ids

        X_train, y_train = X[train_mask, 5:], y_all[train_mask]
        X_test, y_test = X[test_mask, 5:], y_all[test_mask]
        del X, y_all, train_mask, test_mask
        gc.collect()

        n_samples, n_features = X_train.shape
        gpu_chunks = build_gpu_chunks(X_train, y_train, chunk_size=args.chunk_size) if USE_GPU else None

        for c_val in c_values:
            t0 = time.perf_counter()

            if USE_GPU:
                model = ChunkedFullBatchGPULogisticRegression(
                    C=c_val,
                    max_iter=args.iter,
                    chunk_size=args.chunk_size,
                )
                model.fit_chunks(gpu_chunks, n_samples, n_features, y_train)
                y_pred_train = model.predict_proba_chunks(gpu_chunks, n_samples)[:, 1]
                y_pred_test = model.predict_proba(X_test)[:, 1]
                n_iters = model.n_iter_
                del model
                cp.get_default_memory_pool().free_all_blocks()
            else:
                model = CPULogisticRegression(solver="liblinear", max_iter=args.iter, C=c_val, tol=1e-3)
                model.fit(X_train, y_train)
                y_pred_train = model.predict_proba(X_train)[:, 1]
                y_pred_test = model.predict_proba(X_test)[:, 1]
                n_iters = int(np.max(model.n_iter_))
                del model

            elapsed = time.perf_counter() - t0

            acc_train, auc_train, nll_train, mse_train = compute_metrics(y_pred_train, y_train)
            acc_test, auc_test, nll_test, mse_test = compute_metrics(y_pred_test, y_test)

            fold_records.append({
                "fold": fold,
                "C": c_val,
                "auc_train": auc_train,
                "auc_test": auc_test,
                "auc_gap": auc_train - auc_test,
                "nll_train": nll_train,
                "nll_test": nll_test,
                "acc_test": acc_test,
                "mse_test": mse_test,
                "n_iters": n_iters,
                "time_sec": elapsed,
            })

            print(
                f"[Fold {fold} | C={c_val:<6g}] "
                f"auc_test={auc_test:.5f} (train={auc_train:.5f}) | "
                f"nll_test={nll_test:.5f} | acc_test={acc_test:.5f} | "
                f"mse_test={mse_test:.5f} | iters={n_iters} ({elapsed:.1f}s)"
            )

            del y_pred_train, y_pred_test
            gc.collect()

        if gpu_chunks is not None:
            free_gpu_chunks(gpu_chunks)
        del X_train, y_train, X_test, y_test
        gc.collect()

    # Aggregate results across evaluated folds
    folds_df = pd.DataFrame(fold_records)
    summary_rows = []

    print(f"\n=== Regularization (C) Benchmark Summary: {args.dataset} ({features_suffix}, {len(folds_to_run)} fold(s)) ===")
    header = (
        f"{'C':<8} | {'AUC_test (avg±sd)':<20} | {'AUC_train':<10} | "
        f"{'NLL_test (avg±sd)':<20} | {'ACC_test':<9} | {'MSE_test':<9} | {'Time/fold':<9}"
    )
    print(header)
    print("-" * len(header))

    for c_val in c_values:
        sub = folds_df[folds_df["C"] == c_val]
        row = {"C": c_val, "n_folds": len(sub)}
        for m in ["auc_test", "auc_train", "auc_gap", "nll_test", "nll_train", "acc_test", "mse_test", "time_sec"]:
            vals = sub[m].to_numpy(dtype=float)
            row[f"{m}_avg"] = float(np.mean(vals))
            row[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row)

        print(
            f"{c_val:<8g} | "
            f"{row['auc_test_avg']:.5f} ± {row['auc_test_sd']:.5f} | "
            f"{row['auc_train_avg']:.5f}   | "
            f"{row['nll_test_avg']:.5f} ± {row['nll_test_sd']:.5f} | "
            f"{row['acc_test_avg']:.5f}   | "
            f"{row['mse_test_avg']:.5f}   | "
            f"{row['time_sec_avg']:6.1f}s"
        )

    summary_df = pd.DataFrame(summary_rows)
    best_auc_row = summary_df.loc[summary_df["auc_test_avg"].idxmax()]
    best_nll_row = summary_df.loc[summary_df["nll_test_avg"].idxmin()]

    print(f"\nBest C by Test AUC: C = {best_auc_row['C']:g} (auc_test = {best_auc_row['auc_test_avg']:.5f})")
    print(f"Best C by Test NLL: C = {best_nll_row['C']:g} (nll_test = {best_nll_row['nll_test_avg']:.5f})")

    summary_out = os.path.join(data_path, f"benchmark_C_{features_suffix}_summary.csv")
    folds_out = os.path.join(data_path, f"benchmark_C_{features_suffix}_folds.csv")
    summary_df.to_csv(summary_out, index=False)
    folds_df.to_csv(folds_out, index=False)
    print(f"\nSaved summary to: {summary_out}")
    print(f"Saved per-fold metrics to: {folds_out}")
