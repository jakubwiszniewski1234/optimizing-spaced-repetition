import os
import gc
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


class ChunkedFullBatchGPULogisticRegression:
    """
    Exact full-batch L2-regularized Logistic Regression using SciPy L-BFGS-B (float64)
    with chunked sparse matrix-vector products on GPU (CuPy).
    Caches as many chunks in VRAM as safely fit and streams any remainder from CPU RAM,
    producing identical numerical results regardless of dataset size.
    """

    def __init__(self, C=1.0, max_iter=1000, chunk_size=500_000, ftol=1e-8, gtol=1e-5):
        self.C = C
        self.max_iter = max_iter
        self.chunk_size = chunk_size
        self.ftol = ftol
        self.gtol = gtol
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X_csr, y):
        if not isinstance(X_csr, csr_matrix):
            X_csr = X_csr.tocsr()
        X_csr.sort_indices()

        n_samples, n_features = X_csr.shape
        y = np.asarray(y, dtype=np.float64)

        cp.get_default_memory_pool().free_all_blocks()
        free_vram, total_vram = cp.cuda.runtime.memGetInfo()
        # Keep 1.2 GB free for gradients, logits temporaries, and cuSPARSE workspaces
        vram_budget = max(0, int(free_vram - 1.2 * (1024 ** 3)))

        chunks = []
        cached_bytes = 0
        total_bytes = 0
        gpu_chunk_count = 0
        allow_gpu_cache = True

        for start in range(0, n_samples, self.chunk_size):
            end = min(start + self.chunk_size, n_samples)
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
            f"  [GPU Fit] {n_samples:,} rows x {n_features:,} cols | "
            f"VRAM cached: {cached_bytes / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GB "
            f"({pct_vram:.1f}%, {gpu_chunk_count}/{len(chunks)} chunks in VRAM)"
        )

        inv_n = 1.0 / n_samples
        l2_coeff = 1.0 / (self.C * n_samples)
        eval_state = {"count": 0}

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

            eval_state["count"] += 1
            if eval_state["count"] % 50 == 0:
                print(f"    [GPU L-BFGS] eval {eval_state['count']} | loss = {loss:.6f}")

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

        for is_gpu, X_src, y_src in chunks:
            if is_gpu:
                del X_src, y_src
        chunks.clear()
        cp.get_default_memory_pool().free_all_blocks()
        return self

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
    parser = argparse.ArgumentParser(description='Train logistic regression on sparse feature matrix across 5 folds.')
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--iter', type=int, default=1000)
    parser.add_argument('--chunk_size', type=int, default=500_000)
    parser.add_argument('--cpu', action="store_true")

    algo_group = parser.add_mutually_exclusive_group(required=True)
    algo_group.add_argument('--irt', dest='algo', action='store_const', const='irt',
                            help='Train IRT model (X-i).')
    algo_group.add_argument('--pfa', dest='algo', action='store_const', const='pfa',
                            help='Train PFA model (X-sscwa).')
    algo_group.add_argument('--das3h', dest='algo', action='store_const', const='das3h',
                            help='Train DAS3H model (X-isscwatw).')
    algo_group.add_argument('--das3h-cj', dest='algo', action='store_const', const='das3h-cj',
                            help='Train DAS3H-CJ model (X-isscwatwcj).')
    algo_group.add_argument('--best-lr', dest='algo', action='store_const', const='best-lr',
                            help='Train Best-LR model (X-isicsctcwa).')

    args = parser.parse_args()

    if args.cpu:
        USE_GPU = False

    features_suffix = ''.join(ALGO_FEATURES[args.algo])
    data_path = datasets.DATA_FOLDER + args.dataset + "/"
    folds_path = os.path.join(data_path, "folds")

    num_folds = len([d for d in os.listdir(folds_path) if os.path.isdir(os.path.join(folds_path, d))])

    fold_metrics = {
        "auc": [],
        "acc": [],
        "mse": [],
        "nll": []
    }

    for fold in range(num_folds):
        fold_path = os.path.join(folds_path, f"fold{fold}")
        x_path = os.path.join(fold_path, f"X-{features_suffix}.npz")
        test_csv_path = os.path.join(fold_path, "preprocessed_data_test.csv")

        X = load_npz(x_path)
        if not isinstance(X, csr_matrix):
            X = X.tocsr()
        if X.dtype != np.float32:
            X = X.astype(np.float32)

        users_train = pd.read_csv(
            os.path.join(fold_path, "preprocessed_data_train.csv"),
            sep="\t",
            usecols=["user_id"]
        )["user_id"].unique()
        users_test = pd.read_csv(
            test_csv_path,
            sep="\t",
            usecols=["user_id"]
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

        if USE_GPU:
            model = ChunkedFullBatchGPULogisticRegression(
                C=1.0,
                max_iter=args.iter,
                chunk_size=args.chunk_size,
            )
            model.fit(X_train, y_train)

            y_pred_train = model.predict_proba(X_train)[:, 1]
            y_pred_test = model.predict_proba(X_test)[:, 1]

            del model
            cp.get_default_memory_pool().free_all_blocks()
        else:
            model = CPULogisticRegression(solver="liblinear", max_iter=args.iter, C=1.0, tol=1e-3)
            model.fit(X_train, y_train)

            y_pred_train = model.predict_proba(X_train)[:, 1]
            y_pred_test = model.predict_proba(X_test)[:, 1]

        del X_train, X_test
        gc.collect()

        test_df = pd.read_csv(test_csv_path, sep="\t")
        test_df[f"LR_{features_suffix}"] = y_pred_test
        test_df.to_csv(test_csv_path, sep="\t", index=False)
        del test_df

        acc_train, auc_train, nll_train, mse_train = compute_metrics(y_pred_train, y_train)
        acc_test, auc_test, nll_test, mse_test = compute_metrics(y_pred_test, y_test)

        fold_metrics["auc"].append(auc_test)
        fold_metrics["acc"].append(acc_test)
        fold_metrics["mse"].append(mse_test)
        fold_metrics["nll"].append(nll_test)

        print(f"[Fold {fold}] {args.dataset}, features = {features_suffix} | "
              f"auc_test = {auc_test:.5f}, acc_test = {acc_test:.5f}, "
              f"mse_test = {mse_test:.5f}, nll_test = {nll_test:.5f}")

        del y_train, y_test, y_pred_train, y_pred_test
        gc.collect()

    summary_row = {"features": features_suffix}
    print(f"\n=== 5-Fold Summary: {args.dataset} (features = {features_suffix}) ===")
    for metric in ["auc", "acc", "mse", "nll"]:
        vals = np.array(fold_metrics[metric], dtype=float)
        avg_val = np.mean(vals)
        min_val = np.min(vals)
        max_val = np.max(vals)
        sd_val = np.std(vals, ddof=1) if len(vals) > 1 else 0.0

        summary_row[f"{metric}_avg"] = avg_val
        summary_row[f"{metric}_min"] = min_val
        summary_row[f"{metric}_max"] = max_val
        summary_row[f"{metric}_sd"] = sd_val

        print(f"{metric.upper():<4} -> avg: {avg_val:.5f} | min: {min_val:.5f} | max: {max_val:.5f} | sd: {sd_val:.5f}")

    results_path = os.path.join(data_path, "results.csv")
    new_row_df = pd.DataFrame([summary_row])

    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path)
        results_df = results_df[results_df["features"] != features_suffix]
        results_df = pd.concat([results_df, new_row_df], ignore_index=True)
    else:
        results_df = new_row_df

    results_df.to_csv(results_path, index=False)