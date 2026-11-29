import os
import gc
import argparse
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, csr_matrix
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, brier_score_loss

import datasets

USE_GPU = False

try:
    import rmm
    from rmm.allocators.cupy import rmm_cupy_allocator
    from cuml.linear_model import LogisticRegression as GPULogisticRegression
    import cupy as cp
    import cupyx.scipy.sparse as cps

    rmm.reinitialize(
        managed_memory=True,
        pool_allocator=False,
    )
    cp.cuda.set_allocator(rmm_cupy_allocator)
    print("GPU drivers detected (RMM managed memory enabled)")
    USE_GPU = True
except ImportError:
    pass
finally:
    from sklearn.linear_model import LogisticRegression as CPULogisticRegression


def compute_metrics(y_pred, y):
    y_pred = np.asarray(y_pred)
    y = np.asarray(y)

    acc = accuracy_score(y, np.round(y_pred))
    auc = roc_auc_score(y, y_pred)
    nll = log_loss(y, y_pred)
    mse = brier_score_loss(y, y_pred)

    return acc, auc, nll, mse


def predict_proba_gpu_batched(model, X_csr, batch_size=500_000):
    n_samples = X_csr.shape[0]
    preds = np.empty(n_samples, dtype=np.float32)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        X_batch_gpu = cps.csr_matrix(X_csr[start:end], dtype=cp.float32)
        preds[start:end] = cp.asnumpy(model.predict_proba(X_batch_gpu)[:, 1])
        del X_batch_gpu
    cp.get_default_memory_pool().free_all_blocks()
    return preds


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

        # Load only user_id now; defer reading the full test CSV until after GPU training
        users_test = pd.read_csv(
            test_csv_path,
            sep="\t",
            usecols=["user_id"]
        )["user_id"].unique()

        user_ids = X[:, 0].toarray().ravel()
        y_all = X[:, 3].toarray().ravel()

        train_mask = np.isin(user_ids, users_train)
        test_mask = np.isin(user_ids, users_test)
        del users_train, users_test, user_ids

        X_train = X[train_mask, 5:]
        y_train = y_all[train_mask]
        X_test = X[test_mask, 5:]
        y_test = y_all[test_mask]

        del X, y_all, train_mask, test_mask
        gc.collect()

        if USE_GPU:
            X_train_gpu = cps.csr_matrix(X_train, dtype=cp.float32)
            y_train_gpu = cp.asarray(y_train, dtype=cp.float32)
            del X_train
            gc.collect()

            model = GPULogisticRegression(
                max_iter=args.iter,
                C=1.0,
                tol=1e-3,
                fit_intercept=False,
                lbfgs_memory=2,
                linesearch_max_iter=15
            )
            model.fit(X_train_gpu, y_train_gpu)

            del X_train_gpu, y_train_gpu
            cp.get_default_memory_pool().free_all_blocks()
            gc.collect()

            y_pred_test = predict_proba_gpu_batched(model, X_test, batch_size=500_000)

            del model
            cp.get_default_memory_pool().free_all_blocks()
        else:
            model = CPULogisticRegression(
                solver="liblinear",
                max_iter=args.iter,
                C=1.0,
                tol=1e-3,
                fit_intercept=False
            )
            model.fit(X_train, y_train)
            del X_train
            gc.collect()

            y_pred_test = model.predict_proba(X_test)[:, 1]
            del model

        del X_test
        gc.collect()

        # Now that heavy matrices are freed, load test_df to save predictions
        test_df = pd.read_csv(test_csv_path, sep="\t")
        test_df[f"LR_{features_suffix}"] = y_pred_test
        test_df.to_csv(test_csv_path, sep="\t", index=False)
        del test_df

        acc_test, auc_test, nll_test, mse_test = compute_metrics(y_pred_test, y_test)

        fold_metrics["auc"].append(auc_test)
        fold_metrics["acc"].append(acc_test)
        fold_metrics["mse"].append(mse_test)
        fold_metrics["nll"].append(nll_test)

        print(f"[Fold {fold}] {args.dataset}, features = {features_suffix} | "
              f"auc_test = {auc_test:.5f}, acc_test = {acc_test:.5f}, "
              f"mse_test = {mse_test:.5f}, nll_test = {nll_test:.5f}")

        del y_train, y_test, y_pred_test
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