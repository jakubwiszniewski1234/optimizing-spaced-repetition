import argparse
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, csr_matrix
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, brier_score_loss

# Import cuML z automatycznym spakowaniem na GPU (RAPIDS)
try:
    from cuml.linear_model import LogisticRegression as GPULogisticRegression
    import cupy as cp
    USE_GPU = True
    print("Wykorzystuję GPU (NVIDIA RAPIDS cuML)...")
except ImportError:
    from sklearn.linear_model import LogisticRegression as CPULogisticRegression
    USE_GPU = False
    print("Brak RAPIDS/cuML. Automatyczny powrót do CPU (scikit-learn)...")


def compute_metrics(y_pred, y):
    # Przekształcenie CuPy array na NumPy if na GPU
    if hasattr(y_pred, "get"):
        y_pred = y_pred.get()
    if hasattr(y, "get"):
        y = y.get()
        
    acc = accuracy_score(y, np.round(y_pred))
    auc = roc_auc_score(y, y_pred)
    nll = log_loss(y, y_pred)
    mse = brier_score_loss(y, y_pred)
    return acc, auc, nll, mse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train logistic regression on sparse feature matrix.')
    parser.add_argument('--X_file', type=str)
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--iter', type=int, default=1000)
    args = parser.parse_args()

    features_suffix = (args.X_file.split("-")[-1]).split(".")[0]

    X = csr_matrix(load_npz(args.X_file))
    df_full = pd.read_csv(f'../data/{args.dataset}/preprocessed_data.csv', sep="\t")
    user_ids = df_full["user_id"].values

    train_df = pd.read_csv(f'../data/{args.dataset}/preprocessed_data_train.csv', sep="\t")
    test_df = pd.read_csv(f'../data/{args.dataset}/preprocessed_data_test.csv', sep="\t")

    users_train = set(train_df["user_id"].unique())
    users_test = set(test_df["user_id"].unique())

    train_mask = np.isin(user_ids, list(users_train))
    test_mask = np.isin(user_ids, list(users_test))

    X_train, y_train = X[train_mask, 5:], X[train_mask, 3].toarray().flatten()
    X_test, y_test = X[test_mask, 5:], X[test_mask, 3].toarray().flatten()

    print("Trenowanie modelu...")

    if USE_GPU:
        X_train_gpu = cp.sparse.csr_matrix(X_train, dtype=cp.float32)
        y_train_gpu = cp.array(y_train, dtype=cp.float32)
        
        X_test_gpu = cp.sparse.csr_matrix(X_test, dtype=cp.float32)

        model = GPULogisticRegression(max_iter=args.iter, C=1.0)
        model.fit(X_train_gpu, y_train_gpu)

        y_pred_train = model.predict_proba(X_train_gpu)[:, 1]
        y_pred_test = model.predict_proba(X_test_gpu)[:, 1]

        if hasattr(y_pred_train, "get"):
            y_pred_train = y_pred_train.get()
        if hasattr(y_pred_test, "get"):
            y_pred_test = y_pred_test.get()

    else:
        model = CPULogisticRegression(solver="liblinear", max_iter=args.iter, C=1.0, tol=1e-3)
        model.fit(X_train, y_train)

        y_pred_train = model.predict_proba(X_train)[:, 1]
        y_pred_test = model.predict_proba(X_test)[:, 1]

    test_df[f"LR_{features_suffix}"] = y_pred_test
    test_df.to_csv(f'../data/{args.dataset}/preprocessed_data_test.csv', sep="\t", index=False)

    acc_train, auc_train, nll_train, mse_train = compute_metrics(y_pred_train, y_train)
    acc_test, auc_test, nll_test, mse_test = compute_metrics(y_pred_test, y_test)

    print(f"{args.dataset}, features = {features_suffix}, "
          f"auc_train = {auc_train:.4f}, auc_test = {auc_test:.4f}, "
          f"mse_train = {mse_train:.4f}, mse_test = {mse_test:.4f}")