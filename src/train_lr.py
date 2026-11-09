import argparse
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, csr_matrix
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, brier_score_loss

USE_GPU = False

try:
    from cuml.linear_model import LogisticRegression as GPULogisticRegression
    import cupy as cp
    import cupyx.scipy.sparse as cps
    print("GPU drivers detected")
    USE_GPU = True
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train logistic regression on sparse feature matrix.')
    parser.add_argument('--X_file', type=str)
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--iter', type=int, default=1000)
    parser.add_argument('--cpu', action="store_true")
    args = parser.parse_args()

    if args.cpu: USE_GPU = False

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

    if USE_GPU:
        X_train_gpu = cps.csr_matrix(X_train, dtype=cp.float32)
        X_test_gpu = cps.csr_matrix(X_test, dtype=cp.float32)
        y_train_gpu = cp.asarray(y_train, dtype=cp.float32)
        model = GPULogisticRegression(
            max_iter=args.iter,
            C=1.0
        )

        print("Trenowanie modelu GPU...")
        
        gpu_iterations = 10
        acc_train, auc_train, nll_train, mse_train = 0, 0, 0, 0
        acc_test, auc_test, nll_test, mse_test = 0, 0, 0, 0


        for iteration in range(gpu_iterations):
            print(f"Iteracja: {iteration}")
            model.fit(X_train_gpu, y_train_gpu)

            y_pred_train = cp.asnumpy(
                model.predict_proba(X_train_gpu)[:, 1]
            )

            y_pred_test = cp.asnumpy(
                model.predict_proba(X_test_gpu)[:, 1]
            )
        
            test_df[f"LR_{features_suffix}"] = y_pred_test
            test_df.to_csv(f'../data/{args.dataset}/preprocessed_data_test.csv', sep="\t", index=False)

            train_metrics = compute_metrics(y_pred_train, y_train)
            acc_train += train_metrics[0]
            auc_train += train_metrics[1]
            nll_train += train_metrics[2]
            mse_train += train_metrics[3]

            test_metrics = compute_metrics(y_pred_test, y_test)
            acc_test += test_metrics[0]
            auc_test += test_metrics[1]
            nll_test += test_metrics[2]
            mse_test += test_metrics[3]

        acc_train /= gpu_iterations
        auc_train /= gpu_iterations
        nll_train /= gpu_iterations
        mse_train /= gpu_iterations
        acc_test /= gpu_iterations
        auc_test /= gpu_iterations
        nll_test /= gpu_iterations
        mse_test /= gpu_iterations

        print(f"{args.dataset}, features = {features_suffix}\n"
            f"auc_train = {auc_train:.5f}, auc_test = {auc_test:.5f}\n",
            f"acc_train = {acc_train:.5f}, acc_test = {acc_test:.5f}\n"
            f"mse_train = {mse_train:.5f}, mse_test = {mse_test:.5f}\n",
            f"nll_train = {nll_train:.5f}, nll_test = {nll_test:.5f}")
        

        

    else:
        model = CPULogisticRegression(solver="liblinear", max_iter=args.iter, C=1.0, tol=1e-3)

        print("Trenowanie modelu CPU...")

        model.fit(X_train, y_train)

        y_pred_train = model.predict_proba(X_train)[:, 1]
        y_pred_test = model.predict_proba(X_test)[:, 1]

        test_df[f"LR_{features_suffix}"] = y_pred_test
        test_df.to_csv(f'../data/{args.dataset}/preprocessed_data_test.csv', sep="\t", index=False)

        acc_train, auc_train, nll_train, mse_train = compute_metrics(y_pred_train, y_train)
        acc_test, auc_test, nll_test, mse_test = compute_metrics(y_pred_test, y_test)

        print(f"{args.dataset}, features = {features_suffix}\n"
                f"auc_train = {auc_train:.5f}, auc_test = {auc_test:.5f}\n",
                f"acc_train = {acc_train:.5f}, acc_test = {acc_test:.5f}\n"
                f"mse_train = {mse_train:.5f}, mse_test = {mse_test:.5f}\n",
                f"nll_train = {nll_train:.5f}, nll_test = {nll_test:.5f}")