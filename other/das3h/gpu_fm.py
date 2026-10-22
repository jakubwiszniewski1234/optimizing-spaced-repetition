import pandas as pd
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


def scipy_to_csr(X, device):
    X = X.tocsr().astype(np.float32, copy=False)
    X.sum_duplicates()
    X.sort_indices()

    return torch.sparse_csr_tensor(
        torch.as_tensor(X.indptr.astype(np.int64), device=device),
        torch.as_tensor(X.indices.astype(np.int64), device=device),
        torch.as_tensor(X.data, dtype=torch.float32, device=device),
        size=X.shape,
        dtype=torch.float32,
        device=device,
    )


class GPUFactorizationMachine(nn.Module):
    def __init__(self, n_features, n_factors, device):
        super().__init__()
        self.device_name = device

        self.bias = nn.Parameter(torch.zeros((), device=device))
        self.linear = nn.Parameter(
            torch.zeros(n_features, device=device)
        )
        self.V = nn.Parameter(
            torch.randn(n_features, n_factors, device=device) * 0.01
        )

    def forward(self, X, X_sq=None):
        # X: sparse CSR, X_sq: CSR containing squared values
        linear_term = torch.sparse.mm(
            X, self.linear[:, None]
        ).squeeze(1)

        interactions = torch.sparse.mm(X, self.V)

        if X_sq is None:
            X_sq = torch.sparse_csr_tensor(
                X.crow_indices(),
                X.col_indices(),
                X.values().square(),
                size=X.shape,
                device=X.device,
            )

        squared_term = torch.sparse.mm(X_sq, self.V.square())

        interaction_term = 0.5 * (
            interactions.square().sum(dim=1)
            - squared_term.sum(dim=1)
        )

        return self.bias + linear_term + interaction_term


class GPUFMClassifier:
    def __init__(
        self, n_factors, epochs=100, lr=1e-2,
        reg=1e-5, device="cuda"
    ):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        self.device = torch.device(device)
        self.n_factors = n_factors
        self.epochs = epochs
        self.lr = lr
        self.reg = reg

    def fit(self, X, y, X_val=None, y_val=None):
        X = X.tocsr().astype(np.float32, copy=False)
        X.sum_duplicates()
        X.sort_indices()

        X_sq = X.copy()
        X_sq.data **= 2

        Xt = scipy_to_csr(X, self.device)
        X2t = scipy_to_csr(X_sq, self.device)
        yt = torch.as_tensor(
            np.asarray(y, dtype=np.float32),
            device=self.device
        )

        self.model = GPUFactorizationMachine(
            X.shape[1], self.n_factors, self.device
        )
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr
        )

        log = []

        for epoch in range(self.epochs):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)

            logits = self.model(Xt, X2t)
            data_loss = nn.functional.binary_cross_entropy_with_logits(
                logits, yt
            )
            penalty = (
                self.model.linear.square().sum()
                + self.model.V.square().sum()
            )
            loss = data_loss + self.reg * penalty

            loss.backward()
            optimizer.step()

            row = {
                "epoch": epoch + 1,
                "train_loss": loss.item(),
                "train_bce": data_loss.item(),
            }

            if X_val is not None and y_val is not None:
                val_proba = self.predict_proba(X_val)
                val_y = np.asarray(y_val, dtype=np.float32)
                eps = 1e-7
                val_proba = np.clip(val_proba, eps, 1 - eps)

                row["valid_logloss"] = float(
                    -np.mean(
                        val_y * np.log(val_proba)
                        + (1 - val_y) * np.log(1 - val_proba)
                    )
                )

            log.append(row)

        self.rlog = pd.DataFrame(log)
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        X = X.tocsr().astype(np.float32, copy=False)
        X.sum_duplicates()
        X.sort_indices()

        Xt = scipy_to_csr(X, self.device)
        X_sq = X.copy()
        X_sq.data **= 2
        X2t = scipy_to_csr(X_sq, self.device)

        self.model.eval()
        logits = self.model(Xt, X2t)

        return torch.sigmoid(logits).cpu().numpy()
