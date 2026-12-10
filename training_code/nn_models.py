"""PyTorch networks wrapped as scikit-learn estimators.

TorchRegressor covers the MLP, DNN and 1D-CNN regressors; AutoencoderExtractor is the "ae"
feature-extraction method.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from torch import nn

from training_code.cv_utils import holdout_split


def _device(dev: str = "auto"):
    if dev == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(dev)


class CNN1D(nn.Module):
    """1D-CNN that reads the ordered feature vector as a one-channel signal, (B, d) -> (B, 1, d)."""

    def __init__(self, d: int, channels=(32, 64, 64), kernel: int = 3, dense: int = 64,
                 dropout: float = 0.2):
        super().__init__()
        layers, cin = [], 1
        for c in channels:
            layers += [nn.Conv1d(cin, c, kernel, padding=kernel // 2), nn.BatchNorm1d(c), nn.ReLU()]
            cin = c
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(cin * d, dense), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(dense, 1))

    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1)))


def build_net(arch: str, d: int, hidden: int = 64, dropout: float = 0.2) -> nn.Module:
    if arch == "mlp":            # one hidden layer
        return nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    if arch == "dnn":
        widths = [4 * hidden, 2 * hidden, hidden, hidden // 2]
        layers, cin = [], d
        for i, w in enumerate(widths):
            layers += [nn.Linear(cin, w), nn.BatchNorm1d(w), nn.ReLU()]
            if i < len(widths) - 1:
                layers.append(nn.Dropout(dropout))
            cin = w
        layers.append(nn.Linear(cin, 1))
        return nn.Sequential(*layers)
    if arch == "cnn1d":
        return CNN1D(d, dropout=dropout)
    raise ValueError(arch)


def _train(net, X, Y, loss_fn, *, lr, weight_decay, batch_size, max_epochs, patience,
           val_frac, seed, device):
    """Mini-batch Adam with early stopping on a random validation split."""
    rng = np.random.default_rng(seed)
    tr, va = holdout_split(len(X), val_frac, seed)
    Xt = torch.from_numpy(X).to(device)
    Yt = torch.from_numpy(Y).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                       patience=max(3, patience // 3))
    best, best_state, wait, epoch = np.inf, None, 0, 0
    for epoch in range(max_epochs):
        net.train()
        perm = tr[rng.permutation(len(tr))]
        for b in range(0, len(perm), batch_size):
            idx = perm[b:b + batch_size]
            if len(idx) < 2:                    # BatchNorm needs more than one sample
                continue
            idx_t = torch.from_numpy(idx).to(device)
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx_t]), Yt[idx_t])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            va_t = torch.from_numpy(va).to(device)
            vl = float(loss_fn(net(Xt[va_t]), Yt[va_t]).item())
        sched.step(vl)
        if vl < best - 1e-7:
            best, best_state, wait = vl, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, epoch + 1, best


class TorchRegressor(BaseEstimator, RegressorMixin):
    """scikit-learn wrapper for the MLP, DNN and 1D-CNN regressors."""

    def __init__(self, arch="mlp", hidden=64, dropout=0.2, lr=1e-3, weight_decay=1e-5,
                 batch_size=64, max_epochs=300, patience=25, val_frac=0.15, seed=0,
                 device="auto", n_threads=None):
        self.arch = arch
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_frac = val_frac
        self.seed = seed
        self.device = device
        self.n_threads = n_threads

    def fit(self, X, y):
        if self.n_threads:
            torch.set_num_threads(int(self.n_threads))
        torch.manual_seed(self.seed)
        X = np.ascontiguousarray(X, dtype=np.float32)
        Y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        dev = _device(self.device)
        net = build_net(self.arch, X.shape[1], self.hidden, self.dropout).to(dev)
        self.model_, self.n_epochs_, self.best_val_loss_ = _train(
            net, X, Y, nn.MSELoss(), lr=self.lr, weight_decay=self.weight_decay,
            batch_size=self.batch_size, max_epochs=self.max_epochs, patience=self.patience,
            val_frac=self.val_frac, seed=self.seed, device=dev)
        self.n_features_in_ = X.shape[1]
        self.n_params_ = int(sum(p.numel() for p in self.model_.parameters()))
        return self

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        dev = next(self.model_.parameters()).device
        out = []
        with torch.no_grad():
            for b in range(0, len(X), 8192):
                out.append(self.model_(torch.from_numpy(X[b:b + 8192]).to(dev)).cpu().numpy())
        return np.concatenate(out).ravel()


class _AE(nn.Module):
    def __init__(self, d, k, hidden=(64, 32)):
        super().__init__()
        h1, h2 = hidden
        self.encoder = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(),
                                     nn.Linear(h2, k))
        self.decoder = nn.Sequential(nn.Linear(k, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(),
                                     nn.Linear(h1, d))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AutoencoderExtractor(BaseEstimator, TransformerMixin):
    """Under-complete autoencoder d -> 64 -> 32 -> k with a linear bottleneck.

    Trained on the standardised training-fold predictors only, without the target.
    """

    def __init__(self, k=10, hidden=(64, 32), lr=1e-3, weight_decay=1e-5, batch_size=64,
                 max_epochs=300, patience=25, val_frac=0.1, seed=0, device="auto", n_threads=None):
        self.k = k
        self.hidden = hidden
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_frac = val_frac
        self.seed = seed
        self.device = device
        self.n_threads = n_threads

    def fit(self, X, y=None):
        if self.n_threads:
            torch.set_num_threads(int(self.n_threads))
        torch.manual_seed(self.seed)
        X = np.ascontiguousarray(X, dtype=np.float32)
        dev = _device(self.device)
        ae = _AE(X.shape[1], self.k, tuple(self.hidden)).to(dev)
        ae, self.n_epochs_, self.val_mse_ = _train(
            ae, X, X, nn.MSELoss(), lr=self.lr, weight_decay=self.weight_decay,
            batch_size=self.batch_size, max_epochs=self.max_epochs, patience=self.patience,
            val_frac=self.val_frac, seed=self.seed, device=dev)
        self.encoder_ = ae.encoder.cpu().eval()
        return self

    def transform(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        with torch.no_grad():
            return self.encoder_(torch.from_numpy(X)).numpy().astype(float)
