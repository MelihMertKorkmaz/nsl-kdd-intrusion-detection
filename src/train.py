"""Shared mini-batch training loop with early stopping on validation loss."""
import copy
import random

import numpy as np
import torch
from torch import nn

from . import config
from .models import MLP, Autoencoder


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batches(n, batch_size, rng):
    idx = rng.permutation(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def fit(model, loss_fn, X_tr, T_tr, X_val, T_val, lr, batch_size, max_epochs, patience,
        seed, verbose=False):
    """Train `model` so that model(X) matches target T. Returns loss history.

    The weights from the epoch with the lowest validation loss are restored at the end.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    X_tr, T_tr = torch.as_tensor(X_tr), torch.as_tensor(T_tr)
    X_val, T_val = torch.as_tensor(X_val), torch.as_tensor(T_val)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": []}
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(max_epochs):
        model.train()
        total = 0.0
        for b in _batches(len(X_tr), batch_size, rng):
            opt.zero_grad()
            loss = loss_fn(model(X_tr[b]), T_tr[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(X_val), T_val).item()
        history["train_loss"].append(total / len(X_tr))
        history["val_loss"].append(val)
        if verbose:
            print(f"  epoch {epoch + 1:3d}  train {history['train_loss'][-1]:.5f}  val {val:.5f}")
        if val < best - 1e-6:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    return history


def train_mlp(ds, seed, max_epochs=None, verbose=False, **overrides):
    """`overrides` replace entries of config.MLP (e.g. hidden=(64,), dropout=0.0)."""
    cfg = {**config.MLP, **overrides}
    if max_epochs:
        cfg["max_epochs"] = max_epochs
    set_seed(seed)
    model = MLP(ds.fit.X.shape[1], cfg["hidden"], cfg["dropout"])
    # Class weighting: weight attacks by n_normal / n_attack (computed on the fit split).
    pos_weight = torch.tensor((ds.fit.y == 0).sum() / (ds.fit.y == 1).sum(), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    y_fit, y_val = ds.fit.y.astype(np.float32), ds.val.y.astype(np.float32)
    hist = fit(model, loss_fn, ds.fit.X, y_fit, ds.val.X, y_val, cfg["lr"], cfg["batch_size"],
               cfg["max_epochs"], cfg["patience"], seed, verbose)
    return model, hist


def train_autoencoder(ds, seed, max_epochs=None, verbose=False, **overrides):
    """Trained and early-stopped on *normal* traffic only (fit / validation normal rows).

    `overrides` replace entries of config.AE (e.g. bottleneck=8)."""
    cfg = {**config.AE, **overrides}
    if max_epochs:
        cfg["max_epochs"] = max_epochs
    set_seed(seed)
    model = Autoencoder(ds.fit.X.shape[1], cfg["hidden"], cfg["bottleneck"])
    X_fit_n = ds.fit.X[ds.fit.y == 0]
    X_val_n = ds.val.X[ds.val.y == 0]
    hist = fit(model, nn.BCELoss(), X_fit_n, X_fit_n, X_val_n, X_val_n, cfg["lr"],
               cfg["batch_size"], cfg["max_epochs"], cfg["patience"], seed, verbose)
    return model, hist
