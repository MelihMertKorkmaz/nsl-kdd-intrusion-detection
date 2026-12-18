"""ANN-1 (supervised MLP) and ANN-2 (autoencoder) plus the conventional baseline."""
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from . import config


class MLP(nn.Module):
    """122 -> 64 -> 32 -> 1. Returns logits; the sigmoid lives inside BCEWithLogitsLoss."""

    def __init__(self, n_in, hidden=(64, 32), dropout=0.3):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, X):
        self.eval()
        return torch.sigmoid(self(torch.as_tensor(X))).numpy()

    @torch.no_grad()
    def logits(self, X):
        """Raw output before the sigmoid. Same ranking as predict_proba, but a float32 sigmoid
        rounds to exactly 1.0 for logits above ~17, which creates artificial ties between the
        most confident rows. Thresholds and rankings therefore use logits
        (probability 0.5 <=> logit 0)."""
        self.eval()
        return self(torch.as_tensor(X)).double().numpy()


class Autoencoder(nn.Module):
    """122 -> 64 -> 32 -> 16 -> 32 -> 64 -> 122 with a sigmoid output in [0, 1]."""

    def __init__(self, n_in, hidden=(64, 32), bottleneck=16):
        super().__init__()
        enc, prev = [], n_in
        for h in (*hidden, bottleneck):
            enc += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec = []
        for h in reversed(hidden):
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec += [nn.Linear(prev, n_in), nn.Sigmoid()]
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    @torch.no_grad()
    def scores(self, X, kind="kl"):
        """Per-sample anomaly score (higher = more anomalous).

        kind="kl":  per-feature BCE minus the entropy of the target value, averaged.
                    BCE(x, x_hat) = H(x) + KL(x || x_hat); H(x) does not depend on the model
                    but is non-zero for numeric values strictly inside (0, 1), so removing it
                    gives a score that is exactly 0 for a perfect reconstruction and treats
                    one-hot and numeric features on the same scale. Training still uses
                    plain BCE (same gradients).
        kind="mse": mean squared error, reported as a robustness check.
        """
        self.eval()
        if kind == "mse":
            x = torch.as_tensor(X)
            x_hat = self(x).clamp(1e-7, 1 - 1e-7)
            return ((x - x_hat) ** 2).mean(1).numpy()
        return self.feature_errors(X).mean(1)

    @torch.no_grad()
    def feature_errors(self, X):
        """Per-feature reconstruction error, shape (rows, 122): BCE minus target entropy.

        The anomaly score is the row mean of this matrix, so each column shows how much
        one feature contributes to a connection being flagged.
        """
        self.eval()
        x = torch.as_tensor(X)
        x_hat = self(x).clamp(1e-7, 1 - 1e-7)
        bce = F.binary_cross_entropy(x_hat, x, reduction="none")
        xc = x.clamp(1e-7, 1 - 1e-7)
        entropy = -(x * torch.log(xc) + (1 - x) * torch.log(1 - xc))
        return (bce - entropy).clamp(min=0).numpy()


def n_parameters(model):
    """Number of trainable weights and biases in a PyTorch model."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def make_rf(seed=config.SEED):
    return RandomForestClassifier(random_state=seed, **config.RF)
