"""Paths and hyperparameters, kept in one place so every model sees the same setup."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

TRAIN_FILE = RAW_DIR / "KDDTrain+.txt"
TEST_FILE = RAW_DIR / "KDDTest+.txt"
TEST21_FILE = RAW_DIR / "KDDTest-21.txt"

SEED = 42
SEEDS = [42, 43, 44]          # neural nets are trained once per seed
VAL_SIZE = 0.15               # carved from KDDTrain+, stratified on the binary label

# ANN-1: supervised MLP
MLP = dict(hidden=(64, 32), dropout=0.3, lr=1e-3, batch_size=256,
           max_epochs=100, patience=10)

# ANN-2: autoencoder trained on normal traffic only
AE = dict(hidden=(64, 32), bottleneck=16, lr=1e-3, batch_size=256,
          max_epochs=200, patience=10)   # still improving at epoch 100 in the first run
AE_PERCENTILES = (95.0, 99.0)   # thresholds from validation *normal* scores

# Conventional ML baseline
RF = dict(n_estimators=100, class_weight="balanced", n_jobs=-1)

# Architecture sensitivity (section 15 of the notebook). The first entry of each family is the
# configuration from the proposal; the others change one design choice at a time.
MLP_VARIANTS = {
    "64-32, dropout 0.3 (main)": dict(hidden=(64, 32), dropout=0.3),
    "64-32, no dropout": dict(hidden=(64, 32), dropout=0.0),
    "64, dropout 0.3 (1 hidden layer)": dict(hidden=(64,), dropout=0.3),
    "128-64, dropout 0.3 (wider)": dict(hidden=(128, 64), dropout=0.3),
}
AE_VARIANTS = {
    "bottleneck 16 (main)": dict(bottleneck=16),
    "bottleneck 8": dict(bottleneck=8),
    "bottleneck 32": dict(bottleneck=32),
}

# Autoencoder interpretation: attack types shown individually (largest or most instructive).
EXPLAIN_LABELS = ["neptune", "smurf", "ipsweep", "mscan", "apache2", "processtable", "mailbomb",
                  "guess_passwd", "warezmaster", "httptunnel", "snmpguess"]

# Validation with held-out attack types (section 18 of the notebook). One training attack type
# per category is removed from training and used as "unseen" attacks during validation, to test
# whether such a validation set predicts test performance better than the ordinary one.
# Not the largest type of each category (neptune is 70% of DoS), but each has enough rows.
HOLDOUT_LABELS = ["back", "satan", "warezclient", "buffer_overflow"]

# Robustness check (end of section 18): other choices of held-out types, one per category.
# The four Probe types are each held out once; neptune is never held out (70% of DoS).
HOLDOUT_SETS = {
    "A (main)": HOLDOUT_LABELS,
    "B": ["smurf", "ipsweep", "guess_passwd", "rootkit"],
    "C": ["teardrop", "portsweep", "warezmaster", "loadmodule"],
    "D": ["pod", "nmap", "imap", "perl"],
}
