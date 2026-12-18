"""Loading, labelling, splitting and preprocessing NSL-KDD.

Leakage rules enforced here:
  * every statistic (min/max for scaling) is fitted on the *fit* split only;
  * validation and test data are only ever passed through `transform`;
  * the one-hot vocabulary is the set of category values seen in KDDTrain+ (no labels, no
    statistics, no test data), so the feature dimension is fixed at 122 regardless of the
    random split. Unknown values in test data are encoded as all-zeros.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from . import config

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
COLUMNS = FEATURES + ["label", "difficulty"]

CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

# Unbounded counters with heavy right tails: compressed with log1p before min-max scaling,
# otherwise a few huge values (src_bytes reaches ~1.4e9) squash everything else to ~0.
LOG_COLUMNS = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "count", "srv_count",
    "dst_host_count", "dst_host_srv_count",
]

# Attack name -> category. Includes the attack types that only appear in the test sets.
ATTACK_CATEGORY = {
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "mailbomb": "DoS", "processtable": "DoS",
    "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L", "phf": "R2L",
    "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L", "sendmail": "R2L",
    "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "httptunnel": "R2L", "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}
CATEGORIES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def load_raw(path) -> pd.DataFrame:
    """Read one NSL-KDD .txt file and add `binary`, `category` columns."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df = df.drop(columns="difficulty")
    df["label"] = df["label"].str.strip()
    unknown = set(df["label"]) - set(ATTACK_CATEGORY) - {"normal"}
    if unknown:
        raise ValueError(f"Unmapped attack labels in {path}: {sorted(unknown)}")
    df["binary"] = (df["label"] != "normal").astype(int)
    df["category"] = df["label"].map(ATTACK_CATEGORY).fillna("Normal")
    return df


class Preprocessor:
    """One-hot for categoricals, log1p + min-max for numerics, clipped to [0, 1].

    Every output value lies in [0, 1], which is what makes a sigmoid output and per-feature
    binary cross-entropy a valid reconstruction loss for the autoencoder.
    """

    def __init__(self, vocabulary: dict, log_transform: bool = True):
        self.log_transform = log_transform
        self.ohe = OneHotEncoder(categories=[vocabulary[c] for c in CATEGORICAL],
                                 handle_unknown="ignore", sparse_output=False)
        self.scaler = MinMaxScaler()
        self.fitted = False

    def _numeric(self, df):
        x = df[NUMERIC].astype(float).copy()
        if self.log_transform:
            x[LOG_COLUMNS] = np.log1p(x[LOG_COLUMNS].clip(lower=0))
        return x.to_numpy()

    def fit(self, df_fit):
        self.ohe.fit(df_fit[CATEGORICAL])
        self.scaler.fit(self._numeric(df_fit))
        self.fitted = True
        self.n_fit_rows = len(df_fit)
        return self

    def transform(self, df) -> np.ndarray:
        assert self.fitted, "fit() on the fit split first"
        num = np.clip(self.scaler.transform(self._numeric(df)), 0.0, 1.0)
        cat = self.ohe.transform(df[CATEGORICAL])
        return np.hstack([num, cat]).astype(np.float32)

    @property
    def feature_names(self):
        return NUMERIC + list(self.ohe.get_feature_names_out(CATEGORICAL))

    @property
    def parent_features(self):
        """Original feature behind each of the 122 columns (service_http -> service)."""
        parents = list(NUMERIC)
        for col, cats in zip(CATEGORICAL, self.ohe.categories_):
            parents += [col] * len(cats)
        return parents


@dataclass
class Split:
    X: np.ndarray
    y: np.ndarray
    df: pd.DataFrame          # original rows (label, category, is_unseen) for analysis


@dataclass
class Dataset:
    fit: Split
    val: Split
    test: Split
    test21: Split
    prep: Preprocessor
    holdout: Split | None = None   # attack types removed from training (see load_dataset)


def load_dataset(seed: int = config.SEED, frac: float = 1.0, log_transform: bool = True,
                 holdout_labels=()) -> Dataset:
    """Full pipeline. `frac` < 1 subsamples every split (stratified) for quick smoke runs.

    `log_transform=False` drops the log1p step (plain min-max scaling, as in the proposal);
    used only for the preprocessing ablation.

    `holdout_labels` removes those attack types from the fit and validation splits and returns
    all their KDDTrain+ rows as `ds.holdout`: attack types the models never see, taken from the
    training file only, so they can act as "unseen" attacks during validation. The preprocessor
    is then fitted without them as well. The test sets are unchanged."""
    train = load_raw(config.TRAIN_FILE)
    test = load_raw(config.TEST_FILE)
    test21 = load_raw(config.TEST21_FILE)

    # Attack types never seen in training -> direct test of generalisation to new attacks.
    seen = set(train["label"])
    for df in (test, test21):
        df["is_unseen"] = (df["binary"] == 1) & ~df["label"].isin(seen)
    train["is_unseen"] = False

    vocabulary = {c: sorted(train[c].unique()) for c in CATEGORICAL}

    if frac < 1.0:
        def sub(d):
            return d.groupby("binary", group_keys=False).sample(frac=frac, random_state=seed)
        train, test, test21 = sub(train), sub(test), sub(test21)

    fit_df, val_df = train_test_split(train, test_size=config.VAL_SIZE,
                                      stratify=train["binary"], random_state=seed)
    held = None
    if holdout_labels:
        is_held = lambda d: d["label"].isin(holdout_labels)
        held = train[is_held(train)]
        fit_df, val_df = fit_df[~is_held(fit_df)], val_df[~is_held(val_df)]

    prep = Preprocessor(vocabulary, log_transform).fit(fit_df)
    make = lambda d: Split(prep.transform(d), d["binary"].to_numpy(), d.reset_index(drop=True))
    ds = Dataset(make(fit_df), make(val_df), make(test), make(test21), prep,
                 make(held) if held is not None else None)

    for name in ("fit", "val", "test", "test21") + (("holdout",) if held is not None else ()):
        X = getattr(ds, name).X
        assert X.shape[1] == 122, f"{name}: expected 122 features, got {X.shape[1]}"
        assert not np.isnan(X).any() and X.min() >= 0 and X.max() <= 1, name
    assert prep.n_fit_rows == len(fit_df)
    return ds


def summary(ds: Dataset) -> pd.DataFrame:
    """Row counts per split and category, plus the attack share."""
    rows = {}
    for name in ("fit", "val", "test", "test21"):
        df = getattr(ds, name).df
        counts = df["category"].value_counts().reindex(CATEGORIES, fill_value=0)
        rows[name] = {**counts.to_dict(), "total": len(df),
                      "attack_share": round(df["binary"].mean(), 3),
                      "unseen_attacks": int(df["is_unseen"].sum())}
    return pd.DataFrame(rows).T
