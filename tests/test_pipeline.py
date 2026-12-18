"""Checks that the pipeline does what the README and notebook claim, above all: no leakage.

Run from the project root, either with plain Python or with pytest if it is installed:

    python -m tests.test_pipeline
    python -m pytest tests

Takes about half a minute (it loads the full dataset and trains tiny models on 5% of it).
"""
import numpy as np
import pandas as pd

from src import config, data
from src import evaluate as ev

_CACHE = {}


def full():
    if "full" not in _CACHE:
        _CACHE["full"] = data.load_dataset()
    return _CACHE["full"]


def test_row_counts_and_split_sizes():
    ds = full()
    assert len(ds.fit.y) + len(ds.val.y) == 125_973
    assert len(ds.test.y) == 22_544 and len(ds.test21.y) == 11_850
    assert abs(len(ds.val.y) / 125_973 - config.VAL_SIZE) < 0.001
    # stratified: the attack share is the same in fit and validation
    assert abs(ds.fit.y.mean() - ds.val.y.mean()) < 0.001


def test_122_features_all_in_unit_interval():
    ds = full()
    for name in ("fit", "val", "test", "test21"):
        X = getattr(ds, name).X
        assert X.shape[1] == 122 == len(ds.prep.feature_names)
        assert np.isfinite(X).all() and X.min() >= 0 and X.max() <= 1


def test_scaler_fitted_on_fit_split_only():
    """The min-max statistics equal those of the fit rows, not of fit + validation or test."""
    ds = full()
    fit_num = ds.prep._numeric(ds.fit.df)
    assert ds.prep.n_fit_rows == len(ds.fit.df)
    assert np.allclose(ds.prep.scaler.data_min_, fit_num.min(0))
    assert np.allclose(ds.prep.scaler.data_max_, fit_num.max(0))
    # Fit rows land exactly in [0, 1] without clipping; the max of each column is 1 (or 0 if constant).
    num = ds.fit.X[:, :len(data.NUMERIC)]
    assert np.allclose(num.max(0)[fit_num.max(0) > fit_num.min(0)], 1.0)


def test_one_hot_vocabulary_comes_from_training_file():
    ds = full()
    train = data.load_raw(config.TRAIN_FILE)
    for col, cats in zip(data.CATEGORICAL, ds.prep.ohe.categories_):
        assert set(cats) == set(train[col].unique())
    # a test row with an unknown category value is encoded as all zeros for that feature
    test = data.load_raw(config.TEST_FILE)
    unknown = set(test["service"]) - set(train["service"])
    if unknown:
        row = test[test["service"].isin(unknown)].head(1)
        cols = [i for i, f in enumerate(ds.prep.feature_names) if f.startswith("service_")]
        assert ds.prep.transform(row)[0, cols].sum() == 0


def test_every_label_mapped_and_unseen_types_flagged():
    ds = full()
    seen = set(data.load_raw(config.TRAIN_FILE)["label"])
    unseen_types = set(ds.test.df.loc[ds.test.df["is_unseen"], "label"])
    assert unseen_types and not unseen_types & seen
    assert not ds.test.df.loc[ds.test.df["binary"] == 0, "is_unseen"].any()
    assert set(ds.test.df["category"]) <= set(data.CATEGORIES)


def test_holdout_types_absent_from_training():
    ds = data.load_dataset(holdout_labels=config.HOLDOUT_LABELS)
    for name in ("fit", "val"):
        assert not getattr(ds, name).df["label"].isin(config.HOLDOUT_LABELS).any()
    assert set(ds.holdout.df["label"]) == set(config.HOLDOUT_LABELS)
    assert ds.prep.n_fit_rows == len(ds.fit.df)


def test_far_threshold_never_exceeds_target_with_ties():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 101, 5000) / 100          # Random-Forest-like ties
    for far in (0.01, 0.02, 0.05, 0.1):
        t = ev.far_threshold(scores, far)
        assert np.mean(scores >= t) <= far


def test_percentile_threshold_flags_expected_share():
    scores = np.random.default_rng(1).exponential(size=20_000)
    t = ev.percentile_threshold(scores, 95)
    assert abs(np.mean(scores >= t) - 0.05) < 0.001


def test_thresholds_do_not_depend_on_test_data():
    """Train everything twice: once normally, once with both test sets replaced by random noise.

    If any model, threshold or early-stopping decision used test data, something would change.
    """
    import run_all
    from src import train

    def thresholds(ds):
        runs, *_ = run_all.train_all(ds, seeds=[42], max_epochs=2)
        return {name: thr for name, (fn, thr) in runs[42].items()}

    ds = data.load_dataset(frac=0.05)
    before = thresholds(ds)
    rng = np.random.default_rng(0)
    ds.test.X = rng.random(ds.test.X.shape, dtype=np.float32)
    ds.test21.X = rng.random(ds.test21.X.shape, dtype=np.float32)
    ds.test.y = rng.integers(0, 2, len(ds.test.y))
    after = thresholds(ds)
    assert before.keys() == after.keys()
    for k in before:
        assert before[k] == after[k], k


def test_autoencoder_score_is_zero_for_perfect_reconstruction():
    """The KL score subtracts the target entropy, so a perfect reconstruction scores 0."""
    import torch
    from src.models import Autoencoder
    ae = Autoencoder(122)
    x = np.random.default_rng(2).random((5, 122)).astype(np.float32)
    x[:, 38:] = (x[:, 38:] > 0.5)                       # one-hot-like columns
    ae.forward = lambda X: torch.as_tensor(x)            # pretend the output equals the input
    errors = ae.feature_errors(x)
    assert np.abs(errors).max() < 1e-4


if __name__ == "__main__":
    import sys
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, f in tests:
        try:
            f()
            print(f"PASS  {name}")
        except Exception as e:                           # noqa: BLE001 - report every failure
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
