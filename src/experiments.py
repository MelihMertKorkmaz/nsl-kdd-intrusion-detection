"""Extra experiments: interpretation, architecture sensitivity, preprocessing ablation, cost.

Every model here is trained and thresholded exactly like the main models (same splits, same
early stopping, AE threshold = 95th percentile of validation normal scores, classifiers at
probability 0.5), so the numbers are directly comparable with the main tables.
"""
import time

import numpy as np
import pandas as pd

from . import config, data, models, train
from . import evaluate as ev


# --------------------------------------------------------------------------- shared helpers
def fit_and_score(ds, kind, seed, max_epochs=None, **overrides):
    """Train one model and return (score_fn, threshold, info) at its main operating point."""
    t0 = time.perf_counter()
    if kind == "MLP":
        m, h = train.train_mlp(ds, seed, max_epochs, **overrides)
        fn, thr = m.logits, 0.0                       # logit 0 <=> probability 0.5
        info = {"parameters": models.n_parameters(m), "best_epoch": h["best_epoch"]}
    elif kind == "Autoencoder":
        m, h = train.train_autoencoder(ds, seed, max_epochs, **overrides)
        fn = m.scores
        thr = ev.percentile_threshold(fn(ds.val.X[ds.val.y == 0]), 95)
        info = {"parameters": models.n_parameters(m), "best_epoch": h["best_epoch"]}
    else:
        m = models.make_rf(seed).fit(ds.fit.X, ds.fit.y)
        fn, thr = (lambda X, m=m: m.predict_proba(X)[:, 1]), 0.5
        info = {"parameters": int(sum(e.tree_.node_count for e in m.estimators_))}
    info["train_seconds"] = time.perf_counter() - t0
    return fn, thr, info


def operating_metrics(ds, fn, thr):
    """Compact metric set used by the sensitivity and ablation tables."""
    out = {}
    v = ds.val
    sv = fn(v.X)
    out["val_auc_pr"] = ev.binary_metrics(v.y, sv, thr)["auc_pr"]
    out["val_f1"] = ev.binary_metrics(v.y, sv, thr)["f1"]
    t = ds.test
    s = fn(t.X)
    m = ev.binary_metrics(t.y, s, thr)
    g = ev.detection_by_group(t.df, (s >= thr).astype(int))
    out.update(test_f1=m["f1"], test_auc_pr=m["auc_pr"], test_recall=m["recall"],
               test_far=m["false_alarm_rate"], R2L=g["R2L"], U2R=g["U2R"],
               unseen=g["unseen_attacks"])
    # Detection at an equal 5% false-alarm rate on KDDTest+ (evaluation device, see analysis.py).
    thr5 = ev.far_threshold(s[t.y == 0], 0.05)
    pred5 = (s >= thr5).astype(int)
    out["detect_at_5pct_far"] = pred5[t.y == 1].mean()
    out["unseen_at_5pct_far"] = pred5[t.df["is_unseen"].to_numpy()].mean()
    return out


def mean_over_seeds(df, keys):
    return df.drop(columns="seed").groupby(keys, sort=False).mean()


# --------------------------------------------------------------------------- 1. interpretation
def ae_feature_shares(ds, ae_fn_model, threshold, split="test"):
    """Share of the autoencoder's anomaly score coming from each of the 41 original features.

    One-hot columns are summed back into their parent feature (service_http -> service).
    Rows: groups of test connections (normal passed / normal false alarm / selected attack
    types / categories). Values: mean share of the score, so each row sums to 1.
    """
    sp = getattr(ds, split)
    E = ae_fn_model.feature_errors(sp.X)
    per_feature = pd.DataFrame(E, columns=ds.prep.parent_features).T.groupby(level=0, sort=False).sum().T
    share = per_feature.div(per_feature.sum(1) + 1e-12, axis=0)
    flagged = ae_fn_model.scores(sp.X) >= threshold
    df = sp.df
    groups = {
        "Normal, passed": (df["binary"] == 0).to_numpy() & ~flagged,
        "Normal, false alarm": (df["binary"] == 0).to_numpy() & flagged,
    }
    for lab in config.EXPLAIN_LABELS:
        groups[lab] = (df["label"] == lab).to_numpy()
    for cat in ("DoS", "Probe", "R2L", "U2R"):
        groups[f"all {cat}"] = (df["category"] == cat).to_numpy()
    table = pd.DataFrame({k: share[m].mean() for k, m in groups.items() if m.any()}).T
    n = pd.Series({k: int(m.sum()) for k, m in groups.items() if m.any()}, name="n")
    detected = pd.Series({k: flagged[m].mean() for k, m in groups.items() if m.any()}, name="flagged")
    top = table.apply(lambda r: ", ".join(f"{f} {v:.0%}" for f, v in r.nlargest(3).items()), axis=1)
    summary = pd.concat([n, detected, top.rename("top 3 features (share of score)")], axis=1)
    return summary, table


def rf_importance(forests, prep):
    """Mean decrease in Gini impurity per original feature (one-hot columns summed), mean over seeds."""
    imps = []
    for rf in forests:
        s = pd.Series(rf.feature_importances_, index=prep.parent_features)
        imps.append(s.groupby(level=0, sort=False).sum())
    return pd.concat(imps, axis=1).mean(1).sort_values(ascending=False).rename("importance")


# --------------------------------------------------------------------------- 2. sensitivity
def architecture_sensitivity(ds, seeds, max_epochs=None):
    """Each MLP / AE variant trained with every seed, scored like the main models."""
    rows = []
    for kind, variants in (("MLP", config.MLP_VARIANTS), ("Autoencoder", config.AE_VARIANTS)):
        for name, overrides in variants.items():
            for seed in seeds:
                print(f"  sensitivity: {kind} {name}, seed {seed}", flush=True)
                fn, thr, info = fit_and_score(ds, kind, seed, max_epochs, **overrides)
                rows.append({"model": kind, "variant": name, "seed": seed, **info,
                             **operating_metrics(ds, fn, thr)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 3. log1p ablation
def squash_table(ds_log, ds_plain):
    """How strongly plain min-max squashes the heavy-tailed counters (fit split).

    For each log-transformed feature: median of its non-zero scaled values, with and without
    log1p. A median near 0 means the feature is almost constant for the network.
    """
    rows = []
    for name, ds in (("log1p + min-max", ds_log), ("min-max only", ds_plain)):
        idx = {f: i for i, f in enumerate(ds.prep.feature_names)}
        for f in data.LOG_COLUMNS:
            x = ds.fit.X[:, idx[f]]
            nz = x[ds.fit.df[f].to_numpy() > 0]
            rows.append({"feature": f, "preprocessing": name,
                         "median of non-zero values": float(np.median(nz)) if len(nz) else np.nan})
    t = pd.DataFrame(rows).pivot(index="feature", columns="preprocessing",
                                 values="median of non-zero values")
    return t.loc[data.LOG_COLUMNS]


def log_ablation(ds_log, seeds, max_epochs=None, frac=1.0):
    """Same models and seeds, trained on plain min-max inputs vs. log1p + min-max inputs."""
    ds_plain = data.load_dataset(frac=frac, log_transform=False)
    rows = []
    for prep_name, ds in (("log1p + min-max (main)", ds_log), ("min-max only (proposal)", ds_plain)):
        for kind in ("MLP", "Autoencoder", "Random Forest"):
            for seed in seeds:
                print(f"  ablation: {kind}, {prep_name}, seed {seed}", flush=True)
                fn, thr, info = fit_and_score(ds, kind, seed, max_epochs)
                rows.append({"model": kind, "preprocessing": prep_name, "seed": seed,
                             "best_epoch": info.get("best_epoch", np.nan),
                             **operating_metrics(ds, fn, thr)})
    return pd.DataFrame(rows), squash_table(ds_log, ds_plain)


# --------------------------------------------------------------------------- 4. cost
def cost_table(ds, fitted, timings, runs, seed):
    """Model size, training time and prediction time.

    fitted: {seed: {"MLP": mlp, "Autoencoder": ae, "Random Forest": rf}}
    timings: {seed: {family: seconds}}
    Prediction time is measured once (one seed) on all of KDDTest+.
    """
    from .analysis import MAIN
    rows = []
    n_test = len(ds.test.X)
    for fam, name in MAIN.items():
        m = fitted[seed][fam]
        if fam == "Random Forest":
            size = int(sum(e.tree_.node_count for e in m.estimators_))
            unit = "tree nodes"
        else:
            size, unit = models.n_parameters(m), "weights"
        fn = runs[seed][name][0]
        fn(ds.test.X[:1000])                          # warm-up
        t0 = time.perf_counter()
        fn(ds.test.X)
        pred = time.perf_counter() - t0
        train_s = [timings[s][fam] for s in timings]
        rows.append({"model": fam, "size": size, "size unit": unit,
                     "train seconds (mean)": float(np.mean(train_s)),
                     "train seconds (std)": float(np.std(train_s, ddof=1)) if len(train_s) > 1 else 0.0,
                     "predict seconds, KDDTest+": pred,
                     "ms per 1,000 connections": pred / n_test * 1e6})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 5. held-out validation
def holdout_validation(seeds, max_epochs=None, frac=1.0, labels=None):
    """Would a validation set with *unseen* attack types have predicted the test results?

    The ordinary validation set comes from the same file and the same attack types as training,
    so every model looks nearly perfect on it (section 8). Here one attack type per category
    (config.HOLDOUT_LABELS) is removed from training entirely. Every model is retrained without
    them, with the usual rules, and then validated on

        "shifted validation" = ordinary validation rows + all rows of the held-out types,

    so the validation set now contains attacks the models never saw, as the test sets do.
    Everything still comes from KDDTrain+; the test sets are only used to check the prediction.

    Returns (one row per model and seed, detection per held-out type).
    """
    labels = list(labels or config.HOLDOUT_LABELS)
    ds = data.load_dataset(frac=frac, holdout_labels=labels)
    v, h, t = ds.val, ds.holdout, ds.test
    y_shift = np.r_[v.y, h.y]
    rows, per_type = [], []
    for kind in ("MLP", "Autoencoder", "Random Forest"):
        for seed in seeds:
            print(f"  held-out validation: {kind}, seed {seed}", flush=True)
            fn, thr, _ = fit_and_score(ds, kind, seed, max_epochs)
            sv, sh, st = fn(v.X), fn(h.X), fn(t.X)
            s_shift = np.r_[sv, sh]
            # Thresholds chosen on validation data only:
            thr5 = ev.far_threshold(sv[v.y == 0], 0.05)          # 5% of validation normal traffic
            thr_f1 = ev.best_f1_threshold(y_shift, s_shift)      # best F1 on shifted validation
            thr_f1_ord = ev.best_f1_threshold(v.y, sv)           # best F1 on ordinary validation
            m_val = ev.binary_metrics(v.y, sv, thr)
            m_shift = ev.binary_metrics(y_shift, s_shift, thr)
            m_test = ev.binary_metrics(t.y, st, thr)
            m_test_f1 = ev.binary_metrics(t.y, st, thr_f1)
            m_test_f1_ord = ev.binary_metrics(t.y, st, thr_f1_ord)
            type_rates = [np.mean(sh[(h.df["label"] == lab).to_numpy()] >= thr) for lab in labels
                          if (h.df["label"] == lab).any()]
            rows.append({
                "model": kind, "seed": seed,
                "val_f1 (ordinary)": m_val["f1"],
                "val_f1 (shifted)": m_shift["f1"],
                "held-out types detected": float(np.mean(sh >= thr)),
                "held-out detected (mean over types)": float(np.mean(type_rates)),
                "held-out detected @5% val FAR": float(np.mean(sh >= thr5)),
                "test_f1": m_test["f1"],
                "test_far": m_test["false_alarm_rate"],
                "test_f1 @shifted-val-F1 threshold": m_test_f1["f1"],
                "test_far @shifted-val-F1 threshold": m_test_f1["false_alarm_rate"],
                "test_f1 @ordinary-val-F1 threshold": m_test_f1_ord["f1"],
                "test_far @ordinary-val-F1 threshold": m_test_f1_ord["false_alarm_rate"],
            })
            for lab in labels:
                m = (h.df["label"] == lab).to_numpy()
                per_type.append({"model": kind, "seed": seed, "label": lab,
                                 "category": data.ATTACK_CATEGORY[lab], "n": int(m.sum()),
                                 "detected": float(np.mean(sh[m] >= thr)) if m.any() else np.nan})
    rows, per_type = pd.DataFrame(rows), pd.DataFrame(per_type)
    per_type = (per_type.groupby(["label", "category", "n", "model"], sort=False)["detected"].mean()
                .unstack("model").reindex(labels, level=0))
    return rows, per_type


def holdout_sets(seeds, max_epochs=None, frac=1.0, sets=None):
    """Repeat `holdout_validation` for several choices of held-out attack types.

    The first set in config.HOLDOUT_SETS is the main one (section 18); the others rotate through
    the remaining training attack types, one per category, so that every Probe type is held out
    once. Returns (one row per set, model and seed; detection per held-out type and set).
    """
    sets = sets or config.HOLDOUT_SETS
    rows, types = [], []
    for name, labels in sets.items():
        print(f"held-out set {name}: {', '.join(labels)}", flush=True)
        r, t = holdout_validation(seeds, max_epochs, frac, labels)
        rows.append(r.assign(set=name))
        types.append(t.reset_index().assign(set=name))
    rows = pd.concat(rows, ignore_index=True)
    rows.insert(0, "set", rows.pop("set"))
    types = pd.concat(types, ignore_index=True)
    types.insert(0, "set", types.pop("set"))
    return rows, types


def holdout_ranking(rows):
    """Per held-out set: does each validation set rank the three models like the test set does?

    Rankings use the mean over seeds of F1 at each model's main operating point. The test ranking
    is that of the *retrained* models (trained without the held-out types) on KDDTest+.
    """
    m = rows.drop(columns="seed").groupby(["set", "model"], sort=False).mean()
    out = []
    for name, g in m.groupby(level="set", sort=False):
        g = g.droplevel("set")
        order = lambda col: " > ".join(g[col].sort_values(ascending=False).index)
        o_ord, o_shift, o_test = order("val_f1 (ordinary)"), order("val_f1 (shifted)"), order("test_f1")
        out.append({"set": name, "ordinary validation": o_ord, "shifted validation": o_shift,
                    "KDDTest+": o_test, "ordinary matches test": o_ord == o_test,
                    "shifted matches test": o_shift == o_test})
    return pd.DataFrame(out).set_index("set")
