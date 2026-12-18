"""Run the whole experiment: data -> RF, MLP, autoencoder (3 seeds) -> tables and figures.

    python run_all.py            # full run incl. extra experiments, ~15 minutes on a laptop CPU
    python run_all.py --no-extra # main results only, ~2 minutes
    python run_all.py --quick    # 10% of the data, 3 epochs, 1 seed: smoke test

Outputs go to results/: metrics.csv (every model/variant/split/seed), metrics_summary.csv
(mean ± std over seeds), per_category.csv, ae_threshold_sweep.csv and figures/*.png, plus the
follow-up analyses: matched_far*.csv, attack_types_test.csv, per_category_ci.csv,
false_alarm_cost.csv, false_alarms_by_service.csv and significance_*.csv, and (unless --no-extra)
the extra experiments of notebook sections 14-18.
The test sets are used only after every model and threshold is fixed.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from src import analysis as an
from src import config, data, models, plots, train
from src import experiments as ex
from src import evaluate as ev

SPLITS = ("test", "test21")
METRICS = ["precision", "recall", "f1", "auc_pr", "roc_auc", "accuracy", "false_alarm_rate"]


def train_all(ds, seeds, max_epochs=None, verbose=False):
    """Fit every model and fix every threshold using fit/validation data only.

    Returns {seed: {variant name: (score_fn, threshold)}}, training histories, the fitted
    models {seed: {family: model}} and training times {seed: {family: seconds}}.
    """
    runs, histories, fitted, timings = {}, {}, {}, {}
    for seed in seeds:
        print(f"seed {seed}: Random Forest", flush=True)
        t0 = time.perf_counter()
        rf = models.make_rf(seed).fit(ds.fit.X, ds.fit.y)
        t_rf = time.perf_counter() - t0
        rf_score = lambda X, rf=rf: rf.predict_proba(X)[:, 1]

        print(f"seed {seed}: MLP", flush=True)
        t0 = time.perf_counter()
        mlp, h_mlp = train.train_mlp(ds, seed, max_epochs, verbose)
        t_mlp = time.perf_counter() - t0
        mlp_score = mlp.logits          # MLP thresholds live in logit space: p = 0.5 <=> logit 0
        mlp_thr = ev.best_f1_threshold(ds.val.y, mlp_score(ds.val.X))

        print(f"seed {seed}: Autoencoder", flush=True)
        t0 = time.perf_counter()
        ae, h_ae = train.train_autoencoder(ds, seed, max_epochs, verbose)
        t_ae = time.perf_counter() - t0
        val_normal = ds.val.X[ds.val.y == 0]
        variants = {
            "Random Forest @0.5": (rf_score, 0.5),
            # Same threshold rule as the autoencoder: flag at most 5% of validation normal traffic.
            "Random Forest @p95": (rf_score, ev.far_threshold(rf_score(val_normal), 0.05)),
            "MLP @0.5": (mlp_score, 0.0),
            "MLP @val-F1": (mlp_score, mlp_thr),
            "MLP @p95": (mlp_score, ev.far_threshold(mlp_score(val_normal), 0.05)),
        }
        for kind, tag in (("kl", ""), ("mse", " (MSE score)")):
            fn = lambda X, ae=ae, kind=kind: ae.scores(X, kind)
            vn = fn(val_normal)
            for q in config.AE_PERCENTILES:
                variants[f"Autoencoder @p{q:g}{tag}"] = (fn, ev.percentile_threshold(vn, q))
            if not tag:
                variants["Autoencoder @val-F1"] = (fn, ev.best_f1_threshold(ds.val.y, fn(ds.val.X)))
        runs[seed] = variants
        histories[seed] = {"MLP": h_mlp, "Autoencoder": h_ae}
        fitted[seed] = {"MLP": mlp, "Autoencoder": ae, "Random Forest": rf}
        timings[seed] = {"MLP": t_mlp, "Autoencoder": t_ae, "Random Forest": t_rf}
        print(f"  MLP best epoch {h_mlp['best_epoch']}/{len(h_mlp['val_loss'])}, "
              f"AE best epoch {h_ae['best_epoch']}/{len(h_ae['val_loss'])}")
    return runs, histories, fitted, timings


def evaluate_all(ds, runs):
    """Score every frozen model/threshold on the validation and test sets."""
    rows, cat_rows = [], []
    for seed, variants in runs.items():
        for name, (fn, thr) in variants.items():
            for split in ("val", *SPLITS):
                s = getattr(ds, split)
                score = fn(s.X)
                m = ev.binary_metrics(s.y, score, thr)
                base = {"model": name, "split": split, "seed": seed, "threshold": thr}
                rows.append({**base, **m})
                cat_rows.append({**base, **ev.detection_by_group(s.df, (score >= thr).astype(int))})
    return pd.DataFrame(rows), pd.DataFrame(cat_rows)


def summarise(df, cols):
    """mean ± std over seeds, one row per (split, model)."""
    g = df.groupby(["split", "model"], sort=False)[cols]
    mean, std = g.mean(), g.std().fillna(0)
    return mean.round(4).astype(str) + " ± " + std.round(4).astype(str), mean


def make_figures(ds, runs, histories, seed):
    """Figures for one representative seed."""
    out = config.FIG_DIR
    out.mkdir(parents=True, exist_ok=True)
    v = runs[seed]
    plots.loss_curves(histories[seed], out / "loss_curves.png")
    main = {"MLP": "MLP @0.5", "Autoencoder": "Autoencoder @p95", "Random Forest": "Random Forest @0.5"}
    for split, label in (("test", "KDDTest+"), ("test21", "KDDTest-21")):
        s = getattr(ds, split)
        plots.pr_curves(s.y, {k: v[n][0](s.X) for k, n in main.items()},
                        f"Precision-recall, {label}", out / f"pr_{split}.png")
        plots.confusion_matrices(
            {n: ev.binary_metrics(s.y, v[n][0](s.X), v[n][1]) for n in main.values()},
            f"Confusion matrices, {label}", out / f"confusion_{split}.png")

    ae_fn = v["Autoencoder @p95"][0]
    vn = ae_fn(ds.val.X[ds.val.y == 0])
    percentiles = [80, 85, 90, 92.5, 95, 97, 98, 99, 99.5, 99.9]
    sweep = ev.threshold_sweep(ds.test.y, ae_fn(ds.test.X), vn, percentiles)
    sweep.to_csv(config.RESULTS_DIR / "ae_threshold_sweep.csv", index=False)
    plots.threshold_sensitivity(sweep, title="Autoencoder threshold sensitivity, KDDTest+",
                                path=out / "ae_threshold_sensitivity.png")
    plots.score_histograms(ae_fn(ds.test.X), ds.test.df, v["Autoencoder @p95"][1],
                           "Autoencoder scores by category, KDDTest+", out / "ae_score_hist.png")
    plt_close()


def plt_close():
    import matplotlib.pyplot as plt
    plt.close("all")


def run(quick=False, verbose=False, extra=True):
    seeds = config.SEEDS[:1] if quick else config.SEEDS
    ds = data.load_dataset(frac=0.1 if quick else 1.0)
    print(data.summary(ds).to_string(), "\n")

    max_epochs = 3 if quick else None
    runs, histories, fitted, timings = train_all(ds, seeds, max_epochs=max_epochs, verbose=verbose)
    metrics, per_cat = evaluate_all(ds, runs)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    per_cat.to_csv(config.RESULTS_DIR / "per_category.csv", index=False)
    summary, _ = summarise(metrics, METRICS)
    summary.to_csv(config.RESULTS_DIR / "metrics_summary.csv")
    groups = data.CATEGORIES + ["seen_attacks", "unseen_attacks"]
    cat_summary, cat_mean = summarise(per_cat, groups)
    cat_summary.to_csv(config.RESULTS_DIR / "per_category_summary.csv")
    with open(config.RESULTS_DIR / "histories.json", "w") as f:
        json.dump({str(s): h for s, h in histories.items()}, f)

    make_figures(ds, runs, histories, seeds[0])
    main = list(an.MAIN.values())
    plots.category_bars(cat_mean.loc["test"].loc[main], path=config.FIG_DIR / "per_category_test.png")
    plt_close()

    followup = follow_up_analyses(ds, runs, per_cat, cat_mean, metrics, seeds[0])
    more = extra_experiments(ds, runs, fitted, timings, seeds, max_epochs, quick) if extra else {}

    print("\n=== KDDTest+ (mean ± std over seeds) ===")
    print(summary.loc["test"][["precision", "recall", "f1", "auc_pr", "false_alarm_rate"]].to_string())
    print("\n=== KDDTest+ detection rate per category ===")
    print(cat_mean.loc["test"].round(3).to_string())
    print("\n=== KDDTest+ detection at equal false-alarm rate (mean over seeds) ===")
    print(followup["matched_far_summary"].loc["test"].round(3).to_string())
    print("\n=== False-alarm cost on KDDTest+ ===")
    print(followup["false_alarm_cost"].round(3).to_string(index=False))
    if more:
        print("\n=== Architecture sensitivity (mean over seeds) ===")
        print(more["sensitivity_summary"].round(3).to_string())
        print("\n=== log1p ablation (mean over seeds) ===")
        print(more["ablation_summary"].round(3).to_string())
        print("\n=== Cost ===")
        print(more["cost"].round(3).to_string(index=False))
        print("\n=== Validation with held-out attack types (mean over seeds) ===")
        print(more["holdout_summary"].round(3).to_string())
        print(more["holdout_types"].round(3).to_string())
        print(more["holdout_ranking"].to_string())
    return dict(ds=ds, runs=runs, histories=histories, fitted=fitted, metrics=metrics,
                per_category=per_cat, summary=summary, category_summary=cat_summary,
                **followup, **more)


def extra_experiments(ds, runs, fitted, timings, seeds, max_epochs, quick):
    """Interpretation, architecture sensitivity, log1p ablation, cost and validation with
    held-out attack types (notebook sections 14-18)."""
    out, fig = config.RESULTS_DIR, config.FIG_DIR
    seed = seeds[0]

    # 1. What drives the autoencoder's score, and what the forest looks at.
    ae = fitted[seed]["Autoencoder"]
    shares, share_table = ex.ae_feature_shares(ds, ae, runs[seed]["Autoencoder @p95"][1])
    shares.to_csv(out / "ae_feature_shares_summary.csv")
    share_table.round(4).to_csv(out / "ae_feature_shares.csv")
    plots.share_heatmap(share_table, title="Share of the autoencoder's anomaly score per feature, KDDTest+",
                        path=fig / "ae_feature_shares.png")
    imp = ex.rf_importance([fitted[s]["Random Forest"] for s in seeds], ds.prep)
    imp.round(4).to_csv(out / "rf_importance.csv")
    plots.importance_bars(imp, path=fig / "rf_importance.png")
    plt_close()

    # 2. Architecture sensitivity.
    sens = ex.architecture_sensitivity(ds, seeds, max_epochs)
    sens.to_csv(out / "sensitivity.csv", index=False)
    sens_summary = ex.mean_over_seeds(sens, ["model", "variant"])
    sens_summary.round(4).to_csv(out / "sensitivity_summary.csv")

    # 3. log1p ablation.
    abl, squash = ex.log_ablation(ds, seeds, max_epochs, frac=0.1 if quick else 1.0)
    abl.to_csv(out / "log_ablation.csv", index=False)
    abl_summary = ex.mean_over_seeds(abl, ["model", "preprocessing"])
    abl_summary.round(4).to_csv(out / "log_ablation_summary.csv")
    squash.round(6).to_csv(out / "log_squash.csv")

    # 4. Cost.
    cost = ex.cost_table(ds, fitted, timings, runs, seed)
    cost.round(4).to_csv(out / "cost.csv", index=False)

    # 5. Validation with held-out attack types: the main set (A) and three other choices.
    hs, hs_types = ex.holdout_sets(seeds, max_epochs, frac=0.1 if quick else 1.0)
    hs.to_csv(out / "holdout_sets.csv", index=False)
    hs_summary = ex.mean_over_seeds(hs, ["set", "model"])
    hs_summary.round(4).to_csv(out / "holdout_sets_summary.csv")
    hs_types.round(4).to_csv(out / "holdout_sets_types.csv", index=False)
    hs_ranking = ex.holdout_ranking(hs)
    hs_ranking.to_csv(out / "holdout_sets_ranking.csv")
    main_set = next(iter(config.HOLDOUT_SETS))
    hv = hs[hs["set"] == main_set].drop(columns="set")
    hv.to_csv(out / "holdout_validation.csv", index=False)
    hv_summary = ex.mean_over_seeds(hv, ["model"])
    hv_summary.round(4).to_csv(out / "holdout_validation_summary.csv")
    hv_types = (hs_types[hs_types["set"] == main_set].drop(columns="set")
                .set_index(["label", "category", "n"]))
    hv_types.round(4).to_csv(out / "holdout_types.csv")
    return dict(ae_feature_shares=shares, ae_feature_share_table=share_table, rf_importance=imp,
                sensitivity=sens, sensitivity_summary=sens_summary, ablation=abl,
                ablation_summary=abl_summary, log_squash=squash, cost=cost,
                holdout_validation=hv, holdout_summary=hv_summary, holdout_types=hv_types,
                holdout_sets=hs, holdout_sets_summary=hs_summary, holdout_sets_types=hs_types,
                holdout_ranking=hs_ranking)


def follow_up_analyses(ds, runs, per_cat, cat_mean, metrics, seed):
    """Equal-FAR comparison, per-attack-type table, confidence intervals, false-alarm cost,
    significance tests."""
    out = config.RESULTS_DIR
    cache = an.score_cache(ds, runs)

    mf = an.matched_far(ds, runs, cache)
    mf.to_csv(out / "matched_far.csv", index=False)
    mf_summary = mf.drop(columns="seed").groupby(["split", "target_far", "model"], sort=False).mean()
    mf_summary.round(4).to_csv(out / "matched_far_summary.csv")

    types = an.attack_type_table(ds, runs, cache)
    types.round(4).to_csv(out / "attack_types_test.csv")

    ci = an.category_ci(cat_mean, per_cat)
    ci.round(4).to_csv(out / "per_category_ci.csv", index=False)

    _, mean = summarise(metrics, METRICS)
    cost = an.false_alarm_cost(mean)
    cost.round(4).to_csv(out / "false_alarm_cost.csv", index=False)

    svc = an.false_alarms_by_service(ds, runs, cache, seed)
    svc.round(4).to_csv(out / "false_alarms_by_service.csv")

    # Are the differences between models larger than test-sample noise?
    print("significance tests (paired bootstrap, McNemar)", flush=True)
    boot = pd.concat([an.paired_bootstrap(ds, runs, cache, split) for split in SPLITS])
    boot.round(4).to_csv(out / "significance_bootstrap.csv", index=False)
    mcn = pd.concat([an.mcnemar(ds, runs, cache, split) for split in SPLITS])
    mcn.to_csv(out / "significance_mcnemar.csv", index=False)

    # Detection rate vs. false-alarm rate (ROC on a log axis), one seed.
    from sklearn.metrics import roc_curve
    for split, label in (("test", "KDDTest+"), ("test21", "KDDTest-21")):
        sp = getattr(ds, split)
        unseen = sp.df["is_unseen"].to_numpy()
        panels = {"All attacks": {}, "Attack types unseen in training": {}}
        for fam in an.MAIN:
            s = cache[(seed, fam, split)]
            fpr, tpr, _ = roc_curve(sp.y, s)
            panels["All attacks"][fam] = (fpr, tpr)
            keep = (sp.y == 0) | unseen
            fpr, tpr, _ = roc_curve(sp.y[keep], s[keep])
            panels["Attack types unseen in training"][fam] = (fpr, tpr)
        plots.detection_vs_far(panels, f"Detection vs. false alarms, {label}",
                               config.FIG_DIR / f"detection_vs_far_{split}.png")
    plt_close()
    return dict(matched_far=mf, matched_far_summary=mf_summary, attack_types=types,
                category_ci=ci, false_alarm_cost=cost, false_alarms_by_service=svc,
                bootstrap=boot, mcnemar=mcn)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="10%% of data, 3 epochs, 1 seed")
    p.add_argument("--verbose", action="store_true", help="print every epoch")
    p.add_argument("--no-extra", action="store_true",
                   help="skip interpretation, sensitivity, ablation and cost (saves ~6 minutes)")
    a = p.parse_args()
    run(a.quick, a.verbose, extra=not a.no_extra)
