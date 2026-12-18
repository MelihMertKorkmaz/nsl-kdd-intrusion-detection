"""Follow-up analyses requested in the proposal feedback.

* Equal false-alarm comparison: is the autoencoder better at finding rare and unseen attacks,
  or does it just flag more traffic? Every model is cut at the same false-alarm rate.
* Per-attack-type detection and confidence intervals for the small categories.
* What false alarms cost: precision at realistic attack rates, and which normal services
  trigger them.

Random Forest scores are multiples of 1/100 and many normal rows score exactly 1.0 (all trees
vote attack), so the forest cannot hit every target exactly; `achieved_far` reports what it got
(always at or below the target).

The equal-false-alarm thresholds are read off the *test* normal scores. That is an
evaluation device (one point on each model's ROC curve), never used to choose a model or a
deployed threshold, so it does not leak test information into any reported operating point.
"""
import numpy as np
import pandas as pd

from . import data
from . import evaluate as ev

# Model family -> the operating point reported in the main tables.
MAIN = {"MLP": "MLP @0.5", "Autoencoder": "Autoencoder @p95", "Random Forest": "Random Forest @0.5"}
SPLITS = ("test", "test21")
FARS = (0.01, 0.02, 0.05, 0.10)
PREVALENCES = (0.5, 0.1, 0.01, 0.001)


def score_cache(ds, runs, splits=SPLITS):
    """{(seed, family, split): scores} so every analysis reuses one forward pass."""
    return {(seed, fam, split): v[name][0](getattr(ds, split).X)
            for seed, v in runs.items() for fam, name in MAIN.items() for split in splits}


def matched_far(ds, runs, cache):
    """Detection at equal false-alarm rates on each test set, one row per seed/model/FAR."""
    rows = []
    for (seed, fam, split), s in cache.items():
        sp = getattr(ds, split)
        normal = s[sp.y == 0]
        for far in FARS:
            thr = ev.far_threshold(normal, far)
            pred = (s >= thr).astype(int)
            g = ev.detection_by_group(sp.df, pred)
            rows.append({"split": split, "model": fam, "seed": seed, "target_far": far,
                         "achieved_far": g["Normal"],
                         "all_attacks": pred[sp.y == 1].mean(),
                         **{k: g[k] for k in ("DoS", "Probe", "R2L", "U2R",
                                              "seen_attacks", "unseen_attacks")}})
    return pd.DataFrame(rows)


def attack_type_table(ds, runs, cache, split="test", far=0.05):
    """Detection rate per attack label, at the main operating point and at equal FAR.

    Mean over seeds. Rows are sorted by category and test-set size.
    """
    sp = getattr(ds, split)
    cols = {}
    for fam, name in MAIN.items():
        at_op, at_far = [], []
        for seed, v in runs.items():
            s = cache[(seed, fam, split)]
            at_op.append(ev.detection_by_attack_type(sp.df, (s >= v[name][1]).astype(int)))
            thr = ev.far_threshold(s[sp.y == 0], far)
            at_far.append(ev.detection_by_attack_type(sp.df, (s >= thr).astype(int)))
        base = at_op[0][["category", "unseen", "n"]]
        cols[f"{fam} (main)"] = pd.concat([d["detected"] for d in at_op], axis=1).mean(1)
        cols[f"{fam} @{far:.0%} FAR"] = pd.concat([d["detected"] for d in at_far], axis=1).mean(1)
    out = pd.concat([base, pd.DataFrame(cols)], axis=1)
    order = {c: i for i, c in enumerate(data.CATEGORIES)}
    return (out.assign(_c=out["category"].map(order)).sort_values(["_c", "n"], ascending=[True, False])
               .drop(columns="_c"))


def category_ci(cat_mean, per_cat, variants=tuple(MAIN.values())):
    """Detection rate per category with a 95% Wilson interval from the group size."""
    rows = []
    groups = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    for split in SPLITS:
        sizes = per_cat[per_cat["split"] == split].iloc[0]
        for name in variants:
            for g in groups:
                rate, n = cat_mean.loc[(split, name), g], int(sizes[f"n_{g}"])
                lo, hi = ev.wilson_ci(rate, n)
                rows.append({"split": split, "model": name, "group": g, "n": n,
                             "rate": rate, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def false_alarm_cost(summary_mean, split="test"):
    """Precision each model would have if attacks were rarer than in NSL-KDD."""
    rows = []
    for fam, name in MAIN.items():
        r, f = summary_mean.loc[(split, name), "recall"], summary_mean.loc[(split, name), "false_alarm_rate"]
        row = {"model": name, "recall": r, "false_alarm_rate": f,
               "false_alerts_per_10k_normal": f * 1e4}
        for p in PREVALENCES:
            row[f"precision_at_{p:g}"] = ev.precision_at_prevalence(r, f, p)
        prec = ev.precision_at_prevalence(r, f, 0.01)
        row["false_per_true_alert_at_0.01"] = (1 - prec) / prec
        rows.append(row)
    return pd.DataFrame(rows)


def false_alarms_by_service(ds, runs, cache, seed, split="test", top=10):
    """Which normal services produce the false alarms (one seed)."""
    sp = getattr(ds, split)
    normal = sp.df[sp.df["binary"] == 0][["service"]].copy()
    for fam, name in MAIN.items():
        s = cache[(seed, fam, split)][sp.y == 0]
        normal[fam] = (s >= runs[seed][name][1]).astype(int)
    g = normal.groupby("service").agg(n_normal=("service", "size"),
                                     **{f"{f} false alarms": (f, "sum") for f in MAIN})
    g["share_of_normal"] = g["n_normal"] / g["n_normal"].sum()
    for f in MAIN:
        g[f"{f} rate"] = g[f"{f} false alarms"] / g["n_normal"]
    return g.sort_values("Autoencoder false alarms", ascending=False).head(top)


# --------------------------------------------------------------------------- significance
PAIRS = (("Autoencoder", "MLP"), ("Autoencoder", "Random Forest"), ("MLP", "Random Forest"))
BOOT_METRICS = ("f1", "auc_pr", "detect_at_5pct_far", "R2L", "U2R", "unseen_attacks")


class _Weighted:
    """Metrics of one model (one seed) on a bootstrap resample given as row weights.

    A bootstrap resample is the same as giving every test row a weight = how many times it was
    drawn, so each resample costs O(n) instead of a new sort. Tied scores are grouped, so the
    weighted AUC-PR and equal-FAR detection match sklearn / `far_threshold` on the full set.
    """

    def __init__(self, y, score, threshold, masks):
        self.y = y.astype(float)
        self.pred = (score >= threshold).astype(float)
        self.masks = masks
        order = np.argsort(-score, kind="mergesort")
        s = score[order]
        self.ys = self.y[order]
        self.order = order
        self.ends = np.r_[s[1:] != s[:-1], True]       # last row of each group of tied scores

    def metrics(self, w):
        y, p = self.y, self.pred
        tp = np.sum(w * p * y)
        fp = np.sum(w * p * (1 - y))
        fn = np.sum(w * (1 - p) * y)
        out = {"f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0}
        ws = w[self.order]
        ctp = np.cumsum(ws * self.ys)[self.ends]
        cfp = np.cumsum(ws * (1 - self.ys))[self.ends]
        P, N = ctp[-1], cfp[-1]
        prec = ctp / np.maximum(ctp + cfp, 1e-12)
        rec = ctp / P
        out["auc_pr"] = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
        # Same rule as `far_threshold`: the threshold sits on a normal row's score, at the
        # lowest such score that still flags at most 5% of normal rows.
        has_normal = np.diff(np.r_[0.0, cfp]) > 0
        ok = np.flatnonzero(has_normal & (cfp <= 0.05 * N))
        if len(ok):
            out["detect_at_5pct_far"] = ctp[ok[-1]] / P
        else:                                          # only attacks above every normal row
            first = np.flatnonzero(has_normal)[0]
            out["detect_at_5pct_far"] = ctp[first - 1] / P if first else 0.0
        for name, m in self.masks.items():
            wm = w * m
            out[name] = np.sum(wm * p) / np.sum(wm) if np.sum(wm) else np.nan
        return out


def paired_bootstrap(ds, runs, cache, split="test", n_boot=1000, seed=0):
    """95% bootstrap intervals for the difference between two models, on the same test rows.

    Each resample draws the test rows with replacement, computes every metric for every model
    and seed on that resample, averages over seeds, and takes model A minus model B. Because both
    models are scored on the same resampled rows, the interval reflects only how the *difference*
    varies with the test sample. `p_two_sided` is twice the share of resamples on the losing side
    (a simple bootstrap p-value). Seed-to-seed variation is reported separately (± std).
    """
    sp = getattr(ds, split)
    df = sp.df
    masks = {"R2L": (df["category"] == "R2L").to_numpy(),
             "U2R": (df["category"] == "U2R").to_numpy(),
             "unseen_attacks": df["is_unseen"].to_numpy()}
    models_ = {fam: [_Weighted(sp.y, cache[(s, fam, split)], runs[s][name][1], masks)
                     for s in runs] for fam, name in MAIN.items()}

    def all_metrics(w):
        return {fam: pd.DataFrame([m.metrics(w) for m in ms]).mean() for fam, ms in models_.items()}

    observed = all_metrics(np.ones(len(sp.y)))
    rng = np.random.default_rng(seed)
    n = len(sp.y)
    diffs = {pair: [] for pair in PAIRS}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        m = all_metrics(w)
        for a, b in PAIRS:
            diffs[(a, b)].append(m[a] - m[b])
    rows = []
    for (a, b), d in diffs.items():
        d = pd.DataFrame(d)
        for metric in BOOT_METRICS:
            x = d[metric].dropna().to_numpy()
            obs = observed[a][metric] - observed[b][metric]
            lo, hi = np.percentile(x, [2.5, 97.5])
            p = 2 * min(np.mean(x <= 0), np.mean(x >= 0))
            rows.append({"split": split, "metric": metric, "comparison": f"{a} − {b}",
                         "A": observed[a][metric], "B": observed[b][metric], "difference": obs,
                         "ci_low": lo, "ci_high": hi, "p_two_sided": min(p, 1.0),
                         "significant": not (lo <= 0 <= hi)})
    return pd.DataFrame(rows)


def mcnemar(ds, runs, cache, split="test"):
    """Exact McNemar test per seed: do two models make *different* mistakes on the same rows?

    b = rows only model A gets right, c = rows only model B gets right. Under "the models are
    equally accurate", b and c are equally likely, so min(b, c) follows Binomial(b + c, 0.5).
    Done on all rows and on the attack groups that decide the comparison.
    """
    from scipy.stats import binomtest
    sp = getattr(ds, split)
    df = sp.df
    groups = {"all rows": np.ones(len(df), bool),
              "R2L": (df["category"] == "R2L").to_numpy(),
              "U2R": (df["category"] == "U2R").to_numpy(),
              "unseen attacks": df["is_unseen"].to_numpy()}
    rows = []
    for seed, v in runs.items():
        correct = {fam: (cache[(seed, fam, split)] >= v[name][1]).astype(int) == sp.y
                   for fam, name in MAIN.items()}
        for a, b in PAIRS:
            for g, m in groups.items():
                only_a = int(np.sum(correct[a][m] & ~correct[b][m]))
                only_b = int(np.sum(~correct[a][m] & correct[b][m]))
                p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
                rows.append({"split": split, "seed": seed, "comparison": f"{a} vs {b}", "rows": g,
                             "n": int(m.sum()), "only_A_correct": only_a, "only_B_correct": only_b,
                             "p_value": p})
    return pd.DataFrame(rows)
