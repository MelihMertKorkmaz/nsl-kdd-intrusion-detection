"""Figures. Each function draws one figure, saves it if `path` is given, and returns it."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from .data import CATEGORIES

COLORS = {"MLP": "#2b6cb0", "Autoencoder": "#c05621", "Random Forest": "#2f855a"}
CAT_COLORS = {"Normal": "#4a5568", "DoS": "#e53e3e", "Probe": "#d69e2e", "R2L": "#805ad5",
              "U2R": "#319795"}


def _save(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def loss_curves(histories, path=None):
    """histories: {name: history dict}. One panel per model, train vs. validation loss."""
    fig, axes = plt.subplots(1, len(histories), figsize=(5.5 * len(histories), 3.8))
    for ax, (name, h) in zip(np.atleast_1d(axes), histories.items()):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], label="train")
        ax.plot(ep, h["val_loss"], label="validation")
        ax.axvline(h["best_epoch"], ls="--", c="grey", lw=1, label=f"best epoch {h['best_epoch']}")
        ax.set(title=name, xlabel="epoch", ylabel="loss")
        ax.legend()
    return _save(fig, path)


def pr_curves(y, scores, title, path=None):
    """scores: {model name: continuous score}. Precision-recall curves with AUC-PR in legend."""
    from sklearn.metrics import average_precision_score
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=f"{name} (AUC-PR {average_precision_score(y, s):.3f})",
                c=COLORS.get(name))
    ax.axhline(y.mean(), ls=":", c="grey", lw=1, label=f"chance ({y.mean():.2f})")
    ax.set(xlabel="recall", ylabel="precision", title=title, xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower left")
    return _save(fig, path)


def confusion_matrices(results, title, path=None):
    """results: {name: metrics dict with tn/fp/fn/tp}."""
    fig, axes = plt.subplots(1, len(results), figsize=(3.4 * len(results), 3.3))
    for ax, (name, m) in zip(np.atleast_1d(axes), results.items()):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                share = cm[i, j] / cm[i].sum()
                ax.text(j, i, f"{cm[i, j]:,}\n({share:.1%})", ha="center", va="center",
                        color="white" if share > 0.6 else "black", fontsize=9)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Attack"],
               yticklabels=["Normal", "Attack"], xlabel="predicted", ylabel="true", title=name)
    fig.suptitle(title)
    return _save(fig, path)


def threshold_sensitivity(sweep, chosen=(95, 99), title="", path=None):
    """sweep: DataFrame from evaluate.threshold_sweep."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for col in ("precision", "recall", "f1", "false_alarm_rate"):
        ax.plot(sweep["percentile"], sweep[col], marker=".", label=col.replace("_", " "))
    for q in chosen:
        ax.axvline(q, ls="--", c="grey", lw=1)
    ax.set(xlabel="threshold = percentile of validation normal scores", ylabel="value",
           title=title or "Autoencoder threshold sensitivity", ylim=(0, 1.02))
    ax.legend()
    return _save(fig, path)


def score_histograms(scores, df, threshold=None, title="", path=None):
    """Autoencoder anomaly score distribution per category (log x-axis)."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    s = np.log10(np.clip(scores, 1e-7, None))
    bins = np.linspace(s.min(), s.max(), 60)
    for cat in CATEGORIES:
        m = (df["category"] == cat).to_numpy()
        if m.sum():
            ax.hist(s[m], bins=bins, histtype="step", density=True, lw=1.5,
                    label=f"{cat} (n={m.sum():,})", color=CAT_COLORS[cat])
    if threshold is not None:
        ax.axvline(np.log10(threshold), ls="--", c="black", lw=1, label="95th pct threshold")
    ax.set(xlabel="log10 anomaly score", ylabel="density (per category)",
           title=title or "Autoencoder scores by category")
    ax.legend(fontsize=8)
    return _save(fig, path)


def detection_vs_far(curves, title="", path=None):
    """curves: {panel title: {model: (far array, detection array)}}. Log x-axis, FAR <= 30%."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.6 * len(curves), 4.2), sharey=True)
    for ax, (panel, models) in zip(np.atleast_1d(axes), curves.items()):
        for name, (fpr, tpr) in models.items():
            ax.plot(np.clip(fpr, 1e-4, None), tpr, label=name, c=COLORS.get(name), lw=1.8)
        for f in (0.01, 0.05):
            ax.axvline(f, ls=":", c="grey", lw=1)
        ax.set(xscale="log", xlim=(1e-3, 0.3), ylim=(0, 1.02), title=panel,
               xlabel="false-alarm rate on normal traffic (log)")
        ax.legend(loc="lower right")
    np.atleast_1d(axes)[0].set_ylabel("detection rate")
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def share_heatmap(table, n_features=12, title="", path=None):
    """Rows = groups of connections, columns = features with the largest shares, cell = share."""
    cols = table.max().nlargest(n_features).index
    t = table[cols]
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 3, 0.42 * len(t) + 1.6))
    im = ax.imshow(t.values, cmap="Oranges", vmin=0, vmax=max(0.5, float(t.values.max())), aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.35 else "black")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(t)), t.index, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.025, label="share of anomaly score")
    ax.set_title(title or "Which features make up the autoencoder's anomaly score")
    return _save(fig, path)


def importance_bars(series, top=12, title="", path=None):
    s = series.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(s) + 1.2))
    ax.barh(s.index, s.values, color=COLORS["Random Forest"])
    ax.set(xlabel="mean decrease in Gini impurity (share of total)",
           title=title or "Random Forest feature importance")
    return _save(fig, path)


def category_bars(table, title="", path=None):
    """table: DataFrame, index = model, columns = groups, values = share flagged."""
    fig, ax = plt.subplots(figsize=(8, 4))
    groups = list(table.columns)
    w = 0.8 / len(table)
    for i, (name, row) in enumerate(table.iterrows()):
        ax.bar(np.arange(len(groups)) + i * w, row.values, w, label=name,
               color=COLORS.get(name.split(" @")[0]))
    names = [g.replace("_attacks", " types") .capitalize() if "_" in g else g for g in groups]
    ax.set_xticks(np.arange(len(groups)) + w * (len(table) - 1) / 2, names)
    ax.set(ylabel="share flagged as attack", ylim=(0, 1.05),
           title=title or "Detection rate per category (Normal = false-alarm rate)")
    ax.legend(fontsize=8)
    return _save(fig, path)
