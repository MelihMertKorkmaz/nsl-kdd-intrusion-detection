"""Metrics, threshold selection and per-category breakdowns."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

from .data import CATEGORIES


def binary_metrics(y, score, threshold):
    """All headline metrics. `score` is continuous (higher = more likely an attack)."""
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auc_pr": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
        "accuracy": accuracy_score(y, pred),
        "false_alarm_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def percentile_threshold(normal_scores, q):
    """Threshold = q-th percentile of scores on *validation normal* traffic.

    Uses no attack labels and no test data: by construction about (100 - q)% of normal
    validation traffic is flagged, which fixes the expected false-alarm rate in advance.
    """
    return float(np.percentile(normal_scores, q))


def best_f1_threshold(y_val, val_scores):
    """Threshold that maximises F1 on the validation set (uses validation attack labels)."""
    p, r, t = precision_recall_curve(y_val, val_scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.argmax(f1[:-1])])


def detection_by_group(df, pred):
    """Share flagged as attack per category, plus seen vs. unseen attack types.

    For attack groups this is the detection rate (recall); for Normal it is the false-alarm rate.
    """
    out = {}
    for cat in CATEGORIES:
        m = (df["category"] == cat).to_numpy()
        out[cat] = pred[m].mean() if m.any() else np.nan
        out[f"n_{cat}"] = int(m.sum())
    attacks = (df["binary"] == 1).to_numpy()
    unseen = df["is_unseen"].to_numpy()
    out["seen_attacks"] = pred[attacks & ~unseen].mean() if (attacks & ~unseen).any() else np.nan
    out["unseen_attacks"] = pred[unseen].mean() if unseen.any() else np.nan
    return out


def far_threshold(normal_scores, far):
    """Smallest threshold t with mean(normal_scores >= t) <= far.

    Unlike a plain percentile this handles tied scores (Random Forest probabilities are
    multiples of 1/100), so the achieved false-alarm rate never exceeds the target.
    """
    a = np.sort(np.asarray(normal_scores))
    n, k = len(a), int(np.floor(far * len(a)))
    if k == 0:
        return float(np.nextafter(a[-1], np.inf))
    t = a[n - k]
    if n - np.searchsorted(a, t, "left") > k:          # ties push the count over k
        j = np.searchsorted(a, t, "right")
        t = a[j] if j < n else np.nextafter(a[-1], np.inf)
    return float(t)


def wilson_ci(rate, n, z=1.96):
    """95% Wilson score interval for a proportion `rate` observed on `n` rows.

    Used for detection rates on small groups (U2R has 67 test rows): it shows how much of
    a difference between models could be sampling noise.
    """
    if not n:
        return (np.nan, np.nan)
    denom = 1 + z * z / n
    centre = (rate + z * z / (2 * n)) / denom
    half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def precision_at_prevalence(recall, far, prevalence):
    """Share of alerts that are real attacks if attacks made up `prevalence` of traffic.

    NSL-KDD's test set is 57% attacks; real networks are mostly benign, so the same
    detector produces far more false alerts per true one (the base-rate effect).
    """
    tp = recall * prevalence
    fp = far * (1 - prevalence)
    return tp / (tp + fp) if (tp + fp) else np.nan


def detection_by_attack_type(df, pred):
    """Detection rate for every attack label (e.g. neptune, snmpgetattack)."""
    att = df[df["binary"] == 1].assign(flagged=pred[(df["binary"] == 1).to_numpy()])
    g = att.groupby("label").agg(category=("category", "first"), unseen=("is_unseen", "first"),
                                 n=("flagged", "size"), detected=("flagged", "mean"))
    return g


def threshold_sweep(y, scores, normal_val_scores, percentiles):
    """Precision / recall / F1 / false-alarm rate for a range of percentile thresholds."""
    rows = []
    for q in percentiles:
        thr = percentile_threshold(normal_val_scores, q)
        m = binary_metrics(y, scores, thr)
        rows.append({"percentile": q, "threshold": thr, **{k: m[k] for k in
                     ("precision", "recall", "f1", "false_alarm_rate")}})
    return pd.DataFrame(rows)
