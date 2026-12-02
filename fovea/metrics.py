"""Paired per-image evaluation; all probabilities refer to a shared classifier."""
from collections import defaultdict

import numpy as np


def metrics(rows):
    if not rows:
        raise ValueError("cannot summarize an empty split")
    correct = np.array([r["prediction"] == r["label"] for r in rows])
    before = np.array([r["first_prediction"] == r["label"] for r in rows])
    confidence = np.array([r["confidence"] for r in rows])
    tokens = np.array([r["tokens"] for r in rows])
    latency = np.array([r["milliseconds"] for r in rows])
    bins = np.minimum((confidence*15).astype(int), 14)
    ece = 0.
    for group in np.unique(bins):
        mask = bins == group
        ece += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())
    return dict(images=len(rows), accuracy=float(correct.mean()), ece=float(ece),
                recovered=int((~before & correct).sum()), lost=int((before & ~correct).sum()),
                avg_tokens=float(tokens.mean()), avg_glimpses=float(np.mean([r["steps"] for r in rows])),
                latency_median_ms=float(np.median(latency)), latency_p95_ms=float(np.percentile(latency, 95)),
                true_class_gain=float(np.mean([r["true_gain"] for r in rows])))


def report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["policy"]].append(row)
    return {key: metrics(group) for key, group in groups.items()}


def choose_threshold(validation, token_price):
    """Use validation accuracy minus cost per full-frame-equivalent visual token budget."""
    if token_price < 0:
        raise ValueError("token price must be nonnegative")
    confidence = np.array([r["first_confidence"] for r in validation])
    first = np.array([r["first_prediction"] == r["label"] for r in validation])
    second = np.array([r["prediction"] == r["label"] for r in validation])
    tokens = np.array([r["tokens"] for r in validation])
    initial = np.array([r["first_tokens"] for r in validation])
    best_score, best_threshold = -np.inf, 0.
    # Include an operating point that always continues.
    for threshold in np.r_[np.linspace(0, 1, 101), 1.000001]:
        stop = confidence >= threshold
        utility = np.where(stop, first, second).mean() - token_price*np.where(stop, initial, tokens).mean()/1024
        if utility > best_score:
            best_score, best_threshold = utility, float(threshold)
    return best_threshold
