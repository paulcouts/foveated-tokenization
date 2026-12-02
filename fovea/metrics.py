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


def paired_comparisons(rows, seed):
    """Image-paired accuracy differences at exactly matched visual-token cost."""
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["policy"]]
        if row["id"] in group:
            raise ValueError("duplicate image ID within a policy")
        group[row["id"]] = row
    learned = groups["learned"]
    result = {}
    for mode in ("fixed", "random", "coverage"):
        baseline = groups[mode]
        if not learned or learned.keys() != baseline.keys():
            raise ValueError(f"incomplete image pairs for {mode}")
        wins = losses = 0
        for image, a in learned.items():
            b = baseline[image]
            if a["tokens"] != b["tokens"] or a["label"] != b["label"]:
                raise ValueError(f"unmatched tokens or labels for image {image}")
            wins += int(a["prediction"] == a["label"] != b["prediction"])
            losses += int(b["prediction"] == b["label"] != a["prediction"])
        n = len(learned)
        # Resampling image pairs is equivalent to resampling their three outcome counts.
        probabilities = np.array([wins, losses, n-wins-losses]) / n
        sample = np.random.default_rng(seed).multinomial(n, probabilities, size=10000)
        interval = np.quantile((sample[:, 0] - sample[:, 1])/n, [.025, .975])
        result[mode] = dict(images=n, wins=wins, losses=losses, ties=n-wins-losses,
                            accuracy_difference=(wins-losses)/n, bootstrap_95=interval.tolist())
    return result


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
