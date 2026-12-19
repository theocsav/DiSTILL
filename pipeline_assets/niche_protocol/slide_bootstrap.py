"""Describe uncertainty by resampling held-out slide blocks of saved predictions."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score


def metric_vector(y, p):
    return np.array([balanced_accuracy_score(y, p >= .5), roc_auc_score(y, p),
                     log_loss(y, p, labels=[0, 1])])


def summarize(rows, comparator=None, *, draws=2000, seed=20261217):
    rows = rows.reset_index(drop=True)
    y, p = rows.true.to_numpy(), rows.p_scz.to_numpy()
    q = None if comparator is None else np.asarray(comparator)
    indices = list(rows.groupby("held_out_slides", sort=True).indices.values())
    if len(indices) < 2 or any(len(np.unique(y[block])) != 2 for block in indices):
        raise ValueError("Expected at least two held-out slide blocks, each with two diagnoses")
    if q is not None and q.shape != p.shape:
        raise ValueError("Paired probabilities must align with the same donor rows")
    if len(set(rows.donor)) != len(rows):
        raise ValueError("Duplicate donor rows within a comparison")
    point = metric_vector(y, p)
    if q is not None:
        point -= metric_vector(y, q)
    rng = np.random.default_rng(seed)
    values = []
    for sample in rng.integers(len(indices), size=(draws, len(indices))):
        selected = np.concatenate([indices[i] for i in sample])
        metrics = metric_vector(y[selected], p[selected])
        if q is not None:
            metrics -= metric_vector(y[selected], q[selected])
        values.append(metrics)
    limits = np.percentile(values, [2.5, 97.5], axis=0)
    return {f"{name}{suffix}": float(value)
            for suffix, vector in (("", point), ("_lo", limits[0]), ("_hi", limits[1]))
            for name, value in zip(("balanced_accuracy", "auc", "log_loss"), vector)}
