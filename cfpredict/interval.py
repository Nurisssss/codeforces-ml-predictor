"""Prediction ranges ("1400 – 1900") from the model's own out-of-fold errors.

The model is cross-validated by contest; for each problem we get a prediction made
without seeing its contest. The spread of the errors (actual - predicted) gives an honest
range. Errors are larger for hard problems, so the range is computed separately for
low / middle / high predictions (split conformal prediction, binned).
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.model_selection import GroupKFold

from .config import MAX_RATING, MIN_RATING, N_FOLDS

COVERAGE = 0.8
N_BINS = 3


def out_of_fold_predictions(factory, X, y, groups) -> np.ndarray:
    """Each prediction comes from a model that never saw that problem's contest."""
    pred = np.empty(len(y), dtype=float)
    for train_idx, val_idx in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
        model = factory().fit(X.iloc[train_idx], y.iloc[train_idx])
        pred[val_idx] = model.predict(X.iloc[val_idx])
    return np.clip(pred, MIN_RATING, MAX_RATING)


def fit_interval(pred, y, coverage: float = COVERAGE, n_bins: int = N_BINS) -> dict:
    """Residual quantiles per bin of predicted rating."""
    pred, resid = np.asarray(pred, float), np.asarray(y, float) - np.asarray(pred, float)
    edges = np.quantile(pred, np.linspace(0, 1, n_bins + 1)[1:-1]).tolist()
    bins = np.digitize(pred, edges)
    lo_q, hi_q = (1 - coverage) / 2, 1 - (1 - coverage) / 2
    offsets = []
    for b in range(n_bins):
        r = resid[bins == b] if (bins == b).sum() >= 20 else resid
        offsets.append([float(np.quantile(r, lo_q)), float(np.quantile(r, hi_q))])
    return {"coverage": coverage, "edges": edges, "offsets": offsets}


def apply_interval(interval: dict | None, pred: float, fallback: float) -> tuple[int, int]:
    """Range for one prediction, widened outward to multiples of 100 and clipped."""
    if interval:
        lo_off, hi_off = interval["offsets"][int(np.digitize(pred, interval["edges"]))]
    else:  # old model bundles: +- the average error
        lo_off, hi_off = -fallback, fallback
    lo = max(MIN_RATING, math.floor((pred + lo_off) / 100) * 100)
    hi = min(MAX_RATING, math.ceil((pred + hi_off) / 100) * 100)
    return int(lo), int(max(hi, lo))


def empirical_coverage(interval: dict, pred, y) -> float:
    """Share of problems whose true rating falls inside their predicted range."""
    hits = [lo <= t <= hi for p, t in zip(pred, y, strict=True)
            for lo, hi in [apply_interval(interval, p, 0)]]
    return float(np.mean(hits))
