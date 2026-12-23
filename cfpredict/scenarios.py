"""One specialist model for every combination of known inputs.

A problem may come with any subset of {letter, division, tags}: a Codeforces round gives
all three, a problem you invented gives none. For each subset ("scenario") we compare, by
cross-validation on recent contests (see data.recent_folds):

    statement  gradient boosting on the text score, statement features and the contest
               date (+ the known inputs)
    metadata   gradient boosting on the known inputs and the date only (no statement)
    blend      a weighted average of the two (weight chosen by cross-validation)

All models are trained with recency weights (data.recency_weights).

and keep the best. A single model trained with randomly hidden inputs was tried first and
lost badly once the letter and round were known (MAE 311 vs 186): the trees spend their
splits on text features, which help every row, and the letter x round interaction gets
diluted. See README, "What I learned".
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .config import MAX_RATING, MIN_RATING
from .data import recency_weights, recent_folds
from .features import letter_position
from .interval import empirical_coverage, fit_interval
from .models import contest_only, fit_weighted, stacked_gbm

INPUTS = ("letter", "division", "tags")
SCENARIOS: list[frozenset[str]] = [
    frozenset(c) for r in range(len(INPUTS) + 1) for c in combinations(INPUTS, r)
]
BLEND_WEIGHTS = (0.3, 0.5, 0.7)   # share of the statement model in a blend


def scenario_key(inputs) -> str:
    """frozenset({'division', 'letter'}) -> 'letter+division'; nothing known -> 'statement'."""
    return "+".join(i for i in INPUTS if i in inputs) or "statement"


def known_inputs(frame: pd.DataFrame) -> list[frozenset[str]]:
    """Which inputs each row of a model input frame actually has."""
    letter = frame["index"].map(lambda s: not np.isnan(letter_position(s)))
    division = frame["division"].fillna("") != ""
    tags = frame["tags"].fillna("") != ""
    return [frozenset(name for name, ok in (("letter", lt), ("division", dv), ("tags", tg)) if ok)
            for lt, dv, tg in zip(letter, division, tags, strict=True)]


def base_models(inputs: frozenset[str]) -> dict:
    """Factories of the base models for a scenario."""
    flags = {"use_index": "letter" in inputs, "use_division": "division" in inputs,
             "use_tags": "tags" in inputs}
    bases = {"statement": lambda: stacked_gbm(**flags)}
    if inputs:
        bases["metadata"] = lambda: contest_only(**flags, use_date=True)
    return bases


def fit(factory, X, y):
    """A fresh model from ``factory`` trained on X (which has contest ids), weighted."""
    return fit_weighted(factory(), X, y, recency_weights(X["contest_id"]))


class Blend:
    """Weighted average of fitted models. ``weights`` maps base name -> weight."""

    def __init__(self, models: dict, weights: dict[str, float]):
        self.models = models
        self.weights = weights

    def predict(self, X) -> np.ndarray:
        return sum(w * self.models[name].predict(X) for name, w in self.weights.items())


def _clip(pred) -> np.ndarray:
    return np.clip(np.asarray(pred, dtype=float), MIN_RATING, MAX_RATING)


def _folds(X, groups) -> list:
    frame = pd.DataFrame({"contestId": X["contest_id"].to_numpy(),
                          "group": np.asarray(groups)})
    return list(recent_folds(frame))


def _oof(factory, X, y, folds) -> np.ndarray:
    """Out-of-fold predictions; NaN for rows never validated (older contests)."""
    pred = np.full(len(y), np.nan)
    for tr, va in folds:
        pred[va] = fit(factory, X.iloc[tr], y.iloc[tr]).predict(X.iloc[va])
    return pred


def _candidates(oof: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Name -> weights over base models."""
    cands = {name: {name: 1.0} for name in oof}
    if "metadata" in oof:
        for w in BLEND_WEIGHTS:
            cands[f"blend {int(w * 100)}% statement"] = {"statement": w, "metadata": 1 - w}
    return cands


def select_and_fit(inputs, X_train, y_train, g_train, X_test, y_test, X_all, y_all) -> dict:
    """Pick the best candidate for one scenario and return a servable entry."""
    bases = base_models(inputs)
    folds = _folds(X_train, g_train)
    val = np.concatenate([va for _, va in folds])
    oof = {name: _oof(f, X_train, y_train, folds)[val] for name, f in bases.items()}
    y_val = y_train.to_numpy()[val]
    cands = _candidates(oof)

    def mix(preds, weights):
        return _clip(sum(w * preds[n] for n, w in weights.items()))

    cv = {name: float(np.abs(mix(oof, w) - y_val).mean()) for name, w in cands.items()}
    best = min(cv, key=cv.get)
    weights = cands[best]

    # held-out contests: bases fit on train only
    test_pred = mix({n: fit(bases[n], X_train, y_train).predict(X_test) for n in weights},
                    weights)
    interval = fit_interval(mix(oof, weights), y_val)   # calibrated on out-of-fold errors
    interval["test_coverage"] = round(empirical_coverage(interval, test_pred, y_test), 3)

    final = Blend({n: fit(bases[n], X_all, y_all) for n in weights}, weights)
    within_200 = float((np.abs(np.round(test_pred, -2) - y_test) <= 200).mean())
    return {
        "name": f"{scenario_key(inputs)}: {best}",
        "estimator": final,
        "inputs": sorted(inputs),
        "cv_mae": round(cv[best], 1),
        "test_mae": round(float(np.abs(test_pred - y_test).mean()), 1),
        "test_within_200": round(within_200, 3),
        "interval": interval,
        "candidates_cv_mae": {k: round(v, 1) for k, v in sorted(cv.items(), key=lambda kv: kv[1])},
    }
