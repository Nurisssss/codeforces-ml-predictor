"""Run all experiments, write a results table and save the best models.

    python -m cfpredict.train                 # every model
    python -m cfpredict.train --models tfidf_ridge meta_gbm+letter
"""

from __future__ import annotations

import argparse
import datetime as dt
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from . import __version__
from .config import ARTIFACTS_DIR, MAX_RATING, MIN_RATING, MODEL_PATH, N_FOLDS, RESULTS_DIR
from .data import load_dataset, train_test_split_grouped
from .features import to_frame
from .interval import empirical_coverage, fit_interval, out_of_fold_predictions
from .models import MODELS, SERVED_KINDS


def clip_rating(pred) -> np.ndarray:
    return np.clip(np.asarray(pred, dtype=float), MIN_RATING, MAX_RATING)


def metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, dtype=float), clip_rating(y_pred)
    err = y_pred - y_true
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        # Codeforces ratings are multiples of 100: how often are we within one/two steps?
        "within_200": float((np.abs(np.round(y_pred, -2) - y_true) <= 200).mean()),
    }


def cross_validate(factory, X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> list[float]:
    """MAE on each fold; folds never split a contest."""
    scores = []
    for train_idx, val_idx in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
        model = factory().fit(X.iloc[train_idx], y.iloc[train_idx])
        scores.append(metrics(y.iloc[val_idx], model.predict(X.iloc[val_idx]))["mae"])
    return scores


def build_xy(df: pd.DataFrame):
    X = to_frame(df["text"], df["index"], df["division"], df["tags"])
    return X, df["rating"], df["group"]


def describe_inputs(inputs: frozenset[str]) -> str:
    order = ["letter", "division", "tags"]
    return ", ".join(i for i in order if i in inputs) or "-"


def run(model_names: list[str], save: bool = True) -> pd.DataFrame:
    df = load_dataset()
    train_df, test_df = train_test_split_grouped(df)
    X_train, y_train, g_train = build_xy(train_df)
    X_test, y_test, _ = build_xy(test_df)
    print(f"train: {len(train_df)} problems, test: {len(test_df)} problems "
          f"(split by contest, {test_df['group'].nunique()} contests held out)\n")

    rows, fitted = [], {}
    for name in model_names:
        factory, inputs = MODELS[name]
        start = time.perf_counter()
        cv = cross_validate(factory, X_train, y_train, g_train)
        model = factory().fit(X_train, y_train)
        test = metrics(y_test, model.predict(X_test))
        fitted[name] = model
        rows.append({
            "model": name, "inputs": describe_inputs(inputs),
            "cv_mae": np.mean(cv), "cv_mae_std": np.std(cv),
            "test_mae": test["mae"], "test_rmse": test["rmse"],
            "test_within_200": test["within_200"],
            "seconds": time.perf_counter() - start,
        })
        print(f"{name:40s} CV MAE {np.mean(cv):6.1f} ± {np.std(cv):4.1f} | "
              f"test MAE {test['mae']:6.1f} | within ±200: {test['within_200']:.0%}")

    results = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    if set(model_names) == set(MODELS):
        _write_results(results, n_train=len(train_df), n_test=len(test_df))
    else:
        print("\npartial run: results/ not updated (run without --models to refresh it)")
    if save:
        _save_best(results, df, train_df, test_df)
    return results


def _write_results(results: pd.DataFrame, n_train: int, n_test: int) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    results.round(4).to_csv(RESULTS_DIR / "results.csv", index=False)
    table = results.assign(
        cv_mae=results.apply(lambda r: f"{r.cv_mae:.0f} ± {r.cv_mae_std:.0f}", axis=1),
        test_mae=results["test_mae"].map("{:.0f}".format),
        test_rmse=results["test_rmse"].map("{:.0f}".format),
        test_within_200=results["test_within_200"].map("{:.0%}".format),
    )[["model", "inputs", "cv_mae", "test_mae", "test_rmse", "test_within_200"]]
    header = "| " + " | ".join(table.columns) + " |\n|" + "---|" * len(table.columns) + "\n"
    body = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in table.itertuples(index=False))
    (RESULTS_DIR / "RESULTS.md").write_text(
        f"# Results\n\nTrain: {n_train} problems, held-out test: {n_test} problems "
        f"(split by contest). CV: {N_FOLDS}-fold GroupKFold by contest on the train set.\n"
        "MAE and RMSE are in rating points; `within_200` is the share of predictions, "
        "rounded to 100, that are at most 200 points off. `inputs` lists what a model needs "
        "besides the statement.\n\n" + header + body + "\n"
    )
    print(f"\nwrote {RESULTS_DIR / 'RESULTS.md'}")


def _save_best(results: pd.DataFrame, df: pd.DataFrame,
               train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Refit the best model of each kind on ALL data and save them together, with the
    prediction range calibrated on out-of-fold errors."""
    X, y, groups = build_xy(df)
    X_train, y_train, g_train = build_xy(train_df)
    X_test, y_test, _ = build_xy(test_df)
    real = results[results["model"] != "median_baseline"]
    bundle = {"version": __version__, "trained_at": dt.datetime.now(dt.UTC).isoformat(),
              "n_train": len(df), "models": {}}
    for kind, inputs in SERVED_KINDS.items():
        candidates = real[real["inputs"] == describe_inputs(inputs)]
        if candidates.empty:
            continue
        best = candidates.iloc[0]
        factory = MODELS[best["model"]][0]

        # 1) check the range honestly: calibrate on train, measure on the held-out contests
        check = fit_interval(out_of_fold_predictions(factory, X_train, y_train, g_train), y_train)
        test_pred = clip_rating(factory().fit(X_train, y_train).predict(X_test))
        test_coverage = empirical_coverage(check, test_pred, y_test)
        # 2) the range that is shipped is calibrated on all data
        interval = fit_interval(out_of_fold_predictions(factory, X, y, groups), y)
        interval["test_coverage"] = round(test_coverage, 3)

        bundle["models"][kind] = {
            "name": best["model"], "estimator": clone(factory()).fit(X, y),
            "cv_mae": round(float(best["cv_mae"]), 1),
            "test_mae": round(float(best["test_mae"]), 1),
            "interval": interval,
        }
        print(f"saved {kind}: {best['model']} (test MAE {best['test_mae']:.0f}, "
              f"80% range covers {test_coverage:.0%} of held-out problems)")
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"model bundle -> {MODEL_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare rating predictors.")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--no-save", action="store_true",
                        help="do not write artifacts/model.joblib")
    args = parser.parse_args()
    run(args.models, save=not args.no_save)


if __name__ == "__main__":
    main()
