"""The previous setup against the current one, on the same folds over every recent problem.

previous: 2024+ contests only, statement topics + features, no date, no weights (the
          models served before the 11k scrape)
current:  all 11k problems, text score + features + contest date, recency weights

Each recent contest is predicted once by models that never saw it (5 folds over the recent
contests). This uses about 2,000 problems instead of the ~400 of the held-out test set, so
differences of 10-15 points are not noise.

    python scripts/old_vs_new.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfpredict.config import RECENT_FROM, RESULTS_DIR  # noqa: E402
from cfpredict.data import load_dataset, recent_folds  # noqa: E402
from cfpredict.models import contest_only, stacked_gbm, text_svd_meta_gbm  # noqa: E402
from cfpredict.scenarios import fit  # noqa: E402
from cfpredict.train import build_xy, build_xy_scored, clip_rating  # noqa: E402

# scenario: (MetaFeatures flags, whether the served model blends in a metadata-only model)
SCENARIOS = {
    "nothing": ({}, False),
    "letter": ({"use_index": True}, False),
    "tags": ({"use_tags": True}, False),
    "letter + round": ({"use_index": True, "use_division": True}, True),
}
PREVIOUS_BLEND, CURRENT_BLEND = 0.3, 0.5   # statement share chosen by each setup's CV


def flags_for(flags: dict) -> dict:
    return {"use_index": False, **flags}


def previous(flags, blend, train, val_X):
    """Trained on recent contests only, unweighted (the setup before the 11k scrape)."""
    recent = train[train["contestId"] >= RECENT_FROM]
    X, y, _ = build_xy(recent)
    text = text_svd_meta_gbm(**flags_for(flags)).fit(X, y).predict(val_X)
    if not blend:
        return text
    meta = contest_only().fit(X, y).predict(val_X)
    return PREVIOUS_BLEND * text + (1 - PREVIOUS_BLEND) * meta


def current(flags, blend, X, y, val_X):
    text = fit(lambda: stacked_gbm(**flags_for(flags)), X, y).predict(val_X)
    if not blend:
        return text
    meta = fit(lambda: contest_only(use_date=True), X, y).predict(val_X)
    return CURRENT_BLEND * text + (1 - CURRENT_BLEND) * meta


def main() -> None:
    df = load_dataset()
    preds = {(name, setup): np.full(len(df), np.nan)
             for name in SCENARIOS for setup in ("previous", "current")}
    for k, (tr, va) in enumerate(recent_folds(df), 1):
        train, val = df.iloc[tr], df.iloc[va]
        _, (X, y, _), (val_X, _, _) = build_xy_scored(train, val)
        for name, (flags, blend) in SCENARIOS.items():
            preds[(name, "previous")][va] = previous(flags, blend, train, val_X)
            preds[(name, "current")][va] = current(flags, blend, X, y, val_X)
        print(f"fold {k} done ({len(va)} problems)", flush=True)

    recent = df["contestId"] >= RECENT_FROM
    y = df.loc[recent, "rating"].to_numpy()
    rows = []
    for name in SCENARIOS:
        mae = {s: float(np.abs(clip_rating(preds[(name, s)][recent]) - y).mean())
               for s in ("previous", "current")}
        rows.append((name, mae["previous"], mae["current"]))
        print(f"{name:15s} previous {mae['previous']:6.1f} | current {mae['current']:6.1f}")

    lines = ["| known besides the statement | previous | current | change |",
             "|---|---:|---:|---:|"]
    lines += [f"| {n} | {p:.0f} | {c:.0f} | {c - p:+.0f} |" for n, p, c in rows]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "OLD_VS_NEW.md").write_text(
        "# Previous setup vs current, on every recent problem\n\n"
        f"MAE over all {int(recent.sum())} problems from contests with id ≥ {RECENT_FROM}, "
        "each predicted by models that never saw its contest (5 folds by contest). "
        "Produced by `scripts/old_vs_new.py`.\n\n"
        "- previous: trained on 2024+ contests only; statement topics + features\n"
        "- current: trained on all 11k problems; text score + features + contest date, "
        "recency weights\n\n" + "\n".join(lines) + "\n")
    print(f"wrote {RESULTS_DIR / 'OLD_VS_NEW.md'}")


if __name__ == "__main__":
    main()
