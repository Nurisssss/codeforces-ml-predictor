"""Does more (older) data help? Train the statement-free "letter + division" model on
problems from data/problems_meta.csv (all ~11k rated problems), keeping only contests
newer than a cut-off, and test it on the same held-out contests as cfpredict.train.

    python scripts/more_data_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfpredict.config import META_PATH, RESULTS_DIR  # noqa: E402
from cfpredict.data import load_dataset, train_test_split_grouped  # noqa: E402
from cfpredict.models import contest_only  # noqa: E402
from cfpredict.train import clip_rating  # noqa: E402

CUTOFFS = [0, 500, 1000, 1300, 1600, 1800, 1936]   # minimum contest id kept for training


def frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"index": df["index"], "division": df["division"].fillna(""),
                         "tags": df["tags"].fillna("")})


def main() -> None:
    _, test = train_test_split_grouped(load_dataset())
    meta = pd.read_csv(META_PATH)
    pool = meta[~meta["contestId"].isin(set(test["contestId"]))]

    rows = []
    for cutoff in CUTOFFS:
        train = pool[pool["contestId"] >= cutoff]
        model = contest_only().fit(frame(train), train["rating"])
        mae = float(np.abs(clip_rating(model.predict(frame(test))) - test["rating"]).mean())
        rows.append({"min_contest_id": cutoff, "train_problems": len(train), "test_mae": mae})
        print(f"contests >= {cutoff:5d}: {len(train):6d} problems -> test MAE {mae:6.1f}")

    table = pd.DataFrame(rows)
    lines = ["| trained on contests with id ≥ | problems | test MAE |", "|---|---|---|"]
    lines += [f"| {r.min_contest_id} | {r.train_problems} | {r.test_mae:.0f} |"
              for r in table.itertuples()]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "MORE_DATA.md").write_text(
        "# Does more data help?\n\nModel: letter + division (no statement). Test set: the "
        "held-out contests of `cfpredict.train`. Contest ids grow with time "
        "(500: Dec 2014, 1000: Jun 2018, 1300: Feb 2020, 1600: Oct 2021, "
        "1800: Mar 2023, 1936: Feb 2024).\n\n" + "\n".join(lines) + "\n")
    print(f"wrote {RESULTS_DIR / 'MORE_DATA.md'}")


if __name__ == "__main__":
    main()
