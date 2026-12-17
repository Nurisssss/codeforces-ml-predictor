"""Add contest name, division and tags to problems.csv using only the official API
(no page scraping), and save metadata for ALL rated problems to data/problems_meta.csv.

    python scripts/add_metadata.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfpredict.codeforces import fetch_rated_problems, make_session  # noqa: E402
from cfpredict.config import DATA_PATH, META_PATH  # noqa: E402

META_COLUMNS = ["contestId", "index", "name", "rating", "tags", "contestName", "division"]


def main() -> None:
    meta = pd.DataFrame(fetch_rated_problems(make_session()), columns=META_COLUMNS)
    META_PATH.parent.mkdir(exist_ok=True)
    meta.to_csv(META_PATH, index=False)
    print(f"{len(meta)} rated problems -> {META_PATH}")

    problems = pd.read_csv(DATA_PATH)
    problems = problems.drop(columns=[c for c in ("tags", "contestName", "division", "solvedCount")
                                      if c in problems.columns])
    merged = problems.merge(meta[["contestId", "index", "tags", "contestName", "division"]],
                            on=["contestId", "index"], how="left")
    merged["division"] = merged["division"].fillna("other")
    merged = merged[["contestId", "index", "name", "rating", "contestName", "division", "tags",
                     "text"]]
    merged.to_csv(DATA_PATH, index=False)
    print(f"added contest name, division and tags to {DATA_PATH}")
    print(merged["division"].value_counts().to_string())


if __name__ == "__main__":
    main()
