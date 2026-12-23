"""Load the dataset, clean it and split it without leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .config import (
    DATA_PATH,
    HALF_LIFE,
    MAX_RATING,
    MIN_RATING,
    MIN_STATEMENT_CHARS,
    N_FOLDS,
    RANDOM_STATE,
    RECENT_FROM,
    TEST_SIZE,
)
from .text import parse_statement

REQUIRED_COLUMNS = {"contestId", "index", "name", "rating", "text"}


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    """Read the scraped CSV and add parsed columns.

    Rows without a statement (or with a stub shorter than MIN_STATEMENT_CHARS) or with a
    rating outside [800, 3500] are dropped.
    Adds: ``body`` (statement text used by text models), parsed metadata columns
    and ``group`` (the contest id, see :func:`train_test_split_grouped`).
    """
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    df = df.dropna(subset=["text", "rating"])
    df = df[df["text"].str.len() >= MIN_STATEMENT_CHARS]
    df = df[df["rating"].between(MIN_RATING, MAX_RATING)].copy()

    # contest metadata (added by scripts/add_metadata.py); older CSVs may not have it
    df["division"] = df["division"].fillna("") if "division" in df else ""
    df["tags"] = df["tags"].fillna("") if "tags" in df else ""

    parsed = df["text"].map(parse_statement)
    df["body"] = parsed.map(lambda s: s.body)
    df["time_limit_s"] = parsed.map(lambda s: s.time_limit_s)
    df["memory_mb"] = parsed.map(lambda s: s.memory_mb)
    df["interactive"] = parsed.map(lambda s: s.interactive)
    df["group"] = df["contestId"].astype(str)
    df["rating"] = df["rating"].astype(int)
    return df.reset_index(drop=True)


def _recent(df: pd.DataFrame) -> np.ndarray:
    """Rows from recent contests; all rows if there are none (small datasets in tests)."""
    recent = (df["contestId"] >= RECENT_FROM).to_numpy()
    return recent if recent.any() else np.ones(len(df), bool)


def train_test_split_grouped(df: pd.DataFrame, test_size=TEST_SIZE, seed=RANDOM_STATE):
    """Hold out ``test_size`` of the recent contests; everything else is training data.
    Each contest stays entirely on one side.

    Easy/Hard versions (E1/E2) share most of their statement and sit in the same contest;
    a random row split would put one version in train and the other in test and make the
    test score look better than it is. Splitting by contest also matches the real use:
    rating the problems of a new, unseen round. Testing on recent contests only matches it
    too: ratings drift, and the app rates problems written today.
    """
    recent = df[_recent(df)]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    _, test_idx = next(splitter.split(recent, groups=recent["group"]))
    is_test = df["group"].isin(set(recent["group"].iloc[test_idx]))
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def recent_folds(df: pd.DataFrame, n_splits: int = N_FOLDS):
    """Cross-validation folds: each validation fold is a share of the recent contests,
    and every other row (older contests included) is training data. ``df`` needs
    ``contestId`` and ``group`` columns. Yields (train positions, validation positions)."""
    recent = np.flatnonzero(_recent(df))
    groups = df["group"].to_numpy()[recent]
    for _, val in GroupKFold(n_splits=n_splits).split(recent, groups=groups):
        is_val = np.zeros(len(df), bool)
        is_val[recent[val]] = True
        yield np.flatnonzero(~is_val), np.flatnonzero(is_val)


def recency_weights(contest_ids, latest: float | None = None) -> np.ndarray:
    """Training weight per problem: 1 for the newest contest, halving every HALF_LIFE ids."""
    ids = np.asarray(contest_ids, dtype=float)
    latest = ids.max() if latest is None else latest
    return 0.5 ** (np.clip(latest - ids, 0, None) / HALF_LIFE)


def describe(df: pd.DataFrame) -> str:
    """A short human-readable summary of the dataset."""
    letters = df["index"].str[0]
    contests = df["contestId"]
    median_mae = np.abs(df["rating"] - df["rating"].median()).mean()
    lines = [
        f"problems:            {len(df)}",
        f"contests:            {contests.nunique()} ({contests.min()}..{contests.max()})",
        f"rating mean / std:   {df['rating'].mean():.0f} / {df['rating'].std():.0f}",
        f"duplicate statements: {int(df['body'].duplicated().sum())}",
        f"interactive:         {int(df['interactive'].sum())}",
        "problems by division: " + ", ".join(
            f"{d or 'unknown'} {n}" for d, n in df["division"].value_counts().items()),
        f"MAE of always predicting the median: {median_mae:.0f}",
        "mean rating by problem letter:",
    ]
    for letter, rating in df.groupby(letters)["rating"].mean().items():
        lines.append(f"  {letter}: {rating:.0f}  (n={int((letters == letter).sum())})")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe(load_dataset()))
