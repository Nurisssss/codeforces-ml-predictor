"""Turn parsed statements into model inputs.

Every model takes a DataFrame with the columns produced by :func:`to_frame`, so training
(from the CSV) and serving (from a single pasted statement) share one code path.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .text import count_formulas, max_constraint_log10, normalize_user_text, parse_statement

FRAME_COLUMNS = ["body", "title", "index", "time_limit_s", "memory_mb", "interactive", "n_formulas"]

_MOD_RE = re.compile(r"998\s*244\s*353|10\s*\^\s*\{?9\}?\s*\+\s*7|modulo", re.IGNORECASE)
_VERSION_RE = re.compile(r"\((?:easy|hard)\s+version\)|version\s+\d", re.IGNORECASE)


def to_frame(texts: Iterable[str], indexes: Iterable[str | None] | None = None) -> pd.DataFrame:
    """Parse raw statements into the model input frame.

    ``indexes`` overrides the problem letter found in the statement header (useful when a
    caller pastes only the statement body).
    """
    texts = list(texts)
    indexes = list(indexes) if indexes is not None else [None] * len(texts)
    rows = []
    for raw, index in zip(texts, indexes, strict=True):
        st = parse_statement(raw)
        rows.append({
            "body": st.body,
            "title": st.title,
            "index": (index or st.index or "").upper(),
            "time_limit_s": st.time_limit_s,
            "memory_mb": st.memory_mb,
            "interactive": st.interactive,
            "n_formulas": raw.count("$$$") // 2,
        })
    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def from_fields(*, legend: str, input_spec: str, output_spec: str, note: str = "",
                title: str = "", index: str | None = None, time_limit_s: float | None = None,
                memory_mb: float | None = None, interactive: bool = False) -> pd.DataFrame:
    """Model input for a problem typed into the structured form (one row)."""
    parts = [legend, input_spec, output_spec, note]
    return pd.DataFrame([{
        "body": " ".join(normalize_user_text(p) for p in parts if p and p.strip()),
        "title": title.strip(),
        "index": (index or "").upper(),
        "time_limit_s": math.nan if time_limit_s is None else float(time_limit_s),
        "memory_mb": math.nan if memory_mb is None else float(memory_mb),
        "interactive": bool(interactive),
        "n_formulas": sum(count_formulas(p or "") for p in parts),
    }], columns=FRAME_COLUMNS)


def letter_position(index: str) -> float:
    """'A' -> 0, 'B' -> 1, 'E2' -> 4.5 (the hard version sits after the easy one).

    NaN when unknown, which tree models handle natively.
    """
    if not index or not index[0].isalpha():
        return math.nan
    pos = float(ord(index[0].upper()) - ord("A"))
    if len(index) > 1 and index[1:].isdigit():
        pos += 0.5 * (int(index[1:]) - 1)
    return pos


def letter_column(X: pd.DataFrame) -> np.ndarray:
    """The problem letter as a single numeric column (module-level so models pickle)."""
    return X["index"].map(letter_position).to_numpy(dtype=float).reshape(-1, 1)


class MetaFeatures(BaseEstimator, TransformerMixin):
    """Hand-made numeric features a competitive programmer would look at first.

    use_index: include the problem letter. The letter is the strongest single signal
    (A is easy, F is hard) but is not always known, so models are trained with and
    without it.
    """

    def __init__(self, use_index: bool = True):
        self.use_index = use_index

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        names = [
            "time_limit_s", "log_memory_mb", "interactive", "max_constraint_log10",
            "log_body_words", "log_formulas", "has_modulo", "is_version", "multi_test",
        ]
        return np.array((["letter_position"] if self.use_index else []) + names)

    def transform(self, X: pd.DataFrame):
        body = X["body"].fillna("")
        cols = {
            "time_limit_s": X["time_limit_s"].astype(float),
            "log_memory_mb": np.log2(X["memory_mb"].astype(float).clip(lower=1)),  # NaN stays NaN
            "interactive": X["interactive"].astype(float),
            "max_constraint_log10": body.map(max_constraint_log10),
            "log_body_words": np.log1p(body.str.split().str.len().fillna(0)),
            "log_formulas": np.log1p(X["n_formulas"].astype(float)),
            "has_modulo": body.str.contains(_MOD_RE).astype(float),
            "is_version": X["title"].fillna("").str.contains(_VERSION_RE).astype(float),
            "multi_test": body.str.contains("number of test cases", case=False).astype(float),
        }
        if self.use_index:
            cols = {"letter_position": X["index"].map(letter_position), **cols}
        return pd.DataFrame(cols).to_numpy(dtype=float)
