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

from .codeforces import DIVISIONS, TAGS
from .text import count_formulas, max_constraint_log10, normalize_user_text, parse_statement

TOPIC_COLUMNS = [f"topic_{i}" for i in range(100)]
FRAME_COLUMNS = ["body", "title", "index", "division", "tags", "time_limit_s", "memory_mb",
                 "interactive", "n_formulas", "contest_id", "text_score", *TOPIC_COLUMNS]
# contest_id, text_score and the topics are context, not read from the statement: training
# sets the real contest id and the text features (cfpredict.text_features); the predictor
# sets the newest contest id ("rate it as of today") and the text features. Left empty
# (NaN) by to_frame and from_fields.

_MOD_RE = re.compile(r"998\s*244\s*353|10\s*\^\s*\{?9\}?\s*\+\s*7|modulo", re.IGNORECASE)
_VERSION_RE = re.compile(r"\((?:easy|hard)\s+version\)|version\s+\d", re.IGNORECASE)


def _division(value) -> str:
    """Known division name, or '' when unknown."""
    return value if isinstance(value, str) and value in DIVISIONS else ""


def _tags(value) -> str:
    """Tags as a ';'-separated string ('' when unknown)."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ";".join(value)
    return ""


def to_frame(texts: Iterable[str], indexes: Iterable[str | None] | None = None,
             divisions: Iterable[str | None] | None = None,
             tags: Iterable[str | None] | None = None) -> pd.DataFrame:
    """Parse raw statements into the model input frame.

    ``indexes`` overrides the problem letter found in the statement header (useful when a
    caller pastes only the statement body). ``divisions`` and ``tags`` are optional
    contest metadata (see :mod:`cfpredict.codeforces`).
    """
    texts = list(texts)
    n = len(texts)
    indexes = list(indexes) if indexes is not None else [None] * n
    divisions = list(divisions) if divisions is not None else [None] * n
    tags = list(tags) if tags is not None else [None] * n
    rows = []
    for raw, index, division, tag in zip(texts, indexes, divisions, tags, strict=True):
        st = parse_statement(raw)
        rows.append({
            "body": st.body,
            "title": st.title,
            "index": (index or st.index or "").upper(),
            "division": _division(division),
            "tags": _tags(tag),
            "time_limit_s": st.time_limit_s,
            "memory_mb": st.memory_mb,
            "interactive": st.interactive,
            "n_formulas": raw.count("$$$") // 2,
            "contest_id": math.nan,
            "text_score": math.nan,
        })
    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def from_fields(*, legend: str, input_spec: str, output_spec: str, note: str = "",
                title: str = "", index: str | None = None, division: str | None = None,
                tags: list[str] | None = None, time_limit_s: float | None = None,
                memory_mb: float | None = None, interactive: bool = False) -> pd.DataFrame:
    """Model input for a problem typed into the structured form (one row)."""
    parts = [legend, input_spec, output_spec, note]
    return pd.DataFrame([{
        "body": " ".join(normalize_user_text(p) for p in parts if p and p.strip()),
        "title": title.strip(),
        "index": (index or "").upper(),
        "division": _division(division),
        "tags": _tags([t for t in (tags or []) if t in TAGS]),
        "time_limit_s": math.nan if time_limit_s is None else float(time_limit_s),
        "memory_mb": math.nan if memory_mb is None else float(memory_mb),
        "interactive": bool(interactive),
        "n_formulas": sum(count_formulas(p or "") for p in parts),
        "contest_id": math.nan,
        "text_score": math.nan,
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

    use_index:    the problem letter. The strongest single signal (A is easy, F is hard),
                  but it means different things in different rounds, hence:
    use_division: the round type (Div. 1 ... Div. 4, Educational, ICPC-style), one-hot.
                  "D in Div. 1" and "D in Div. 4" are very different problems.
    use_tags:     the Codeforces tags (dp, graphs, ...), multi-hot.
    statement:    the features read from the statement text (limits, constraints, ...).
    use_date:     the contest id, i.e. when the problem was set: ratings drift over years.
    use_text_score: the rating guess of the linear text model (cfpredict.text_features).
    use_topics:   100 latent topics of the statement (cfpredict.text_features).
    """

    def __init__(self, use_index: bool = True, use_division: bool = False,
                 use_tags: bool = False, statement: bool = True, use_date: bool = False,
                 use_text_score: bool = False, use_topics: bool = False):
        self.use_index = use_index
        self.use_division = use_division
        self.use_tags = use_tags
        self.statement = statement
        self.use_date = use_date
        self.use_text_score = use_text_score
        self.use_topics = use_topics

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        names = ["letter_position"] if self.use_index else []
        if self.use_division:
            names += [f"div_{d}" for d in DIVISIONS]
        if self.use_tags:
            names += [f"tag_{t}" for t in TAGS] + ["n_tags"]
        if self.statement:
            names += [
                "time_limit_s", "log_memory_mb", "interactive", "max_constraint_log10",
                "log_body_words", "log_formulas", "has_modulo", "is_version", "multi_test",
            ]
        if self.use_date:
            names.append("contest_id")
        if self.use_text_score:
            names.append("text_score")
        if self.use_topics:
            names += TOPIC_COLUMNS
        return np.array(names)

    def transform(self, X: pd.DataFrame):
        cols: dict[str, pd.Series] = {}
        if self.use_index:
            cols["letter_position"] = X["index"].map(letter_position)
        if self.use_division:
            division = X["division"].fillna("")
            for d in DIVISIONS:
                cols[f"div_{d}"] = (division == d).astype(float)
        if self.use_tags:
            tag_sets = X["tags"].fillna("").map(lambda s: set(filter(None, s.split(";"))))
            for t in TAGS:
                cols[f"tag_{t}"] = tag_sets.map(lambda ts, t=t: float(t in ts))
            cols["n_tags"] = tag_sets.map(len).astype(float)
        if self.statement:
            body = X["body"].fillna("")
            cols.update({
                "time_limit_s": X["time_limit_s"].astype(float),
                "log_memory_mb": np.log2(X["memory_mb"].astype(float).clip(lower=1)),
                "interactive": X["interactive"].astype(float),
                "max_constraint_log10": body.map(max_constraint_log10),
                "log_body_words": np.log1p(body.str.split().str.len().fillna(0)),
                "log_formulas": np.log1p(X["n_formulas"].astype(float)),
                "has_modulo": body.str.contains(_MOD_RE).astype(float),
                "is_version": X["title"].fillna("").str.contains(_VERSION_RE).astype(float),
                "multi_test": body.str.contains("number of test cases", case=False).astype(float),
            })
        if self.use_date:
            cols["contest_id"] = X["contest_id"].astype(float)
        if self.use_text_score:
            cols["text_score"] = X["text_score"].astype(float)
        if self.use_topics:
            cols.update({c: X[c].astype(float) for c in TOPIC_COLUMNS})
        return pd.DataFrame(cols, index=X.index).to_numpy(dtype=float)
