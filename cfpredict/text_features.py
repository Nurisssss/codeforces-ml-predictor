"""Text features computed once per training set: a text score and 100 topics.

text score  a ridge regression on the full TF-IDF matrix: its rating guess from the words.
            Gradient boosting cannot use 20,000 sparse word features well; the linear
            model uses every word, and it is the part that keeps improving with more
            statements. Its guess becomes one feature for the boosted trees (stacking).
topics      the TF-IDF matrix compressed to 100 latent topics (truncated SVD): what the
            problem is about. They help most when the letter is known.

On training rows the score must be out-of-fold: a model that has seen a problem predicts
its rating too well, and the trees would trust the score more than they should. The folds
are grouped by contest, so Easy/Hard versions never leak into each other. The topics use
no ratings, so they need no such care.

Computing these once, instead of inside every model, keeps training fast: the eight served
models and their cross-validation only read the columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict

from .config import N_FOLDS, RANDOM_STATE
from .features import TOPIC_COLUMNS
from .models import _tfidf


class TextFeatures:
    """Fit on training statements. ``oof_`` holds the out-of-fold text score of each
    training statement; ``add_to`` gives other statements the score of the model fitted
    on all of them, and everyone their topics."""

    def fit(self, bodies, y, groups) -> TextFeatures:
        bodies = pd.Series(bodies).fillna("").reset_index(drop=True)
        y = np.asarray(y, dtype=float)
        self.tfidf_ = _tfidf().fit(bodies)
        words = self.tfidf_.transform(bodies)
        n_splits = min(N_FOLDS, pd.Series(groups).nunique())
        self.oof_ = cross_val_predict(Ridge(alpha=3.0), words, y, groups=np.asarray(groups),
                                      cv=GroupKFold(n_splits=n_splits))
        self.ridge_ = Ridge(alpha=3.0).fit(words, y)
        n_topics = min(len(TOPIC_COLUMNS), words.shape[1] - 1)
        self.svd_ = TruncatedSVD(n_topics, random_state=RANDOM_STATE).fit(words)
        return self

    def score(self, bodies) -> np.ndarray:
        return self.ridge_.predict(self.tfidf_.transform(pd.Series(bodies).fillna("")))

    def topics(self, bodies) -> np.ndarray:
        values = self.svd_.transform(self.tfidf_.transform(pd.Series(bodies).fillna("")))
        out = np.zeros((len(values), len(TOPIC_COLUMNS)))
        out[:, : values.shape[1]] = values
        return out

    def add_to(self, frame: pd.DataFrame, oof: bool = False) -> pd.DataFrame:
        """``frame`` with text_score and topic columns filled in. ``oof=True`` only for
        the frame of the statements this was fitted on (same order)."""
        frame = frame.copy()
        frame["text_score"] = self.oof_ if oof else self.score(frame["body"])
        frame[TOPIC_COLUMNS] = self.topics(frame["body"])
        return frame


def with_context(frame: pd.DataFrame, text: TextFeatures, latest_contest: float
                 ) -> pd.DataFrame:
    """A request frame as the models expect it: text features, and the newest contest id
    (a problem written today is rated by today's standards)."""
    frame = text.add_to(frame)
    frame["contest_id"] = float(latest_contest)
    return frame
