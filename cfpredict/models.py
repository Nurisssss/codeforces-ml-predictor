"""The model zoo. Each entry is a function returning a fresh, unfitted sklearn pipeline
whose input is the frame from :func:`cfpredict.features.to_frame`."""

from __future__ import annotations

from collections.abc import Callable

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import RANDOM_STATE
from .features import FRAME_COLUMNS, MetaFeatures, letter_column


def _tfidf(max_features: int = 20000) -> TfidfVectorizer:
    # Statements are full of LaTeX ("\leq", "10^5"); keep tokens like "leq" and "10".
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
        max_features=max_features, token_pattern=r"(?u)\b\w+\b",
    )


def _meta(use_index: bool) -> Pipeline:
    return make_pipeline(
        MetaFeatures(use_index=use_index),
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )


def median_baseline() -> DummyRegressor:
    """Always predicts the median rating. Every real model must beat this."""
    return DummyRegressor(strategy="median")


def letter_only() -> Pipeline:
    """Only the problem letter: 'how hard is problem D usually?'."""
    return make_pipeline(
        FunctionTransformer(letter_column),
        HistGradientBoostingRegressor(max_iter=50, random_state=RANDOM_STATE),
    )


def tfidf_rf() -> Pipeline:
    """The original model of this repo: TF-IDF + random forest."""
    return Pipeline([
        ("text", ColumnTransformer([("tfidf", _tfidf(5000), "body")])),
        ("rf", RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)),
    ])


def tfidf_ridge() -> Pipeline:
    """Linear model on TF-IDF. Fast, strong on sparse text."""
    return Pipeline([
        ("text", ColumnTransformer([("tfidf", _tfidf(), "body")])),
        ("ridge", Ridge(alpha=3.0)),
    ])


def text_meta_ridge(use_index: bool) -> Pipeline:
    """TF-IDF and the hand-made features in one linear model."""
    return Pipeline([
        ("features", ColumnTransformer([
            ("tfidf", _tfidf(), "body"),
            ("meta", _meta(use_index), FRAME_COLUMNS),
        ])),
        ("ridge", Ridge(alpha=3.0)),
    ])


def meta_gbm(use_index: bool) -> Pipeline:
    """Gradient boosting on the hand-made features only."""
    return Pipeline([
        ("meta", MetaFeatures(use_index=use_index)),
        ("gbm", HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=RANDOM_STATE,
        )),
    ])


def text_svd_meta_gbm(use_index: bool) -> Pipeline:
    """Gradient boosting on the hand-made features plus 100 latent topics of the text
    (TF-IDF compressed with truncated SVD)."""
    return Pipeline([
        ("features", ColumnTransformer([
            ("topics", make_pipeline(_tfidf(), TruncatedSVD(100, random_state=RANDOM_STATE)),
             "body"),
            ("meta", MetaFeatures(use_index=use_index), FRAME_COLUMNS),
        ])),
        ("gbm", HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=RANDOM_STATE,
        )),
    ])


MODELS: dict[str, tuple[Callable[[], object], bool]] = {
    # name: (factory, needs the problem letter)
    "median_baseline": (median_baseline, False),
    "tfidf_rf": (tfidf_rf, False),
    "tfidf_ridge": (tfidf_ridge, False),
    "text_meta_ridge": (lambda: text_meta_ridge(use_index=False), False),
    "meta_gbm": (lambda: meta_gbm(use_index=False), False),
    "text_svd_meta_gbm": (lambda: text_svd_meta_gbm(use_index=False), False),
    "letter_only": (letter_only, True),
    "meta_gbm+letter": (lambda: meta_gbm(use_index=True), True),
    "text_meta_ridge+letter": (lambda: text_meta_ridge(use_index=True), True),
    "text_svd_meta_gbm+letter": (lambda: text_svd_meta_gbm(use_index=True), True),
}
