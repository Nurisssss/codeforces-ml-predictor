"""The model zoo. Each entry is a function returning a fresh, unfitted sklearn pipeline
whose input is the frame from :func:`cfpredict.features.to_frame`."""

from __future__ import annotations

from collections.abc import Callable

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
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


def _gbm(max_leaf_nodes: int = 15, max_iter: int = 300, learning_rate: float = 0.05
         ) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
        l2_regularization=1.0, random_state=RANDOM_STATE,
    )


def contest_only(use_tags: bool = False) -> Pipeline:
    """Letter and division (and optionally tags), no statement at all."""
    return Pipeline([
        ("meta", MetaFeatures(use_index=True, use_division=True, use_tags=use_tags,
                              statement=False)),
        ("gbm", _gbm()),
    ])


def meta_gbm(use_index: bool, use_division: bool = False) -> Pipeline:
    """Gradient boosting on the hand-made features only."""
    return Pipeline([
        ("meta", MetaFeatures(use_index=use_index, use_division=use_division)),
        ("gbm", _gbm()),
    ])


def text_svd_meta_gbm(use_index: bool, use_division: bool = False,
                      use_tags: bool = False) -> Pipeline:
    """Gradient boosting on the hand-made features plus 100 latent topics of the text
    (TF-IDF compressed with truncated SVD)."""
    return Pipeline([
        ("features", ColumnTransformer([
            ("topics", make_pipeline(_tfidf(), TruncatedSVD(100, random_state=RANDOM_STATE)),
             "body"),
            ("meta", MetaFeatures(use_index=use_index, use_division=use_division,
                                  use_tags=use_tags), FRAME_COLUMNS),
        ])),
        ("gbm", _gbm(max_iter=400, learning_rate=0.04)),
    ])


def blend_letter_division(text_weight: float = 0.3) -> VotingRegressor:
    """Weighted average of the round+letter model and the text-aware one. Once the round
    and letter are known the statement adds little, but a small share of it helps a bit
    (weight chosen by cross-validation on the train set: 0.3)."""
    return VotingRegressor(
        [("contest", contest_only()), ("text", text_svd_meta_gbm(True, use_division=True))],
        weights=[1 - text_weight, text_weight],
    )


NONE: frozenset[str] = frozenset()
LETTER = frozenset({"letter"})
LETTER_DIVISION = frozenset({"letter", "division"})
LETTER_DIVISION_TAGS = frozenset({"letter", "division", "tags"})

# name: (factory, inputs the model needs besides the statement)
MODELS: dict[str, tuple[Callable[[], object], frozenset[str]]] = {
    "median_baseline": (median_baseline, NONE),
    "tfidf_rf": (tfidf_rf, NONE),
    "tfidf_ridge": (tfidf_ridge, NONE),
    "text_meta_ridge": (lambda: text_meta_ridge(use_index=False), NONE),
    "meta_gbm": (lambda: meta_gbm(use_index=False), NONE),
    "text_svd_meta_gbm": (lambda: text_svd_meta_gbm(use_index=False), NONE),
    "letter_only": (letter_only, LETTER),
    "meta_gbm+letter": (lambda: meta_gbm(use_index=True), LETTER),
    "text_meta_ridge+letter": (lambda: text_meta_ridge(use_index=True), LETTER),
    "text_svd_meta_gbm+letter": (lambda: text_svd_meta_gbm(use_index=True), LETTER),
    "letter+division": (contest_only, LETTER_DIVISION),
    "meta_gbm+letter+division": (lambda: meta_gbm(True, use_division=True), LETTER_DIVISION),
    "text_svd_meta_gbm+letter+division": (
        lambda: text_svd_meta_gbm(True, use_division=True), LETTER_DIVISION),
    "blend+letter+division": (blend_letter_division, LETTER_DIVISION),
    "letter+division+tags": (lambda: contest_only(use_tags=True), LETTER_DIVISION_TAGS),
    "text_svd_meta_gbm+letter+division+tags": (
        lambda: text_svd_meta_gbm(True, use_division=True, use_tags=True), LETTER_DIVISION_TAGS),
}

# What the service can serve, from the most to the least informed. Models that need tags
# are only compared, not served: a new problem has no tags yet.
SERVED_KINDS: dict[str, frozenset[str]] = {
    "letter_division": LETTER_DIVISION,
    "with_letter": LETTER,
    "text_only": NONE,
}
