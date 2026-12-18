"""Do pretrained sentence embeddings help? Embed every statement with a pretrained text
model and compare against the current TF-IDF features, on the same contest split and
cross-validation folds as cfpredict.train.

Needs one extra package, not used by the app:

    pip install fastembed
    python scripts/embedding_experiment.py

Models are downloaded from Hugging Face on the first run; embeddings are cached in
artifacts/embeddings/ so later runs take a few minutes.
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cfpredict.config import RESULTS_DIR  # noqa: E402
from cfpredict.data import load_dataset, train_test_split_grouped  # noqa: E402
from cfpredict.features import FRAME_COLUMNS, MetaFeatures  # noqa: E402
from cfpredict.models import _gbm, text_svd_meta_gbm, tfidf_ridge  # noqa: E402
from cfpredict.train import build_xy, cross_validate, metrics  # noqa: E402

EMBEDDERS = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5",
             "BAAI/bge-base-en-v1.5"]
CACHE = ROOT / "artifacts" / "embeddings"
RIDGE_ALPHA = 1000.0   # best for every embedder in a search over 1 ... 3000
SCENARIOS = {          # name: MetaFeatures flags
    "statement": {"use_index": False},
    "letter": {"use_index": True},
    "letter + round": {"use_index": True, "use_division": True},
}

VECTORS: dict[str, np.ndarray] = {}   # md5 of a statement body -> its embedding


def _key(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def embed(name: str, texts: list[str]) -> None:
    """Fill VECTORS with ``name``'s embedding of every text, using the disk cache."""
    from fastembed import TextEmbedding

    path = CACHE / (name.split("/")[-1] + ".npz")
    cached = dict(zip(*np.load(path).values(), strict=True)) if path.exists() else {}
    keys = [_key(t) for t in texts]
    missing = [t for t, k in zip(texts, keys, strict=True) if k not in cached]
    if missing:
        start = time.perf_counter()
        vectors = TextEmbedding(name).embed(missing, batch_size=32)
        cached.update(zip((_key(t) for t in missing), vectors, strict=True))
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, keys=np.array(list(cached)), vectors=np.array(list(cached.values())))
        print(f"embedded {len(missing)} statements in {time.perf_counter() - start:.0f}s")
    VECTORS.clear()
    VECTORS.update({k: cached[k] for k in keys})


class Embedding(BaseEstimator, TransformerMixin):
    """Statement body -> its cached embedding."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.vstack([VECTORS[_key(t)] for t in X])


def embedding_ridge() -> Pipeline:
    return make_pipeline(ColumnTransformer([("e", Embedding(), "body")]),
                         StandardScaler(), Ridge(alpha=RIDGE_ALPHA))


class EmbeddingScore(BaseEstimator, TransformerMixin):
    """One feature: a ridge model's rating guess from the embedding. On the training
    rows the guess is out-of-fold, so the trees downstream never see a leaked score."""

    def fit(self, X, y):
        self.model_ = make_pipeline(Embedding(), StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        self.model_.fit(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        oof = cross_val_predict(make_pipeline(Embedding(), StandardScaler(),
                                              Ridge(alpha=RIDGE_ALPHA)), X, y, cv=5)
        return oof.reshape(-1, 1)

    def transform(self, X):
        return self.model_.predict(X).reshape(-1, 1)


def with_embedding(**flags) -> Pipeline:
    """The current statement model (text topics + hand-made features) plus the score."""
    current = text_svd_meta_gbm(**flags)
    topics = current.named_steps["features"].transformers[0][1]
    return Pipeline([
        ("features", ColumnTransformer([
            ("score", EmbeddingScore(), "body"),
            ("topics", topics, "body"),
            ("meta", MetaFeatures(**flags), FRAME_COLUMNS),
        ])),
        ("gbm", _gbm(max_iter=400, learning_rate=0.04)),
    ])


def score(factory, X_train, y_train, g_train, X_test, y_test) -> tuple[float, float]:
    cv = float(np.mean(cross_validate(factory, X_train, y_train, g_train)))
    test = metrics(y_test, factory().fit(X_train, y_train).predict(X_test))["mae"]
    return cv, test


def main() -> None:
    df = load_dataset()
    train_df, test_df = train_test_split_grouped(df)
    X_train, y_train, g_train = build_xy(train_df)
    X_test, y_test, _ = build_xy(test_df)
    texts = pd.concat([X_train["body"], X_test["body"]]).tolist()

    folds = GroupKFold(n_splits=5)
    alone = {"TF-IDF (current words)": float(np.mean(np.abs(cross_val_predict(
        tfidf_ridge(), X_train, y_train, groups=g_train, cv=folds) - y_train)))}
    rows = []
    for name, flags in SCENARIOS.items():
        cv, test = score(lambda f=flags: text_svd_meta_gbm(**f),
                         X_train, y_train, g_train, X_test, y_test)
        rows.append({"scenario": name, "model": "current", "cv": cv, "test": test})
        print(f"{name:15s} current{'':22s} CV {cv:6.1f} | test {test:6.1f}")

    for embedder in EMBEDDERS:
        embed(embedder, texts)
        short = embedder.split("/")[-1]
        alone[short] = float(np.mean(np.abs(cross_val_predict(
            embedding_ridge(), X_train, y_train, groups=g_train, cv=folds) - y_train)))
        for name, flags in SCENARIOS.items():
            cv, test = score(lambda f=flags: with_embedding(**f),
                             X_train, y_train, g_train, X_test, y_test)
            rows.append({"scenario": name, "model": f"+ {short}", "cv": cv, "test": test})
            print(f"{name:15s} + {short:26s} CV {cv:6.1f} | test {test:6.1f}")

    write_report(pd.DataFrame(rows), alone)


def write_report(rows: pd.DataFrame, alone: dict[str, float]) -> None:
    lines = [
        "# Do pretrained text embeddings help?", "",
        "Produced by `scripts/embedding_experiment.py`. Same contest split and 5-fold "
        "grouped cross-validation as `cfpredict.train`; MAE in rating points.", "",
        "## Text alone (linear model, CV MAE)", "",
        "| text representation | CV MAE |", "|---|---|",
        *[f"| {k} | {v:.0f} |" for k, v in alone.items()], "",
        "## Added to the current statement model", "",
        "The embedding becomes one extra feature (an out-of-fold ridge guess of the "
        "rating) next to the TF-IDF topics and the hand-made features.", "",
        "| inputs | model | CV MAE | test MAE |", "|---|---|---|---|",
        *[f"| {r.scenario} | {r.model} | {r.cv:.0f} | {r.test:.0f} |"
          for r in rows.itertuples()], "",
    ]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "EMBEDDINGS.md").write_text("\n".join(lines))
    print(f"wrote {RESULTS_DIR / 'EMBEDDINGS.md'}")


if __name__ == "__main__":
    main()
