import numpy as np
import pytest

from cfpredict.data import load_dataset
from cfpredict.features import TOPIC_COLUMNS, to_frame
from cfpredict.models import stacked_gbm
from cfpredict.predict import Predictor
from cfpredict.text_features import TextFeatures, with_context
from cfpredict.train import build_xy, build_xy_scored


@pytest.fixture(scope="module")
def sample():
    return load_dataset().sample(300, random_state=1)


@pytest.fixture(scope="module")
def fitted(sample):
    X, y, g = build_xy(sample)
    return TextFeatures().fit(X["body"], y, g), X


def test_one_out_of_fold_score_per_training_problem(fitted, sample):
    text, X = fitted
    assert len(text.oof_) == len(sample) and np.isfinite(text.oof_).all()
    filled = text.add_to(X, oof=True)
    assert np.array_equal(filled["text_score"], text.oof_)
    assert filled[TOPIC_COLUMNS].notna().all().all()


def test_test_rows_get_the_score_of_the_model_fitted_on_train(sample):
    train, test = sample.iloc[:250], sample.iloc[250:]
    text, (X_tr, _, _), (X_te, _, _) = build_xy_scored(train, test)
    assert np.allclose(X_te["text_score"], text.score(X_te["body"]))
    assert X_tr["contest_id"].notna().all() and X_te[TOPIC_COLUMNS].notna().all().all()


def test_context_rates_a_request_as_of_the_newest_contest(fitted, sample_statement):
    text, _ = fitted
    frame = with_context(to_frame([sample_statement]), text, latest_contest=2300)
    assert frame["contest_id"].iloc[0] == 2300 and np.isfinite(frame["text_score"].iloc[0])


def test_predictor_fills_in_the_context(sample, sample_statement):
    text, (X, y, _) = build_xy_scored(sample)
    model = stacked_gbm(False).fit(X, y)
    bundle = {"models": {"statement": {
        "name": "statement: statement", "estimator": model,
        "inputs": [], "cv_mae": 400.0, "test_mae": 400.0, "interval": None}},
        "context": {"text_features": text, "latest_contest": 2300.0}}
    p = Predictor(bundle).predict(sample_statement)
    expected = model.predict(with_context(to_frame([sample_statement]), text, 2300.0))[0]
    assert p.raw == pytest.approx(np.clip(expected, 800, 3500), abs=0.1)
