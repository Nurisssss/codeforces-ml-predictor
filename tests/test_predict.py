import pytest

from cfpredict.predict import Predictor


@pytest.fixture(scope="module")
def predictor(small_bundle_path):
    return Predictor.load(small_bundle_path)


def test_uses_letter_model_when_letter_known(predictor, sample_statement):
    p = predictor.predict(sample_statement)
    assert p.used_letter and p.model == "meta_gbm+letter"
    assert 800 <= p.rating <= 3500 and p.rating % 100 == 0


def test_falls_back_to_text_only(predictor):
    p = predictor.predict("You are given an array of n integers. Find the maximum sum. " * 3)
    assert not p.used_letter and p.model == "meta_gbm"


def test_batch_keeps_order(predictor, sample_statement):
    body = "You are given a string s. Count its palindromic substrings. " * 3
    preds = predictor.predict_many([sample_statement, body, sample_statement], [None, None, "F"])
    assert [p.used_letter for p in preds] == [True, False, True]


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor.load(tmp_path / "nope.joblib")
