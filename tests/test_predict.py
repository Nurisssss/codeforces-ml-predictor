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


def test_range_contains_rating(predictor, sample_statement):
    p = predictor.predict(sample_statement)
    assert p.low <= p.rating <= p.high
    assert p.low % 100 == 0 and p.high % 100 == 0


def test_text_only_bundle_without_interval_falls_back_to_mae(predictor):
    p = predictor.predict("You are given an array of n integers. Find the maximum sum. " * 3)
    assert p.low <= p.rating <= p.high   # this test bundle's text-only model has no interval


def test_predict_fields_returns_signals(predictor, form_payload):
    p, signals = predictor.predict_fields(**form_payload)
    assert p.used_letter
    assert signals["letter_position"] == 3
    assert signals["has_modulo"] == 1
    assert round(signals["max_constraint_log10"], 2) == 5.3


def test_letter_and_division_use_the_best_model(predictor, sample_statement):
    p = predictor.predict(sample_statement, division="div1")
    assert p.used_division and p.used_letter and p.model == "letter+division"


def test_division_without_letter_falls_back_to_text(predictor):
    body = "You are given a string s. Count its palindromic substrings. " * 3
    p = predictor.predict(body, division="div1")
    assert not p.used_division and not p.used_letter


def test_division_changes_the_rating(predictor, sample_statement):
    """The same letter is harder in Div. 1 than in Div. 4."""
    div1 = predictor.predict(sample_statement, "D", "div1").raw
    div4 = predictor.predict(sample_statement, "D", "div4").raw
    assert div1 > div4
