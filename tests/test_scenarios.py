import numpy as np
import pandas as pd

from cfpredict.features import to_frame
from cfpredict.scenarios import (
    SCENARIOS,
    Blend,
    _candidates,
    base_models,
    known_inputs,
    scenario_key,
)


def test_all_eight_combinations():
    assert len(SCENARIOS) == 8
    assert {scenario_key(s) for s in SCENARIOS} == {
        "statement", "letter", "division", "tags", "letter+division", "letter+tags",
        "division+tags", "letter+division+tags"}


def test_known_inputs(sample_statement):
    body = "You are given an array. Input n. Output the answer."
    frame = to_frame([sample_statement, body, body], [None, None, "B"],
                     [None, "div3", None], [None, "dp", ""])
    assert known_inputs(frame) == [frozenset({"letter"}), frozenset({"division", "tags"}),
                                   frozenset({"letter"})]


def test_no_metadata_model_without_inputs():
    assert set(base_models(frozenset())) == {"statement"}
    assert set(base_models(frozenset({"letter"}))) == {"statement", "metadata"}


def test_blend_candidates():
    names = set(_candidates({"statement": np.zeros(1), "metadata": np.zeros(1)}))
    assert {"statement", "metadata", "blend 30% statement"} <= names


def test_blend_is_a_weighted_average():
    class Const:
        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.full(len(X), self.v)

    blend = Blend({"a": Const(1000.0), "b": Const(2000.0)}, {"a": 0.3, "b": 0.7})
    assert blend.predict(pd.DataFrame({"x": [0, 1]})).tolist() == [1700.0, 1700.0]
