"""Shared fixtures. The API tests use a small model trained in a few seconds on a slice
of the real dataset, so the suite does not depend on a pre-trained artifact."""

from __future__ import annotations

import joblib
import pytest

from cfpredict.data import load_dataset
from cfpredict.features import to_frame
from cfpredict.models import contest_only, meta_gbm

SAMPLE = (
    "C. Sample Problem time limit per test 2 seconds memory limit per test 256 megabytes "
    "input standard input output standard output You are given an array a of n integers. "
    "Note that the array may be empty. Input The first line contains n ( $$$1 \\le n \\le "
    "2 \\cdot 10^5$$$ ). Output Print the answer modulo 998244353 . Example Input 3 1 2 3 "
    "Output 6 Note In the first test case the answer is 6 ."
)


@pytest.fixture(scope="session")
def sample_statement() -> str:
    return SAMPLE


FORM = {
    "title": "Balanced Segments", "index": "D", "time_limit_s": 2, "memory_mb": 256,
    "legend": "You are given an array $a$ of $n$ integers. Count balanced segments.",
    "input_spec": "The first line contains $n$ ($1 \\le n \\le 2 \\cdot 10^5$).",
    "output_spec": "Print the answer modulo 998244353.",
}


@pytest.fixture
def form_payload() -> dict:
    return dict(FORM)


@pytest.fixture(scope="session")
def small_bundle_path(tmp_path_factory):
    df = load_dataset().sample(300, random_state=0)
    X, y = to_frame(df["text"], df["index"], df["division"]), df["rating"]
    bundle = {"version": "test", "trained_at": "now", "n_train": len(df), "models": {
        "letter_division": {"name": "letter+division", "estimator": contest_only().fit(X, y),
                            "cv_mae": 0.0, "test_mae": 190.0},
        "with_letter": {"name": "meta_gbm+letter", "estimator": meta_gbm(True).fit(X, y),
                        "cv_mae": 0.0, "test_mae": 300.0,
                        "interval": {"coverage": 0.8, "test_coverage": 0.85, "edges": [1500.0],
                                     "offsets": [[-300.0, 300.0], [-500.0, 500.0]]}},
        "text_only": {"name": "meta_gbm", "estimator": meta_gbm(False).fit(X, y),
                      "cv_mae": 0.0, "test_mae": 450.0},
    }}
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(bundle, path)
    return path
