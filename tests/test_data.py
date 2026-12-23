import numpy as np
import pandas as pd

from cfpredict.config import HALF_LIFE, RECENT_FROM
from cfpredict.data import load_dataset, recency_weights, recent_folds, train_test_split_grouped


def test_load_drops_bad_rows(tmp_path, sample_statement):
    csv = tmp_path / "p.csv"
    pd.DataFrame([
        {"contestId": 1, "index": "A", "name": "ok", "rating": 800, "text": sample_statement},
        {"contestId": 1, "index": "B", "name": "no text", "rating": 900, "text": None},
        {"contestId": 2, "index": "A", "name": "bad rating", "rating": 5000,
         "text": sample_statement},
    ]).to_csv(csv, index=False)
    df = load_dataset(csv)
    assert df["name"].tolist() == ["ok"]


def test_split_keeps_contests_together():
    df = load_dataset()
    train, test = train_test_split_grouped(df)
    assert len(train) + len(test) == len(df)
    assert set(train["contestId"]).isdisjoint(set(test["contestId"]))


def test_load_drops_stub_statements(tmp_path, sample_statement):
    csv = tmp_path / "p.csv"
    pd.DataFrame([
        {"contestId": 1, "index": "A", "name": "ok", "rating": 800, "text": sample_statement},
        {"contestId": 1, "index": "B", "name": "stub", "rating": 900,
         "text": "B. Stub See the problem statement here: http://example.com/statement.pdf"},
    ]).to_csv(csv, index=False)
    assert load_dataset(csv)["name"].tolist() == ["ok"]


def test_test_set_is_recent_contests_only():
    train, test = train_test_split_grouped(load_dataset())
    assert (test["contestId"] >= RECENT_FROM).all()
    assert (train["contestId"] < RECENT_FROM).any()


def test_recent_folds_validate_each_recent_row_once():
    df = pd.DataFrame({"contestId": [100, 100, 200, 2000, 2000, 2001, 2002, 2003, 2004, 2005]})
    df["group"] = df["contestId"].astype(str)
    seen = []
    for train, val in recent_folds(df, n_splits=3):
        assert (df["contestId"].iloc[val] >= RECENT_FROM).all()
        assert {0, 1, 2} <= set(train)                      # old contests always train
        assert set(df["group"].iloc[train]).isdisjoint(df["group"].iloc[val])
        seen += list(val)
    assert sorted(seen) == list(range(3, 10))


def test_recency_weights_halve_every_half_life():
    w = recency_weights([2000, 2000 - HALF_LIFE, 2000 - 2 * HALF_LIFE, 2100], latest=2000)
    assert np.allclose(w, [1.0, 0.5, 0.25, 1.0])
