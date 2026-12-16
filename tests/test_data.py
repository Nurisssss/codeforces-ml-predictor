import pandas as pd

from cfpredict.data import load_dataset, train_test_split_grouped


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
