import pandas as pd
import pytest

from cfpredict.codeforces import DIVISIONS, TAGS, division_from_name
from cfpredict.features import MetaFeatures, to_frame


@pytest.mark.parametrize("name, division", [
    ("Codeforces Round 1142 (Div. 1)", "div1"),
    ("Codeforces Round 1142 (Div. 2)", "div2"),
    ("Codeforces Round 1143 (Div. 3)", "div3"),
    ("Codeforces Round 1000 (Div. 4)", "div4"),
    ("Codeforces Round 990 (Div. 1 + Div. 2)", "div1+2"),
    ("Codeforces Global Round 28", "div1+2"),
    ("Good Bye 2026", "div1+2"),
    ("Educational Codeforces Round 170 (Rated for Div. 2)", "educational"),
    ("2025-2026 ICPC, NERC (Unrated, Online Mirror, ICPC Rules, Teams Preferred)", "icpc"),
    ("Kotlin Heroes: Episode 10", "other"),
    ("", "other"),
])
def test_division_from_name(name, division):
    assert division_from_name(name) == division


def test_division_and_tag_features(sample_statement):
    frame = to_frame([sample_statement], divisions=["div3"], tags=["dp;graphs"])
    meta = MetaFeatures(use_index=True, use_division=True, use_tags=True, statement=False)
    values = dict(zip(meta.get_feature_names_out(), meta.transform(frame)[0], strict=True))
    assert values["div_div3"] == 1 and sum(values[f"div_{d}"] for d in DIVISIONS) == 1
    assert values["tag_dp"] == 1 and values["tag_graphs"] == 1 and values["n_tags"] == 2
    assert len(values) == 1 + len(DIVISIONS) + len(TAGS) + 1


def test_unknown_division_is_all_zeros(sample_statement):
    frame = to_frame([sample_statement], divisions=["div9"])
    assert frame["division"].iloc[0] == ""
    meta = MetaFeatures(use_index=False, use_division=True, statement=False)
    assert meta.transform(frame).sum() == 0


def test_frame_from_dataframe_columns_with_missing_values(sample_statement):
    df = pd.DataFrame({"text": [sample_statement], "division": [float("nan")],
                       "tags": [float("nan")]})
    frame = to_frame(df["text"], None, df["division"], df["tags"])
    assert frame["division"].iloc[0] == "" and frame["tags"].iloc[0] == ""
