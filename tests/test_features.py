import math

import numpy as np

from cfpredict.features import MetaFeatures, letter_position, to_frame


def test_letter_position():
    assert letter_position("A") == 0
    assert letter_position("c") == 2
    assert letter_position("E1") == 4
    assert letter_position("E2") == 4.5
    assert math.isnan(letter_position(""))
    assert math.isnan(letter_position(None))


def test_to_frame_reads_letter_from_header(sample_statement):
    assert to_frame([sample_statement])["index"].iloc[0] == "C"


def test_explicit_index_overrides_header(sample_statement):
    assert to_frame([sample_statement], ["f"])["index"].iloc[0] == "F"


def test_meta_features_shape_and_values(sample_statement):
    frame = to_frame([sample_statement])
    with_letter = MetaFeatures(use_index=True).fit_transform(frame)
    without = MetaFeatures(use_index=False).fit_transform(frame)
    assert with_letter.shape == (1, len(MetaFeatures(True).get_feature_names_out()))
    assert without.shape[1] == with_letter.shape[1] - 1

    values = dict(zip(MetaFeatures(True).get_feature_names_out(), with_letter[0], strict=True))
    assert values["letter_position"] == 2
    assert values["has_modulo"] == 1
    assert np.isclose(values["max_constraint_log10"], math.log10(2) + 5)


def test_from_fields_keeps_only_known_tags():
    from cfpredict.features import from_fields

    frame = from_fields(legend="Some legend text here.", input_spec="n", output_spec="x",
                        tags=["dp", "made up", "greedy"])
    assert sorted(frame["tags"].iloc[0].split(";")) == ["dp", "greedy"]
