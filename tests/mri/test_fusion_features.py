"""Frozen feature-layout, MMSE missingness and serialization contracts."""
import numpy as np
import pandas as pd
import pytest

from mri.fusion.clinical import COGNITIVE_FEATURES
from mri.fusion.features import FeatureTransform, OOF_PROBABILITY_COLUMNS
from mri.fusion.preprocessing import TemporalClinicalPreprocessor


def clinical_rows():
    rows = []
    for index in range(3):
        row = dict(age_at_visit=65 + index, education_years=12, sex=1,
                   apoe=33, father_dementia_history=0, mother_dementia_history=1,
                   split="train")
        row.update({feature: float(index + 1) for feature in COGNITIVE_FEATURES})
        row["mmse"] = float(index * 15)
        row.update(dict(zip(OOF_PROBABILITY_COLUMNS, (.2, .3, .5))))
        rows.append(row)
    return pd.DataFrame(rows)


def test_serialized_fusion_layout_preserves_mri_mmse_zero_and_missingness():
    frame = clinical_rows()
    preprocessor = TemporalClinicalPreprocessor.fit(frame, continuous_features=COGNITIVE_FEATURES)
    original = FeatureTransform("mri_plus_demographics_timestamped_cognitive_with_mmse", preprocessor)
    frozen = FeatureTransform.from_dict(original.to_dict())
    frame.loc[1, "mmse"] = np.nan
    frame.loc[2, "sex"] = 99  # Unseen source categories retain the saved unknown bucket.
    values = frozen.transform(frame)
    assert values.dtype == np.float32 and np.isfinite(values).all()
    np.testing.assert_array_equal(values[:, :3], np.tile(np.array([.2, .3, .5], dtype=np.float32), (3, 1)))
    missing_column = 3 + preprocessor.feature_names.index("mmse__missing")
    assert values[:, missing_column].tolist() == [0., 1., 0.]
    assert frozen.to_dict() == original.to_dict()
    np.testing.assert_array_equal(values, original.transform(frame))


def test_saved_layout_rejects_feature_order_tampering():
    frame = clinical_rows()
    preprocessor = TemporalClinicalPreprocessor.fit(frame, continuous_features=COGNITIVE_FEATURES)
    payload = FeatureTransform("mri_plus_demographics_timestamped_cognitive_with_mmse", preprocessor).to_dict()
    payload["preprocessor"]["feature_names"] = list(reversed(payload["preprocessor"]["feature_names"]))
    with pytest.raises(ValueError, match="layout"):
        FeatureTransform.from_dict(payload)


def test_unknown_saved_feature_group_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        FeatureTransform.from_dict({"feature_group": "unrecognized_model", "preprocessor": None})
