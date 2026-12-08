"""Temporal availability, source identity and native-NaN fusion contracts."""

import numpy as np
import pandas as pd
import pytest

from mri.fusion.assessment_matching import NativeNaNFusionTransform, RAW_CLINICAL_ORDER, rebuild_assessment_clinical
from mri.fusion.clinical import COGNITIVE_RENAME


def fixtures(mri=150, reference=100):
    development = pd.DataFrame([dict(oasis_id="OAS00001", relative_path="scan.nii.gz", target_class=1,
        target_label="Early Impairment", split="train", scan_days_to_visit=mri, cdr_days_to_visit=reference,
        cdr_session_label="reference", age_at_visit=75, sex=2, education_years=16, apoe=0,
        father_dementia_history=0, mother_dementia_history=np.nan, mmse=28)])
    cognitive = pd.DataFrame([dict(OASISID="OAS00001", days_to_visit=day, **{c: value for c in COGNITIVE_RENAME})
                             for day, value in [(90, 10), (130, 20), (160, 30)]])
    diagnoses = pd.DataFrame([dict(OASISID="OAS00001", days_to_visit=140, DEP=0)])
    cdr = pd.DataFrame([dict(OASISID="OAS00001", OASIS_session_label="reference", days_to_visit=reference, MMSE=28)])
    return development, cognitive, diagnoses, cdr


def test_recovers_post_reference_pre_mri_values_but_excludes_post_prediction_values():
    frame, trace, report = rebuild_assessment_clinical(*fixtures())
    assert frame.loc[0, "assessment_prediction_day"] == 150
    assert frame.loc[0, "animal_fluency"] == 20
    assert frame.loc[0, "mmse"] == 28
    assert frame.loc[0, "depression"] == 0
    observed = trace.loc[trace.observed]
    assert (observed.source_day <= observed.prediction_day).all()
    assert report["observed_cells_after_prediction_time"] == 0


def test_reference_assessment_after_mri_defines_later_multimodal_decision_time():
    frame, trace, _ = rebuild_assessment_clinical(*fixtures(mri=100, reference=150))
    assert frame.loc[0, "assessment_prediction_day"] == 150
    assert frame.loc[0, "cognitive_source_day"] == 130
    assert trace.loc[trace.feature.eq("mmse"), "lag_days"].iloc[0] == 0


def test_source_mmse_or_visit_date_mismatch_is_rejected():
    d, c, x, ref = fixtures()
    ref.loc[0, "MMSE"] = 20
    with pytest.raises(ValueError, match="MMSE differs"):
        rebuild_assessment_clinical(d, c, x, ref)
    ref.loc[0, "MMSE"] = 28
    ref.loc[0, "days_to_visit"] = 99
    with pytest.raises(ValueError, match="visit"):
        rebuild_assessment_clinical(d, c, x, ref)


def test_stale_measurements_remain_missing_and_sources_from_other_patients_are_ignored():
    d, c, x, ref = fixtures(mri=280, reference=200)
    c = c.iloc[:1].copy()
    c.loc[:, "days_to_visit"] = 99  # 181 days before decision
    c = pd.concat([c, c.assign(OASISID="OTHER", days_to_visit=280)], ignore_index=True)
    frame, _, _ = rebuild_assessment_clinical(d, c, x, ref)
    assert pd.isna(frame.loc[0, "animal_fluency"])


def test_training_only_and_conflicting_source_records_are_enforced():
    d, c, x, ref = fixtures()
    with pytest.raises(ValueError, match="original-training"):
        rebuild_assessment_clinical(d.assign(split="test"), c, x, ref)
    duplicate = c.iloc[[1]].copy()
    duplicate.loc[:, "ANIMALS"] = 99
    with pytest.raises(ValueError, match="conflicting"):
        rebuild_assessment_clinical(d, pd.concat([c, duplicate]), x, ref)


def test_matching_does_not_use_target_value_to_choose_clinical_inputs():
    d, c, x, ref = fixtures()
    a, _, _ = rebuild_assessment_clinical(d, c, x, ref)
    b, _, _ = rebuild_assessment_clinical(d.assign(target_class=2, target_label="Dementia"), c, x, ref)
    pd.testing.assert_frame_equal(a[list(RAW_CLINICAL_ORDER)], b[list(RAW_CLINICAL_ORDER)])


def test_native_transform_preserves_missingness_mmse_zero_and_numeric_source_codes():
    d, c, x, ref = fixtures()
    frame, _, _ = rebuild_assessment_clinical(d, c, x, ref)
    frame["mmse"] = 0
    for i, value in enumerate([.2, .5, .3]):
        frame[f"mri_probability_{i}"] = value
    tr = NativeNaNFusionTransform.fit(frame)
    values = tr.transform(frame)
    assert values.shape == (1, 20)
    assert values[0, tr.feature_names.index("mmse")] == 0
    assert values[0, tr.feature_names.index("apoe")] == 0
    assert np.isnan(values[0, tr.feature_names.index("mother_dementia_history")])
    assert "target_class" not in tr.feature_names
    np.testing.assert_allclose(NativeNaNFusionTransform.from_dict(tr.to_dict()).transform(frame), values, equal_nan=True)


def test_native_transform_rejects_missing_mri_and_incompatible_feature_order():
    d, c, x, ref = fixtures()
    frame, _, _ = rebuild_assessment_clinical(d, c, x, ref)
    for i, value in enumerate([.2, .5, .3]):
        frame[f"mri_probability_{i}"] = value
    tr = NativeNaNFusionTransform.fit(frame)
    bad = frame.copy()
    bad["mri_probability_0"] = np.nan
    with pytest.raises(ValueError, match="MRI probabilities"):
        tr.transform(bad)
    payload = tr.to_dict()
    payload["feature_names"] = list(reversed(payload["feature_names"]))
    with pytest.raises(ValueError, match="feature order"):
        NativeNaNFusionTransform.from_dict(payload)
