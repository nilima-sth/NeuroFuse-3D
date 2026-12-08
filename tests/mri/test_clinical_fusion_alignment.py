import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.fusion.clinical import (
    ALL_CLINICAL_FEATURES,
    FORBIDDEN_FEATURES,
    collapse_duplicate_visits,
    nearest_visit_features,
)


def test_fusion_feature_contract_excludes_target_and_diagnosis_fields():
    assert not set(ALL_CLINICAL_FEATURES) & FORBIDDEN_FEATURES
    assert "CDRTOT" not in ALL_CLINICAL_FEATURES
    assert "DEMENTED" not in ALL_CLINICAL_FEATURES


def test_identical_duplicate_visits_are_collapsed_without_conflict():
    source = pd.DataFrame({
        "OASISID": ["subject", "subject"],
        "days_to_visit": [10, 10],
        "score": [3.0, 3.0],
        "partly_missing": [np.nan, 4.0],
    })

    collapsed, audit = collapse_duplicate_visits(
        source, feature_columns=("score", "partly_missing"),
    )

    assert len(collapsed) == 1
    assert collapsed.loc[0, "score"] == 3.0
    assert collapsed.loc[0, "partly_missing"] == 4.0
    assert audit == {
        "duplicate_subject_day_groups": 1,
        "conflicting_approved_feature_groups": 0,
    }


def test_conflicting_duplicate_visits_fail_closed():
    source = pd.DataFrame({
        "OASISID": ["subject", "subject"],
        "days_to_visit": [10, 10],
        "score": [3.0, 5.0],
    })

    with pytest.raises(ValueError, match="conflicting approved feature"):
        collapse_duplicate_visits(source, feature_columns=("score",))


def test_nearest_visit_prefers_past_visit_for_equal_distance_tie():
    reference = pd.DataFrame({"oasis_id": ["subject"], "cdr_day": [100]})
    source = pd.DataFrame({
        "OASISID": ["subject", "subject"],
        "days_to_visit": [90, 110],
        "score": [1.0, 2.0],
    })

    matched = nearest_visit_features(
        reference,
        source,
        reference_day_column="cdr_day",
        feature_columns=("score",),
        prefix="clinical",
        maximum_delta_days=20,
    )

    assert bool(matched.loc[0, "clinical_matched"])
    assert matched.loc[0, "clinical_signed_delta_days"] == -10
    assert matched.loc[0, "score"] == 1.0


def test_nearest_visit_respects_maximum_temporal_window():
    reference = pd.DataFrame({"oasis_id": ["subject"], "cdr_day": [100]})
    source = pd.DataFrame({
        "OASISID": ["subject"],
        "days_to_visit": [281],
        "score": [1.0],
    })

    matched = nearest_visit_features(
        reference,
        source,
        reference_day_column="cdr_day",
        feature_columns=("score",),
        prefix="clinical",
        maximum_delta_days=180,
    )

    assert not bool(matched.loc[0, "clinical_matched"])
    assert np.isnan(matched.loc[0, "score"])


def test_nearest_visit_excludes_future_clinical_information_by_default():
    reference = pd.DataFrame({"oasis_id": ["subject"], "cdr_day": [100]})
    source = pd.DataFrame({
        "OASISID": ["subject"],
        "days_to_visit": [110],
        "score": [2.0],
    })

    matched = nearest_visit_features(
        reference,
        source,
        reference_day_column="cdr_day",
        feature_columns=("score",),
        prefix="clinical",
        maximum_delta_days=180,
    )

    assert not bool(matched.loc[0, "clinical_matched"])
    assert bool(matched.loc[0, "clinical_future_candidate_excluded"])
    assert np.isnan(matched.loc[0, "score"])
