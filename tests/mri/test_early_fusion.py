from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.model import (  # noqa: E402
    DemographicEarlyFusionClassifier,
    ResidualClinicalFusionClassifier,
    trainable_parameter_count,
)
from mri.fusion.preprocessing import DemographicMMSEPreprocessor, DemographicPreprocessor  # noqa: E402
from mri.fusion.training import (  # noqa: E402
    align_clinical_to_mri_records,
    validate_development_manifest,
)


def training_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "split": ["train", "train", "train"],
        "age_at_visit": [60.0, 70.0, np.nan],
        "education_years": [12.0, 16.0, 14.0],
        "sex": [1, 2, 1],
        "apoe": [33, 34, np.nan],
        "father_dementia_history": [0, 1, np.nan],
        "mother_dementia_history": [0, 5, 1],
    })


def test_demographic_preprocessor_fits_train_only_and_round_trips():
    fitted = DemographicPreprocessor.fit(training_frame())
    matrix = fitted.transform(training_frame())
    restored = DemographicPreprocessor.from_dict(fitted.to_dict())

    assert fitted.fitted_rows == 3
    assert matrix.shape == (3, fitted.output_dim)
    assert np.isfinite(matrix).all()
    assert restored.feature_names == fitted.feature_names
    assert np.array_equal(restored.transform(training_frame()), matrix)


def test_demographic_preprocessor_rejects_validation_during_fit():
    frame = training_frame()
    frame.loc[2, "split"] = "validation"
    with pytest.raises(ValueError, match="training rows only"):
        DemographicPreprocessor.fit(frame)


def test_unseen_category_uses_unknown_bucket_and_missing_uses_missing_bucket():
    fitted = DemographicPreprocessor.fit(training_frame())
    validation = training_frame().iloc[:2].copy()
    validation["sex"] = [9, np.nan]
    transformed = fitted.transform(validation)
    names = list(fitted.feature_names)

    assert transformed[0, names.index("sex==__UNKNOWN__")] == 1
    assert transformed[1, names.index("sex==__MISSING__")] == 1


def test_early_fusion_model_returns_three_logits_and_has_trainable_head():
    fitted = DemographicPreprocessor.fit(training_frame())
    model = DemographicEarlyFusionClassifier(clinical_input_dim=fitted.output_dim)
    logits = model(torch.randn(4, 512), torch.randn(4, fitted.output_dim))

    assert logits.shape == (4, 3)
    assert torch.isfinite(logits).all()
    assert trainable_parameter_count(model) > 0


def test_early_fusion_model_rejects_mismatched_batches():
    model = DemographicEarlyFusionClassifier(clinical_input_dim=8)
    with pytest.raises(ValueError, match="equal size"):
        model(torch.randn(4, 512), torch.randn(3, 8))


def test_residual_fusion_starts_at_exact_mri_logits():
    model = ResidualClinicalFusionClassifier(clinical_input_dim=8)
    logits = torch.randn(4, 3)
    assert torch.equal(model(logits, torch.randn(4, 8)), logits)


def test_mmse_ablation_preprocessor_is_train_only_and_round_trips():
    frame = training_frame().assign(mmse=[30.0, 24.0, np.nan])
    fitted = DemographicMMSEPreprocessor.fit(frame)
    restored = DemographicMMSEPreprocessor.from_dict(fitted.to_dict())
    assert fitted.output_dim == fitted.demographics.output_dim + 2
    assert np.array_equal(fitted.transform(frame), restored.transform(frame))
    frame.loc[0, "split"] = "validation"
    with pytest.raises(ValueError, match="training rows only"):
        DemographicMMSEPreprocessor.fit(frame)


def test_development_manifest_rejects_any_test_rows():
    rows = []
    for split, count in (("train", 561), ("validation", 120)):
        for index in range(count):
            rows.append({
                "oasis_id": f"{split}-{index}",
                "relative_path": f"{split}/{index}.nii.gz",
                "target_class": index % 3,
                "target_label": ("Non-Demented", "Early Impairment", "Dementia")[index % 3],
                "split": split,
                **{feature: 1 for feature in (
                    "age_at_visit", "sex", "education_years", "apoe",
                    "father_dementia_history", "mother_dementia_history",
                )},
            })
    frame = pd.DataFrame(rows)
    audit = validate_development_manifest(frame)
    assert audit["test_rows"] == 0
    frame.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="561 train and 120 validation"):
        validate_development_manifest(frame)


def test_clinical_alignment_rejects_target_drift():
    clinical = pd.DataFrame({
        "relative_path": ["a.nii.gz", "b.nii.gz"],
        "target_class": [0, 1],
        "split": ["train", "train"],
    })
    records = pd.DataFrame({
        "relative_path": ["b.nii.gz", "a.nii.gz"],
        "target_class": [1, 0],
        "split": ["train", "train"],
    })
    aligned = align_clinical_to_mri_records(clinical, records)
    assert aligned["relative_path"].tolist() == ["b.nii.gz", "a.nii.gz"]
    clinical.loc[0, "target_class"] = 2
    with pytest.raises(ValueError, match="targets differ"):
        align_clinical_to_mri_records(clinical, records)
