"""Tests for temporal preprocessing and late-fusion leakage guards."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.clinical import BASELINE_FEATURES, COGNITIVE_FEATURES  # noqa: E402
from mri.fusion.late_fusion import (  # noqa: E402
    FeatureTransform,
    MMSE_ABLATION_GROUPS,
    MRI_ONLY_GROUPS,
    NON_MMSE_GROUPS,
    NON_MMSE_COGNITIVE,
    fit_feature_transform,
    validate_and_align_oof,
)
from mri.fusion.preprocessing import TemporalClinicalPreprocessor  # noqa: E402


def clinical_rows() -> pd.DataFrame:
    rows = []
    counts = (309, 166, 86)
    for target, count in enumerate(counts):
        for index in range(count):
            subject = f"c{target}-{index:03d}"
            row = {
                "oasis_id": subject,
                "relative_path": f"c{target}/{subject}.nii.gz",
                "target_class": target,
                "target_label": ("Non-Demented", "Early Impairment", "Dementia")[target],
                "split": "train",
                "cognitive_signed_delta_days": -10.0,
                "diagnosis_signed_delta_days": -5.0,
            }
            row.update({feature: float(index % 5) for feature in BASELINE_FEATURES})
            row.update({feature: float(index % 7) for feature in COGNITIVE_FEATURES})
            rows.append(row)
    validation = pd.DataFrame(rows[:120]).copy()
    validation["oasis_id"] = "validation-" + validation["oasis_id"]
    validation["relative_path"] = "validation/" + validation["relative_path"]
    validation["split"] = "validation"
    return pd.concat((pd.DataFrame(rows), validation), ignore_index=True)


def original_rows(clinical: pd.DataFrame) -> pd.DataFrame:
    original = clinical[["oasis_id", "relative_path", "target_class", "target_label", "split"]].copy()
    test = original.loc[original["split"].eq("validation")].copy()
    test["oasis_id"] = "test-" + test["oasis_id"]
    test["relative_path"] = "test/" + test["relative_path"]
    test["split"] = "test"
    return pd.concat((original, test), ignore_index=True)


def oof_rows(clinical: pd.DataFrame) -> pd.DataFrame:
    source = clinical.loc[clinical["split"].eq("train")].copy().reset_index(drop=True)
    probabilities = np.tile(np.array([[0.6, 0.3, 0.1]]), (len(source), 1))
    return pd.DataFrame({
        "oasis_id": source["oasis_id"],
        "relative_path": source["relative_path"],
        "target_class": source["target_class"],
        "target_label": source["target_label"],
        "oof_fold": np.arange(len(source)) % 5,
        "mri_probability_0": probabilities[:, 0],
        "mri_probability_1": probabilities[:, 1],
        "mri_probability_2": probabilities[:, 2],
    })


def test_temporal_preprocessor_fits_statistics_on_training_rows_only():
    frame = clinical_rows().iloc[:40].copy()
    frame["split"] = "train"
    frame.loc[0, "animal_fluency"] = np.nan
    processor = TemporalClinicalPreprocessor.fit(
        frame, continuous_features=NON_MMSE_COGNITIVE,
    )
    transformed = processor.transform(frame)
    assert transformed.shape == (len(frame), processor.output_dim)
    assert np.isfinite(transformed).all()
    assert "mmse" not in processor.continuous_features
    assert processor.fitted_rows == len(frame)


def test_alignment_excludes_old_validation_and_rejects_future_features(tmp_path: Path):
    clinical = clinical_rows()
    manifest = tmp_path / "clinical.csv"
    original_manifest = tmp_path / "original.csv"
    clinical.to_csv(manifest, index=False)
    original_rows(clinical).to_csv(original_manifest, index=False)
    aligned, audit = validate_and_align_oof(
        clinical_manifest=manifest,
        original_split_manifest=original_manifest,
        oof_probabilities=oof_rows(clinical),
    )
    assert len(aligned) == 561
    assert audit["original_validation_records_excluded"] == 120
    assert not set(aligned["oasis_id"]) & set(clinical.loc[clinical["split"].eq("validation"), "oasis_id"])

    clinical.loc[0, "cognitive_signed_delta_days"] = 1.0
    clinical.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="future visit"):
        validate_and_align_oof(
            clinical_manifest=manifest,
            original_split_manifest=original_manifest,
            oof_probabilities=oof_rows(clinical),
        )


def test_mmse_is_only_added_in_explicit_outcome_proximal_group():
    frame = clinical_rows().iloc[:30].copy()
    frame["split"] = "train"
    no_mmse = fit_feature_transform(
        "mri_plus_demographics_timestamped_cognitive_no_mmse", frame.assign(
            mri_probability_0=0.6, mri_probability_1=0.3, mri_probability_2=0.1,
        ),
    )
    with_mmse = fit_feature_transform(
        "mri_plus_demographics_timestamped_cognitive_with_mmse", frame.assign(
            mri_probability_0=0.6, mri_probability_1=0.3, mri_probability_2=0.1,
        ),
    )
    assert "mmse" not in no_mmse.preprocessor.continuous_features
    assert "mmse" in with_mmse.preprocessor.continuous_features
    assert with_mmse.preprocessor.output_dim == no_mmse.preprocessor.output_dim + 2
    assert MRI_ONLY_GROUPS == ("mri_only",)
    assert "mri_only" not in NON_MMSE_GROUPS
    assert MMSE_ABLATION_GROUPS == ("mri_plus_demographics_timestamped_cognitive_with_mmse",)
    restored = FeatureTransform.from_dict(with_mmse.to_dict())
    assert restored.name == with_mmse.name
    assert restored.preprocessor.feature_names == with_mmse.preprocessor.feature_names
