"""Synthetic tests for subject-isolated model-ready MRI split creation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.training.splits import (  # noqa: E402
    SplitConfig,
    assign_subject_splits,
    build_training_split,
    load_model_ready_records,
    load_training_split,
)


def make_fixture(tmp_path: Path) -> tuple[Path, Path]:
    manifest_path = tmp_path / "mri_manifest.csv"
    processed_dir = tmp_path / "processed"
    rows: list[dict] = []
    for target_class, folder in ((0, "Non_Demented"), (1, "Very_Mild_Dementia"), (2, "Mild_Dementia")):
        for number in range(12):
            subject = f"OAS{target_class}{number:04d}"
            relative = f"{folder}/{subject}_MR_d0000.nii.gz"
            rows.append({
                "oasis_id": subject, "relative_path": relative, "target_class": target_class,
                "target_label": ["Non-Demented", "Early Impairment", "Dementia"][target_class],
                "eligible_for_training": True,
            })
            output = processed_dir / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.touch()

    # One longitudinal, multi-class subject proves assignment operates on subjects, not scans.
    for target_class in (0, 1):
        relative = f"Non_Demented/OAS99999_MR_d{target_class:04d}.nii.gz"
        rows.append({
            "oasis_id": "OAS99999", "relative_path": relative, "target_class": target_class,
            "target_label": ["Non-Demented", "Early Impairment"][target_class], "eligible_for_training": True,
        })
        output = processed_dir / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        output.touch()

    # Temporal eligibility stays true for this record, but preprocessing excludes it.
    excluded = "Moderate_Dementia/OAS88888_MR_d0000.nii.gz"
    rows.append({
        "oasis_id": "OAS88888", "relative_path": excluded, "target_class": 2,
        "target_label": "Dementia", "eligible_for_training": True,
    })
    # An ineligible path must never enter the split even though its folder resembles a class label.
    rows.append({
        "oasis_id": "OAS77777", "relative_path": "Non_Demented/OAS77777_MR_d0000.nii.gz",
        "target_class": 2, "target_label": "Dementia", "eligible_for_training": False,
    })
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    processed_dir.mkdir(exist_ok=True)
    (processed_dir / "preprocessing_report.json").write_text(json.dumps({
        "exclusions": [{"relative_path": excluded, "preprocessing_outcome": "EXCLUDED_QC"}],
    }), encoding="utf-8")
    return manifest_path, processed_dir


def build(tmp_path: Path, seed: int = 42):
    manifest, processed = make_fixture(tmp_path)
    config = SplitConfig(
        manifest_path=manifest,
        processed_dir=processed,
        split_output=tmp_path / "split.csv",
        report_output=tmp_path / "report.json",
        seed=seed,
    )
    return build_training_split(config), config


def test_split_assigns_each_model_ready_scan_once_and_excludes_qc_and_ineligible(tmp_path: Path):
    (split, report), _ = build(tmp_path)
    assert len(split) == 38
    assert split["relative_path"].nunique() == 38
    assert "Moderate_Dementia/OAS88888_MR_d0000.nii.gz" not in set(split["relative_path"])
    assert "Non_Demented/OAS77777_MR_d0000.nii.gz" not in set(split["relative_path"])
    assert report["model_ready_audit"]["temporal_eligible"] == 39
    assert report["model_ready_audit"]["preprocessing_qc_excluded"] == 1
    assert report["model_ready_audit"]["model_ready"] == 38


def test_subject_isolation_and_multiclass_subject_assignment(tmp_path: Path):
    (split, report), _ = build(tmp_path)
    assert (split.groupby("oasis_id")["split"].nunique() == 1).all()
    assert split.loc[split["oasis_id"] == "OAS99999", "split"].nunique() == 1
    assert report["validation"]["subject_overlap"] == {
        "train_validation": 0, "train_test": 0, "validation_test": 0,
    }


def test_labels_are_manifest_derived_not_folder_derived(tmp_path: Path):
    (split, _), _ = build(tmp_path)
    # The multi-class subject's class-1 scan sits under Non_Demented intentionally.
    row = split.loc[split["relative_path"].str.contains("OAS99999_MR_d0001", regex=False)].iloc[0]
    assert row["target_class"] == 1
    assert row["target_label"] == "Early Impairment"


def test_same_seed_is_deterministic_and_different_seed_changes_assignment(tmp_path: Path):
    manifest, processed = make_fixture(tmp_path)
    records, _ = load_model_ready_records(manifest, processed)
    first = assign_subject_splits(records, seed=42, ratios={"train": 0.70, "validation": 0.15, "test": 0.15})
    second = assign_subject_splits(records, seed=42, ratios={"train": 0.70, "validation": 0.15, "test": 0.15})
    different = assign_subject_splits(records, seed=43, ratios={"train": 0.70, "validation": 0.15, "test": 0.15})
    assert_frame_equal(first, second)
    assert not first.sort_values("relative_path")["split"].equals(different.sort_values("relative_path")["split"])


def test_ratios_all_classes_and_reload_are_valid(tmp_path: Path):
    (split, report), config = build(tmp_path)
    counts = split["split"].value_counts()
    assert abs(counts["train"] / len(split) - 0.70) < 0.10
    assert abs(counts["validation"] / len(split) - 0.15) < 0.10
    assert abs(counts["test"] / len(split) - 0.15) < 0.10
    for name in ("train", "validation", "test"):
        assert set(split.loc[split["split"] == name, "target_class"]) == {0, 1, 2}
        assert report["all_three_classes_in_each_split"][name]
    assert_frame_equal(load_training_split(config.split_output), split)
