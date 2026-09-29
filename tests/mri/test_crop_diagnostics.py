"""Unit tests for the diagnostic-only crop-retention helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.preprocessing.crop_diagnostics import analyze_crop_candidate, select_pilot_records


def test_selection_is_seeded_stratified_and_forces_smoke_scan(tmp_path: Path):
    rows = []
    for target_class, count in ((0, 10), (1, 10), (2, 10)):
        for number in range(count):
            scan_id = f"OAS3{target_class}{number:04d}_MR_d0000"
            rows.append({
                "relative_path": f"class_{target_class}/{scan_id}.nii.gz",
                "eligible_for_training": True,
                "target_class": target_class,
            })
    rows[10]["relative_path"] = "class_1/OAS30007_MR_d3807.nii.gz"
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    selected_one = select_pilot_records(manifest)
    selected_two = select_pilot_records(manifest)
    assert selected_one[["manifest_row_index", "target_class"]].equals(selected_two[["manifest_row_index", "target_class"]])
    assert selected_one["target_class"].value_counts().to_dict() == {0: 7, 1: 7, 2: 6}
    assert selected_one["relative_path"].str.contains("OAS30007_MR_d3807", regex=False).any()


def test_crop_retention_requires_zero_removed_voxels():
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[2:18, 2:18, 2:18] = True
    clipped = analyze_crop_candidate(mask, crop_centroid=np.array([10, 10, 10]), candidate_size=12, boundary_warning_margin=2)
    full = analyze_crop_candidate(mask, crop_centroid=np.array([10, 10, 10]), candidate_size=20, boundary_warning_margin=2)
    assert clipped["removed_voxels"] > 0 and clipped["fully_retained"] is False
    assert full["removed_voxels"] == 0 and full["fully_retained"] is True


def test_bbox_center_can_retain_a_mask_that_intensity_centroid_clips():
    mask = np.zeros((150, 150, 150), dtype=bool)
    mask[10:30, 10:134, 20:40] = True
    current = analyze_crop_candidate(mask, crop_centroid=np.array([20, 66, 30]), candidate_size=128, boundary_warning_margin=2)
    bbox = analyze_crop_candidate(mask, crop_centroid=np.array([19.5, 71.5, 29.5]), candidate_size=128, boundary_warning_margin=2)
    assert current["removed_voxels"] > 0
    assert bbox["removed_voxels"] == 0
