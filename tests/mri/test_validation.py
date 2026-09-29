"""Synthetic tests for the processed-MRI validation command."""

from __future__ import annotations

import sys
import json
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from mri.preprocessing.pipeline import PreprocessingConfig
from validate_preprocessing import inspect_processed_file, validate_directory


def test_validation_reports_unreadable_nifti_as_fail(tmp_path: Path):
    config = PreprocessingConfig(tmp_path, tmp_path / "manifest.csv", tmp_path / "processed", tmp_path / "intermediate")
    invalid = tmp_path / "invalid.nii.gz"
    invalid.write_text("not a nifti", encoding="utf-8")
    result = inspect_processed_file(invalid, config)
    assert result["qc_status"] == "FAIL"
    assert result["qc_reasons"] == ["unreadable_nifti"]


def test_validation_detects_wrong_shape_and_directory_counts(tmp_path: Path):
    config = PreprocessingConfig(tmp_path, tmp_path / "manifest.csv", tmp_path / "processed", tmp_path / "intermediate")
    config.output_dir.mkdir()
    image_path = config.output_dir / "wrong_shape.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((127, 128, 128), dtype=np.float32), np.diag([1.5, 1.5, 1.5, 1])), image_path)
    report = validate_directory(config.output_dir, config)
    assert report["summary"]["checked"] == 1
    assert report["summary"]["FAIL"] == 1
    json.dumps(report)


def test_validation_ignores_hidden_intermediate_and_diagnostic_niftis(tmp_path: Path):
    config = PreprocessingConfig(tmp_path, tmp_path / "manifest.csv", tmp_path / "processed", tmp_path / "intermediate")
    final = config.output_dir / "class" / "final.nii.gz"
    final.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((128, 128, 128), dtype=np.float32), np.diag([1.5, 1.5, 1.5, 1])), final)
    hidden = config.output_dir / ".intermediate" / "wrong.nii.gz"
    hidden.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), np.eye(4)), hidden)
    diagnostic = config.output_dir / ".diagnostics" / "wrong.nii.gz"
    diagnostic.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), np.eye(4)), diagnostic)

    report = validate_directory(config.output_dir, config)

    assert report["summary"]["checked"] == 1
