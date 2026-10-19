"""Synthetic tests for the model-ready MRI Dataset and DataLoader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.training import (  # noqa: E402
    AugmentationConfig,
    MRISplitDataset,
    build_transforms,
    calculate_class_weights,
    create_dataloader,
)


def write_volume(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.diag([1.5, 1.5, 1.5, 1])), path)


def make_dataset_fixture(tmp_path: Path) -> tuple[Path, Path]:
    processed = tmp_path / "processed"
    rows = []
    for split, subject, target, folder in (
        ("train", "OAS00001", 2, "Non_Demented"),  # folder intentionally disagrees with target
        ("train", "OAS00002", 1, "Very_Mild_Dementia"),
        ("train", "OAS00003", 0, "Mild_Dementia"),
        ("validation", "OAS00004", 0, "Non_Demented"),
        ("test", "OAS00005", 1, "Very_Mild_Dementia"),
    ):
        relative = f"{folder}/{subject}_MR_d0000.nii.gz"
        volume = np.zeros((128, 128, 128), dtype=np.float32)
        volume[20:100, 20:100, 20:100] = np.linspace(-1, 1, 80**3, dtype=np.float32).reshape(80, 80, 80)
        write_volume(processed / relative, volume)
        rows.append({
            "oasis_id": subject, "relative_path": relative, "target_class": target,
            "target_label": ["Non-Demented", "Early Impairment", "Dementia"][target], "split": split,
        })
    split_manifest = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(split_manifest, index=False)
    (processed / "preprocessing_report.json").write_text(json.dumps({
        "exclusions": [{"relative_path": "Moderate_Dementia/OASQC_MR_d0000.nii.gz", "preprocessing_outcome": "EXCLUDED_QC"}],
    }), encoding="utf-8")
    return split_manifest, processed


def test_dataset_shape_dtype_and_manifest_target_not_folder(tmp_path: Path):
    split, processed = make_dataset_fixture(tmp_path)
    dataset = MRISplitDataset(split, processed, split="train", transform=build_transforms(training=False))
    sample = dataset[0]
    assert sample["image"].shape == (1, 128, 128, 128)
    assert sample["image"].dtype == torch.float32
    assert sample["target"].item() == 2
    batch = next(iter(create_dataloader(dataset, batch_size=1, shuffle=False)))
    assert batch["image"].shape == (1, 1, 128, 128, 128)


def test_wrong_shape_and_nonfinite_volumes_raise_clear_errors(tmp_path: Path):
    split, processed = make_dataset_fixture(tmp_path)
    records = pd.read_csv(split)
    wrong = processed / records.loc[0, "relative_path"]
    write_volume(wrong, np.ones((127, 128, 128), dtype=np.float32))
    with pytest.raises(ValueError, match="128³"):
        MRISplitDataset(split, processed, split="train", transform=build_transforms(training=False))[0]

    split, processed = make_dataset_fixture(tmp_path / "nan")
    records = pd.read_csv(split)
    invalid = processed / records.loc[0, "relative_path"]
    volume = np.ones((128, 128, 128), dtype=np.float32)
    volume[0, 0, 0] = np.nan
    write_volume(invalid, volume)
    with pytest.raises(ValueError, match="NaN or Inf"):
        MRISplitDataset(split, processed, split="train", transform=build_transforms(training=False))[0]


def test_validation_and_test_are_deterministic_and_training_augmentation_keeps_shape(tmp_path: Path):
    split, processed = make_dataset_fixture(tmp_path)
    for name in ("validation", "test"):
        dataset = MRISplitDataset(split, processed, split=name, transform=build_transforms(training=False))
        assert torch.equal(dataset[0]["image"], dataset[0]["image"])
    augmented = MRISplitDataset(
        split, processed, split="train",
        transform=build_transforms(training=True, config=AugmentationConfig(
            affine_probability=1.0, intensity_shift_probability=1.0, noise_probability=1.0,
        )),
    )[0]["image"]
    assert augmented.shape == (1, 128, 128, 128)
    assert augmented.dtype == torch.float32
    assert torch.isfinite(augmented).all()


def test_qc_excluded_scan_cannot_enter_dataset(tmp_path: Path):
    split, processed = make_dataset_fixture(tmp_path)
    records = pd.read_csv(split)
    records.loc[0, "relative_path"] = "Moderate_Dementia/OASQC_MR_d0000.nii.gz"
    records.to_csv(split, index=False)
    with pytest.raises(ValueError, match="QC-excluded"):
        MRISplitDataset(split, processed, split="train")


def test_class_weights_use_training_targets_only():
    weights = calculate_class_weights([0] * 309 + [1] * 166 + [2] * 86)
    assert torch.allclose(weights, torch.tensor([
        561 / (3 * 309), 561 / (3 * 166), 561 / (3 * 86),
    ], dtype=torch.float32))
