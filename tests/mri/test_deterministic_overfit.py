"""Unit checks for deterministic MRI overfit diagnostic selection."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from deterministic_mri_overfit import fixed_six_scan_tensors, tensor_digest  # noqa: E402


class _FixedDataset:
    targets = torch.tensor([2, 0, 1, 0, 2, 1]).numpy()

    def __getitem__(self, index: int):
        return {
            "image": torch.full((1, 128, 128, 128), float(index), dtype=torch.float32),
            "target": torch.tensor(int(self.targets[index]), dtype=torch.long),
            "relative_path": f"scan-{index}.nii.gz",
        }


def test_fixed_six_scan_selection_is_balanced_manifest_ordered_and_stable():
    images, targets, paths = fixed_six_scan_tensors(_FixedDataset())
    assert images.shape == (6, 1, 128, 128, 128)
    assert targets.tolist() == [0, 0, 1, 1, 2, 2]
    assert paths == ["scan-1.nii.gz", "scan-3.nii.gz", "scan-2.nii.gz", "scan-5.nii.gz", "scan-0.nii.gz", "scan-4.nii.gz"]
    assert tensor_digest(images) == tensor_digest(images.clone())
    assert tensor_digest(targets) == tensor_digest(targets.clone())
