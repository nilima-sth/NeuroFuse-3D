from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest
import torch

from ml.mri.research_inference import load_research_volume, predict_preprocessed_128


class FixedResearchModel(torch.nn.Module):
    def forward(self, tensor):
        assert tuple(tensor.shape) == (1, 1, 128, 128, 128)
        return torch.tensor([[0.0, 1.0, 2.0]], device=tensor.device)


def write_volume(path: Path, shape=(128, 128, 128)) -> None:
    volume = np.zeros(shape, dtype=np.float32)
    volume[(0,) * len(shape)] = 1.0
    nib.save(nib.Nifti1Image(volume, np.eye(4)), path)


def test_research_prediction_uses_three_class_r4_contract(tmp_path):
    scan_path = tmp_path / "research.nii.gz"
    write_volume(scan_path)

    with patch("ml.mri.research_inference._load_verified_model", return_value=FixedResearchModel()):
        result = predict_preprocessed_128(
            nii_path=scan_path,
            checkpoint_path=tmp_path / "checkpoint.pt",
            expected_sha256="known-checkpoint",
        )

    assert result["predicted_class"] == "Dementia"
    assert result["class_index"] == 2
    assert set(result["probabilities"]) == {"Non_Demented", "Early_Impairment", "Dementia"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["pipeline"] == "research-128-preprocessed"


def test_research_volume_rejects_legacy_shape(tmp_path):
    scan_path = tmp_path / "legacy.nii.gz"
    write_volume(scan_path, shape=(96, 96, 96))

    with pytest.raises(ValueError, match="128³"):
        load_research_volume(scan_path)
