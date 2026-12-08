"""Inference adapter for the frozen 128-cubed ResNet34 R4 research model.

This adapter intentionally accepts only volumes that have already completed the
research preprocessing pipeline.  Raw clinical uploads still belong to the
legacy path until HD-BET, N4 correction, resampling, and QC are available in the
web worker.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch

from mri.training.models import build_model


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_PATH = (
    REPO_ROOT
    / "data/processed/.training_runs/resnet34_r4_corrected_weighted_ce/best_checkpoint.pt"
)
EXPECTED_CHECKPOINT_SHA256 = "29530c6497dca25f5c3bee59a198a32daf3de453f948cd62f6ab9a8a25bf49a4"
EXPECTED_SPLIT_SHA256 = "f3637f57435a231fc55881a8623cdf7c2b96e203ec8aedae60c4e0383cc9a593"
EXPECTED_EPOCH = 12
EXPECTED_CLASS_MAPPING = {
    "0": "Non-Demented",
    "1": "Early Impairment",
    "2": "Dementia",
}

_DJANGO_CLASS_NAMES = {
    0: "Non_Demented",
    1: "Early_Impairment",
    2: "Dementia",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_checkpoint_metadata(checkpoint: dict[str, Any]) -> None:
    if checkpoint.get("split_identifier_sha256") != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("R4 checkpoint split identifier is incompatible.")
    if checkpoint.get("class_mapping") != EXPECTED_CLASS_MAPPING:
        raise RuntimeError("R4 checkpoint class mapping is incompatible.")
    if int(checkpoint.get("epoch", -1)) != EXPECTED_EPOCH:
        raise RuntimeError("R4 checkpoint is not the frozen epoch-12 selection.")

    model_config = checkpoint.get("config", {}).get("model", {})
    if model_config != {
        "name": "resnet34",
        "input_channels": 1,
        "num_classes": 3,
        "input_shape": [128, 128, 128],
    }:
        raise RuntimeError("R4 checkpoint model configuration is incompatible.")


@lru_cache(maxsize=2)
def _load_verified_model(
    checkpoint_path_text: str,
    expected_sha256: str,
    device_name: str,
) -> torch.nn.Module:
    checkpoint_path = Path(checkpoint_path_text).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "The frozen R4 research checkpoint is unavailable. Configure "
            "MRI_RESEARCH_128_CHECKPOINT or use the legacy pipeline."
        )
    if file_sha256(checkpoint_path) != expected_sha256:
        raise RuntimeError("R4 checkpoint failed SHA-256 integrity verification.")

    # weights_only=False is required because the training checkpoint also
    # contains optimizer and RNG state. The exact SHA-256 is verified first.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    _validate_checkpoint_metadata(checkpoint)
    model = build_model("resnet34", num_classes=3)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.requires_grad_(False)
    model.eval()
    return model.to(torch.device(device_name))


def load_research_volume(nii_path: str | Path) -> torch.Tensor:
    """Load one final research-pipeline NIfTI as ``[1, 1, 128, 128, 128]``."""
    path = Path(nii_path)
    try:
        image = nib.load(str(path))
        volume = np.asarray(image.dataobj, dtype=np.float32)
    except Exception as error:
        raise ValueError("The research input is not a readable NIfTI volume.") from error

    if image.ndim != 3 or volume.shape != (128, 128, 128):
        raise ValueError(
            f"Research inference requires an already-preprocessed 3D 128³ volume; got {volume.shape}."
        )
    if not np.isfinite(volume).all():
        raise ValueError("Research inference input contains NaN or infinite values.")
    if not np.any(volume != 0):
        raise ValueError("Research inference input has an empty brain region.")
    return torch.from_numpy(np.ascontiguousarray(volume)).unsqueeze(0).unsqueeze(0)


def predict_preprocessed_128(
    *,
    nii_path: str | Path,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    expected_sha256: str = EXPECTED_CHECKPOINT_SHA256,
) -> dict[str, Any]:
    """Classify one already-preprocessed 128³ scan with the frozen R4 model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_verified_model(str(Path(checkpoint_path).resolve()), expected_sha256, str(device))
    tensor = load_research_volume(nii_path).to(device)

    with torch.inference_mode():
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(tensor)
        probabilities_tensor = torch.softmax(logits.float(), dim=1)[0].cpu()

    class_index = int(torch.argmax(probabilities_tensor).item())
    probabilities = {
        _DJANGO_CLASS_NAMES[index]: float(probabilities_tensor[index].item())
        for index in range(3)
    }
    return {
        "predicted_class": _DJANGO_CLASS_NAMES[class_index],
        "class_index": class_index,
        "probabilities": probabilities,
        "backbone": "resnet34",
        "pipeline": "research-128-preprocessed",
        "model_version": "r4-epoch-12",
        "checkpoint_sha256": expected_sha256,
    }
