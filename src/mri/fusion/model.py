"""Feature-level MRI and demographic early-fusion models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from mri.training.models import build_model


EXPECTED_CLASS_MAPPING = {"0": "Non-Demented", "1": "Early Impairment", "2": "Dementia"}


def load_frozen_resnet34_classifier(
    checkpoint_path: Path,
    *,
    expected_split_hash: str,
    expected_epoch: int,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load the selected R4 classifier, validate its provenance, and freeze it."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("split_identifier_sha256") != expected_split_hash:
        raise ValueError("R4 checkpoint split hash is incompatible.")
    if checkpoint.get("class_mapping") != EXPECTED_CLASS_MAPPING:
        raise ValueError("R4 checkpoint class mapping is incompatible.")
    if int(checkpoint.get("epoch", -1)) != expected_epoch:
        raise ValueError("R4 checkpoint epoch is not the frozen selected epoch.")
    model = build_model("resnet34")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if not isinstance(model.fc, nn.Linear) or model.fc.in_features != 512:
        raise RuntimeError("Unexpected ResNet34 classifier layout.")
    model.requires_grad_(False)
    model.eval()
    return model, checkpoint


def load_frozen_resnet34_encoder(
    checkpoint_path: Path,
    *,
    expected_split_hash: str,
    expected_epoch: int,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load the selected R4 checkpoint and expose its 512-value embedding."""
    model, checkpoint = load_frozen_resnet34_classifier(
        checkpoint_path,
        expected_split_hash=expected_split_hash,
        expected_epoch=expected_epoch,
    )
    model.fc = nn.Identity()
    return model, checkpoint


class DemographicEarlyFusionClassifier(nn.Module):
    """Fuse a frozen MRI embedding with train-processed demographics."""

    def __init__(
        self,
        *,
        clinical_input_dim: int,
        mri_embedding_dim: int = 512,
        mri_projection_dim: int = 64,
        clinical_hidden_dim: int = 32,
        clinical_embedding_dim: int = 16,
        fusion_hidden_dim: int = 64,
        dropout: float = 0.15,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        if min(
            clinical_input_dim, mri_embedding_dim, mri_projection_dim,
            clinical_hidden_dim, clinical_embedding_dim, fusion_hidden_dim, num_classes,
        ) < 1:
            raise ValueError("Fusion dimensions must be positive.")
        if not 0 <= dropout < 1:
            raise ValueError("Fusion dropout must be in [0, 1).")
        self.mri_branch = nn.Sequential(
            nn.LayerNorm(mri_embedding_dim),
            nn.Linear(mri_embedding_dim, mri_projection_dim),
            nn.ReLU(),
        )
        self.clinical_branch = nn.Sequential(
            nn.Linear(clinical_input_dim, clinical_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(clinical_hidden_dim, clinical_embedding_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(mri_projection_dim + clinical_embedding_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def forward(self, mri_embedding: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        if mri_embedding.ndim != 2 or clinical.ndim != 2:
            raise ValueError("Fusion inputs must both be [batch, features].")
        if mri_embedding.shape[0] != clinical.shape[0]:
            raise ValueError("MRI and clinical fusion batches must have equal size.")
        return self.classifier(torch.cat((self.mri_branch(mri_embedding), self.clinical_branch(clinical)), dim=1))


class ResidualClinicalFusionClassifier(nn.Module):
    """Add a small clinical correction while preserving frozen MRI logits."""

    def __init__(
        self,
        *,
        clinical_input_dim: int,
        hidden_dim: int = 16,
        dropout: float = 0.1,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        if min(clinical_input_dim, hidden_dim, num_classes) < 1:
            raise ValueError("Residual fusion dimensions must be positive.")
        if not 0 <= dropout < 1:
            raise ValueError("Residual fusion dropout must be in [0, 1).")
        self.clinical_correction = nn.Sequential(
            nn.Linear(clinical_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        final = self.clinical_correction[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, mri_logits: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        if mri_logits.ndim != 2 or clinical.ndim != 2:
            raise ValueError("Residual fusion inputs must both be [batch, features].")
        if mri_logits.shape[0] != clinical.shape[0] or mri_logits.shape[1] != 3:
            raise ValueError("Residual fusion requires aligned three-class MRI logits.")
        return mri_logits + self.clinical_correction(clinical)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
