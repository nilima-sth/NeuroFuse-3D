"""Reusable MONAI 3D MRI classification model factory."""

from __future__ import annotations

import torch.nn as nn
from monai.networks.nets import DenseNet121, resnet34


def build_model(name: str, *, num_classes: int = 3) -> nn.Module:
    """Build a 3D single-channel ResNet34 or DenseNet121 classifier."""
    normalized = name.lower().replace("-", "").replace("_", "")
    if normalized == "resnet34":
        return resnet34(spatial_dims=3, n_input_channels=1, num_classes=num_classes)
    if normalized == "densenet121":
        return DenseNet121(spatial_dims=3, in_channels=1, out_channels=num_classes)
    raise ValueError("Unsupported model. Choose 'resnet34' or 'densenet121'.")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
