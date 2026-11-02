"""
3D CNN architecture factory -- extracted from training/train_v3_3class.py
so inference.py and any future training script share one definition
instead of two copies that can silently drift apart.
"""

import torch.nn as nn
from monai.networks.nets import DenseNet121, resnet34

CLASSES = ["Non_Demented", "Early_Impairment", "Moderate_Severe"]


def get_model(name: str) -> nn.Module:
    if name == "DenseNet121":
        return DenseNet121(spatial_dims=3, in_channels=1, out_channels=len(CLASSES))
    if name == "ResNet34":
        # Equivalent to manually specifying
        # ResNet(block='basic', layers=[3,4,6,3], block_inplanes=[64,128,256,512], ...)
        # -- resnet34() is MONAI's convenience factory for exactly that configuration.
        return resnet34(spatial_dims=3, n_input_channels=1, num_classes=len(CLASSES))
    raise ValueError(f"Unknown model: {name}")
