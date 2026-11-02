"""Run three-class MRI and clinical inference.

A 3D CNN supplies three class probabilities to an XGBoost classifier alongside
17 clinical variables. Callers select the backbone; the Django adapter uses
ResNet34. Clinical values use raw OASIS encodings and may be missing.

Use predict for raw T1 NIfTI scans or predict_preprocessed for normalized
96-cubed research fixtures. Labels describe CDR-derived groups, not pathology."""

import json
from pathlib import Path
from typing import Literal, TypedDict

import joblib
import numpy as np
import pandas as pd
import torch

from ml.artifacts import verified_artifact_file
from ml.mri.models.cnn_architectures import CLASSES, get_model
from ml.mri.preprocessing.clinical_features import build_clinical_row
from ml.mri.preprocessing.mri_pipeline import preprocess_single_scan

PROJECT = Path(__file__).resolve().parent
FINAL_MODELS_DIR = PROJECT / "final_models"

Backbone = Literal["resnet34", "densenet121"]

_BACKBONE_TO_ARCH = {
    "resnet34": "ResNet34",
    "densenet121": "DenseNet121",
}
_BACKBONE_TO_CHECKPOINT = {
    "resnet34": "ResNet34_best_auc.pth",
    "densenet121": "DenseNet121_best_auc.pth",
}

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Cache verified models and feature order for each worker process.
_CACHE: dict[Backbone, tuple[torch.nn.Module, object, list[str]]] = {}


class PredictionResult(TypedDict):
    predicted_class: str
    class_index: int
    probabilities: dict[str, float]
    backbone: Backbone


def _load_backbone(backbone: Backbone) -> tuple[torch.nn.Module, object, list[str]]:
    if backbone in _CACHE:
        return _CACHE[backbone]

    model_dir = FINAL_MODELS_DIR / backbone
    checkpoint_path = model_dir / _BACKBONE_TO_CHECKPOINT[backbone]
    fusion_path = model_dir / "fusion_xgb.pkl"
    report_path = model_dir / "fusion_report.json"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"CNN checkpoint not found: {checkpoint_path}")
    if not fusion_path.exists():
        raise FileNotFoundError(f"Fusion model not found: {fusion_path}")
    if not report_path.exists():
        raise FileNotFoundError(f"Fusion report not found: {report_path}")

    with verified_artifact_file(checkpoint_path) as checkpoint_handle:
        checkpoint = torch.load(checkpoint_handle, map_location=_DEVICE, weights_only=True)
    # Checkpoints store class_names as the literal data/preprocessed/
    # subfolder names used during training (e.g. "0_Non_Demented"), not
    # the bare CLASSES list -- strip the "<digit>_" ordinal prefix for
    # clean output labels, but keep the checkpoint's own order/spelling
    # as the source of truth rather than assuming it matches CLASSES.
    class_names = [c.split("_", 1)[1] if c[:1].isdigit() else c
                   for c in checkpoint["class_names"]]
    if class_names != CLASSES:
        raise ValueError(
            f"Checkpoint class_names {checkpoint['class_names']} (normalized: "
            f"{class_names}) don't match expected {CLASSES} -- refusing to use "
            f"a possibly mismatched checkpoint."
        )

    cnn_model = get_model(_BACKBONE_TO_ARCH[backbone])
    cnn_model.load_state_dict(checkpoint["model_state_dict"])
    cnn_model.to(_DEVICE)
    cnn_model.eval()

    with verified_artifact_file(fusion_path) as fusion_handle:
        fusion_model = joblib.load(fusion_handle)
    report = json.loads(report_path.read_text())
    feature_columns: list[str] = report["feature_columns"]

    model_features = list(fusion_model.feature_names_in_)
    if model_features != feature_columns:
        raise ValueError(
            f"{fusion_path} feature order {model_features} doesn't match "
            f"{report_path} feature_columns {feature_columns} -- refusing to "
            f"predict with a possibly misaligned fusion model."
        )

    _CACHE[backbone] = (cnn_model, fusion_model, feature_columns)
    return _CACHE[backbone]


def _cnn_probabilities(cnn_model: torch.nn.Module, volume: np.ndarray) -> np.ndarray:
    """(96, 96, 96) preprocessed array -> length-3 softmax probability
    vector, in CLASSES order."""
    tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).to(_DEVICE)  # (1, 1, 96, 96, 96)
    with torch.no_grad():
        logits = cnn_model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    return probs


def _predict_preprocessed_volume(volume: np.ndarray, clinical: dict, backbone: Backbone) -> PredictionResult:
    """Run the model on an already normalized 96^3 OASIS demo volume."""
    if tuple(volume.shape) != (96, 96, 96):
        raise ValueError(f"preprocessed MRI fixture must be 96^3, got {volume.shape}")
    cnn_model, fusion_model, feature_columns = _load_backbone(backbone)
    cnn_probs = _cnn_probabilities(cnn_model, volume.astype(np.float32, copy=False))
    prefix = "resnet" if backbone == "resnet34" else "densenet"
    cnn_prob_row = pd.Series({f"{prefix}_prob_{i}": float(p) for i, p in enumerate(cnn_probs)})
    row = pd.concat([cnn_prob_row, build_clinical_row(clinical)])
    fusion_probs = fusion_model.predict_proba(row.reindex(feature_columns).to_frame().T)[0]
    class_index = int(np.argmax(fusion_probs))
    return {
        "predicted_class": CLASSES[class_index],
        "class_index": class_index,
        "probabilities": {c: float(p) for c, p in zip(CLASSES, fusion_probs, strict=False)},
        "backbone": backbone,
    }


def predict_preprocessed(nii_path: str | Path, clinical: dict, backbone: Backbone) -> PredictionResult:
    """Run inference on a repository-provided, preprocessed 3D NIfTI fixture."""
    import nibabel as nib

    image = nib.load(str(nii_path))
    return _predict_preprocessed_volume(
        np.asarray(image.get_fdata(dtype=np.float32)), clinical, backbone
    )


def predict(
    nii_path: str | Path,
    clinical: dict,
    backbone: Backbone,
) -> PredictionResult:
    """Raw T1w .nii/.nii.gz + a clinical dict -> a 3-stage prediction.

    `backbone` is required -- "resnet34" or "densenet121" -- both are
    equally supported, first-class pipelines; there is no implicit
    default.

    `clinical` keys must be a subset of
    preprocessing.clinical_features.CLINICAL_FIELDS, already encoded
    exactly as the OASIS-3 UDS source columns are (see that module's
    docstring). Any field the caller doesn't have can be omitted --
    the fusion model handles missing values natively.
    """
    if backbone not in _BACKBONE_TO_ARCH:
        raise ValueError(f"backbone must be one of {list(_BACKBONE_TO_ARCH)}, got {backbone!r}")

    cnn_model, fusion_model, feature_columns = _load_backbone(backbone)

    volume = preprocess_single_scan(nii_path)
    cnn_probs = _cnn_probabilities(cnn_model, volume)

    prefix = "resnet" if backbone == "resnet34" else "densenet"
    cnn_prob_row = pd.Series(
        {f"{prefix}_prob_{i}": float(p) for i, p in enumerate(cnn_probs)}
    )
    clinical_row = build_clinical_row(clinical)

    row = pd.concat([cnn_prob_row, clinical_row])
    X = row.reindex(feature_columns).to_frame().T

    fusion_probs = fusion_model.predict_proba(X)[0]
    class_index = int(np.argmax(fusion_probs))

    return {
        "predicted_class": CLASSES[class_index],
        "class_index": class_index,
        "probabilities": {c: float(p) for c, p in zip(CLASSES, fusion_probs, strict=False)},
        "backbone": backbone,
    }
