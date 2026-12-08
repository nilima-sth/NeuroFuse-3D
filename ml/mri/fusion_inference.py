"""Frozen 128-cube ResNet34 predictions + clinical inputs including MMSE -> XGBoost."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from mri.fusion.late_fusion import FeatureTransform

from ml.mri.fusion_contract import ARTIFACTS, CLASS_NAMES, CLINICAL_COLUMN_MAP, MODEL_NAME, MODEL_VERSION, PIPELINE_VERSION
from ml.mri.research_inference import EXPECTED_CHECKPOINT_SHA256, file_sha256, predict_preprocessed_128


@lru_cache(maxsize=2)
def _load_bundle(directory):
    root = Path(directory)
    for name, expected in ARTIFACTS.items():
        path = root / name
        if not path.is_file() or file_sha256(path) != expected:
            raise RuntimeError(f"Fusion Model artifact missing or failed integrity verification: {name}")
    model = XGBClassifier()
    model.load_model(root / "mri_clinical_mmse_model.ubj")
    transform = FeatureTransform.from_dict(json.loads((root / "mri_clinical_mmse_transform.json").read_text()))
    names = json.loads((root / "mri_clinical_mmse_feature_names.json").read_text())
    expected_names = [f"mri_probability_{i}" for i in range(3)] + list(transform.preprocessor.feature_names)
    if (names != expected_names or len(names) != 52 or model.n_features_in_ != 52
            or not np.array_equal(model.classes_, [0, 1, 2])
            or transform.name != "mri_plus_demographics_timestamped_cognitive_with_mmse"
            or transform.preprocessor.fitted_rows != 561 or "mmse" not in names):
        raise RuntimeError("Fusion Model feature order, MMSE or class contract is incompatible.")
    return model, transform


def clinical_frame(clinical):
    """Map editable web fields to the exact training columns; preserve real zeroes."""
    unknown = set(clinical) - set(CLINICAL_COLUMN_MAP)
    if unknown:
        raise ValueError(f"Unrecognized Fusion Model clinical fields: {sorted(unknown)}")
    values = {}
    for web_name, training_name in CLINICAL_COLUMN_MAP.items():
        value = clinical.get(web_name)
        number = np.nan if value in (None, "") else float(value)
        if np.isinf(number):
            raise ValueError(f"Clinical input {web_name} must be finite.")
        values[training_name] = number
    if not np.isnan(values["mmse"]) and not 0 <= values["mmse"] <= 30:
        raise ValueError("MMSE must be between 0 and 30.")
    return pd.DataFrame([values])


def fuse_probabilities(mri_probabilities, clinical, *, artifact_dir):
    """Shared inference seam: the same saved 52-column transform used in evaluation."""
    model, transform = _load_bundle(str(Path(artifact_dir).resolve()))
    mri = np.asarray(mri_probabilities, dtype=np.float64)
    if mri.shape != (3,) or not np.isfinite(mri).all() or (mri < 0).any() or not np.isclose(mri.sum(), 1, atol=1e-5):
        raise ValueError("Fusion Model requires three valid MRI class probabilities.")
    frame = clinical_frame(clinical)
    for index, value in enumerate(mri):
        frame[f"mri_probability_{index}"] = value
    features = transform.transform(frame)
    probabilities = model.predict_proba(features)[0]
    if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1, atol=1e-5):
        raise RuntimeError("Fusion Model produced invalid probabilities.")
    index = int(probabilities.argmax())
    return {
        "predicted_class": CLASS_NAMES[index], "class_index": index,
        "probabilities": {name: float(probabilities[i]) for i, name in enumerate(CLASS_NAMES)},
        "backbone": "resnet34", "model_name": MODEL_NAME, "model_version": MODEL_VERSION,
        "pipeline": PIPELINE_VERSION, "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "fusion_sha256": ARTIFACTS["mri_clinical_mmse_model.ubj"],
        "transform_sha256": ARTIFACTS["mri_clinical_mmse_transform.json"],
        "clinical_features_consumed": True, "mmse_included": True,
        "clinical_observed": [k for k, v in CLINICAL_COLUMN_MAP.items() if pd.notna(frame.at[0, v])],
        "clinical_missing": [k for k, v in CLINICAL_COLUMN_MAP.items() if pd.isna(frame.at[0, v])],
    }


def predict_fusion(*, nii_path, clinical, artifact_dir, checkpoint_path, expected_sha256,
                   processed_dir, split_manifest, work_dir, preprocessing_python,
                   original_filename="", demo_fixture=False):
    from ml.mri.fusion_preprocessing import prepare_fusion_scan

    # Check artifacts and clinical values before expensive preprocessing/CNN inference.
    _load_bundle(str(Path(artifact_dir).resolve()))
    clinical_frame(clinical)
    if expected_sha256 != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Fusion Model requires the selected frozen R4 checkpoint.")
    prepared, qc = prepare_fusion_scan(
        nii_path, processed_dir=processed_dir, split_manifest=split_manifest,
        work_dir=work_dir, preprocessing_python=preprocessing_python,
        original_filename=original_filename, demo_fixture=demo_fixture,
    )
    mri = predict_preprocessed_128(nii_path=prepared, checkpoint_path=checkpoint_path, expected_sha256=expected_sha256)
    result = fuse_probabilities([mri["probabilities"][name] for name in CLASS_NAMES], clinical, artifact_dir=artifact_dir)
    result["quality_control"] = qc
    return result
