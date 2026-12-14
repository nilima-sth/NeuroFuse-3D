"""Frozen binary ResNet34 ensemble + clinical/MMSE XGBoost inference."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from mri.fusion.preprocessing import TemporalClinicalPreprocessor
from ml.mri.fusion_inference import clinical_frame
from ml.mri.research_inference import file_sha256

MODEL_NAME = "Fusion Model"
MODEL_VERSION = "fusion-binary-v1"
PIPELINE_VERSION = "resnet34-128-binary-ensemble-xgboost-mmse-v1"
CLASS_NAMES = ("Non-impaired", "Impaired")
MODEL_SHA256 = "d1362e0c8ef15cd2a8f2b8f1c0f606605be46cfcadadfc882530dd77364b3a83"
FUSION_SHA256 = "4b2cb4dd320e3bfbce976f244a7116f800346ce660fcc34dbb374a95c9137b23"
TRANSFORM_SHA256 = "875e3bb411e0674b64761d13014dd7a0ebe09a1fedec51cb6ce3457a04f9c4ac"
CHECKPOINT_SHA256 = (
    "436fc2590bc61d634479ac66f246974e1ba9813b1f8969bba622994af4682329",
    "5c9d96a0327ba2e5d9ff8508b6f6834399a5c70a34063303ebdfb5b512468d6c",
    "3b18860ac29b5239c397fbaf6b88c71f886121df3fc01b8ba41a6dde30e5ff9f",
)


@lru_cache(maxsize=2)
def load_bundle(directory):
    root = Path(directory)
    metadata_path = root / "model.json"
    if not metadata_path.is_file() or file_sha256(metadata_path) != MODEL_SHA256:
        raise RuntimeError("Binary Fusion Model metadata failed integrity verification.")
    metadata = json.loads(metadata_path.read_text())
    for name in ("fusion.ubj", "preprocessor.json", "thresholds.json", *metadata["cnn_checkpoints"]):
        if not (root/name).is_file() or file_sha256(root/name) != metadata["artifact_sha256"][name]:
            raise RuntimeError(f"Binary Fusion Model artifact failed integrity verification: {name}")
    processor = TemporalClinicalPreprocessor.from_dict(json.loads((root/"preprocessor.json").read_text()))
    model = XGBClassifier()
    model.load_model(root/"fusion.ubj")
    thresholds = json.loads((root/"thresholds.json").read_text())["values"]
    if (metadata["class_names"] != list(CLASS_NAMES) or thresholds != metadata["thresholds"]
            or "mmse" not in processor.feature_names or model.n_features_in_ != processor.output_dim + 1
            or not np.array_equal(model.classes_, [0, 1])):
        raise RuntimeError("Binary Fusion Model feature, threshold or class contract is incompatible.")
    return metadata, processor, model


def fuse_probability(mri_probability, clinical, *, artifact_dir):
    metadata, processor, model = load_bundle(str(Path(artifact_dir).resolve()))
    if not np.isfinite(mri_probability) or not 0 <= mri_probability <= 1:
        raise ValueError("A valid binary MRI probability is required.")
    frame = clinical_frame(clinical)
    features = np.column_stack(([mri_probability], processor.transform(frame)))
    probability = float(model.predict_proba(features)[0, 1])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise RuntimeError("Binary Fusion Model produced an invalid probability.")
    threshold = metadata["thresholds"]["fusion"]
    index = int(probability >= threshold)
    from ml.mri.fusion_contract import CLINICAL_COLUMN_MAP
    return dict(predicted_class=CLASS_NAMES[index], class_index=index,
                probabilities={CLASS_NAMES[0]: 1-probability, CLASS_NAMES[1]: probability},
                decision_threshold=threshold, threshold_objective="validation F1",
                model_name=MODEL_NAME, model_version=MODEL_VERSION, pipeline=PIPELINE_VERSION,
                checkpoint_sha256=[metadata["artifact_sha256"][name] for name in metadata["cnn_checkpoints"]],
                fusion_sha256=FUSION_SHA256, transform_sha256=TRANSFORM_SHA256,
                clinical_features_consumed=True, mmse_included=True,
                clinical_observed=[k for k,v in CLINICAL_COLUMN_MAP.items() if frame[v].notna().iloc[0]],
                clinical_missing=[k for k,v in CLINICAL_COLUMN_MAP.items() if frame[v].isna().iloc[0]])


def ensemble_probability(nii_path, *, artifact_dir):
    import torch
    from monai.networks.nets import resnet34
    from ml.mri.research_inference import load_research_volume

    metadata, _, _ = load_bundle(str(Path(artifact_dir).resolve()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor = load_research_volume(nii_path).to(device)
    model = resnet34(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=2).to(device)
    probabilities = []
    for name in metadata["cnn_checkpoints"]:
        checkpoint = torch.load(Path(artifact_dir)/name, map_location="cpu", weights_only=True)
        if checkpoint.get("pretrained") is not False or checkpoint.get("class_names") != list(CLASS_NAMES):
            raise RuntimeError("Expected the frozen scratch-trained binary CNN checkpoint.")
        model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
        model.eval()
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(tensor)
        probabilities.append(float(torch.softmax(logits.float(), 1)[0, 1].item()))
    return float(np.mean(probabilities))


def predict_binary_fusion(*, nii_path, clinical, artifact_dir, processed_dir, split_manifest,
                          work_dir, preprocessing_python, original_filename="", demo_fixture=False):
    from ml.mri.fusion_preprocessing import prepare_fusion_scan

    load_bundle(str(Path(artifact_dir).resolve()))
    clinical_frame(clinical)
    prepared, qc = prepare_fusion_scan(nii_path, processed_dir=processed_dir, split_manifest=split_manifest,
                                     work_dir=work_dir, preprocessing_python=preprocessing_python,
                                     original_filename=original_filename, demo_fixture=demo_fixture)
    probability = ensemble_probability(prepared, artifact_dir=artifact_dir)
    result = fuse_probability(probability, clinical, artifact_dir=artifact_dir)
    result["quality_control"] = qc
    return result
