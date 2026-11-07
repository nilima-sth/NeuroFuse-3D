"""Guarded R4 cross-fitting helpers for clinical late fusion."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from mri.training.data import (
    MRISplitDataset,
    build_transforms,
    calculate_class_weights,
    create_dataloader,
)
from mri.training.models import build_model
from mri.training.production import (
    ProductionTrainingConfig,
    file_sha256,
    load_production_config,
    validation_metrics,
)


OOF_PROBABILITY_COLUMNS = ("mri_probability_0", "mri_probability_1", "mri_probability_2")
EXPECTED_CLASS_MAPPING = {
    "0": "Non-Demented",
    "1": "Early Impairment",
    "2": "Dementia",
}


def project_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_oof_protocol(path: Path, *, project_root: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("experiment", {}).get("name") != "mri_clinical_oof_r4":
        raise ValueError("Unexpected OOF protocol configuration.")
    protocol = raw.get("protocol", {})
    required = {
        "outer_folds": 5,
        "fold_seed": 42,
        "model_seed_policy": "4200_plus_fold",
        "inner_validation_fraction": 0.2,
        "checkpoint_selection": "inner_validation_macro_f1",
        "outer_held_use": "probability_generation_once_after_checkpoint_selection",
        "original_validation_prohibited": True,
        "original_test_prohibited": True,
        "expected_original_train_records": 561,
        "expected_original_validation_records": 120,
        "expected_original_test_records": 120,
    }
    if protocol != required:
        raise ValueError("OOF protocol differs from the predeclared leakage-control contract.")
    if raw.get("backbone", {}).get("policy") != "resnet34_r4_corrected_weighted_ce":
        raise ValueError("OOF generation must retain the R4 training policy.")
    if raw["backbone"].get("initialization") != "from_scratch_per_fold":
        raise ValueError("Each OOF CNN must initialize from scratch.")
    if not raw["backbone"].get("pretrained_checkpoint_prohibited"):
        raise ValueError("A full-development R4 checkpoint must not initialize OOF folds.")

    development = pd.read_csv(project_path(project_root, raw["data"]["development_manifest"]))
    counts = development["split"].value_counts().to_dict()
    if counts != {"train": 561, "validation": 120}:
        raise ValueError("Development manifest no longer has the approved 561/120 partition.")
    original = pd.read_csv(project_path(project_root, raw["data"]["original_split_manifest"]))
    original_counts = original["split"].value_counts().to_dict()
    if original_counts != {"train": 561, "validation": 120, "test": 120}:
        raise ValueError("Original MRI split no longer has the approved 561/120/120 partition.")
    return raw


def _subject_set(frame: pd.DataFrame) -> set[str]:
    return set(frame["oasis_id"].astype(str))


def validate_fold_manifests(
    *,
    development_manifest: Path,
    original_split_manifest: Path,
    training_manifest: Path,
    held_manifest: Path,
    fold: int,
) -> dict[str, Any]:
    if fold not in range(5):
        raise ValueError("OOF fold must be between 0 and 4.")
    development = pd.read_csv(development_manifest)
    original = pd.read_csv(original_split_manifest)
    training = pd.read_csv(training_manifest)
    held = pd.read_csv(held_manifest)
    original_train = development.loc[development["split"].eq("train")].copy()
    original_validation = development.loc[development["split"].eq("validation")].copy()
    if len(original_train) != 561 or len(original_validation) != 120:
        raise ValueError("Unexpected original development split counts.")
    original_counts = original["split"].value_counts().to_dict()
    if original_counts != {"train": 561, "validation": 120, "test": 120}:
        raise ValueError("Unexpected original MRI split counts.")
    source_train_subjects = _subject_set(original.loc[original["split"].eq("train")])
    source_validation_subjects = _subject_set(original.loc[original["split"].eq("validation")])
    source_test_subjects = _subject_set(original.loc[original["split"].eq("test")])
    if _subject_set(original_train) != source_train_subjects:
        raise ValueError("Development training subjects differ from the original split.")
    if _subject_set(original_validation) != source_validation_subjects:
        raise ValueError("Development validation subjects differ from the original split.")
    if set(training["split"]) != {"train", "validation"} or set(held["split"]) != {"validation"}:
        raise ValueError("Fold manifests have unexpected split labels.")
    if training["relative_path"].duplicated().any() or held["relative_path"].duplicated().any():
        raise ValueError("Fold manifests repeat an MRI path.")

    training_subjects = _subject_set(training)
    held_subjects = _subject_set(held)
    original_train_subjects = _subject_set(original_train)
    original_validation_subjects = _subject_set(original_validation)
    if training_subjects & held_subjects:
        raise ValueError("Outer-held subjects overlap fold checkpoint training data.")
    if (training_subjects | held_subjects) != original_train_subjects:
        raise ValueError("Fold manifests do not partition the 561 original training subjects.")
    if (training_subjects | held_subjects) & original_validation_subjects:
        raise ValueError("An original validation subject entered OOF generation.")
    if (training_subjects | held_subjects) & source_test_subjects:
        raise ValueError("An original test subject entered OOF generation.")
    if len(training_subjects) != len(training) or len(held_subjects) != len(held):
        raise ValueError("OOF generation requires exactly one scan per subject.")
    return {
        "fold": fold,
        "inner_train_records": int(training["split"].eq("train").sum()),
        "inner_validation_records": int(training["split"].eq("validation").sum()),
        "outer_held_records": int(len(held)),
        "training_manifest_sha256": file_sha256(training_manifest),
        "held_manifest_sha256": file_sha256(held_manifest),
        "original_validation_records_excluded": int(len(original_validation)),
        "original_test_records_excluded": 120,
        "subject_overlap": False,
    }


def build_fold_training_config(
    *,
    base_config_path: Path,
    training_manifest: Path,
    output_dir: Path,
    fold: int,
) -> ProductionTrainingConfig:
    """Clone R4 policy while deriving weights from this fold's inner training rows."""
    base = load_production_config(base_config_path)
    manifest = pd.read_csv(training_manifest)
    train_targets = pd.to_numeric(
        manifest.loc[manifest["split"].eq("train"), "target_class"], errors="raise",
    ).astype(int).to_numpy()
    weights = tuple(float(value) for value in calculate_class_weights(train_targets).tolist())
    seed = 4200 + fold
    raw = copy.deepcopy(base.raw)
    raw["experiment"] = {
        "name": f"mri_clinical_oof_r4_fold_{fold}",
        "output_dir": str(output_dir),
        "random_seed": seed,
    }
    raw["data"]["split_manifest"] = str(training_manifest)
    raw["loss"]["class_weights"] = list(weights)
    raw["oof_contract"] = {
        "fold": fold,
        "initialization": "from_scratch",
        "checkpoint_selection": "inner_validation_macro_f1",
        "outer_held_not_in_this_manifest": True,
        "original_validation_prohibited": True,
        "original_test_prohibited": True,
    }
    return replace(
        base,
        raw=raw,
        output_dir=output_dir,
        split_manifest=training_manifest,
        seed=seed,
        class_weights=weights,
    )


@torch.inference_mode()
def predict_outer_held(
    *,
    checkpoint_path: Path,
    training_config: ProductionTrainingConfig,
    held_manifest: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Predict one outer fold after the inner-validation checkpoint is locked."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("split_identifier_sha256") != file_sha256(training_config.split_manifest):
        raise ValueError("Checkpoint was not trained from this fold training manifest.")
    if payload.get("random_seed") != training_config.seed or payload.get("config") != training_config.raw:
        raise ValueError("Checkpoint configuration does not match the declared OOF fold.")
    if payload.get("class_mapping") != EXPECTED_CLASS_MAPPING:
        raise ValueError("Checkpoint class mapping differs from the approved three-class task.")

    training_subjects = _subject_set(pd.read_csv(training_config.split_manifest))
    held_frame = pd.read_csv(held_manifest)
    if training_subjects & _subject_set(held_frame):
        raise ValueError("Refusing to predict a subject present in fold training data.")
    dataset = MRISplitDataset(
        held_manifest,
        training_config.processed_dir,
        split="validation",
        transform=build_transforms(training=False),
    )
    loader = create_dataloader(dataset, batch_size=1, num_workers=training_config.num_workers, shuffle=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to generate 3D R4 OOF probabilities.")
    device = torch.device("cuda")
    model = build_model(training_config.model_name).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    probabilities: list[np.ndarray] = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=training_config.amp):
            logits = model(images)
        if logits.shape[1:] != (3,) or not torch.isfinite(logits).all():
            raise RuntimeError("OOF prediction produced invalid logits.")
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    probability_array = np.concatenate(probabilities)
    records = dataset.records[["oasis_id", "relative_path", "target_class", "target_label"]].copy()
    for index, name in enumerate(OOF_PROBABILITY_COLUMNS):
        records[name] = probability_array[:, index]
    records["predicted_class"] = probability_array.argmax(axis=1)
    records["oof_fold"] = int(payload["config"]["oof_contract"]["fold"])
    metrics = validation_metrics(
        records["target_class"].to_numpy(dtype=np.int64),
        probability_array,
        class_mapping=EXPECTED_CLASS_MAPPING,
    )
    report = {
        "fold": int(records["oof_fold"].iloc[0]),
        "records": int(len(records)),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_selected_by": "inner_validation_macro_f1",
        "outer_labels_used_for_checkpoint_selection": False,
        "probability_rows_sum_to_one": bool(np.allclose(probability_array.sum(axis=1), 1.0)),
        "metrics_for_reporting_not_selection": metrics,
    }
    return records, report


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
