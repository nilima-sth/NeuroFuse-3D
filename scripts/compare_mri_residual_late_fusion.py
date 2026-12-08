#!/usr/bin/env python3
"""Select a frozen-R4 fusion strategy by train-only CV, then validate once."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.model import (  # noqa: E402
    EXPECTED_CLASS_MAPPING,
    ResidualClinicalFusionClassifier,
    load_frozen_resnet34_classifier,
    trainable_parameter_count,
)
from mri.fusion.preprocessing import DemographicMMSEPreprocessor, DemographicPreprocessor  # noqa: E402
from mri.fusion.training import (  # noqa: E402
    align_clinical_to_mri_records,
    tensor_loader,
    train_fusion_epoch,
    validate_development_manifest,
    validate_fusion_epoch,
    write_json,
)
from mri.training.data import MRISplitDataset, build_transforms, create_dataloader  # noqa: E402
from mri.training.production import file_sha256, set_training_seed, validation_metrics  # noqa: E402


CONFIG = ROOT / "configs/mri_residual_late_fusion_cv.yaml"
FEATURE_GROUPS = ("demographics_only", "demographics_plus_mmse")


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_config() -> dict[str, Any]:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if raw["experiment"]["name"] != "mri_residual_late_fusion_cv":
        raise ValueError("Unexpected fusion comparison experiment name.")
    protocol = raw["protocol"]
    if protocol != {
        "folds": 5,
        "selection_metric": "mean_training_cv_macro_f1",
        "primary_feature_group": "demographics_only",
        "mmse_role": "outcome_proximal_ablation_only",
        "validation_evaluations_after_lock": 1,
        "test_access_prohibited": True,
    }:
        raise ValueError("Fusion comparison protocol differs from the predeclared contract.")
    if not raw["backbone"]["frozen"] or raw["backbone"]["checkpoint_epoch"] != 12:
        raise ValueError("Fusion comparison requires frozen selected R4 epoch 12.")
    weights = tuple(float(value) for value in raw["training"]["class_weights"])
    if not np.allclose(weights, (0.605178, 1.126506, 2.174419), atol=5e-7, rtol=0):
        raise ValueError("Unexpected fusion class weights.")
    return raw


def make_preprocessor(feature_group: str, frame: pd.DataFrame):
    if feature_group == "demographics_only":
        return DemographicPreprocessor.fit(frame)
    if feature_group == "demographics_plus_mmse":
        return DemographicMMSEPreprocessor.fit(frame)
    raise ValueError(f"Unsupported feature group: {feature_group}")


@torch.inference_mode()
def extract_logits(model, dataset, device: torch.device, *, split: str) -> np.ndarray:
    loader = create_dataloader(dataset, batch_size=1, num_workers=0, shuffle=False)
    values: list[np.ndarray] = []
    started = time.monotonic()
    for index, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images)
        if logits.shape != (images.shape[0], 3) or not torch.isfinite(logits).all():
            raise RuntimeError("Frozen R4 produced invalid logits.")
        values.append(logits.float().cpu().numpy())
        if index == 1 or index % 100 == 0 or index == len(loader):
            print(json.dumps({
                "stage": "r4_logits", "split": split, "completed": index,
                "total": len(loader), "elapsed_seconds": round(time.monotonic() - started, 1),
            }), flush=True)
    return np.concatenate(values).astype(np.float32, copy=False)


def probabilities_from_logits(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return (exponent / exponent.sum(axis=1, keepdims=True)).astype(np.float32)


def metric_summary(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    return validation_metrics(targets, probabilities, class_mapping=EXPECTED_CLASS_MAPPING)


def residual_fold(
    train_logits: np.ndarray,
    frame: pd.DataFrame,
    targets: np.ndarray,
    train_indices: np.ndarray,
    held_indices: np.ndarray,
    *,
    feature_group: str,
    candidate: dict[str, Any],
    training: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    fit_frame = frame.iloc[train_indices].copy()
    held_frame = frame.iloc[held_indices].copy()
    preprocessor = make_preprocessor(feature_group, fit_frame)
    fit_features = preprocessor.transform(fit_frame)
    held_features = preprocessor.transform(held_frame)
    set_training_seed(seed)
    model = ResidualClinicalFusionClassifier(
        clinical_input_dim=preprocessor.output_dim,
        hidden_dim=int(candidate["hidden_dim"]),
        dropout=float(candidate["dropout"]),
    )
    initial_logits = torch.from_numpy(train_logits[held_indices])
    initial_clinical = torch.from_numpy(held_features)
    if not torch.equal(model(initial_logits, initial_clinical), initial_logits):
        raise RuntimeError("Residual model did not initialize at the exact R4 logits.")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(candidate["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(training["class_weights"], dtype=torch.float32))
    loader = tensor_loader(
        train_logits[train_indices], fit_features, targets[train_indices],
        batch_size=int(training["batch_size"]), shuffle=True, seed=seed,
    )
    for _ in range(int(candidate["epochs"])):
        train_fusion_epoch(model, loader, criterion, optimizer, torch.device("cpu"))
    held_loader = tensor_loader(
        train_logits[held_indices], held_features, targets[held_indices],
        batch_size=int(training["batch_size"]), shuffle=False, seed=seed,
    )
    return validate_fusion_epoch(model, held_loader, criterion, torch.device("cpu"))


def late_fold(
    train_logits: np.ndarray,
    frame: pd.DataFrame,
    targets: np.ndarray,
    train_indices: np.ndarray,
    held_indices: np.ndarray,
    *,
    feature_group: str,
    candidate: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    fit_frame = frame.iloc[train_indices].copy()
    held_frame = frame.iloc[held_indices].copy()
    preprocessor = make_preprocessor(feature_group, fit_frame)
    fit_features = preprocessor.transform(fit_frame)
    held_features = preprocessor.transform(held_frame)
    probabilities = probabilities_from_logits(train_logits)
    model = HistGradientBoostingClassifier(
        learning_rate=float(candidate["learning_rate"]),
        max_iter=int(candidate["max_iter"]),
        max_leaf_nodes=int(candidate["max_leaf_nodes"]),
        l2_regularization=float(candidate["l2_regularization"]),
        class_weight="balanced",
        early_stopping=False,
        random_state=seed,
    )
    model.fit(np.column_stack((probabilities[train_indices], fit_features)), targets[train_indices])
    predicted = model.predict_proba(np.column_stack((probabilities[held_indices], held_features)))
    return metric_summary(targets[held_indices], predicted)


def aggregate_candidate(
    *, family: str, feature_group: str, candidate_index: int,
    candidate: dict[str, Any], folds: list[dict[str, Any]],
) -> dict[str, Any]:
    aggregate: dict[str, Any] = {
        "candidate_id": f"{family}:{feature_group}:{candidate_index}",
        "family": family,
        "feature_group": feature_group,
        "parameters": candidate,
        "folds": folds,
    }
    for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_roc_auc"):
        values = np.asarray([fold[metric] for fold in folds], dtype=float)
        aggregate[f"mean_{metric}"] = float(values.mean())
        aggregate[f"std_{metric}"] = float(values.std(ddof=0))
    return aggregate


def rank_key(result: dict[str, Any]) -> tuple[float, float, str]:
    return (result["mean_macro_f1"], result["mean_macro_roc_auc"], result["candidate_id"])


def fit_locked_model(
    selected: dict[str, Any], logits: np.ndarray, frame: pd.DataFrame,
    targets: np.ndarray, training: dict[str, Any], seed: int,
):
    preprocessor = make_preprocessor(selected["feature_group"], frame)
    features = preprocessor.transform(frame)
    if selected["family"] == "residual":
        candidate = selected["parameters"]
        set_training_seed(seed)
        model = ResidualClinicalFusionClassifier(
            clinical_input_dim=preprocessor.output_dim,
            hidden_dim=int(candidate["hidden_dim"]),
            dropout=float(candidate["dropout"]),
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(candidate["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
        )
        criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(training["class_weights"], dtype=torch.float32))
        loader = tensor_loader(
            logits, features, targets, batch_size=int(training["batch_size"]), shuffle=True, seed=seed,
        )
        for _ in range(int(candidate["epochs"])):
            train_fusion_epoch(model, loader, criterion, optimizer, torch.device("cpu"))
        return model, preprocessor
    candidate = selected["parameters"]
    model = HistGradientBoostingClassifier(
        learning_rate=float(candidate["learning_rate"]), max_iter=int(candidate["max_iter"]),
        max_leaf_nodes=int(candidate["max_leaf_nodes"]), l2_regularization=float(candidate["l2_regularization"]),
        class_weight="balanced", early_stopping=False, random_state=seed,
    )
    model.fit(np.column_stack((probabilities_from_logits(logits), features)), targets)
    return model, preprocessor


def evaluate_locked(model, preprocessor, selected, logits, frame, targets, training):
    features = preprocessor.transform(frame)
    if selected["family"] == "residual":
        criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(training["class_weights"], dtype=torch.float32))
        loader = tensor_loader(
            logits, features, targets, batch_size=int(training["batch_size"]), shuffle=False, seed=42,
        )
        return validate_fusion_epoch(model, loader, criterion, torch.device("cpu"))
    values = np.column_stack((probabilities_from_logits(logits), features))
    return metric_summary(targets, model.predict_proba(values))


def main() -> None:
    raw = load_config()
    output_dir = project_path(raw["experiment"]["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Fusion comparison output already exists; refusing to overwrite or retune it.")
    data = raw["data"]
    backbone = raw["backbone"]
    split_manifest = project_path(data["mri_split_manifest"])
    development_manifest = project_path(data["development_fusion_manifest"])
    checkpoint_path = project_path(backbone["checkpoint"])
    if file_sha256(split_manifest) != backbone["split_sha256"]:
        raise ValueError("MRI split hash differs from the selected R4 contract.")
    if file_sha256(checkpoint_path) != backbone["checkpoint_sha256"]:
        raise ValueError("R4 checkpoint hash differs from the selected artifact.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for deterministic 3D R4 logit extraction.")

    clinical = pd.read_csv(development_manifest)
    audit = validate_development_manifest(clinical)
    train_dataset = MRISplitDataset(
        development_manifest, project_path(data["processed_dir"]), split="train",
        transform=build_transforms(training=False),
    )
    train_frame = align_clinical_to_mri_records(clinical, train_dataset.records)
    targets = train_dataset.targets
    device = torch.device("cuda")
    classifier, checkpoint = load_frozen_resnet34_classifier(
        checkpoint_path, expected_split_hash=backbone["split_sha256"],
        expected_epoch=int(backbone["checkpoint_epoch"]),
    )
    classifier.to(device)
    train_logits = extract_logits(classifier, train_dataset, device, split="train")

    folds = list(StratifiedKFold(
        n_splits=int(raw["protocol"]["folds"]), shuffle=True,
        random_state=int(raw["experiment"]["random_seed"]),
    ).split(np.zeros(len(targets)), targets))
    results: list[dict[str, Any]] = []
    for feature_group in FEATURE_GROUPS:
        for index, candidate in enumerate(raw["residual_candidates"], start=1):
            fold_results = [
                residual_fold(
                    train_logits, train_frame, targets, fit, held,
                    feature_group=feature_group, candidate=candidate,
                    training=raw["training"], seed=raw["experiment"]["random_seed"] + fold_index,
                )
                for fold_index, (fit, held) in enumerate(folds)
            ]
            result = aggregate_candidate(
                family="residual", feature_group=feature_group, candidate_index=index,
                candidate=candidate, folds=fold_results,
            )
            results.append(result)
            print(json.dumps({key: value for key, value in result.items() if key != "folds"}), flush=True)
        for index, candidate in enumerate(raw["late_fusion_candidates"], start=1):
            fold_results = [
                late_fold(
                    train_logits, train_frame, targets, fit, held,
                    feature_group=feature_group, candidate=candidate,
                    seed=raw["experiment"]["random_seed"] + fold_index,
                )
                for fold_index, (fit, held) in enumerate(folds)
            ]
            result = aggregate_candidate(
                family="late_hist_gradient_boosting", feature_group=feature_group,
                candidate_index=index, candidate=candidate, folds=fold_results,
            )
            results.append(result)
            print(json.dumps({key: value for key, value in result.items() if key != "folds"}), flush=True)

    primary = max((result for result in results if result["feature_group"] == "demographics_only"), key=rank_key)
    mmse_ablation = max(
        (result for result in results if result["feature_group"] == "demographics_plus_mmse"), key=rank_key,
    )
    locked_model, locked_preprocessor = fit_locked_model(
        primary, train_logits, train_frame, targets, raw["training"], raw["experiment"]["random_seed"],
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    lock = {
        "locked_before_validation_access": True,
        "selection_source": "five_fold_training_only_cv",
        "primary_selection": {key: value for key, value in primary.items() if key != "folds"},
        "mmse_ablation_not_eligible_for_primary_selection": {
            key: value for key, value in mmse_ablation.items() if key != "folds"
        },
        "r4_training_representation_caveat": (
            "R4 was previously trained on all 561 training rows; CV estimates fusion-head stability, "
            "not fully nested end-to-end generalization."
        ),
        "validation_accesses": 0,
        "test_accesses": 0,
    }
    write_json(output_dir / "selection_lock.json", lock)
    if primary["family"] == "residual":
        artifact_path = output_dir / "locked_residual_model.pt"
        torch.save({
            "model_state": copy.deepcopy(locked_model.state_dict()),
            "preprocessor": locked_preprocessor.to_dict(),
            "selected": lock["primary_selection"],
            "r4_checkpoint_sha256": backbone["checkpoint_sha256"],
            "test_accesses": 0,
        }, artifact_path)
        parameter_count = trainable_parameter_count(locked_model)
    else:
        artifact_path = output_dir / "locked_late_fusion_model.joblib"
        joblib.dump({
            "model": locked_model, "preprocessor": locked_preprocessor.to_dict(),
            "selected": lock["primary_selection"], "test_accesses": 0,
        }, artifact_path)
        parameter_count = None

    # Validation is deliberately constructed only after the selection lock is durable.
    validation_dataset = MRISplitDataset(
        development_manifest, project_path(data["processed_dir"]), split="validation",
        transform=build_transforms(training=False),
    )
    validation_frame = align_clinical_to_mri_records(clinical, validation_dataset.records)
    validation_logits = extract_logits(classifier, validation_dataset, device, split="validation")
    del classifier
    torch.cuda.empty_cache()
    r4_validation = metric_summary(validation_dataset.targets, probabilities_from_logits(validation_logits))
    selected_validation = evaluate_locked(
        locked_model, locked_preprocessor, primary, validation_logits,
        validation_frame, validation_dataset.targets, raw["training"],
    )
    report = {
        "status": "completed",
        "protocol": {
            "training_rows": 561, "validation_rows": 120, "folds": 5,
            "development_manifest": audit,
            "selection_locked_before_validation": True,
            "validation_evaluations_after_lock": 1,
            "test_dataset_constructed": False, "test_loader_constructed": False, "test_accesses": 0,
        },
        "backbone": {
            "name": backbone["name"], "frozen": True, "epoch": backbone["checkpoint_epoch"],
            "checkpoint_sha256": backbone["checkpoint_sha256"], "class_mapping": checkpoint["class_mapping"],
        },
        "all_training_cv_candidates": results,
        "primary_selection": lock["primary_selection"],
        "mmse_ablation": {
            "role": "outcome-proximal research ablation; excluded from primary selection",
            "best_training_cv": lock["mmse_ablation_not_eligible_for_primary_selection"],
        },
        "locked_artifact": {
            "path": str(artifact_path.relative_to(ROOT)),
            "sha256": file_sha256(artifact_path),
            "trainable_parameters": parameter_count,
        },
        "validation": {
            "r4_mri_only": r4_validation,
            "selected_demographics_fusion": selected_validation,
            "accuracy_delta": selected_validation["accuracy"] - r4_validation["accuracy"],
            "macro_f1_delta": selected_validation["macro_f1"] - r4_validation["macro_f1"],
            "promotion_recommended": (
                selected_validation["macro_f1"] > r4_validation["macro_f1"]
                and selected_validation["accuracy"] >= r4_validation["accuracy"]
            ),
        },
        "limitations": [
            "The selected R4 representation was trained on all training rows before fusion CV.",
            "MMSE is outcome-proximal and is not eligible for the primary MRI-plus-demographics claim.",
            "One internal validation set is not external clinical validation.",
        ],
    }
    write_json(output_dir / "comparison_report.json", report)
    print(json.dumps({
        "status": "completed", "selected": primary["candidate_id"],
        "r4_validation_macro_f1": r4_validation["macro_f1"],
        "fusion_validation_macro_f1": selected_validation["macro_f1"],
        "promotion_recommended": report["validation"]["promotion_recommended"],
        "test_accesses": 0,
    }), flush=True)


if __name__ == "__main__":
    main()
