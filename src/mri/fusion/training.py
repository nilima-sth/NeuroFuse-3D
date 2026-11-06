"""Guarded training utilities for demographic MRI early fusion."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mri.training.production import validation_metrics

from .clinical import BASELINE_FEATURES
from .model import EXPECTED_CLASS_MAPPING, DemographicEarlyFusionClassifier


EXPECTED_DEVELOPMENT_COUNTS = {"train": 561, "validation": 120}


def _project_path(config_path: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else config_path.parent.parent / path


@dataclass(frozen=True)
class FusionSanityConfig:
    """Strict contract for the bounded, validation-only fusion sanity run."""

    raw: dict[str, Any]
    config_path: Path
    output_dir: Path
    processed_dir: Path
    split_manifest: Path
    development_manifest: Path
    checkpoint_path: Path
    checkpoint_epoch: int
    checkpoint_sha256: str
    split_sha256: str
    seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    class_weights: tuple[float, float, float]
    model_options: dict[str, int | float]


def load_fusion_sanity_config(path: Path) -> FusionSanityConfig:
    """Load and validate the one approved early-fusion sanity configuration."""
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Fusion configuration must be a YAML mapping.")
    try:
        experiment = raw["experiment"]
        data = raw["data"]
        backbone = raw["backbone"]
        clinical = raw["clinical"]
        model = raw["fusion_model"]
        training = raw["training"]
    except KeyError as error:
        raise ValueError(f"Fusion configuration is missing section: {error.args[0]}") from error

    if experiment.get("name") != "early_fusion_demographics_sanity":
        raise ValueError("Only the bounded demographics early-fusion sanity experiment is allowed.")
    if list(clinical.get("features", [])) != list(BASELINE_FEATURES):
        raise ValueError("Clinical features must exactly match the audited demographics-only contract.")
    if clinical.get("fit_split") != "train":
        raise ValueError("Clinical preprocessing must be fitted on the training split only.")
    if not bool(backbone.get("frozen")) or backbone.get("name") != "resnet34_r4_corrected_weighted_ce":
        raise ValueError("The sanity run requires the frozen selected R4 ResNet34 backbone.")
    if int(backbone.get("embedding_dim", 0)) != 512:
        raise ValueError("The frozen R4 embedding dimension must be 512.")
    if training.get("checkpoint_selection") != "validation_macro_f1":
        raise ValueError("Fusion checkpoint selection must use validation macro F1.")
    if not bool(training.get("test_access_prohibited")):
        raise ValueError("The fusion sanity run must prohibit test access.")
    epochs = int(training.get("epochs", 0))
    if epochs != 2:
        raise ValueError("The bounded fusion sanity run must use exactly two epochs.")
    weights = tuple(float(value) for value in training.get("class_weights", []))
    if len(weights) != 3 or not np.allclose(weights, (0.605178, 1.126506, 2.174419), atol=5e-7, rtol=0):
        raise ValueError("Fusion class weights must be the approved training-only weights.")
    if int(model.get("num_classes", 0)) != 3:
        raise ValueError("Fusion classification requires three output classes.")

    model_options = {
        "mri_projection_dim": int(model["mri_projection_dim"]),
        "clinical_hidden_dim": int(model["clinical_hidden_dim"]),
        "clinical_embedding_dim": int(model["clinical_embedding_dim"]),
        "fusion_hidden_dim": int(model["fusion_hidden_dim"]),
        "dropout": float(model["dropout"]),
        "num_classes": int(model["num_classes"]),
    }
    return FusionSanityConfig(
        raw=raw,
        config_path=path,
        output_dir=_project_path(path, str(experiment["output_dir"])),
        processed_dir=_project_path(path, str(data["processed_dir"])),
        split_manifest=_project_path(path, str(data["mri_split_manifest"])),
        development_manifest=_project_path(path, str(data["development_fusion_manifest"])),
        checkpoint_path=_project_path(path, str(backbone["checkpoint"])),
        checkpoint_epoch=int(backbone["checkpoint_epoch"]),
        checkpoint_sha256=str(backbone["checkpoint_sha256"]),
        split_sha256=str(backbone["split_sha256"]),
        seed=int(experiment["random_seed"]),
        epochs=epochs,
        batch_size=int(training["batch_size"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        class_weights=weights,
        model_options=model_options,
    )


def validate_development_manifest(frame: pd.DataFrame) -> dict[str, Any]:
    """Reject test rows, identifiers reused across splits, and label/path drift."""
    required = {"oasis_id", "relative_path", "target_class", "target_label", "split", *BASELINE_FEATURES}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Development fusion manifest is missing columns: {', '.join(sorted(missing))}")
    counts = frame["split"].value_counts().to_dict()
    if counts != EXPECTED_DEVELOPMENT_COUNTS or set(frame["split"]) != {"train", "validation"}:
        raise ValueError("Development fusion manifest must contain exactly 561 train and 120 validation rows.")
    if frame["relative_path"].duplicated().any():
        raise ValueError("Development fusion manifest repeats an MRI relative path.")
    if frame.groupby("oasis_id")["split"].nunique().max() != 1:
        raise ValueError("A subject appears in both development splits.")
    targets = pd.to_numeric(frame["target_class"], errors="raise").astype(int)
    if not targets.isin({0, 1, 2}).all():
        raise ValueError("Development target classes must be 0, 1, or 2.")
    expected_labels = targets.astype(str).map(EXPECTED_CLASS_MAPPING)
    if not expected_labels.eq(frame["target_label"].astype(str)).all():
        raise ValueError("Development labels do not match the approved class mapping.")
    return {
        "rows": int(len(frame)),
        "split_counts": {key: int(value) for key, value in sorted(counts.items())},
        "subject_overlap": False,
        "test_rows": 0,
        "class_counts": {
            split: frame.loc[frame["split"].eq(split), "target_class"]
            .value_counts().reindex([0, 1, 2], fill_value=0).astype(int).tolist()
            for split in ("train", "validation")
        },
    }


def align_clinical_to_mri_records(clinical: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """Order clinical rows like an already split-scoped MRI Dataset."""
    indexed = clinical.set_index("relative_path")
    if not indexed.index.is_unique:
        raise ValueError("Clinical manifest repeats an MRI relative path.")
    paths = records["relative_path"].astype(str)
    missing = set(paths).difference(indexed.index)
    if missing:
        raise ValueError(f"Clinical manifest is missing {len(missing)} MRI paths.")
    aligned = indexed.loc[paths].reset_index()
    if not np.array_equal(
        pd.to_numeric(aligned["target_class"], errors="raise").to_numpy(dtype=np.int64),
        records["target_class"].to_numpy(dtype=np.int64),
    ):
        raise ValueError("Clinical and MRI targets differ after path alignment.")
    if not aligned["split"].eq(records["split"].iloc[0]).all():
        raise ValueError("Clinical and MRI splits differ after path alignment.")
    return aligned


def tensor_loader(
    embeddings: np.ndarray,
    clinical: np.ndarray,
    targets: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    if embeddings.shape[0] != clinical.shape[0] or embeddings.shape[0] != len(targets):
        raise ValueError("Fusion tensors must have equal row counts.")
    dataset = TensorDataset(
        torch.from_numpy(embeddings.astype(np.float32, copy=False)),
        torch.from_numpy(clinical.astype(np.float32, copy=False)),
        torch.from_numpy(targets.astype(np.int64, copy=False)),
    )
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def train_fusion_epoch(
    model: DemographicEarlyFusionClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float | int]:
    model.train()
    total_loss = 0.0
    correct = samples = 0
    for mri, clinical, targets in loader:
        mri, clinical, targets = mri.to(device), clinical.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(mri, clinical)
        loss = criterion(logits, targets)
        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            raise RuntimeError("Fusion training produced non-finite values.")
        loss.backward()
        if not all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
            raise RuntimeError("Fusion training produced non-finite gradients.")
        optimizer.step()
        count = int(targets.numel())
        total_loss += float(loss.detach().cpu()) * count
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        samples += count
    return {"loss": total_loss / samples, "accuracy": correct / samples, "samples": samples}


@torch.no_grad()
def validate_fusion_epoch(
    model: DemographicEarlyFusionClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    samples = 0
    targets_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []
    for mri, clinical, targets in loader:
        mri, clinical, targets = mri.to(device), clinical.to(device), targets.to(device)
        logits = model(mri, clinical)
        loss = criterion(logits, targets)
        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            raise RuntimeError("Fusion validation produced non-finite values.")
        count = int(targets.numel())
        total_loss += float(loss.detach().cpu()) * count
        samples += count
        targets_all.append(targets.cpu().numpy())
        probabilities_all.append(torch.softmax(logits, dim=1).cpu().numpy())
    metrics = validation_metrics(
        np.concatenate(targets_all), np.concatenate(probabilities_all), class_mapping=EXPECTED_CLASS_MAPPING,
    )
    return {"loss": total_loss / samples, "samples": samples, **metrics}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
