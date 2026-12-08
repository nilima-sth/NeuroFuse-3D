#!/usr/bin/env python3
"""Run the guarded two-epoch R5 corrected-CE augmentation sanity experiment."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mri.training.data import MRISplitDataset, build_transforms, calculate_class_weights  # noqa: E402
from mri.training.models import build_model, parameter_count  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    file_sha256,
    load_production_config,
    loader_for_split,
    run_training,
    set_training_seed,
)
from train_mri_resnet34_r3 import augmentation_audit  # noqa: E402
from train_mri_resnet34_r4 import EXPECTED_COUNTS, EXPECTED_SPLIT_HASH, loss_weighting_diagnostic, write_json  # noqa: E402


R5_CONFIG = ROOT / "configs/mri_resnet34_r5_corrected_ce_aug.yaml"
R4_CONFIG = ROOT / "configs/mri_resnet34_r4_corrected_weighted_ce.yaml"
R3_CONFIG = ROOT / "configs/mri_resnet34_r3_augmentation.yaml"


def historical_snapshot() -> dict[str, dict[str, int]]:
    snapshot: dict[str, dict[str, int]] = {}
    for config_name in (
        "mri_resnet34_training.yaml", "mri_resnet34_r2_sampler.yaml",
        "mri_resnet34_r3_augmentation.yaml", "mri_resnet34_r4_corrected_weighted_ce.yaml",
    ):
        path = ROOT / "configs" / config_name
        stat = path.stat()
        snapshot[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    for run_name in (
        "resnet34_baseline", "resnet34_r2_sampler", "resnet34_r3_augmentation",
        "resnet34_r4_corrected_weighted_ce",
    ):
        directory = ROOT / "data/processed/.training_runs" / run_name
        for path in directory.rglob("*"):
            if path.is_file():
                stat = path.stat()
                snapshot[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return snapshot


def preflight(config) -> dict[str, object]:
    r4 = load_production_config(R4_CONFIG)
    r3 = load_production_config(R3_CONFIG)
    for name in ("mri_resnet34_training.yaml", "mri_resnet34_r2_sampler.yaml"):
        load_production_config(ROOT / "configs" / name)

    fixed = lambda raw: {key: value for key, value in raw.items() if key not in {"experiment", "augmentation"}}
    assert fixed(config.raw) == fixed(r4.raw), "R5 differs from R4 outside experiment identity and augmentation"
    assert config.augmentation == r3.augmentation
    assert config.output_dir != r4.output_dir
    assert config.seed == r4.seed == 42
    assert config.loss_mode == r4.loss_mode == "weighted_cross_entropy_sample_mean"
    assert config.class_weights == r4.class_weights == (0.605178, 1.126506, 2.174419)
    assert config.imbalance_strategy == r4.imbalance_strategy == "weighted_loss"

    split_hash = file_sha256(config.split_manifest)
    assert config.split_manifest == r4.split_manifest
    assert split_hash == file_sha256(r4.split_manifest) == EXPECTED_SPLIT_HASH
    split = pd.read_csv(config.split_manifest)
    counts = {
        name: group["target_class"].value_counts().reindex([0, 1, 2], fill_value=0).astype(int).tolist()
        for name, group in split.groupby("split")
    }
    assert len(split) == 801 and counts == EXPECTED_COUNTS
    assert not split["relative_path"].duplicated().any()
    assert split.groupby("oasis_id")["split"].nunique().max() == 1
    source = pd.read_csv(ROOT / "data/manifests/mri_manifest.csv").set_index("relative_path")
    aligned = source.loc[split["relative_path"]]
    assert np.array_equal(aligned["target_class"].to_numpy(), split["target_class"].to_numpy())
    assert np.array_equal(aligned["target_label"].to_numpy(), split["target_label"].to_numpy())

    train = MRISplitDataset(
        config.split_manifest, config.processed_dir, split="train",
        transform=build_transforms(training=True, config=config.augmentation),
    )
    validation = MRISplitDataset(
        config.split_manifest, config.processed_dir, split="validation",
        transform=build_transforms(training=False),
    )
    assert isinstance(loader_for_split(train, config, split="train").sampler, RandomSampler)
    assert isinstance(loader_for_split(validation, config, split="validation").sampler, SequentialSampler)
    assert len(build_transforms(training=False, config=config.augmentation).transforms) == 0
    assert torch.allclose(
        calculate_class_weights(train.targets), torch.tensor(config.class_weights), rtol=0, atol=5e-7,
    )
    criterion = build_criterion(config, torch.device("cpu"))
    assert criterion.reduction == "none" and torch.equal(criterion.weight, torch.tensor(config.class_weights))

    set_training_seed(config.seed)
    r4_model = build_model(r4.model_name)
    set_training_seed(config.seed)
    r5_model = build_model(config.model_name)
    assert r4_model.state_dict().keys() == r5_model.state_dict().keys()
    assert all(torch.equal(r4_model.state_dict()[key], r5_model.state_dict()[key]) for key in r4_model.state_dict())
    parameters = parameter_count(r5_model)
    del r4_model, r5_model

    return {
        "dataset_count": len(split),
        "split_counts": counts,
        "split_sha256": split_hash,
        "paths_and_labels_identical_to_r4": True,
        "subject_overlap": False,
        "model": config.model_name,
        "model_parameters": parameters,
        "initialization_identical_to_r4_for_seed": True,
        "seed": config.seed,
        "normal_sampling": True,
        "weighted_random_sampler": False,
        "loss_mode": config.loss_mode,
        "class_weights": list(config.class_weights),
        "optimizer": {"name": "AdamW", "learning_rate": config.learning_rate, "weight_decay": config.weight_decay},
        "physical_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.accumulation_steps,
        "effective_batch_size": config.batch_size * config.accumulation_steps,
        "amp": config.amp,
        "scheduler": {
            "name": "ReduceLROnPlateau", "monitor": "validation_loss",
            "factor": config.scheduler_factor, "patience": config.scheduler_patience,
            "minimum_learning_rate": config.scheduler_min_lr,
        },
        "early_stopping": {"monitor": "validation_macro_f1", "mode": "max", "patience": config.early_stopping_patience},
        "checkpoint_selection": "maximum validation_macro_f1",
        "r5_augmentation": asdict(config.augmentation),
        "augmentation_identical_to_r3_validated_policy": True,
        "validation_transform": "deterministic identity",
        "test_transform": "deterministic identity (configuration only; no test dataset constructed)",
        "test_accesses": 0,
        "only_intended_difference_from_r4": "training augmentation",
    }


def main() -> None:
    config = load_production_config(R5_CONFIG)
    forbidden = ("last_checkpoint.pt", "best_checkpoint.pt", "training_history.json", "sanity_report.json")
    if any((config.output_dir / name).exists() for name in forbidden):
        raise FileExistsError("R5 results already exist; refusing to overwrite or continue them.")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    preserved = historical_snapshot()

    checks = preflight(config)
    weighting = loss_weighting_diagnostic(config)
    augmentation = augmentation_audit(config)
    write_json(config.output_dir / "preflight.json", checks)
    write_json(config.output_dir / "loss_weighting_diagnostic.json", weighting)
    write_json(config.output_dir / "augmentation_sanity.json", augmentation)
    print(json.dumps({
        "preflight_passed": True,
        "split_sha256": checks["split_sha256"],
        "corrected_weighting_confirmed": weighting["r4_class_weighting_confirmed"],
        "augmentation_draws": len(augmentation["draws"]),
        "max_geometric_foreground_outside_fraction": augmentation["max_geometric_foreground_outside_fraction"],
    }), flush=True)

    original_getitem = MRISplitDataset.__getitem__
    reads = {"train": Counter(), "validation": Counter(), "test": Counter()}
    validation_digests: dict[str, str] = {}

    def audited_getitem(dataset, index):
        split = str(dataset.records.iloc[index]["split"])
        if split not in {"train", "validation"}:
            raise RuntimeError("Sealed test access prohibited")
        item = original_getitem(dataset, index)
        reads[split][item["relative_path"]] += 1
        if split == "validation":
            digest = hashlib.sha256(item["image"].cpu().numpy().tobytes()).hexdigest()
            assert digest == validation_digests.setdefault(item["relative_path"], digest)
        return item

    with patch.object(MRISplitDataset, "__getitem__", audited_getitem):
        result = run_training(config, epochs=2, stop_on_prediction_collapse=True)

    completed_epochs = len(result["history"])
    accesses = {
        name: {
            "total": sum(counter.values()),
            "unique_paths": len(counter),
            "reads_per_path": sorted(set(counter.values())),
        }
        for name, counter in reads.items()
    }
    assert accesses["train"] == {
        "total": 561 * completed_epochs, "unique_paths": 561, "reads_per_path": [completed_epochs],
    }
    assert accesses["validation"] == {
        "total": 120 * completed_epochs, "unique_paths": 120, "reads_per_path": [completed_epochs],
    }
    assert accesses["test"] == {"total": 0, "unique_paths": 0, "reads_per_path": []}
    prediction_counts = [record["validation_predicted_class_counts"] for record in result["history"]]
    result["validation_prediction_counts"] = prediction_counts
    result["catastrophic_one_class_collapse"] = any(sum(count > 0 for count in values) == 1 for values in prediction_counts)
    result["dataset_accesses"] = accesses
    result["validation_transform_deterministic"] = True
    result["validation_tensor_repeat_check_performed"] = completed_epochs > 1
    result["validation_tensors_identical_across_epochs"] = True if completed_epochs > 1 else None
    result["loss_weighting_diagnostic"] = weighting
    result["augmentation_sanity"] = augmentation
    result["historical_r1_r2_r3_r4_artifacts_unchanged"] = preserved == historical_snapshot()
    assert result["historical_r1_r2_r3_r4_artifacts_unchanged"]
    write_json(config.output_dir / "sanity_report.json", result)
    print(json.dumps({
        "completed_epochs": completed_epochs,
        "catastrophic_one_class_collapse": result["catastrophic_one_class_collapse"],
        "test_accesses": accesses["test"]["total"],
    }), flush=True)


if __name__ == "__main__":
    main()
