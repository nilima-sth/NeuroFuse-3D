#!/usr/bin/env python3
"""Run the guarded two-epoch R7 cosine-scheduler sanity experiment."""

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
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mri.training.data import AugmentationConfig, MRISplitDataset, build_transforms, calculate_class_weights  # noqa: E402
from mri.training.models import build_model, parameter_count  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    build_scheduler,
    file_sha256,
    load_production_config,
    loader_for_split,
    run_training,
    set_training_seed,
)
from train_mri_resnet34_r4 import (  # noqa: E402
    EXPECTED_COUNTS,
    EXPECTED_SPLIT_HASH,
    loss_weighting_diagnostic,
    write_json,
)


R4_CONFIG = ROOT / "configs/mri_resnet34_r4_corrected_weighted_ce.yaml"
R7_CONFIG = ROOT / "configs/mri_resnet34_r7_cosine.yaml"
HISTORICAL_CONFIGS = (
    "mri_resnet34_training.yaml",
    "mri_resnet34_r2_sampler.yaml",
    "mri_resnet34_r3_augmentation.yaml",
    "mri_resnet34_r4_corrected_weighted_ce.yaml",
    "mri_resnet34_r5_corrected_ce_aug.yaml",
    "mri_resnet34_r6_batch2.yaml",
)
HISTORICAL_RUNS = (
    "resnet34_baseline",
    "resnet34_r2_sampler",
    "resnet34_r3_augmentation",
    "resnet34_r4_corrected_weighted_ce",
    "resnet34_r5_corrected_ce_aug",
    "resnet34_r6_batch2",
)


def historical_snapshot() -> dict[str, dict[str, int]]:
    snapshot: dict[str, dict[str, int]] = {}
    paths = [ROOT / "configs" / name for name in HISTORICAL_CONFIGS]
    for run_name in HISTORICAL_RUNS:
        paths.extend(path for path in (ROOT / "data/processed/.training_runs" / run_name).rglob("*") if path.is_file())
    for path in paths:
        stat = path.stat()
        snapshot[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return snapshot


def preflight(config) -> dict[str, object]:
    r4 = load_production_config(R4_CONFIG)
    for name in HISTORICAL_CONFIGS:
        load_production_config(ROOT / "configs" / name)

    fixed = lambda raw: {key: value for key, value in raw.items() if key not in {"experiment", "scheduler"}}
    assert fixed(config.raw) == fixed(r4.raw), "R7 differs from R4 outside experiment identity and scheduler"
    assert config.raw["experiment"]["random_seed"] == r4.raw["experiment"]["random_seed"] == 42
    assert config.output_dir != r4.output_dir
    assert config.scheduler_name == "CosineAnnealingLR"
    assert config.scheduler_t_max == 60 and config.scheduler_min_lr == 1e-6
    assert config.scheduler_monitor is None
    assert config.loss_mode == r4.loss_mode == "weighted_cross_entropy_sample_mean"
    assert config.class_weights == r4.class_weights == (0.605178, 1.126506, 2.174419)
    assert config.augmentation == r4.augmentation == AugmentationConfig()
    assert (config.batch_size, config.accumulation_steps) == (r4.batch_size, r4.accumulation_steps) == (1, 2)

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
        transform=build_transforms(training=False, config=config.augmentation),
    )
    train_loader = loader_for_split(train, config, split="train")
    validation_loader = loader_for_split(validation, config, split="validation")
    assert isinstance(train_loader.sampler, RandomSampler) and not train_loader.sampler.replacement
    assert isinstance(validation_loader.sampler, SequentialSampler)
    assert train_loader.batch_size == validation_loader.batch_size == 1
    assert len(train_loader) == 561
    assert len(build_transforms(training=False, config=config.augmentation).transforms) == 0
    assert torch.allclose(calculate_class_weights(train.targets), torch.tensor(config.class_weights), atol=5e-7, rtol=0)
    assert build_criterion(config, torch.device("cpu")).reduction == "none"

    set_training_seed(config.seed)
    r4_model = build_model(r4.model_name)
    set_training_seed(config.seed)
    r7_model = build_model(config.model_name)
    assert r4_model.state_dict().keys() == r7_model.state_dict().keys()
    assert all(torch.equal(r4_model.state_dict()[key], r7_model.state_dict()[key]) for key in r4_model.state_dict())
    parameters = parameter_count(r7_model)
    del r4_model, r7_model

    probe_parameter = torch.nn.Parameter(torch.tensor(0.0))
    probe_optimizer = torch.optim.AdamW([probe_parameter], lr=config.learning_rate, weight_decay=config.weight_decay)
    probe_scheduler = build_scheduler(config, probe_optimizer)
    assert isinstance(probe_scheduler, CosineAnnealingLR)
    assert probe_scheduler.T_max == 60 and probe_scheduler.eta_min == 1e-6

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
        "normal_shuffled_sampling": True,
        "weighted_random_sampler": False,
        "loss_mode": config.loss_mode,
        "class_weights": list(config.class_weights),
        "criterion_reduction": "none_then_sample_mean",
        "augmentation": asdict(config.augmentation),
        "augmentation_identical_to_r4": True,
        "physical_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.accumulation_steps,
        "effective_batch_size": config.batch_size * config.accumulation_steps,
        "optimizer": {"name": "AdamW", "learning_rate": config.learning_rate, "weight_decay": config.weight_decay},
        "early_stopping": {"monitor": "validation_macro_f1", "mode": "max", "patience": config.early_stopping_patience},
        "checkpoint_selection": "maximum validation_macro_f1",
        "scheduler": {"name": config.scheduler_name, "T_max": config.scheduler_t_max, "eta_min": config.scheduler_min_lr},
        "scheduler_uses_validation_metric": False,
        "validation_transform": "deterministic identity",
        "test_transform": "deterministic identity (configuration only; no test dataset constructed)",
        "test_accesses": 0,
        "only_policy_difference_from_r4": "scheduler configuration",
    }


def main() -> None:
    config = load_production_config(R7_CONFIG)
    forbidden = ("last_checkpoint.pt", "best_checkpoint.pt", "training_history.json", "sanity_report.json")
    if any((config.output_dir / name).exists() for name in forbidden):
        raise FileExistsError("R7 results already exist; refusing to overwrite or resume them.")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    preserved = historical_snapshot()

    checks = preflight(config)
    diagnostic = loss_weighting_diagnostic(config)
    write_json(config.output_dir / "preflight.json", checks)
    write_json(config.output_dir / "loss_weighting_diagnostic.json", diagnostic)
    print(json.dumps({
        "preflight_passed": True,
        "split_sha256": checks["split_sha256"],
        "scheduler_only_change": checks["only_policy_difference_from_r4"],
        "loss_weighting_confirmed": diagnostic["r4_class_weighting_confirmed"],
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

    accesses = {
        name: {
            "total": sum(counter.values()),
            "unique_paths": len(counter),
            "reads_per_path": sorted(set(counter.values())),
        }
        for name, counter in reads.items()
    }
    completed_epochs = len(result["history"])
    assert accesses == {
        "train": {"total": 561 * completed_epochs, "unique_paths": 561,
                  "reads_per_path": [completed_epochs]},
        "validation": {"total": 120 * completed_epochs, "unique_paths": 120,
                       "reads_per_path": [completed_epochs]},
        "test": {"total": 0, "unique_paths": 0, "reads_per_path": []},
    }
    assert all(record["finite_gradients"] for record in result["history"])
    assert all(record["train_loss_finite"] and record["validation_loss_finite"] for record in result["history"])
    assert all(record["optimizer_steps"] == record["expected_optimizer_steps"] == 281 for record in result["history"])
    assert all(record["scheduler_name"] == "CosineAnnealingLR" for record in result["history"])
    assert all(record["scheduler_steps_this_epoch"] == 1 for record in result["history"])
    assert all(record["scheduler_monitor_value"] is None for record in result["history"])
    assert result["history"][0]["learning_rate_before_scheduler"] == config.learning_rate
    assert np.isclose(result["history"][0]["learning_rate_after_scheduler"], 9.993215281214616e-05)
    if result["stopped_on_prediction_collapse"]:
        assert completed_epochs == 1
        assert len(result["history"][0]["validation_zero_prediction_classes"]) == 2
        result["status"] = "stopped_on_exact_one_class_validation_collapse"
        result["failure_condition"] = "epoch 1 predicted class counts [0, 0, 120]"
    else:
        assert completed_epochs == 2
        assert np.isclose(result["history"][1]["learning_rate_after_scheduler"], 9.972883759469037e-05)
        assert all(len(record["validation_zero_prediction_classes"]) < 2 for record in result["history"])
        result["status"] = "two_epoch_sanity_passed"

    result["dataset_accesses"] = accesses
    result["validation_transform_deterministic"] = True
    result["validation_tensors_identical_across_epochs"] = completed_epochs == 2
    result["scheduler_only_r4_policy_change"] = True
    result["scheduler_steps_total"] = sum(record["scheduler_steps_this_epoch"] for record in result["history"])
    result["loss_weighting_diagnostic"] = diagnostic
    result["historical_r1_through_r6_artifacts_unchanged"] = preserved == historical_snapshot()
    assert result["historical_r1_through_r6_artifacts_unchanged"]
    write_json(config.output_dir / "sanity_report.json", result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
