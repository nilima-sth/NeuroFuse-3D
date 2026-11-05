#!/usr/bin/env python3
"""Run the guarded two-epoch R4 corrected-weighted-CE sanity experiment."""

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

from mri.training.data import AugmentationConfig, MRISplitDataset, build_transforms, calculate_class_weights  # noqa: E402
from mri.training.models import build_model, parameter_count  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    criterion_loss,
    file_sha256,
    load_production_config,
    loader_for_split,
    run_training,
    set_training_seed,
)


R4_CONFIG = ROOT / "configs/mri_resnet34_r4_corrected_weighted_ce.yaml"
R1_CONFIG = ROOT / "configs/mri_resnet34_training.yaml"
EXPECTED_SPLIT_HASH = "f3637f57435a231fc55881a8623cdf7c2b96e203ec8aedae60c4e0383cc9a593"
EXPECTED_COUNTS = {"train": [309, 166, 86], "validation": [67, 35, 18], "test": [67, 35, 18]}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _artifact_snapshot() -> dict[str, dict[str, int]]:
    snapshot: dict[str, dict[str, int]] = {}
    for name in ("resnet34_baseline", "resnet34_r2_sampler", "resnet34_r3_augmentation"):
        directory = ROOT / "data/processed/.training_runs" / name
        for path in directory.rglob("*"):
            if path.is_file():
                stat = path.stat()
                snapshot[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return snapshot


def loss_weighting_diagnostic(config) -> dict[str, object]:
    """Prove scalar losses and gradients retain each class multiplier."""
    criterion = build_criterion(config, torch.device("cpu"))
    plain = torch.nn.CrossEntropyLoss()
    legacy = torch.nn.CrossEntropyLoss(weight=torch.tensor(config.class_weights), reduction="mean")
    records = []
    for target, expected_weight in enumerate(config.class_weights):
        target_tensor = torch.tensor([target])

        def evaluate(loss_function, accumulation_steps=1):
            logits = torch.zeros((1, 3), requires_grad=True)
            loss = criterion_loss(loss_function, logits, target_tensor)
            (loss / accumulation_steps).backward()
            return float(loss.detach()), logits.grad.detach().clone()

        plain_loss, plain_gradient = evaluate(plain)
        weighted_loss, weighted_gradient = evaluate(criterion)
        legacy_loss, legacy_gradient = evaluate(legacy)

        def evaluate_two_microbatch_accumulation(loss_function):
            logits = torch.zeros((1, 3), requires_grad=True)
            raw_losses = []
            for _ in range(2):
                loss = criterion_loss(loss_function, logits, target_tensor)
                raw_losses.append(float(loss.detach()))
                (loss / 2).backward()
            return raw_losses, logits.grad.detach().clone()

        accumulated_plain_losses, accumulated_plain_gradient = evaluate_two_microbatch_accumulation(plain)
        accumulated_weighted_losses, accumulated_weighted_gradient = evaluate_two_microbatch_accumulation(criterion)
        loss_ratio = weighted_loss / plain_loss
        gradient_ratio = float(weighted_gradient.norm() / plain_gradient.norm())
        accumulation_gradient_ratio = float(accumulated_weighted_gradient.norm() / accumulated_plain_gradient.norm())
        record = {
            "target_class": target,
            "expected_weight": expected_weight,
            "unweighted_loss": plain_loss,
            "r4_weighted_loss": weighted_loss,
            "loss_ratio": loss_ratio,
            "gradient_norm_unweighted": float(plain_gradient.norm()),
            "gradient_norm_r4": float(weighted_gradient.norm()),
            "gradient_norm_ratio": gradient_ratio,
            "accumulation_steps": 2,
            "actual_accumulated_microbatches": 2,
            "accumulated_unweighted_raw_losses": accumulated_plain_losses,
            "accumulated_r4_raw_losses": accumulated_weighted_losses,
            "accumulated_gradient_norm_ratio": accumulation_gradient_ratio,
            "legacy_weighted_mean_loss_ratio": legacy_loss / plain_loss,
            "legacy_weighted_mean_gradient_ratio": float(legacy_gradient.norm() / plain_gradient.norm()),
        }
        assert np.isclose(loss_ratio, expected_weight, rtol=2e-6)
        assert np.isclose(gradient_ratio, expected_weight, rtol=2e-6)
        assert np.isclose(accumulation_gradient_ratio, expected_weight, rtol=2e-6)
        assert np.isclose(record["legacy_weighted_mean_loss_ratio"], 1.0, rtol=2e-6)
        assert np.isclose(record["legacy_weighted_mean_gradient_ratio"], 1.0, rtol=2e-6)
        records.append(record)
    return {
        "criterion_reduction": criterion.reduction,
        "physical_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.accumulation_steps,
        "old_batch_one_weight_cancellation_confirmed": True,
        "r4_class_weighting_confirmed": True,
        "classes": records,
    }


def preflight(config) -> dict[str, object]:
    r1 = load_production_config(R1_CONFIG)
    for name in ("mri_resnet34_r2_sampler.yaml", "mri_resnet34_r3_augmentation.yaml"):
        load_production_config(ROOT / "configs" / name)

    fixed = lambda raw: {key: value for key, value in raw.items() if key not in {"experiment", "loss"}}
    assert fixed(config.raw) == fixed(r1.raw), "R4 changed a non-loss production policy relative to R1"
    assert config.seed == r1.seed == 42
    assert config.augmentation == r1.augmentation == AugmentationConfig()
    assert config.loss_mode == "weighted_cross_entropy_sample_mean"
    assert r1.loss_mode == "weighted_cross_entropy_mean"
    assert config.imbalance_strategy == r1.imbalance_strategy == "weighted_loss"
    assert config.output_dir != r1.output_dir

    split_hash = file_sha256(config.split_manifest)
    assert split_hash == file_sha256(r1.split_manifest) == EXPECTED_SPLIT_HASH
    split = pd.read_csv(config.split_manifest)
    assert len(split) == 801 and not split["relative_path"].duplicated().any()
    assert split.groupby("oasis_id")["split"].nunique().max() == 1
    counts = {
        name: group["target_class"].value_counts().reindex([0, 1, 2], fill_value=0).astype(int).tolist()
        for name, group in split.groupby("split")
    }
    assert counts == EXPECTED_COUNTS
    source = pd.read_csv(ROOT / "data/manifests/mri_manifest.csv").set_index("relative_path")
    aligned = source.loc[split["relative_path"]]
    assert np.array_equal(aligned["target_class"].to_numpy(), split["target_class"].to_numpy())
    assert np.array_equal(aligned["target_label"].to_numpy(), split["target_label"].to_numpy())

    train_dataset = MRISplitDataset(
        config.split_manifest, config.processed_dir, split="train",
        transform=build_transforms(training=True, config=config.augmentation),
    )
    validation_dataset = MRISplitDataset(
        config.split_manifest, config.processed_dir, split="validation",
        transform=build_transforms(training=False),
    )
    train_loader = loader_for_split(train_dataset, config, split="train")
    validation_loader = loader_for_split(validation_dataset, config, split="validation")
    assert isinstance(train_loader.sampler, RandomSampler) and not train_loader.sampler.replacement
    assert isinstance(validation_loader.sampler, SequentialSampler)
    observed_weights = calculate_class_weights(train_dataset.targets)
    assert torch.allclose(observed_weights, torch.tensor(config.class_weights), rtol=0, atol=5e-7)
    assert len(build_transforms(training=False, config=config.augmentation).transforms) == 0

    set_training_seed(config.seed)
    model_r1 = build_model(r1.model_name)
    set_training_seed(config.seed)
    model_r4 = build_model(config.model_name)
    assert model_r1.state_dict().keys() == model_r4.state_dict().keys()
    assert all(torch.equal(model_r1.state_dict()[key], model_r4.state_dict()[key]) for key in model_r1.state_dict())
    parameters = parameter_count(model_r4)
    del model_r1, model_r4

    return {
        "dataset_count": len(split),
        "split_counts": counts,
        "split_sha256": split_hash,
        "labels_identical_to_manifest_and_r1_split": True,
        "subject_overlap": False,
        "model": config.model_name,
        "model_parameters": parameters,
        "initialization_identical_to_r1_for_seed": True,
        "seed": config.seed,
        "normal_sampling": True,
        "weighted_random_sampler": False,
        "augmentation": asdict(config.augmentation),
        "augmentation_identical_to_r1": True,
        "optimizer": {"name": "AdamW", "learning_rate": config.learning_rate, "weight_decay": config.weight_decay},
        "scheduler": {
            "name": "ReduceLROnPlateau", "monitor": "validation_loss",
            "factor": config.scheduler_factor, "patience": config.scheduler_patience,
            "minimum_learning_rate": config.scheduler_min_lr,
        },
        "physical_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.accumulation_steps,
        "effective_batch_size": config.batch_size * config.accumulation_steps,
        "checkpoint_selection": "maximum validation_macro_f1",
        "validation_transform": "deterministic identity",
        "test_transform": "deterministic identity (configuration only; no test dataset constructed)",
        "test_accesses": 0,
        "only_meaningful_difference_from_r1": "corrected weighted-loss reduction",
        "historical_artifact_snapshot": _artifact_snapshot(),
    }


def main() -> None:
    config = load_production_config(R4_CONFIG)
    forbidden = ("last_checkpoint.pt", "best_checkpoint.pt", "training_history.json", "sanity_report.json")
    if any((config.output_dir / name).exists() for name in forbidden):
        raise FileExistsError("R4 results already exist; refusing to overwrite or continue them.")
    config.output_dir.mkdir(parents=True, exist_ok=True)

    checks = preflight(config)
    diagnostic = loss_weighting_diagnostic(config)
    write_json(config.output_dir / "preflight.json", checks)
    write_json(config.output_dir / "loss_weighting_diagnostic.json", diagnostic)
    print(json.dumps({
        "preflight_passed": True,
        "split_sha256": checks["split_sha256"],
        "loss_weighting_confirmed": diagnostic["r4_class_weighting_confirmed"],
    }), flush=True)

    original_getitem = MRISplitDataset.__getitem__
    reads = {"train": Counter(), "validation": Counter(), "test": Counter()}
    validation_digests: dict[str, str] = {}

    def audited_getitem(dataset, index):
        row = dataset.records.iloc[index]
        split = str(row["split"])
        if split not in {"train", "validation"}:
            raise RuntimeError("Sealed test access prohibited")
        item = original_getitem(dataset, index)
        path = item["relative_path"]
        reads[split][path] += 1
        if split == "validation":
            digest = hashlib.sha256(item["image"].cpu().numpy().tobytes()).hexdigest()
            assert digest == validation_digests.setdefault(path, digest), "Validation tensor changed across epochs"
        return item

    with patch.object(MRISplitDataset, "__getitem__", audited_getitem):
        result = run_training(config, epochs=2, stop_on_prediction_collapse=False)

    accesses = {
        name: {
            "total": sum(counter.values()),
            "unique_paths": len(counter),
            "reads_per_path": sorted(set(counter.values())),
        }
        for name, counter in reads.items()
    }
    assert accesses == {
        "train": {"total": 1122, "unique_paths": 561, "reads_per_path": [2]},
        "validation": {"total": 240, "unique_paths": 120, "reads_per_path": [2]},
        "test": {"total": 0, "unique_paths": 0, "reads_per_path": []},
    }
    assert len(result["history"]) == 2
    assert all(record["finite_gradients"] for record in result["history"])
    assert all(np.isfinite(record["train_loss"]) and np.isfinite(record["validation_loss"])
               for record in result["history"])
    prediction_counts = [
        np.asarray(record["validation_confusion_matrix"]).sum(axis=0).astype(int).tolist()
        for record in result["history"]
    ]
    result["validation_prediction_counts"] = prediction_counts
    result["validation_prediction_collapse_by_epoch"] = [sum(value > 0 for value in counts) == 1 for counts in prediction_counts]
    result["all_three_classes_predicted_by_epoch"] = [all(value > 0 for value in counts) for counts in prediction_counts]
    result["dataset_accesses"] = accesses
    result["validation_tensors_identical_across_epochs"] = True
    result["loss_weighting_diagnostic"] = diagnostic
    result["historical_artifacts_unchanged"] = checks["historical_artifact_snapshot"] == _artifact_snapshot()
    assert result["historical_artifacts_unchanged"]
    write_json(config.output_dir / "sanity_report.json", result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
