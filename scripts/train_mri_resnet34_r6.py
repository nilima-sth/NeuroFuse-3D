#!/usr/bin/env python3
"""Run the guarded batch-2 memory probe and two-epoch R6 sanity experiment."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mri.training.data import AugmentationConfig, MRISplitDataset, build_transforms, calculate_class_weights, create_dataloader  # noqa: E402
from mri.training.models import build_model, parameter_count  # noqa: E402
from mri.training.production import (  # noqa: E402
    _amp_enabled,
    build_criterion,
    criterion_loss,
    file_sha256,
    load_production_config,
    loader_for_split,
    run_training,
    set_training_seed,
)
from train_mri_resnet34_r4 import EXPECTED_COUNTS, EXPECTED_SPLIT_HASH, loss_weighting_diagnostic, write_json  # noqa: E402


R6_CONFIG = ROOT / "configs/mri_resnet34_r6_batch2.yaml"
R4_CONFIG = ROOT / "configs/mri_resnet34_r4_corrected_weighted_ce.yaml"


def historical_snapshot() -> dict[str, dict[str, int]]:
    snapshot: dict[str, dict[str, int]] = {}
    for config_name in (
        "mri_resnet34_training.yaml", "mri_resnet34_r2_sampler.yaml",
        "mri_resnet34_r3_augmentation.yaml", "mri_resnet34_r4_corrected_weighted_ce.yaml",
        "mri_resnet34_r5_corrected_ce_aug.yaml",
    ):
        path = ROOT / "configs" / config_name
        stat = path.stat()
        snapshot[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    for run_name in (
        "resnet34_baseline", "resnet34_r2_sampler", "resnet34_r3_augmentation",
        "resnet34_r4_corrected_weighted_ce", "resnet34_r5_corrected_ce_aug",
    ):
        directory = ROOT / "data/processed/.training_runs" / run_name
        for path in directory.rglob("*"):
            if path.is_file():
                stat = path.stat()
                snapshot[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return snapshot


def mixed_batch_weighting_diagnostic(config) -> dict[str, object]:
    criterion = build_criterion(config, torch.device("cpu"))
    logits = torch.zeros((2, 3), requires_grad=True)
    targets = torch.tensor([0, 2])
    per_sample = criterion(logits, targets)
    plain_per_sample = torch.nn.functional.cross_entropy(logits.detach(), targets, reduction="none")
    weighted_mean = criterion_loss(criterion, logits, targets)
    weighted_mean.backward()
    weighted_gradient = logits.grad.detach().clone()

    plain_logits = torch.zeros((2, 3), requires_grad=True)
    plain_mean = torch.nn.functional.cross_entropy(plain_logits, targets, reduction="mean")
    plain_mean.backward()
    loss_ratios = (per_sample.detach() / plain_per_sample).tolist()
    gradient_ratios = [
        float(weighted_gradient[index].norm() / plain_logits.grad[index].norm()) for index in range(2)
    ]
    expected = [config.class_weights[0], config.class_weights[2]]
    assert np.allclose(loss_ratios, expected, rtol=2e-6)
    assert np.allclose(gradient_ratios, expected, rtol=2e-6)
    return {
        "targets": [0, 2],
        "criterion_reduction": criterion.reduction,
        "per_sample_weighted_losses": per_sample.detach().tolist(),
        "per_sample_unweighted_losses": plain_per_sample.tolist(),
        "per_sample_loss_ratios": loss_ratios,
        "per_row_gradient_norm_ratios": gradient_ratios,
        "weighted_sample_mean": float(weighted_mean.detach()),
        "unweighted_sample_mean": float(plain_mean.detach()),
        "mixed_batch_weighting_confirmed": True,
    }


def memory_probe(config) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the R6 batch-2 memory probe.")
    set_training_seed(config.seed)
    device = torch.device("cuda")
    dataset = MRISplitDataset(
        config.split_manifest, config.processed_dir, split="train",
        transform=build_transforms(training=True, config=config.augmentation),
    )
    loader = create_dataloader(dataset, batch_size=2, num_workers=config.num_workers, shuffle=False)
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 1, 128, 128, 128)
    torch.cuda.empty_cache()
    model = build_model(config.model_name).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = build_criterion(config, device)
    amp = _amp_enabled(device, config.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024.0)
    images = batch["image"].to(device)
    targets = batch["target"].to(device)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        logits = model(images)
        loss = criterion_loss(criterion, logits, targets)
    if not torch.isfinite(loss) or not torch.isfinite(logits).all():
        raise RuntimeError("R6 batch-2 memory probe produced non-finite loss or logits.")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    gradients_finite = all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()
    )
    if not gradients_finite:
        raise RuntimeError("R6 batch-2 memory probe produced non-finite gradients.")
    scaler.step(optimizer)
    scaler.update()
    result = {
        "real_mri_tensors": True,
        "input_shape": list(images.shape),
        "output_shape": list(logits.shape),
        "loss": float(loss.detach().cpu()),
        "loss_finite": True,
        "gradients_finite": True,
        "optimizer_step_success": True,
        "amp": amp,
        "amp_scale": float(scaler.get_scale()),
        "gpu_allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "gpu_reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    del model, optimizer, criterion, images, targets, logits, loss
    torch.cuda.empty_cache()
    return result


def preflight(config) -> dict[str, object]:
    r4 = load_production_config(R4_CONFIG)
    for name in (
        "mri_resnet34_training.yaml", "mri_resnet34_r2_sampler.yaml",
        "mri_resnet34_r3_augmentation.yaml", "mri_resnet34_r5_corrected_ce_aug.yaml",
    ):
        load_production_config(ROOT / "configs" / name)

    fixed = lambda raw: {key: value for key, value in raw.items() if key not in {"experiment", "training"}}
    assert fixed(config.raw) == fixed(r4.raw), "R6 differs from R4 outside experiment identity and training batch policy"
    r4_training = dict(r4.raw["training"])
    r6_training = dict(config.raw["training"])
    batch_keys = {"physical_batch_size", "gradient_accumulation_steps", "effective_batch_size"}
    assert {key: value for key, value in r6_training.items() if key not in batch_keys} == {
        key: value for key, value in r4_training.items() if key not in batch_keys
    }
    assert (r4.batch_size, r4.accumulation_steps, r4.batch_size * r4.accumulation_steps) == (1, 2, 2)
    assert (config.batch_size, config.accumulation_steps, config.batch_size * config.accumulation_steps) == (2, 1, 2)
    assert config.output_dir != r4.output_dir
    assert config.augmentation == r4.augmentation == AugmentationConfig()
    assert config.loss_mode == r4.loss_mode == "weighted_cross_entropy_sample_mean"
    assert config.class_weights == r4.class_weights == (0.605178, 1.126506, 2.174419)
    assert config.seed == r4.seed == 42

    split_hash = file_sha256(config.split_manifest)
    assert config.split_manifest == r4.split_manifest
    assert split_hash == file_sha256(r4.split_manifest) == EXPECTED_SPLIT_HASH
    split = pd.read_csv(config.split_manifest)
    counts = {
        name: group["target_class"].value_counts().reindex([0, 1, 2], fill_value=0).astype(int).tolist()
        for name, group in split.groupby("split")
    }
    assert len(split) == 801 and counts == EXPECTED_COUNTS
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
    train_loader = loader_for_split(train, config, split="train")
    validation_loader = loader_for_split(validation, config, split="validation")
    assert isinstance(train_loader.sampler, RandomSampler) and not train_loader.sampler.replacement
    assert isinstance(validation_loader.sampler, SequentialSampler)
    assert train_loader.batch_size == validation_loader.batch_size == 2
    assert len(train_loader) == 281
    assert len(build_transforms(training=False, config=config.augmentation).transforms) == 0
    assert torch.allclose(calculate_class_weights(train.targets), torch.tensor(config.class_weights), atol=5e-7, rtol=0)

    set_training_seed(config.seed)
    r4_model = build_model(r4.model_name)
    set_training_seed(config.seed)
    r6_model = build_model(config.model_name)
    assert all(torch.equal(r4_model.state_dict()[key], r6_model.state_dict()[key]) for key in r4_model.state_dict())
    parameters = parameter_count(r6_model)
    del r4_model, r6_model

    return {
        "dataset_count": len(split),
        "split_counts": counts,
        "split_sha256": split_hash,
        "paths_and_labels_identical_to_r4": True,
        "model": config.model_name,
        "model_parameters": parameters,
        "initialization_identical_to_r4_for_seed": True,
        "seed": config.seed,
        "normal_sampling": True,
        "weighted_random_sampler": False,
        "loss_mode": config.loss_mode,
        "class_weights": list(config.class_weights),
        "augmentation_identical_to_r4": True,
        "optimizer_scheduler_early_stopping_identical_to_r4": True,
        "physical_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.accumulation_steps,
        "effective_batch_size": config.batch_size * config.accumulation_steps,
        "training_batches": len(train_loader),
        "expected_optimizer_updates": 281,
        "validation_transform": "deterministic identity",
        "test_transform": "deterministic identity (configuration only; no test dataset constructed)",
        "test_accesses": 0,
        "only_differences_from_r4": {
            "physical_batch_size": [1, 2],
            "gradient_accumulation_steps": [2, 1],
        },
    }


def main() -> None:
    config = load_production_config(R6_CONFIG)
    forbidden = ("last_checkpoint.pt", "best_checkpoint.pt", "training_history.json", "sanity_report.json")
    if any((config.output_dir / name).exists() for name in forbidden):
        raise FileExistsError("R6 results already exist; refusing to overwrite or continue them.")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    preserved = historical_snapshot()

    checks = preflight(config)
    single_sample_weighting = loss_weighting_diagnostic(config)
    mixed_weighting = mixed_batch_weighting_diagnostic(config)
    write_json(config.output_dir / "preflight.json", checks)
    write_json(config.output_dir / "loss_weighting_diagnostic.json", {
        "single_sample": single_sample_weighting,
        "mixed_batch": mixed_weighting,
    })
    probe = memory_probe(config)
    write_json(config.output_dir / "batch2_memory_probe.json", probe)
    print(json.dumps({
        "preflight_passed": True,
        "split_sha256": checks["split_sha256"],
        "mixed_batch_weighting_confirmed": mixed_weighting["mixed_batch_weighting_confirmed"],
        "memory_probe": probe,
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
    result["catastrophic_one_class_collapse"] = any(sum(value > 0 for value in counts) == 1 for counts in prediction_counts)
    result["dataset_accesses"] = accesses
    result["validation_transform_deterministic"] = True
    result["validation_tensor_repeat_check_performed"] = completed_epochs > 1
    result["validation_tensors_identical_across_epochs"] = True if completed_epochs > 1 else None
    result["batch2_memory_probe"] = probe
    result["loss_weighting_diagnostic"] = {"single_sample": single_sample_weighting, "mixed_batch": mixed_weighting}
    result["historical_r1_r2_r3_r4_r5_artifacts_unchanged"] = preserved == historical_snapshot()
    assert result["historical_r1_r2_r3_r4_r5_artifacts_unchanged"]
    write_json(config.output_dir / "sanity_report.json", result)
    print(json.dumps({
        "completed_epochs": completed_epochs,
        "catastrophic_one_class_collapse": result["catastrophic_one_class_collapse"],
        "test_accesses": 0,
    }), flush=True)


if __name__ == "__main__":
    main()
