"""Matched from-scratch ResNet34 regularization trials without changing R4.

The historical production loader and model factory remain unchanged so frozen
artifacts retain their source/configuration hashes. This research trainer adds
an explicit dropout head and preserves independent data/augmentation RNG state.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from monai.networks.nets import resnet34
from monai.transforms import Randomizable
from monai.utils import set_determinism
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch.utils.data import DataLoader

from .data import MRISplitDataset, build_transforms, calculate_class_weights
from .production import (
    ProductionTrainingConfig, build_criterion, build_scheduler,
    checkpoint_payload, class_mapping_from_dataset, file_sha256,
    load_checkpoint_for_resume, load_production_config, save_checkpoint,
    set_training_seed, step_scheduler, train_one_epoch, validate_one_epoch,
    write_history,
)

MRI_COLUMNS = ["oasis_id", "relative_path", "target_class", "target_label", "split"]
APPROVED_TRIALS = (
    ("baseline", .0001, 0.),
    ("stronger_decay", .001, 0.),
    ("stronger_decay_dropout", .001, .2),
)


def validate_trial_plan(payload: dict[str, Any]) -> None:
    trials = [(x["name"], float(x["weight_decay"]), float(x["classifier_dropout"])) for x in payload["trials"]]
    if tuple(trials) != APPROVED_TRIALS:
        raise ValueError("This experiment requires the three predeclared regularization trials.")
    if payload["training"]["initialization"] != "random_weights_only" or payload["training"]["external_pretrained_weights"] != "prohibited":
        raise ValueError("All trials must train from scratch without pretrained weights.")
    if payload["training"]["checkpoint_initialization"] != "prohibited_except_same_trial_resume":
        raise ValueError("Only same-trial interrupted-training resume is permitted.")
    if payload["training"]["learning_rate"] != 1e-4 or payload["training"]["max_epochs"] != 60 or payload["training"]["early_stopping_patience"] != 10:
        raise ValueError("Regularization screening must retain the R4 learning-rate/epoch policy.")
    if payload["experiment"]["initialization_seed"] != 42 or payload["experiment"]["development_validation_fraction"] != .2:
        raise ValueError("The matched seed and validation fraction are fixed.")
    if not payload["protocol"]["original_validation_prohibited"] or not payload["protocol"]["original_test_prohibited"]:
        raise ValueError("Original held-out subjects are prohibited.")


def training_partition(original: pd.DataFrame, *, seed: int, expected: int = 561) -> pd.DataFrame:
    """Split only the original training subjects; exclude original held-out IDs."""
    if original.oasis_id.duplicated().any() or original.relative_path.duplicated().any():
        raise ValueError("Original subjects/scans must be unique.")
    development = original.loc[original.split.eq("train"), MRI_COLUMNS].sort_values("relative_path", kind="stable").reset_index(drop=True)
    if len(development) != expected or set(development.target_class) != {0, 1, 2}:
        raise ValueError("Unexpected original training cohort.")
    splitter = StratifiedShuffleSplit(1, test_size=.2, random_state=seed)
    fit_idx, held_idx = next(splitter.split(development, development.target_class))
    fit, held = development.iloc[fit_idx].copy(), development.iloc[held_idx].copy()
    fit["split"], held["split"] = "train", "validation"
    combined = pd.concat([fit, held], ignore_index=True)
    forbidden = set(original.loc[~original.split.eq("train"), "oasis_id"])
    if forbidden & set(combined.oasis_id) or set(fit.oasis_id) & set(held.oasis_id):
        raise ValueError("Original held-out or overlapping subject entered the experiment.")
    return combined


def scratch_model(dropout: float) -> nn.Module:
    if not 0 <= dropout < 1:
        raise ValueError("Classifier dropout must be in [0, 1).")
    model = resnet34(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=3)
    if dropout:
        model.fc = nn.Sequential(nn.Dropout(p=dropout), model.fc)
    return model


def initialization_sha256(model: nn.Module) -> str:
    """Canonical digest ignores only the parameter-free dropout wrapper name."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.startswith("fc.1."):
            name = "fc." + name.removeprefix("fc.1.")
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def augmentation_rng_states(transform: Any) -> dict[str, Any]:
    """Capture nested MONAI random states, including internal affine generators."""
    states, visited = {}, set()
    def visit(node, path):
        if id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, Randomizable):
            states[path] = node.R.get_state()
        if isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                visit(child, f"{path}/{index}")
        elif type(node).__module__.startswith("monai.transforms"):
            for key, child in sorted(vars(node).items()):
                if key != "R":
                    visit(child, f"{path}/{key}")
    visit(transform, "augmentation")
    return states


def restore_augmentation_rng(transform: Any, saved: dict[str, Any]) -> None:
    targets, visited = {}, set()
    def visit(node, path):
        if id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, Randomizable):
            targets[path] = node
        if isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                visit(child, f"{path}/{index}")
        elif type(node).__module__.startswith("monai.transforms"):
            for key, child in sorted(vars(node).items()):
                if key != "R":
                    visit(child, f"{path}/{key}")
    visit(transform, "augmentation")
    if set(targets) != set(saved):
        raise ValueError("Augmentation layout changed; refusing incompatible resume.")
    for path, node in targets.items():
        node.R.set_state(saved[path])


def trial_config(base_path: Path, manifest: Path, output_dir: Path, trial: dict[str, Any], seed: int) -> ProductionTrainingConfig:
    base = load_production_config(base_path)
    rows = pd.read_csv(manifest)
    if set(rows.split) != {"train", "validation"}:
        raise ValueError("Research manifest may contain train/validation only.")
    weights = tuple(float(x) for x in calculate_class_weights(rows.loc[rows.split.eq("train"), "target_class"].to_numpy(int)))
    raw = copy.deepcopy(base.raw)
    raw["experiment"] = dict(name=trial["name"], output_dir=str(output_dir), random_seed=seed)
    raw["data"]["split_manifest"] = str(manifest)
    raw["optimizer"]["weight_decay"] = float(trial["weight_decay"])
    raw["model"]["classifier_dropout"] = float(trial["classifier_dropout"])
    raw["loss"]["class_weights"] = list(weights)
    raw["regularization_contract"] = dict(initialization="from_scratch", pretrained=False,
                                            original_validation_and_test_prohibited=True)
    return replace(base, raw=raw, split_manifest=manifest, output_dir=output_dir,
                   seed=seed, weight_decay=float(trial["weight_decay"]), class_weights=weights)


def run_trial(config: ProductionTrainingConfig, *, expected_initialization: str | None = None) -> dict[str, Any]:
    """Resume only this trial's state; every new trial constructs fresh weights."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU access is required for regularization training.")
    set_determinism(seed=config.seed)
    set_training_seed(config.seed)
    torch.set_num_threads(2)
    dropout = float(config.raw["model"]["classifier_dropout"])
    model = scratch_model(dropout)
    initial_hash = initialization_sha256(model)
    if expected_initialization is not None and initial_hash != expected_initialization:
        raise ValueError("Trials did not begin with identical randomly initialized weights.")
    model = model.to("cuda")
    device = torch.device("cuda")
    augmentation = build_transforms(training=True, config=config.augmentation)
    augmentation.set_random_state(seed=config.seed + 1)
    training = MRISplitDataset(config.split_manifest, config.processed_dir, split="train", transform=augmentation)
    validation = MRISplitDataset(config.split_manifest, config.processed_dir, split="validation", transform=build_transforms(training=False))
    if set(training.records.oasis_id) & set(validation.records.oasis_id):
        raise ValueError("Training and validation subjects overlap.")
    if not torch.allclose(calculate_class_weights(training.targets), torch.tensor(config.class_weights), rtol=0, atol=5e-7):
        raise ValueError("Class weights must come from this partition's training rows only.")
    generator = torch.Generator().manual_seed(config.seed + 2)
    validation_generator = torch.Generator().manual_seed(config.seed + 3)
    train_loader = DataLoader(training, batch_size=config.batch_size, shuffle=True, generator=generator,
                              num_workers=0, pin_memory=True)
    held_loader = DataLoader(validation, batch_size=config.batch_size, shuffle=False,
                             generator=validation_generator, num_workers=0, pin_memory=True)
    mapping = class_mapping_from_dataset(training)
    criterion = build_criterion(config, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = build_scheduler(config, optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp, init_scale=1024.)
    split_hash = file_sha256(config.split_manifest)
    best, best_epoch, counter, start = float("-inf"), 0, 0, 1
    history = []
    last_path, best_path = config.output_dir / "last_checkpoint.pt", config.output_dir / "best_checkpoint.pt"
    if last_path.exists():
        payload = load_checkpoint_for_resume(last_path, model=model, optimizer=optimizer, scheduler=scheduler,
                                            scaler=scaler, expected_split_hash=split_hash, expected_seed=config.seed,
                                            expected_config=config.raw, expected_class_mapping=mapping)
        if payload.get("initialization_sha256") != initial_hash:
            raise ValueError("Same-trial resume does not establish the original scratch initialization.")
        if "data_generator_state" not in payload or "augmentation_rng_states" not in payload:
            raise ValueError("Same-trial resume lacks independent data/augmentation RNG state.")
        generator.set_state(payload["data_generator_state"])
        validation_generator.set_state(payload["validation_generator_state"])
        restore_augmentation_rng(augmentation, payload["augmentation_rng_states"])
        history = json.loads((config.output_dir / "training_history.json").read_text())
        if not history or history[-1]["epoch"] != payload["epoch"]:
            raise ValueError("Checkpoint and history disagree; refusing disconnected resume.")
        best, best_epoch = payload["best_validation_macro_f1"], payload["best_validation_epoch"]
        counter, start = payload["epochs_without_improvement"], payload["epoch"] + 1
        del payload
    for epoch in range(start, config.max_epochs + 1):
        if counter >= config.early_stopping_patience:
            break
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        fit = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device,
                              accumulation_steps=config.accumulation_steps, amp=config.amp)
        held = validate_one_epoch(model, held_loader, criterion, device, amp=config.amp, class_mapping=mapping)
        monitor = step_scheduler(scheduler, config, validation_loss=held["loss"])
        improved = held["macro_f1"] > best
        if improved:
            best, best_epoch, counter = held["macro_f1"], epoch, 0
        else:
            counter += 1
        record = dict(epoch=epoch, epoch_runtime_seconds=time.perf_counter() - started,
                      train_loss=fit["loss"], train_accuracy=fit["accuracy"], train_samples=fit["samples"],
                      validation_loss=held["loss"], validation_accuracy=held["accuracy"],
                      validation_macro_f1=held["macro_f1"], validation_macro_roc_auc=held["macro_roc_auc"],
                      validation_per_class=held["per_class"], validation_confusion_matrix=held["confusion_matrix"],
                      validation_samples=held["samples"], learning_rate=optimizer.param_groups[0]["lr"],
                      scheduler_monitor_value=monitor, best_checkpoint_updated=improved,
                      epochs_without_improvement=counter, finite_gradients=fit["finite_gradients"],
                      train_loss_finite=fit["finite_loss"], validation_loss_finite=held["finite_loss"],
                      optimizer_steps=fit["optimizer_steps"], expected_optimizer_steps=fit["expected_optimizer_steps"],
                      peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
        history.append(record)
        payload = checkpoint_payload(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                                     epoch=epoch, best_validation_macro_f1=best, config=config,
                                     class_mapping=mapping, split_hash=split_hash,
                                     epochs_without_improvement=counter, best_validation_epoch=best_epoch)
        payload.update(initialization_sha256=initial_hash, data_generator_state=generator.get_state(),
                       validation_generator_state=validation_generator.get_state(),
                       augmentation_rng_states=augmentation_rng_states(augmentation))
        # Both copies remain available for this trial's own interrupted resume.
        save_checkpoint(last_path, payload)
        if improved:
            save_checkpoint(best_path, payload)
        write_history(config.output_dir, history)
        print(json.dumps(dict(trial=config.raw["experiment"]["name"], epoch=epoch,
                              validation_accuracy=held["accuracy"], validation_macro_f1=held["macro_f1"],
                              seconds=record["epoch_runtime_seconds"])), flush=True)
        del payload
    chosen = next(r for r in history if r["epoch"] == best_epoch)
    # Verify the selected bytes can reload into this trial's exact architecture.
    selected = torch.load(best_path, map_location="cpu", weights_only=False)
    if selected["config"] != config.raw or selected["initialization_sha256"] != initial_hash:
        raise ValueError("Selected checkpoint changed its training/configuration identity.")
    model.load_state_dict(selected["model_state"], strict=True)
    return dict(trial=config.raw["experiment"]["name"], initialization="random_weights_only",
                pretrained=False, initialization_sha256=initial_hash,
                best_validation_epoch=best_epoch, epochs_completed=len(history),
                weight_decay=config.weight_decay, classifier_dropout=dropout,
                selected_metrics=chosen, best_checkpoint_sha256=file_sha256(best_path),
                last_checkpoint_sha256=file_sha256(last_path), split_manifest_sha256=split_hash,
                original_validation_accesses=0, original_test_accesses=0,
                claim="Single development-partition screening; additional folds required before promotion.")
