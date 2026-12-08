"""Production MRI classifier training primitives with validation-only model selection."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import WeightedRandomSampler

from .data import AugmentationConfig, MRISplitDataset, build_transforms, calculate_class_weights, create_dataloader
from .models import build_model


CLASS_IDS = (0, 1, 2)
LOSS_MODES = {
    "weighted_cross_entropy_mean",
    "plain_cross_entropy",
    "weighted_cross_entropy_sample_mean",
}


@dataclass(frozen=True)
class ProductionTrainingConfig:
    """Validated configuration for an approved MRI classifier baseline."""

    raw: dict[str, Any]
    config_path: Path
    output_dir: Path
    processed_dir: Path
    split_manifest: Path
    model_name: str
    imbalance_strategy: str
    loss_weighted: bool
    loss_mode: str
    seed: int
    learning_rate: float
    weight_decay: float
    class_weights: tuple[float, float, float]
    batch_size: int
    accumulation_steps: int
    amp: bool
    max_epochs: int
    early_stopping_patience: int
    scheduler_name: str
    scheduler_monitor: str | None
    scheduler_factor: float | None
    scheduler_patience: int | None
    scheduler_min_lr: float
    scheduler_t_max: int | None
    num_workers: int
    augmentation: AugmentationConfig = AugmentationConfig()


def _project_path(config_path: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    # Configs live directly below the project root.
    return config_path.parent.parent / path


def load_production_config(path: Path) -> ProductionTrainingConfig:
    """Load and strictly validate the fixed initial training baseline."""
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Training configuration must be a YAML mapping.")
    try:
        model = raw["model"]
        optimizer = raw["optimizer"]
        training = raw["training"]
        scheduler = raw["scheduler"]
        loss = raw["loss"]
        early = raw["early_stopping"]
        data = raw["data"]
        experiment = raw["experiment"]
    except KeyError as error:
        raise ValueError(f"Training configuration is missing section: {error.args[0]}") from error
    if model.get("name") not in {"resnet34", "densenet121"} or model.get("input_channels") != 1 or model.get("num_classes") != 3 or model.get("input_shape") != [128, 128, 128]:
        raise ValueError("Baseline must use ResNet34 or DenseNet121 with [1, 128, 128, 128] inputs and three classes.")
    if optimizer.get("name") != "AdamW" or float(optimizer.get("learning_rate")) != 1e-4 or float(optimizer.get("weight_decay")) != 1e-4:
        raise ValueError("Baseline optimizer must be AdamW(lr=1e-4, weight_decay=1e-4).")
    if loss.get("name", "CrossEntropyLoss") != "CrossEntropyLoss" or loss.get("type", "cross_entropy") != "cross_entropy":
        raise ValueError("Baseline loss must be weighted CrossEntropyLoss.")
    expected_weights = (0.605178, 1.126506, 2.174419)
    weights = tuple(float(value) for value in loss.get("class_weights", expected_weights))
    if len(weights) != 3 or not np.allclose(weights, expected_weights, rtol=0, atol=5e-7):
        raise ValueError("Configured class weights do not match the approved train-only weights.")
    loss_weighted = bool(loss.get("weighted", True))
    loss_mode = str(loss.get(
        "mode",
        "weighted_cross_entropy_mean" if loss_weighted else "plain_cross_entropy",
    ))
    if loss_mode not in LOSS_MODES:
        raise ValueError(f"Unsupported loss mode: {loss_mode}")
    if (loss_mode == "plain_cross_entropy") == loss_weighted:
        raise ValueError("Loss mode and weighted flag describe inconsistent weighting semantics.")
    strategy = str(raw.get("class_imbalance", {}).get("strategy", "weighted_loss"))
    validate_imbalance_policy(strategy, loss_weighted)
    batch_policy = (
        int(training.get("physical_batch_size")),
        int(training.get("gradient_accumulation_steps")),
        int(training.get("effective_batch_size")),
    )
    if batch_policy not in {(1, 2, 2), (2, 1, 2)}:
        raise ValueError("Training requires an approved physical-batch/accumulation policy with effective batch size 2.")
    scheduler_name = str(scheduler.get("name"))
    if scheduler_name == "ReduceLROnPlateau":
        if scheduler.get("monitor") != "validation_loss":
            raise ValueError("ReduceLROnPlateau must monitor validation loss.")
        scheduler_monitor = "validation_loss"
        scheduler_factor = float(scheduler["factor"])
        scheduler_patience = int(scheduler["patience"])
        scheduler_min_lr = float(scheduler["minimum_learning_rate"])
        scheduler_t_max = None
    elif scheduler_name == "CosineAnnealingLR":
        if "monitor" in scheduler:
            raise ValueError("CosineAnnealingLR must not be stepped from a validation metric.")
        scheduler_monitor = None
        scheduler_factor = None
        scheduler_patience = None
        scheduler_t_max = int(scheduler.get("T_max", 0))
        scheduler_min_lr = float(scheduler.get("eta_min", -1.0))
        if scheduler_t_max != 60 or scheduler_min_lr != 1e-6:
            raise ValueError("CosineAnnealingLR requires T_max=60 and eta_min=1e-6.")
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    if early.get("monitor") != "validation_macro_f1" or early.get("mode") != "max":
        raise ValueError("Early stopping must maximize validation macro F1.")
    return ProductionTrainingConfig(
        raw=raw,
        config_path=path,
        output_dir=_project_path(path, str(experiment["output_dir"])),
        processed_dir=_project_path(path, str(data["processed_dir"])),
        split_manifest=_project_path(path, str(data["split_manifest"])),
        model_name=str(model["name"]),
        imbalance_strategy=strategy,
        loss_weighted=loss_weighted,
        loss_mode=loss_mode,
        seed=int(experiment["random_seed"]),
        learning_rate=float(optimizer["learning_rate"]),
        weight_decay=float(optimizer["weight_decay"]),
        class_weights=weights,
        batch_size=int(training["physical_batch_size"]),
        accumulation_steps=int(training["gradient_accumulation_steps"]),
        amp=bool(training["amp"]),
        max_epochs=int(training["max_epochs"]),
        early_stopping_patience=int(early["patience"]),
        scheduler_name=scheduler_name,
        scheduler_monitor=scheduler_monitor,
        scheduler_factor=scheduler_factor,
        scheduler_patience=scheduler_patience,
        scheduler_min_lr=scheduler_min_lr,
        scheduler_t_max=scheduler_t_max,
        num_workers=int(data["num_workers"]),
        augmentation=AugmentationConfig(**raw.get("augmentation", {})),
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_training_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def class_mapping_from_dataset(dataset: MRISplitDataset) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for target, group in dataset.records.groupby("target_class", sort=True):
        labels = set(group["target_label"].astype(str))
        if len(labels) != 1:
            raise ValueError(f"Target class {target} has inconsistent labels in the split manifest.")
        mapping[str(int(target))] = labels.pop()
    if set(mapping) != {"0", "1", "2"}:
        raise ValueError("Training split must contain all three target classes.")
    return mapping


def _amp_enabled(device: torch.device, configured: bool) -> bool:
    return bool(configured and device.type == "cuda" and torch.cuda.is_available())


def _assert_finite_gradients(model: nn.Module) -> None:
    if not all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()):
        raise RuntimeError("Training produced non-finite gradients.")


def validate_imbalance_policy(strategy: str, loss_weighted: bool) -> None:
    if strategy not in {"weighted_loss", "weighted_random_sampler"}:
        raise ValueError(f"Unsupported class-imbalance strategy: {strategy}")
    if strategy == "weighted_loss" and not loss_weighted:
        raise ValueError("Normal sampling requires the approved weighted CrossEntropyLoss policy.")
    if strategy == "weighted_random_sampler" and loss_weighted:
        raise ValueError("WeightedRandomSampler must not be combined with weighted CrossEntropyLoss.")


def inverse_frequency_sampler(targets: np.ndarray, *, seed: int) -> tuple[WeightedRandomSampler, dict[str, Any]]:
    values = np.asarray(targets, dtype=np.int64)
    counts = np.bincount(values, minlength=3)
    if values.ndim != 1 or values.size == 0 or np.any(counts == 0):
        raise ValueError("WeightedRandomSampler requires non-empty training labels from all three classes.")
    inverse = 1.0 / counts.astype(np.float64)
    sample_weights = torch.as_tensor(inverse[values], dtype=torch.double)
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(values), replacement=True, generator=generator)
    return sampler, {
        "class_counts": counts.astype(int).tolist(),
        "raw_inverse_frequency_weights": inverse.tolist(),
        "relative_class_weights": (inverse / inverse.min()).tolist(),
        "replacement": sampler.replacement,
        "num_samples": sampler.num_samples,
        "labels_source": "train_only",
    }


def loader_for_split(dataset: MRISplitDataset, config: ProductionTrainingConfig, *, split: str) -> Any:
    if split == "train" and config.imbalance_strategy == "weighted_random_sampler":
        sampler, _ = inverse_frequency_sampler(dataset.targets, seed=config.seed)
        return create_dataloader(dataset, batch_size=config.batch_size, num_workers=config.num_workers,
                                 shuffle=False, sampler=sampler)
    return create_dataloader(dataset, batch_size=config.batch_size, num_workers=config.num_workers,
                             shuffle=split == "train")


def build_criterion(config: ProductionTrainingConfig, device: torch.device) -> nn.CrossEntropyLoss:
    weight = torch.tensor(config.class_weights, dtype=torch.float32, device=device) if config.loss_weighted else None
    reduction = "none" if config.loss_mode == "weighted_cross_entropy_sample_mean" else "mean"
    return nn.CrossEntropyLoss(weight=weight, reduction=reduction)


def criterion_loss(criterion: nn.Module, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return one scalar while preserving R4's sample-count loss normalization."""
    loss = criterion(logits, targets)
    return loss.mean() if loss.ndim else loss


def build_scheduler(
    config: ProductionTrainingConfig,
    optimizer: torch.optim.Optimizer,
) -> ReduceLROnPlateau | CosineAnnealingLR:
    """Construct the scheduler declared by the validated experiment config."""
    if config.scheduler_name == "ReduceLROnPlateau":
        assert config.scheduler_factor is not None and config.scheduler_patience is not None
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
            min_lr=config.scheduler_min_lr,
        )
    if config.scheduler_name == "CosineAnnealingLR":
        assert config.scheduler_t_max is not None
        return CosineAnnealingLR(
            optimizer,
            T_max=config.scheduler_t_max,
            eta_min=config.scheduler_min_lr,
        )
    raise ValueError(f"Unsupported scheduler: {config.scheduler_name}")


def step_scheduler(
    scheduler: ReduceLROnPlateau | CosineAnnealingLR,
    config: ProductionTrainingConfig,
    *,
    validation_loss: float,
) -> float | None:
    """Advance once after an epoch; only plateau scheduling consumes validation loss."""
    if config.scheduler_name == "ReduceLROnPlateau":
        scheduler.step(validation_loss)
        return validation_loss
    scheduler.step()
    return None


def sampler_verification(config: ProductionTrainingConfig, *, simulated_epochs: int = 3) -> dict[str, Any]:
    dataset = MRISplitDataset(config.split_manifest, config.processed_dir, split="train",
                              transform=build_transforms(training=False))
    sampler, details = inverse_frequency_sampler(dataset.targets, seed=config.seed)
    sampled_counts = []
    for _ in range(simulated_epochs):
        indices = list(iter(sampler))
        sampled_counts.append(np.bincount(dataset.targets[indices], minlength=3).astype(int).tolist())
    return {**details, "simulated_epoch_class_counts": sampled_counts}


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    accumulation_steps: int,
    amp: bool,
) -> dict[str, Any]:
    """Train on every loader item, accumulating gradients exactly as configured."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_correct = total_samples = 0
    optimizer_steps = 0
    sampled_class_counts = np.zeros(3, dtype=np.int64)
    finite_gradients = True
    for batch_index, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
            raw_loss = criterion_loss(criterion, logits, targets)
        if not torch.isfinite(raw_loss):
            raise RuntimeError("Training produced non-finite loss.")
        scaler.scale(raw_loss / accumulation_steps).backward()
        total_loss += float(raw_loss.detach().cpu()) * int(targets.numel())
        total_correct += int((logits.detach().argmax(dim=1) == targets).sum().item())
        total_samples += int(targets.numel())
        sampled_class_counts += np.bincount(targets.detach().cpu().numpy(), minlength=3)
        is_update = batch_index % accumulation_steps == 0 or batch_index == len(loader)
        if is_update:
            scaler.unscale_(optimizer)
            _assert_finite_gradients(model)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
    expected_steps = int(np.ceil(len(loader) / accumulation_steps))
    if optimizer_steps != expected_steps:
        raise RuntimeError("Gradient accumulation did not produce the expected optimizer step count.")
    return {
        "loss": total_loss / total_samples,
        "finite_loss": True,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
        "optimizer_steps": optimizer_steps,
        "expected_optimizer_steps": expected_steps,
        "finite_gradients": finite_gradients,
        "sampled_class_counts": sampled_class_counts.astype(int).tolist(),
    }


def validation_metrics(targets: np.ndarray, probabilities: np.ndarray, *, class_mapping: dict[str, str]) -> dict[str, Any]:
    """Calculate validation metrics, including ROC-AUC from softmax probabilities."""
    if probabilities.shape != (len(targets), 3):
        raise ValueError("Validation probability array must be [N, 3].")
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=CLASS_IDS, zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        targets, predictions, labels=CLASS_IDS, average="macro", zero_division=0,
    )
    return {
        "accuracy": float(np.mean(predictions == targets)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "macro_roc_auc": float(roc_auc_score(targets, probabilities, labels=CLASS_IDS, multi_class="ovr", average="macro")),
        "per_class": {
            class_mapping[str(class_id)]: {
                "precision": float(precision[index]), "recall": float(recall[index]),
                "f1": float(f1[index]), "support": int(support[index]),
            }
            for index, class_id in enumerate(CLASS_IDS)
        },
        "confusion_matrix": confusion_matrix(targets, predictions, labels=CLASS_IDS).astype(int).tolist(),
    }


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module, loader: Any, criterion: nn.Module, device: torch.device, *, amp: bool,
    class_mapping: dict[str, str],
) -> dict[str, Any]:
    """Evaluate the deterministic validation loader and retain softmax probabilities."""
    model.eval()
    total_loss = 0.0
    targets_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []
    samples = 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
            loss = criterion_loss(criterion, logits, targets)
        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            raise RuntimeError("Validation produced non-finite loss or logits.")
        batch_size = int(targets.numel())
        total_loss += float(loss.detach().cpu()) * batch_size
        samples += batch_size
        targets_all.append(targets.cpu().numpy())
        probabilities_all.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    targets_array = np.concatenate(targets_all)
    probabilities_array = np.concatenate(probabilities_all)
    return {"loss": total_loss / samples, "finite_loss": True, "samples": samples, **validation_metrics(
        targets_array, probabilities_array, class_mapping=class_mapping,
    )}


def checkpoint_payload(
    *, model: nn.Module, optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau | CosineAnnealingLR,
    scaler: torch.amp.GradScaler, epoch: int, best_validation_macro_f1: float,
    config: ProductionTrainingConfig, class_mapping: dict[str, str], split_hash: str,
    epochs_without_improvement: int, best_validation_epoch: int,
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "amp_scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "best_validation_macro_f1": best_validation_macro_f1,
        "best_validation_epoch": best_validation_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "config": config.raw,
        "class_mapping": class_mapping,
        "split_identifier_sha256": split_hash,
        "random_seed": config.seed,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint_for_resume(
    path: Path, *, model: nn.Module, optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau | CosineAnnealingLR,
    scaler: torch.amp.GradScaler, expected_split_hash: str, expected_seed: int,
    expected_config: dict[str, Any] | None = None, expected_class_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {
        "model_state", "optimizer_state", "scheduler_state", "amp_scaler_state", "epoch",
        "best_validation_macro_f1", "config", "class_mapping", "split_identifier_sha256", "random_seed",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {', '.join(sorted(missing))}")
    if payload["split_identifier_sha256"] != expected_split_hash or payload["random_seed"] != expected_seed:
        raise ValueError("Checkpoint split identifier or random seed does not match this training run.")
    if expected_config is not None and payload["config"] != expected_config:
        raise ValueError("Checkpoint configuration does not exactly match the approved training configuration.")
    if expected_class_mapping is not None and payload["class_mapping"] != expected_class_mapping:
        raise ValueError("Checkpoint class mapping does not match the current approved split manifest.")
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    scaler.load_state_dict(payload["amp_scaler_state"])
    if "python_rng_state" in payload:
        random.setstate(payload["python_rng_state"])
    if "numpy_rng_state" in payload:
        np.random.set_state(payload["numpy_rng_state"])
    if "torch_rng_state" in payload:
        torch.set_rng_state(payload["torch_rng_state"])
    if "cuda_rng_state_all" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])
    return payload


def write_history(output_dir: Path, history: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    flat_rows = []
    for record in history:
        row = {key: value for key, value in record.items() if key not in {"validation_per_class", "validation_confusion_matrix"}}
        row["validation_per_class"] = json.dumps(record["validation_per_class"], sort_keys=True)
        row["validation_confusion_matrix"] = json.dumps(record["validation_confusion_matrix"])
        flat_rows.append(row)
    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)


def checkpoint_loadable(path: Path, *, config: ProductionTrainingConfig, split_hash: str) -> bool:
    """Verify a saved checkpoint can restore all state into a fresh baseline."""
    model = build_model(config.model_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = build_scheduler(config, optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    # The caller that uses this post-run check already constructed the mapping
    # from the same train manifest; full resume validation is done in run_training.
    load_checkpoint_for_resume(path, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                               expected_split_hash=split_hash, expected_seed=config.seed, expected_config=config.raw)
    return True


def run_training(config: ProductionTrainingConfig, *, epochs: int, resume_path: Path | None = None,
                 stop_on_prediction_collapse: bool = False) -> dict[str, Any]:
    """Run train/validation only. The caller controls epochs; this never creates a test loader."""
    if epochs < 1 or epochs > config.max_epochs:
        raise ValueError(f"Requested epochs must be between 1 and configured maximum {config.max_epochs}.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the initial production training baseline.")
    set_training_seed(config.seed)
    device = torch.device("cuda")
    train_dataset = MRISplitDataset(config.split_manifest, config.processed_dir, split="train",
                                    transform=build_transforms(training=True, config=config.augmentation))
    validation_dataset = MRISplitDataset(
        config.split_manifest, config.processed_dir, split="validation", transform=build_transforms(training=False),
    )
    # Dataset initialization validates every final path before any CUDA work; no
    # test dataset or test loader is constructed anywhere in this function.
    train_loader = loader_for_split(train_dataset, config, split="train")
    validation_loader = loader_for_split(validation_dataset, config, split="validation")
    class_mapping = class_mapping_from_dataset(train_dataset)
    configured_weights = torch.tensor(config.class_weights, dtype=torch.float32)
    observed_weights = calculate_class_weights(train_dataset.targets)
    if not torch.allclose(configured_weights, observed_weights, rtol=0, atol=5e-7):
        raise ValueError("Configured class weights do not equal the train-only split class weights.")
    model = build_model(config.model_name).to(device)
    criterion = build_criterion(config, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = build_scheduler(config, optimizer)
    amp = _amp_enabled(device, config.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024.0)
    split_hash = file_sha256(config.split_manifest)
    history: list[dict[str, Any]] = []
    best_f1 = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0
    start_epoch = 1
    if resume_path is not None:
        state = load_checkpoint_for_resume(resume_path, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                                           expected_split_hash=split_hash, expected_seed=config.seed,
                                           expected_config=config.raw, expected_class_mapping=class_mapping)
        start_epoch = int(state["epoch"]) + 1
        best_f1 = float(state["best_validation_macro_f1"])
        epochs_without_improvement = int(state.get("epochs_without_improvement", 0))
        history_path = config.output_dir / "training_history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
            if not history or int(history[-1]["epoch"]) != int(state["epoch"]):
                raise ValueError("Training history does not end at the checkpoint epoch; refusing disconnected resume.")
            historical_best = max(history, key=lambda record: float(record["validation_macro_f1"]))
            if not np.isclose(float(historical_best["validation_macro_f1"]), best_f1, rtol=0, atol=1e-12):
                raise ValueError("Checkpoint best validation macro F1 disagrees with training history.")
            best_epoch = int(state.get("best_validation_epoch", historical_best["epoch"]))
            historical_best_f1 = float("-inf")
            historical_counter = 0
            for record in history:
                value = float(record["validation_macro_f1"])
                if value > historical_best_f1:
                    historical_best_f1 = value
                    historical_counter = 0
                else:
                    historical_counter += 1
                predicted_counts = np.asarray(record["validation_confusion_matrix"]).sum(axis=0).astype(int).tolist()
                record.setdefault("validation_predicted_class_counts", predicted_counts)
                record.setdefault("validation_zero_prediction_classes", [
                    class_id for class_id, count in enumerate(predicted_counts) if count == 0
                ])
                record.setdefault("epochs_without_improvement", historical_counter)
                record.setdefault("train_loss_finite", bool(np.isfinite(record["train_loss"])))
                record.setdefault("validation_loss_finite", bool(np.isfinite(record["validation_loss"])))
                record.setdefault("amp_scaler_state", {
                    "scale": record.get("amp_scale"), "historical_partial_state": True,
                })
    if start_epoch > epochs:
        raise ValueError("Checkpoint epoch is already beyond requested epoch count.")

    best_path = config.output_dir / "best_checkpoint.pt"
    last_path = config.output_dir / "last_checkpoint.pt"
    stopped_early = False
    prediction_collapse = False
    for epoch in range(start_epoch, epochs + 1):
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        train = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device,
                                accumulation_steps=config.accumulation_steps, amp=amp)
        validation = validate_one_epoch(model, validation_loader, criterion, device, amp=amp, class_mapping=class_mapping)
        learning_rate_before_scheduler = float(optimizer.param_groups[0]["lr"])
        scheduler_monitor_value = step_scheduler(
            scheduler, config, validation_loss=float(validation["loss"]),
        )
        learning_rate_after_scheduler = float(optimizer.param_groups[0]["lr"])
        improved = validation["macro_f1"] > best_f1
        if improved:
            best_f1 = validation["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        predicted_counts = np.asarray(validation["confusion_matrix"]).sum(axis=0).astype(int).tolist()
        record = {
            "epoch": epoch,
            "learning_rate": learning_rate_after_scheduler,
            "learning_rate_before_scheduler": learning_rate_before_scheduler,
            "learning_rate_after_scheduler": learning_rate_after_scheduler,
            "scheduler_name": config.scheduler_name,
            "scheduler_steps_this_epoch": 1,
            "epoch_runtime_seconds": time.perf_counter() - started,
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "train_loss": train["loss"], "train_accuracy": train["accuracy"], "train_samples": train["samples"],
            "optimizer_steps": train["optimizer_steps"], "expected_optimizer_steps": train["expected_optimizer_steps"],
            "finite_gradients": train["finite_gradients"], "train_loss_finite": train["finite_loss"],
            "validation_loss_finite": validation["finite_loss"], "amp": amp,
            "sampled_train_class_counts": train["sampled_class_counts"],
            "amp_scale": float(scaler.get_scale()) if amp else None,
            "validation_loss": validation["loss"], "validation_accuracy": validation["accuracy"],
            "validation_macro_precision": validation["macro_precision"], "validation_macro_recall": validation["macro_recall"],
            "validation_macro_f1": validation["macro_f1"], "validation_macro_roc_auc": validation["macro_roc_auc"],
            "validation_samples": validation["samples"], "validation_per_class": validation["per_class"],
            "validation_confusion_matrix": validation["confusion_matrix"],
            "validation_predicted_class_counts": predicted_counts,
            "validation_zero_prediction_classes": [
                class_id for class_id, count in enumerate(predicted_counts) if count == 0
            ],
            "scheduler_monitor_value": scheduler_monitor_value, "best_checkpoint_updated": improved,
            "epochs_without_improvement": epochs_without_improvement,
            "amp_scaler_state": scaler.state_dict(),
        }
        history.append(record)
        payload = checkpoint_payload(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch,
                                     best_validation_macro_f1=best_f1, config=config, class_mapping=class_mapping,
                                     split_hash=split_hash, epochs_without_improvement=epochs_without_improvement,
                                     best_validation_epoch=best_epoch)
        save_checkpoint(last_path, payload)
        if improved:
            save_checkpoint(best_path, payload)
        write_history(config.output_dir, history)
        if stop_on_prediction_collapse:
            predicted_counts = np.asarray(validation["confusion_matrix"]).sum(axis=0)
            prediction_collapse = bool(np.count_nonzero(predicted_counts) == 1)
            print(json.dumps({"epoch": epoch, "validation_macro_f1": validation["macro_f1"],
                              "prediction_counts": predicted_counts.tolist(),
                              "prediction_collapse": prediction_collapse}), flush=True)
            if prediction_collapse:
                break
        if epochs_without_improvement >= config.early_stopping_patience:
            stopped_early = True
            break
    return {
        "history": history,
        "best_validation_macro_f1": best_f1,
        "best_validation_epoch": best_epoch,
        "best_checkpoint": str(best_path), "last_checkpoint": str(last_path),
        "checkpoint_load_verified": checkpoint_loadable(last_path, config=config, split_hash=split_hash),
        "split_identifier_sha256": split_hash, "class_mapping": class_mapping,
        "train_records_reachable": len(train_dataset), "validation_records_reachable": len(validation_dataset),
        "test_split_touched": False, "amp": amp, "stopped_early": stopped_early,
        "resume_start_epoch": start_epoch,
        "class_imbalance_strategy": config.imbalance_strategy,
        "loss_weighted": config.loss_weighted,
        "loss_mode": config.loss_mode,
        "stopped_on_prediction_collapse": prediction_collapse,
    }


def memory_forward_backward_test(config: ProductionTrainingConfig, *, batch_sizes: tuple[int, ...] = (1,)) -> list[dict[str, Any]]:
    """Run bounded real-MRI train-mode forward/backward probes; never creates test data."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for production memory testing.")
    set_training_seed(config.seed)
    device = torch.device("cuda")
    dataset = MRISplitDataset(config.split_manifest, config.processed_dir, split="train",
                              transform=build_transforms(training=True, config=config.augmentation))
    results: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        loader = create_dataloader(dataset, batch_size=batch_size, num_workers=config.num_workers, shuffle=False)
        batch = next(iter(loader))
        model = build_model(config.model_name).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scaler = torch.amp.GradScaler("cuda", enabled=_amp_enabled(device, config.amp), init_scale=1024.0)
        amp = _amp_enabled(device, config.amp)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        images, targets = batch["image"].to(device), batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
            loss = criterion_loss(build_criterion(config, device), logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("Memory test produced non-finite loss.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        _assert_finite_gradients(model)
        scaler.step(optimizer)
        scaler.update()
        results.append({
            "physical_batch_size": batch_size, "output_shape": list(logits.shape),
            "loss_finite": True, "gradients_finite": True, "amp": amp,
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        })
        del model, optimizer
        torch.cuda.empty_cache()
    return results
