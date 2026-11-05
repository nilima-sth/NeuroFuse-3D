#!/usr/bin/env python3
"""Deterministic six-scan MRI memorization diagnostic; never trains or evaluates a split."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

# This must be set before the first CUDA operation when deterministic cuBLAS is
# requested.  It affects this diagnostic process only, not production training.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from mri.training import MRISplitDataset, build_transforms  # noqa: E402
from mri.training.models import build_model  # noqa: E402
from preprocess_mri import load_config, resolve_path  # noqa: E402


def set_deterministic_seed(seed: int) -> None:
    """Make initialization and CUDA kernels deterministic for this process."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # MONAI ResNet34 uses max_pool3d backward, which PyTorch CUDA does not mark
    # as strictly deterministic.  Keep all controllable sources deterministic
    # and verify reproducibility by repeating this exact seeded experiment.
    torch.use_deterministic_algorithms(True, warn_only=True)


def tensor_digest(tensor: torch.Tensor) -> str:
    """Fingerprint an in-memory tensor without relying on its storage address."""
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def fixed_six_scan_tensors(dataset: MRISplitDataset) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Select the same first two manifest-ordered training scans from each class."""
    indices: list[int] = []
    for target in (0, 1, 2):
        matches = np.flatnonzero(dataset.targets == target)
        if len(matches) < 2:
            raise ValueError(f"Training split has fewer than two scans for class {target}.")
        indices.extend(matches[:2].tolist())
    samples = [dataset[index] for index in indices]
    images = torch.stack([sample["image"] for sample in samples]).contiguous()
    targets = torch.stack([sample["target"] for sample in samples]).contiguous()
    paths = [str(sample["relative_path"]) for sample in samples]
    if images.shape != (6, 1, 128, 128, 128) or targets.tolist() != [0, 0, 1, 1, 2, 2]:
        raise RuntimeError("The fixed diagnostic subset is not the intended six balanced training scans.")
    return images, targets, paths


def run_overfit(
    *,
    images: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    seed: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    amp_requested: bool,
) -> dict[str, Any]:
    """Train ResNet34 on immutable, fixed-order batches and audit each operation."""
    set_deterministic_seed(seed)
    if batch_size < 1 or len(images) % batch_size:
        raise ValueError("batch_size must evenly divide the six-scan diagnostic subset.")
    baseline_image_digest = tensor_digest(images)
    baseline_target_digest = tensor_digest(targets)
    model = build_model("resnet34").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()
    use_amp = bool(amp_requested and device.type == "cuda" and torch.cuda.is_available())
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=1024.0)

    optimizer_step_calls = 0
    zero_grad_calls = 0
    original_step = optimizer.step

    def counted_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal optimizer_step_calls
        optimizer_step_calls += 1
        return original_step(*args, **kwargs)

    optimizer.step = counted_step  # type: ignore[method-assign]
    batches = [(images[start:start + batch_size], targets[start:start + batch_size])
               for start in range(0, len(images), batch_size)]
    epoch_metrics: list[dict[str, float]] = []
    all_tensors_unchanged = True
    all_labels_unchanged = True
    all_train_mode = True
    finite_gradients = True
    losses: list[float] = []
    consecutive_perfect = 0
    maximum_consecutive_perfect = 0
    first_perfect_epoch: int | None = None

    for epoch in range(1, epochs + 1):
        # Hash the source tensors before every epoch: no transform, replacement,
        # or label mutation can be hidden by a successful loss curve.
        all_tensors_unchanged &= tensor_digest(images) == baseline_image_digest
        all_labels_unchanged &= tensor_digest(targets) == baseline_target_digest
        model.train()
        all_train_mode &= model.training
        epoch_losses: list[float] = []
        epoch_correct = 0
        epoch_total = 0
        for batch_images, batch_targets in batches:
            optimizer.zero_grad(set_to_none=True)
            zero_grad_calls += 1
            input_device = batch_images.to(device, non_blocking=True)
            target_device = batch_targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_device)
                loss = criterion(logits, target_device)
            if not torch.isfinite(loss):
                raise RuntimeError("Deterministic overfit diagnostic produced NaN/Inf loss.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            finite_gradients &= all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
            )
            if not finite_gradients:
                raise RuntimeError("Deterministic overfit diagnostic produced NaN/Inf gradients.")
            scaler.step(optimizer)
            scaler.update()
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            epoch_losses.append(loss_value)
            epoch_correct += int((logits.detach().argmax(dim=1) == target_device).sum().item())
            epoch_total += int(target_device.numel())
        accuracy = epoch_correct / epoch_total
        epoch_metrics.append({"epoch": epoch, "loss": sum(epoch_losses) / len(epoch_losses), "accuracy": accuracy})
        if accuracy == 1.0:
            first_perfect_epoch = first_perfect_epoch or epoch
            consecutive_perfect += 1
            maximum_consecutive_perfect = max(maximum_consecutive_perfect, consecutive_perfect)
        else:
            consecutive_perfect = 0

    expected_steps = epochs * len(batches)
    if optimizer_step_calls != expected_steps or zero_grad_calls != expected_steps:
        raise RuntimeError("Expected exactly one zero_grad and optimizer step per fixed batch.")
    result = {
        "learning_rate": learning_rate,
        "weight_decay": 0.0,
        "scheduler": None,
        "early_stopping": False,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "sample_order": list(range(len(images))),
        "augmentation": "disabled_identity_transform",
        "amp": use_amp,
        "amp_initial_scale": 1024.0 if use_amp else None,
        "amp_final_scale": float(scaler.get_scale()) if use_amp else None,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "best_accuracy": max(metric["accuracy"] for metric in epoch_metrics),
        "final_accuracy": epoch_metrics[-1]["accuracy"],
        "first_perfect_epoch": first_perfect_epoch,
        "epochs_required_to_memorize": first_perfect_epoch,
        "consecutive_100_accuracy_epochs_at_end": consecutive_perfect,
        "maximum_consecutive_100_accuracy_epochs": maximum_consecutive_perfect,
        "finite_gradients": finite_gradients,
        "tensors_identical_between_epochs": all_tensors_unchanged,
        "labels_identical_between_epochs": all_labels_unchanged,
        "model_in_train_mode_during_optimization": all_train_mode,
        "zero_grad_calls": zero_grad_calls,
        "optimizer_step_calls": optimizer_step_calls,
        "expected_batches": expected_steps,
        "checkpoint_restore_operations": 0,
        "strict_deterministic_kernel_enforcement": False,
        "strict_enforcement_reason": "PyTorch has no strict deterministic CUDA max_pool3d backward for ResNet34.",
        "epoch_metrics": epoch_metrics,
    }
    del model, optimizer
    torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_preprocessing.yaml")
    parser.add_argument("--split-manifest", type=Path, default=PROJECT_ROOT / "data/manifests/mri_training_split.csv")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3])
    parser.add_argument("--repeat", type=int, default=2, help="Identical seeded repetitions used to verify reproducibility.")
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed/.training_diagnostics")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this bounded diagnostic.")
    if args.epochs < 1:
        raise ValueError("epochs must be positive.")

    preprocessing = load_config(resolve_path(args.config))
    dataset = MRISplitDataset(
        resolve_path(args.split_manifest), preprocessing.output_dir, split="train",
        transform=build_transforms(training=False),
    )
    images, targets, paths = fixed_six_scan_tensors(dataset)
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "model": "resnet34",
        "subset_size": 6,
        "target_classes": targets.tolist(),
        "relative_paths": paths,
        "runs": [],
        "production_configuration_changed": False,
        "validation_or_test_data_used": False,
    }
    device = torch.device("cuda")
    for learning_rate in args.learning_rates:
        repetitions = [run_overfit(
            images=images, targets=targets, device=device, seed=args.seed,
            learning_rate=learning_rate, epochs=args.epochs, batch_size=args.batch_size,
            amp_requested=not args.disable_amp,
        ) for _ in range(args.repeat)]
        reference_metrics = repetitions[0]["epoch_metrics"]
        first_difference_epoch: int | None = None
        for repetition in repetitions[1:]:
            for epoch, (reference, observed) in enumerate(zip(reference_metrics, repetition["epoch_metrics"]), start=1):
                if reference != observed:
                    first_difference_epoch = epoch
                    break
            if first_difference_epoch is not None:
                break
        result["runs"].append({
            "learning_rate": learning_rate,
            "repeat_count": args.repeat,
            "reproducible_epoch_metrics": first_difference_epoch is None,
            "first_differing_epoch": first_difference_epoch,
            "result": repetitions[0],
        })
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "deterministic_resnet34_overfit_report.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
