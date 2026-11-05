#!/usr/bin/env python3
"""Bounded GPU diagnostics for MRI Dataset/DataLoader and model plumbing only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from mri.training import (  # noqa: E402
    MRISplitDataset,
    build_transforms,
    calculate_class_weights,
    create_dataloader,
)
from mri.training.engine import forward_memory_measurement, run_training_steps, save_smoke_checkpoint  # noqa: E402
from mri.training.models import build_model, parameter_count  # noqa: E402
from preprocess_mri import load_config, resolve_path  # noqa: E402


def balanced_overfit_subset(dataset: MRISplitDataset, per_class: int = 2) -> Subset:
    indices: list[int] = []
    for target in (0, 1, 2):
        matches = [index for index, value in enumerate(dataset.targets) if value == target]
        if len(matches) < per_class:
            raise ValueError(f"Training split has fewer than {per_class} examples for class {target}.")
        indices.extend(matches[:per_class])
    return Subset(dataset, indices)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bounded MRI training smoke and overfit diagnostics; never touches test data.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_preprocessing.yaml")
    parser.add_argument("--split-manifest", type=Path, default=PROJECT_ROOT / "data/manifests/mri_training_split.csv")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--smoke-batches", type=int, default=2)
    parser.add_argument("--overfit-epochs", type=int, default=24)
    parser.add_argument("--overfit-per-class", type=int, default=2)
    parser.add_argument("--overfit-batch-size", type=int, default=2)
    parser.add_argument("--skip-overfit", action="store_true")
    parser.add_argument("--test-batch2", action="store_true", help="Attempt one additional batch-size-2 forward only.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed/.training_diagnostics")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this GPU smoke diagnostic.")

    preprocessing = load_config(resolve_path(args.config))
    split_manifest = resolve_path(args.split_manifest)
    output_dir = resolve_path(args.output_dir)
    device = torch.device("cuda")
    torch.manual_seed(42)
    train_dataset = MRISplitDataset(split_manifest, preprocessing.output_dir, split="train")
    real_dataset = MRISplitDataset(
        split_manifest, preprocessing.output_dir, split="train", transform=build_transforms(training=False),
    )
    train_loader = create_dataloader(train_dataset, batch_size=args.batch_size, num_workers=0, shuffle=True)
    real_batch = next(iter(create_dataloader(real_dataset, batch_size=1, num_workers=0, shuffle=False)))
    weights = calculate_class_weights(train_dataset.targets).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(device),
        "batch_size": args.batch_size,
        "train_class_counts": torch.bincount(torch.tensor(train_dataset.targets), minlength=3).tolist(),
        "class_weights": [float(value) for value in weights.cpu()],
        "models": {},
    }

    for name in ("resnet34", "densenet121"):
        model = build_model(name)
        synthetic = torch.randn(1, 1, 128, 128, 128, dtype=torch.float32)
        synthetic_forward = forward_memory_measurement(model, synthetic, device)
        real_forward = forward_memory_measurement(model, real_batch["image"], device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        smoke = run_training_steps(
            model, train_loader, criterion, optimizer, device,
            epochs=args.smoke_epochs, max_batches_per_epoch=args.smoke_batches,
        )
        checkpoint = output_dir / f"{name}_smoke.pt"
        save_smoke_checkpoint(checkpoint, model, optimizer)
        model_result: dict[str, object] = {
            "parameter_count": parameter_count(model),
            "synthetic_forward": synthetic_forward,
            "real_forward": real_forward,
            "smoke_training": smoke,
            "checkpoint": str(checkpoint),
        }
        if args.test_batch2:
            model_result["batch2_forward"] = forward_memory_measurement(
                model, torch.randn(2, 1, 128, 128, 128, dtype=torch.float32), device,
            )
        result["models"][name] = model_result
        del model, optimizer
        torch.cuda.empty_cache()

    if not args.skip_overfit:
        overfit_dataset = balanced_overfit_subset(real_dataset, per_class=args.overfit_per_class)
        overfit_loader = DataLoader(
            overfit_dataset, batch_size=args.overfit_batch_size, shuffle=True, num_workers=0, pin_memory=True,
        )
        model = build_model("resnet34")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        # This balanced debugging subset uses ordinary CE to test memorization
        # rather than applying full-training class priors to six samples.
        overfit = run_training_steps(
            model, overfit_loader, nn.CrossEntropyLoss(), optimizer, device,
            epochs=args.overfit_epochs, max_batches_per_epoch=len(overfit_loader),
            amp=True,
        )
        result["overfit_resnet34"] = {
            "subset_size": len(overfit_dataset), "per_class": args.overfit_per_class,
            "batch_size": args.overfit_batch_size,
            "loss": "unweighted_cross_entropy_for_balanced_debug_subset", **overfit,
        }
        del model, optimizer
        torch.cuda.empty_cache()

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "training_smoke_report.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
