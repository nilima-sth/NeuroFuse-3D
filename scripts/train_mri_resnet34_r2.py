#!/usr/bin/env python3
"""Run guarded ResNet34 R2 sampler ablation; defaults to exactly two epochs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.training.production import load_production_config, run_training, sampler_verification  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_resnet34_r2_sampler.yaml")
    parser.add_argument("--sanity-epochs", type=int, default=2)
    parser.add_argument("--full-run", action="store_true")
    args = parser.parse_args()
    config = load_production_config(args.config)
    if config.model_name != "resnet34" or config.imbalance_strategy != "weighted_random_sampler" or config.loss_weighted:
        raise ValueError("R2 runner requires ResNet34 + WeightedRandomSampler + plain CrossEntropyLoss.")
    verification = sampler_verification(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    verification_path = config.output_dir / "sampler_verification.json"
    verification_path.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    epochs = config.max_epochs if args.full_run else args.sanity_epochs
    if not args.full_run and epochs > 2:
        raise ValueError("Refusing more than two R2 epochs without explicit --full-run.")
    result = {"sampler_verification": verification, "training": run_training(config, epochs=epochs)}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
