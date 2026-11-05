#!/usr/bin/env python3
"""Run guarded DenseNet121 MRI training; defaults to a two-epoch sanity check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.training.production import load_production_config, memory_forward_backward_test, run_training  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_densenet121_training.yaml")
    parser.add_argument("--sanity-epochs", type=int, default=2)
    parser.add_argument("--full-run", action="store_true")
    parser.add_argument("--memory-test", action="store_true", help="Run bounded real-MRI batch-size 1 and 2 probes before training.")
    args = parser.parse_args()
    config = load_production_config(args.config)
    if config.model_name != "densenet121":
        raise ValueError("DenseNet121 runner requires the DenseNet121 approved configuration.")
    result: dict[str, object] = {}
    if args.memory_test:
        result["memory_test"] = memory_forward_backward_test(config, batch_sizes=(1, 2))
    epochs = config.max_epochs if args.full_run else args.sanity_epochs
    if not args.full_run and epochs > 2:
        raise ValueError("Refusing more than two epochs without explicit --full-run.")
    result["training"] = run_training(config, epochs=epochs)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
