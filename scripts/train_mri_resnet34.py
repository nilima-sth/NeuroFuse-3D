#!/usr/bin/env python3
"""Run guarded ResNet34 MRI training; defaults to the two-epoch sanity check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.training.production import load_production_config, run_training  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_resnet34_training.yaml")
    parser.add_argument("--sanity-epochs", type=int, default=2, help="Guarded default; never exceeds two without --full-run.")
    parser.add_argument("--full-run", action="store_true", help="Explicitly authorize configured max_epochs training.")
    parser.add_argument("--resume", type=Path, help="Resume from a compatible last checkpoint.")
    args = parser.parse_args()
    config = load_production_config(args.config)
    epochs = config.max_epochs if args.full_run else args.sanity_epochs
    if not args.full_run and epochs > 2:
        raise ValueError("Refusing more than two epochs without explicit --full-run.")
    result = run_training(config, epochs=epochs, resume_path=args.resume)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
