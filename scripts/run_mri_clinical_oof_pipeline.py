#!/usr/bin/env python3
"""Run incomplete R4 OOF folds sequentially, then run nested late fusion."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "data/processed/.training_runs/mri_clinical_oof_r4"
FOLD_RUNNER = ROOT / "scripts/train_mri_clinical_oof_fold.py"
FUSION_RUNNER = ROOT / "scripts/run_mri_clinical_nested_late_fusion.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument(
        "--folds",
        type=int,
        nargs="*",
        default=list(range(5)),
        choices=range(5),
        help="Optional ordered subset of folds; defaults to all five.",
    )
    parser.add_argument(
        "--skip-fusion",
        action="store_true",
        help="Train requested folds without launching nested late fusion.",
    )
    return parser.parse_args()


def command_for_fold(fold: int, *, epochs: int) -> list[str] | None:
    output_dir = RUN_ROOT / f"fold_{fold}"
    if (output_dir / "fold_report.json").is_file() and (output_dir / "outer_held_probabilities.csv").is_file():
        return None
    command = [sys.executable, str(FOLD_RUNNER), "--fold", str(fold), "--epochs", str(epochs)]
    if (output_dir / "last_checkpoint.pt").is_file():
        command.append("--resume")
    return command


def main() -> None:
    args = parse_args()
    for fold in args.folds:
        command = command_for_fold(fold, epochs=args.epochs)
        if command is None:
            print(f"fold {fold}: complete; skipping", flush=True)
            continue
        print(f"fold {fold}: starting {'resume' if '--resume' in command else 'new training'}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    if args.skip_fusion:
        return
    missing = [
        fold for fold in range(5)
        if not (RUN_ROOT / f"fold_{fold}/outer_held_probabilities.csv").is_file()
    ]
    if missing:
        raise RuntimeError(f"Cannot run nested fusion; incomplete OOF folds: {missing}")
    subprocess.run([sys.executable, str(FUSION_RUNNER)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
