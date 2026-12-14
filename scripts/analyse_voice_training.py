#!/usr/bin/env python3
"""Analyse only the extracted ADReSS training partition; no fitting/inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.voice.adress_feasibility import analyse_training, write_outputs  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", required=True, type=Path, help="Extracted ADReSS-IS2020-data/train directory")
    parser.add_argument("--output", required=True, type=Path, help="New private directory; use ignored outputs/ or outside repo")
    parser.add_argument("--energy-threshold-dbfs", type=float, default=-40)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new run directory")
    if args.output.resolve().is_relative_to(args.train_root.resolve()):
        parser.error("Output must be outside the source dataset")
    try:
        manifest, report = analyse_training(args.train_root, threshold_dbfs=args.energy_threshold_dbfs)
        write_outputs(args.output, manifest, report)
    except (ValueError, OSError):
        # Keep transcript fragments, participant IDs and exception paths out of stdout.
        parser.exit(2, "Analysis could not complete. Check training layout, output location and file access.\n")
    print(f"Training participants: {report['participants']}; measured: {report['measured']}; failed: {report['failed']}")
    print(f"Integrity passed: {report['integrity_passed']}; test data read: False; model fitted: False")
    print(f"Private reports: {args.output.resolve()}")
    return 0 if report["integrity_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
