#!/usr/bin/env python3
"""Build the Phase 1A temporal MRI-to-CDR manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.dataset import DatasetConfig, build_manifest  # noqa: E402


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_dataset_config(config_path: Path) -> DatasetConfig:
    """Load the dataset section of the repository-relative YAML configuration."""
    with config_path.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    dataset = values.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("Configuration must contain a 'dataset' section.")
    required = {"raw_mri_dir", "cdr_csv", "manifest_output", "report_output"}
    missing = required.difference(dataset)
    if missing:
        raise ValueError(f"Dataset configuration is missing: {', '.join(sorted(missing))}")
    return DatasetConfig(
        raw_mri_dir=resolve_path(dataset["raw_mri_dir"]),
        cdr_csv=resolve_path(dataset["cdr_csv"]),
        manifest_output=resolve_path(dataset["manifest_output"]),
        report_output=resolve_path(dataset["report_output"]),
        temporal_window_days=int(dataset.get("temporal_window_days", 180)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MRI manifest with nearest longitudinal CDR matching.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_preprocessing.yaml")
    args = parser.parse_args()
    config = load_dataset_config(resolve_path(args.config))
    _, report = build_manifest(config)
    print(f"Manifest: {config.manifest_output}")
    print(f"Report: {config.report_output}")
    print(
        "Discovered={total_mri_scans_discovered} parsed={successfully_parsed_mri_filenames} "
        "eligible={eligible_for_training_count}".format(**report)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
