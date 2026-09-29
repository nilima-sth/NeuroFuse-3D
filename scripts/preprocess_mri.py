from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.preprocessing import PreprocessingConfig, process_dataset  # noqa: E402


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: Path) -> PreprocessingConfig:
    """Load a portable YAML configuration using paths relative to the repository."""
    with config_path.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    preprocessing = values.get("preprocessing", {})
    dataset = values.get("dataset", {})
    return PreprocessingConfig(
        raw_mri_dir=resolve_path(dataset.get("raw_mri_dir", values.get("input_dir", "mri_data_original"))),
        manifest_path=resolve_path(dataset.get("manifest_output", "data/manifests/mri_manifest.csv")),
        output_dir=resolve_path(values.get("output_dir", "data/processed")),
        intermediate_dir=resolve_path(values.get("intermediate_dir", "data/processed/.intermediate")),
        target_spacing=tuple(preprocessing.get("target_spacing", [1.5, 1.5, 1.5])),
        output_shape=tuple(preprocessing.get("output_shape", [128, 128, 128])),
        crop_center_method=str(preprocessing.get("crop_center_method", "hdbet_mask_bbox_center")),
        lower_percentile=float(preprocessing.get("lower_percentile", 0.5)),
        upper_percentile=float(preprocessing.get("upper_percentile", 99.5)),
        n4_shrink_factor=int(preprocessing.get("n4_shrink_factor", 4)),
        n4_maximum_iterations=tuple(preprocessing.get("n4_maximum_iterations", [50, 50, 50, 50])),
        hdbet_device=str(preprocessing.get("hdbet_device", "cpu")),
        disable_hdbet_tta=bool(preprocessing.get("disable_hdbet_tta", True)),
        hdbet_batch_size=int(preprocessing.get("hdbet_batch_size", 16)),
        centroid_offset_warn_voxels=float(preprocessing.get("centroid_offset_warn_voxels", 8.0)),
        boundary_margin_voxels=int(preprocessing.get("boundary_margin_voxels", 2)),
        normalized_mean_tolerance=float(preprocessing.get("normalized_mean_tolerance", 0.05)),
        normalized_std_tolerance=float(preprocessing.get("normalized_std_tolerance", 0.05)),
        foreground_fraction_warning_range=tuple(
            preprocessing.get("foreground_fraction_warning_range", [0.01, 0.75])
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 MRI preprocessing.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_preprocessing.yaml")
    parser.add_argument("--input-dir", type=Path, help="Override the configured raw MRI directory.")
    parser.add_argument("--output-dir", type=Path, help="Override the configured processed MRI directory.")
    parser.add_argument("--limit", type=int, help="Process at most this many scans.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing processed outputs.")
    args = parser.parse_args()

    config = load_config(resolve_path(args.config))
    if args.input_dir:
        config = replace(config, raw_mri_dir=resolve_path(args.input_dir))
    if args.output_dir:
        config = replace(config, output_dir=resolve_path(args.output_dir))

    report = process_dataset(config, force=args.force, limit=args.limit)
    print(f"Preprocessing status: {report['status']}")
    print(f"Report: {config.output_dir / 'preprocessing_report.json'}")
    if report["status"] not in {"completed", "completed_with_warnings", "completed_with_qc_exclusions"}:
        reason = report.get("failure_reason") or report.get("preflight_failure")
        if reason:
            print(f"Reason: {reason}", file=sys.stderr)
        return 1
    print(
        "Processed: {successfully_processed}; reused: {reused}; QC excluded: {preprocessing_excluded_qc}; "
        "technical failures: {technical_failures}".format(
            **report["summary"]
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
