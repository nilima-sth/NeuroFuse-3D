#!/usr/bin/env python3
"""Run detailed PASS/WARNING/FAIL QC over processed Phase 1B MRI volumes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from mri.preprocessing import PreprocessingConfig, inspect_volume, load_eligible_manifest_records  # noqa: E402
from preprocess_mri import load_config, resolve_path  # noqa: E402


def inspect_processed_file(path: Path, config: PreprocessingConfig) -> dict[str, Any]:
    """Load one NIfTI and attach its detailed QC status to a local report record."""
    try:
        image = nib.load(str(path))
        volume = np.asarray(image.dataobj, dtype=np.float32)
    except Exception as error:
        return {
            "file": str(path),
            "qc_status": "FAIL",
            "qc_reasons": ["unreadable_nifti"],
            "failure_detail": str(error),
        }
    qc = inspect_volume(
        volume,
        spacing=tuple(float(value) for value in image.header.get_zooms()[:3]),
        config=config,
    )
    if np.dtype(image.get_data_dtype()) != np.dtype(np.float32):
        qc["qc_status"] = "FAIL"
        qc["qc_reasons"] = [*qc["qc_reasons"], "wrong_output_dtype"]
    return {"file": str(path), **qc}


def _is_production_final(path: Path, output_dir: Path) -> bool:
    """Exclude local hidden intermediates, diagnostics, metadata, and legacy outputs."""
    try:
        relative = path.relative_to(output_dir)
    except ValueError:
        return False
    return path.name.endswith((".nii", ".nii.gz")) and not any(part.startswith(".") for part in relative.parts)


def validate_directory(input_dir: Path, config: PreprocessingConfig) -> dict[str, Any]:
    """Inspect all processed images and produce aggregate plus detailed local QC."""
    files = sorted(path for path in input_dir.rglob("*") if _is_production_final(path, input_dir))
    eligible_paths: set[Path] | None = None
    if config.manifest_path.is_file():
        eligible_paths = set(load_eligible_manifest_records(config.manifest_path))
        public_relative_paths = {path.relative_to(input_dir) for path in files}
        missing_expected = sorted(path.as_posix() for path in eligible_paths - public_relative_paths)
        unexpected = sorted(path.as_posix() for path in public_relative_paths - eligible_paths)
    else:
        missing_expected, unexpected = [], []
    volumes = [inspect_processed_file(path, config) for path in files]
    status_counts = {status: sum(row["qc_status"] == status for row in volumes) for status in ("PASS", "WARNING", "FAIL")}
    return {
        "input_dir": str(input_dir),
        "expected_shape": list(config.output_shape),
        "expected_spacing": list(config.target_spacing),
        "summary": {
            "checked": len(volumes), **status_counts,
            "temporal_eligible_expected": None if eligible_paths is None else len(eligible_paths),
            "missing_expected_final_outputs": len(missing_expected),
            "unexpected_noneligible_outputs": len(unexpected),
        },
        "missing_expected_final_outputs": missing_expected,
        "unexpected_noneligible_outputs": unexpected,
        "volumes": volumes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate processed MRI volumes and write a local JSON QC report.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_preprocessing.yaml")
    parser.add_argument("--input-dir", type=Path, help="Processed MRI directory to inspect.")
    parser.add_argument("--report", type=Path, help="Report path; defaults to <input-dir>/validation_report.json.")
    args = parser.parse_args()
    config = load_config(resolve_path(args.config))
    input_dir = resolve_path(args.input_dir) if args.input_dir else config.output_dir
    report_path = resolve_path(args.report) if args.report else input_dir / "validation_report.json"
    report = validate_directory(input_dir, config)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("QC checked {checked}: PASS={PASS} WARNING={WARNING} FAIL={FAIL}".format(**report["summary"]))
    print(f"QC report: {report_path}")
    return 1 if report["summary"]["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
