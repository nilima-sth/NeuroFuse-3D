#!/usr/bin/env python3
"""Create a local fusion manifest and a de-identified alignment audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.clinical import build_fusion_manifest  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "data/processed/fusion",
    )
    parser.add_argument("--maximum-delta-days", type=int, default=180)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.maximum_delta_days < 0:
        raise ValueError("--maximum-delta-days must be non-negative.")
    source = ROOT / "data/source_metadata"
    manifest, report = build_fusion_manifest(
        split_path=ROOT / "data/manifests/mri_training_split.csv",
        mri_manifest_path=ROOT / "data/manifests/mri_manifest.csv",
        demographics_path=source / "OASIS3_demographics.csv",
        cdr_path=source / "OASIS3_UDSb4_cdr.csv",
        cognitive_path=source / "OASIS3_UDSc1_cognitive_assessments.csv",
        diagnoses_path=source / "OASIS3_UDSd1_diagnoses.csv",
        maximum_delta_days=args.maximum_delta_days,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "mri_clinical_fusion_manifest.csv"
    development_path = args.output_dir / "mri_clinical_fusion_development.csv"
    report_path = args.output_dir / "clinical_alignment_audit.json"
    manifest.to_csv(manifest_path, index=False)
    development = manifest.loc[manifest["split"].isin({"train", "validation"})].copy()
    if set(development["split"].unique()) != {"train", "validation"}:
        raise RuntimeError("Development manifest must contain train and validation only.")
    development.to_csv(development_path, index=False)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(manifest_path),
        "development_manifest": str(development_path),
        "audit": str(report_path),
        "rows": report["rows"],
        "development_rows": len(development),
        "records_by_split": report["records_by_split"],
        "subject_overlap": report["subject_overlap"],
        "forbidden_columns_in_output": report["forbidden_columns_in_output"],
    }, indent=2))


if __name__ == "__main__":
    main()
