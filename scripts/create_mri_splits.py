"""Create a deterministic subject-level split for model-ready MRI outputs."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from mri.training import SplitConfig, build_training_split  # noqa: E402
from preprocess_mri import load_config, resolve_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a subject-isolated MRI train/validation/test split.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_preprocessing.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-output", type=Path, default=PROJECT_ROOT / "data/manifests/mri_training_split.csv")
    parser.add_argument("--report-output", type=Path, default=PROJECT_ROOT / "data/manifests/mri_training_split_report.json")
    args = parser.parse_args()

    preprocessing = load_config(resolve_path(args.config))
    split_config = SplitConfig(
        manifest_path=preprocessing.manifest_path,
        processed_dir=preprocessing.output_dir,
        split_output=resolve_path(args.split_output),
        report_output=resolve_path(args.report_output),
        seed=args.seed,
    )
    split_records, report = build_training_split(split_config)
    print(f"Split manifest: {split_config.split_output}")
    print(f"Split report: {split_config.report_output}")
    print(f"Assigned scans: {len(split_records)}; subject leakage checks: {report['validation']['subject_overlap']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
