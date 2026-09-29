"""Run the bounded, stress-tested 100-scan 128³ bbox-centred validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from mri.preprocessing.bbox_validation import run_bbox_128_validation  # noqa: E402
from preprocess_mri import load_config, resolve_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local 100-scan 128³ bbox-centred validation.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_preprocessing.yaml")
    parser.add_argument(
        "--pilot-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/.diagnostics/crop_size_pilot",
    )
    parser.add_argument(
        "--diagnostic-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/.diagnostics/bbox_128_validation_100",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    config = load_config(resolve_path(args.config))
    report = run_bbox_128_validation(
        config, pilot_dir=resolve_path(args.pilot_dir), diagnostic_dir=resolve_path(args.diagnostic_dir),
        seed=args.seed, workers=args.workers,
    )
    if report.get("status") == "failed_core":
        print("Core screening failed; see progress report.", file=sys.stderr)
        return 1
    summary = report["summary"]
    print(f"Analyzed: {summary['successful_scans']}; failed: {summary['failed_scans']}")
    print(f"Report: {resolve_path(args.diagnostic_dir) / 'bbox_128_validation_report.json'}")
    return 0 if summary["failed_scans"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
