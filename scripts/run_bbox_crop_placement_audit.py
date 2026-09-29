"""Compare 128³ crop-centre choices from existing local pilot intermediates."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.preprocessing.crop_diagnostics import run_bbox_placement_audit  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a mask-only 128³ crop-placement audit; does not invoke HD-BET."
    )
    parser.add_argument(
        "--diagnostic-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/.diagnostics/crop_size_pilot",
    )
    args = parser.parse_args()
    diagnostic_dir = args.diagnostic_dir if args.diagnostic_dir.is_absolute() else PROJECT_ROOT / args.diagnostic_dir
    report = run_bbox_placement_audit(diagnostic_dir)
    summary = report["summary"]
    print(f"Analyzed: {summary['successful_scans']}; failed: {summary['failed_scans']}")
    print(f"Report: {diagnostic_dir / 'bbox_placement_comparison_report.json'}")
    return 0 if summary["failed_scans"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
