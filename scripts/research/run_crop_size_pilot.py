"""Run the local Phase 1B 20-scan crop-size diagnostic pilot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from mri.preprocessing.crop_diagnostics import run_crop_size_pilot  # noqa: E402
from preprocess_mri import load_config, resolve_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local 20-scan Phase 1B crop-retention diagnostic.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mri_preprocessing.yaml")
    parser.add_argument(
        "--diagnostic-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/.diagnostics/crop_size_pilot",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse only complete prior diagnostic intermediates.")
    args = parser.parse_args()
    config = load_config(resolve_path(args.config))
    report = run_crop_size_pilot(
        config, diagnostic_dir=resolve_path(args.diagnostic_dir), seed=args.seed,
        reuse_existing=args.reuse_existing,
    )
    summary = report["summary"]
    print(f"Selected: {summary['selected_scans']}; analyzed: {summary['successful_scans']}; failed: {summary['failed_scans']}")
    print(f"Report: {resolve_path(args.diagnostic_dir) / 'crop_size_pilot_report.json'}")
    return 0 if summary["failed_scans"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
