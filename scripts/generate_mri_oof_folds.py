#!/usr/bin/env python3
"""Generate local subject-level OOF manifests from original training rows only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.oof import build_oof_fold_plan, write_oof_fold_plan  # noqa: E402


DEVELOPMENT = ROOT / "data/processed/fusion/mri_clinical_fusion_development.csv"
OUTPUT = ROOT / "data/processed/fusion/oof"


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError("OOF fold manifests already exist; refusing to overwrite them.")
    development = pd.read_csv(DEVELOPMENT)
    original_train = development.loc[development["split"].eq("train")].copy()
    plans, audit = build_oof_fold_plan(original_train)
    write_oof_fold_plan(plans, audit, OUTPUT)
    (OUTPUT / "fold_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "created", "output": str(OUTPUT), "source_rows": audit["source_rows"],
        "folds": audit["folds"], "all_subjects_held_exactly_once": audit["all_subjects_held_exactly_once"],
        "excluded_original_validation_rows": audit["excluded_original_validation_rows"],
        "excluded_original_test_rows": audit["excluded_original_test_rows"],
    }, indent=2))


if __name__ == "__main__":
    main()
