#!/usr/bin/env python3
"""Train one from-scratch R4 OOF fold and emit its held probabilities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.oof_training import (  # noqa: E402
    build_fold_training_config,
    load_oof_protocol,
    predict_outer_held,
    project_path,
    validate_fold_manifests,
    write_json,
)
from mri.training.production import run_training  # noqa: E402


PROTOCOL_CONFIG = ROOT / "configs/mri_clinical_oof_r4.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Generate held probabilities from an already selected fold checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_oof_protocol(PROTOCOL_CONFIG, project_root=ROOT)
    fold_dir = project_path(ROOT, raw["data"]["fold_manifest_dir"])
    training_manifest = fold_dir / f"fold_{args.fold}_training.csv"
    held_manifest = fold_dir / f"fold_{args.fold}_held.csv"
    output_dir = project_path(ROOT, raw["experiment"]["output_dir"]) / f"fold_{args.fold}"
    audit = validate_fold_manifests(
        development_manifest=project_path(ROOT, raw["data"]["development_manifest"]),
        original_split_manifest=project_path(ROOT, raw["data"]["original_split_manifest"]),
        training_manifest=training_manifest,
        held_manifest=held_manifest,
        fold=args.fold,
    )
    config = build_fold_training_config(
        base_config_path=project_path(ROOT, raw["backbone"]["base_training_config"]),
        training_manifest=training_manifest,
        output_dir=output_dir,
        fold=args.fold,
    )
    prediction_path = output_dir / "outer_held_probabilities.csv"
    report_path = output_dir / "fold_report.json"
    best_checkpoint = output_dir / "best_checkpoint.pt"
    last_checkpoint = output_dir / "last_checkpoint.pt"

    if args.predict_only:
        if not best_checkpoint.is_file():
            raise FileNotFoundError("The fold has no selected best checkpoint.")
    else:
        if prediction_path.exists() or report_path.exists():
            raise FileExistsError("This fold already has OOF outputs; refusing to overwrite them.")
        if last_checkpoint.exists() and not args.resume:
            raise FileExistsError("Fold training exists; pass --resume to continue it.")
        resume_path = last_checkpoint if args.resume else None
        training_result = run_training(config, epochs=args.epochs, resume_path=resume_path)
        write_json(output_dir / "training_result.json", training_result)

    records, prediction_report = predict_outer_held(
        checkpoint_path=best_checkpoint,
        training_config=config,
        held_manifest=held_manifest,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(prediction_path, index=False)
    report = {
        "protocol": "from_scratch_r4_subject_level_cross_fitting",
        "fold_audit": audit,
        "prediction": prediction_report,
        "original_validation_accesses": 0,
        "original_test_accesses": 0,
    }
    write_json(report_path, report)
    print(json.dumps({
        "status": "complete",
        "fold": args.fold,
        "records": len(records),
        "probabilities": str(prediction_path),
        "original_validation_accesses": 0,
        "original_test_accesses": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
