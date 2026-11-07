#!/usr/bin/env python3
"""Run nested CV using honest R4 OOF probabilities, then lock development models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.late_fusion import (  # noqa: E402
    MMSE_ABLATION_GROUPS,
    MRI_ONLY_GROUPS,
    NON_MMSE_GROUPS,
    aggregate_oof_probabilities,
    fit_locked_model,
    nested_cross_validation,
    select_candidate,
    validate_and_align_oof,
)
from mri.fusion.oof_training import project_path, write_json  # noqa: E402
from mri.training.production import file_sha256  # noqa: E402


CONFIG = ROOT / "configs/mri_clinical_late_fusion_nested_cv.yaml"


def load_config() -> dict:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if raw.get("experiment", {}).get("name") != "mri_clinical_late_fusion_nested_cv":
        raise ValueError("Unexpected nested late-fusion configuration.")
    protocol = raw.get("protocol", {})
    required = {
        "development_records": 561,
        "outer_folds": 5,
        "inner_folds": 4,
        "selection_metric": "inner_mean_macro_f1",
        "outer_metric_role": "cross_fitted_development_estimate_of_selection_procedure",
        "final_model_selection": "five_fold_full_development_cv_then_fit_all",
        "original_validation_prohibited": True,
        "original_test_prohibited": True,
        "external_test_required_for_final_claim": True,
        "official_scope": "non_mmse",
        "mmse_role": "outcome_proximal_ablation_only",
    }
    if protocol != required:
        raise ValueError("Nested late-fusion protocol differs from the predeclared contract.")
    checkpoint = project_path(ROOT, raw["backbone"]["new_external_cohort_checkpoint"])
    if file_sha256(checkpoint) != raw["backbone"]["checkpoint_sha256"]:
        raise ValueError("Locked R4 checkpoint hash differs from the declared external-cohort backbone.")
    if raw["backbone"].get("checkpoint_epoch") != 12:
        raise ValueError("The external-cohort MRI backbone must remain the selected R4 epoch 12.")
    return raw


def run_scope(frame, *, scope, feature_groups, candidates, seed):
    nested = nested_cross_validation(
        frame, feature_groups=feature_groups, candidates=candidates, seed=seed,
    )
    all_indices = np.arange(len(frame), dtype=np.int64)
    full_selection = select_candidate(
        frame,
        all_indices,
        feature_groups=feature_groups,
        candidates=candidates,
        folds=5,
        seed=seed,
    )
    model, transform = fit_locked_model(
        frame, selected=full_selection["selected"], seed=seed,
    )
    probabilities = nested.pop("outer_probabilities")
    predictions = pd.DataFrame({
        "oasis_id": frame["oasis_id"],
        "relative_path": frame["relative_path"],
        "target_class": frame["target_class"],
        "oof_fold": frame["oof_fold"],
        "probability_0": probabilities[:, 0],
        "probability_1": probabilities[:, 1],
        "probability_2": probabilities[:, 2],
    })
    artifact = {
        "scope": scope,
        "model": model,
        "feature_transform": transform.to_dict(),
        "selected_by_full_development_cv": full_selection["selected"],
        "training_records": len(frame),
        "external_evaluations": 0,
    }
    return nested, full_selection, predictions, artifact


def main() -> None:
    raw = load_config()
    output_dir = project_path(ROOT, raw["experiment"]["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Nested fusion output exists; refusing to overwrite or retune it.")
    oof = aggregate_oof_probabilities(project_path(ROOT, raw["data"]["oof_run_dir"]))
    frame, alignment = validate_and_align_oof(
        clinical_manifest=project_path(ROOT, raw["data"]["development_manifest"]),
        original_split_manifest=project_path(ROOT, raw["data"]["original_split_manifest"]),
        oof_probabilities=oof,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    seed = int(raw["experiment"]["random_seed"])
    candidates = list(raw["candidates"])

    mri_only = run_scope(
        frame,
        scope="mri_only_cross_fitted_control",
        feature_groups=MRI_ONLY_GROUPS,
        candidates=candidates,
        seed=seed,
    )
    non_mmse = run_scope(
        frame,
        scope="official_non_mmse_mri_clinical",
        feature_groups=NON_MMSE_GROUPS,
        candidates=candidates,
        seed=seed,
    )
    mmse = run_scope(
        frame,
        scope="outcome_proximal_mmse_ablation",
        feature_groups=MMSE_ABLATION_GROUPS,
        candidates=candidates,
        seed=seed,
    )
    for name, values in (
        ("mri_only_control", mri_only),
        ("non_mmse", non_mmse),
        ("mmse_ablation", mmse),
    ):
        nested, full_selection, predictions, artifact = values
        write_json(output_dir / f"{name}_nested_cv.json", nested)
        write_json(output_dir / f"{name}_full_selection.json", full_selection)
        predictions.to_csv(output_dir / f"{name}_outer_predictions.csv", index=False)
        joblib.dump(artifact, output_dir / f"locked_{name}_model.joblib")

    lock = {
        "status": "locked_pending_external_cohort",
        "development_alignment": alignment,
        "official_task_label": "MRI plus clinical late fusion without MMSE",
        "mmse_task_label": "MRI plus clinical late fusion with outcome-proximal MMSE ablation",
        "mri_only_control_nested_metrics": mri_only[0]["pooled_outer_metrics"],
        "official_nested_metrics": non_mmse[0]["pooled_outer_metrics"],
        "mmse_ablation_nested_metrics": mmse[0]["pooled_outer_metrics"],
        "original_validation_accesses": 0,
        "original_test_accesses": 0,
        "external_test_accesses": 0,
        "external_mri_backbone": raw["backbone"],
        "cross_fitted_dependency_caveat": (
            "Nested outer metrics estimate the late-fusion selection procedure from cross-fitted "
            "MRI probabilities; only the new external cohort can support a final performance claim."
        ),
        "accuracy_target_is_not_a_selection_rule": True,
        "final_performance_claim_allowed": False,
        "next_required_action": "Evaluate once on a new untouched external cohort.",
    }
    write_json(output_dir / "model_lock.json", lock)
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
