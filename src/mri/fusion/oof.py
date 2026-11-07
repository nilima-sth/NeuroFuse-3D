"""Subject-level cross-fitting contracts for clinical MRI late fusion."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


MRI_COLUMNS = ("oasis_id", "relative_path", "target_class", "target_label", "split")


def frame_sha256(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_oof_fold_plan(
    development: pd.DataFrame,
    *,
    folds: int = 5,
    seed: int = 42,
    inner_validation_fraction: float = 0.2,
) -> tuple[list[dict[str, pd.DataFrame]], dict[str, Any]]:
    """Create outer-held folds and inner train/validation checkpoint splits."""
    missing = set(MRI_COLUMNS).difference(development.columns)
    if missing:
        raise ValueError(f"Development manifest is missing MRI columns: {', '.join(sorted(missing))}")
    if set(development["split"]) != {"train"}:
        raise ValueError("OOF development must contain original training rows only.")
    if len(development) != 561:
        raise ValueError("OOF development requires exactly the 561 original training records.")
    if development["relative_path"].duplicated().any() or development["oasis_id"].duplicated().any():
        raise ValueError("OOF development requires one unique scan per unique subject.")
    targets = pd.to_numeric(development["target_class"], errors="raise").astype(int)
    if not targets.isin({0, 1, 2}).all():
        raise ValueError("OOF targets must be 0, 1, or 2.")
    if folds != 5 or seed != 42 or inner_validation_fraction != 0.2:
        raise ValueError("The approved OOF protocol is fixed at five folds, seed 42, and 20% inner validation.")

    ordered = development.sort_values("relative_path", kind="stable").reset_index(drop=True)
    targets = ordered["target_class"].astype(int).to_numpy()
    outer = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    plans: list[dict[str, pd.DataFrame]] = []
    held_subjects: list[str] = []
    audit_folds: list[dict[str, Any]] = []
    for fold, (outer_train_indices, held_indices) in enumerate(outer.split(ordered, targets)):
        outer_train = ordered.iloc[outer_train_indices].reset_index(drop=True)
        held = ordered.iloc[held_indices].reset_index(drop=True)
        inner_splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=inner_validation_fraction, random_state=seed + fold,
        )
        inner_train_indices, inner_validation_indices = next(
            inner_splitter.split(outer_train, outer_train["target_class"].astype(int))
        )
        inner_train = outer_train.iloc[inner_train_indices].copy()
        inner_validation = outer_train.iloc[inner_validation_indices].copy()
        inner_train["split"] = "train"
        inner_validation["split"] = "validation"
        training_manifest = pd.concat((inner_train, inner_validation), ignore_index=True)
        training_manifest = training_manifest.loc[:, MRI_COLUMNS].sort_values(
            ["split", "relative_path"], kind="stable",
        ).reset_index(drop=True)
        held_manifest = held.loc[:, MRI_COLUMNS].copy()
        held_manifest["split"] = "validation"
        held_manifest = held_manifest.sort_values("relative_path", kind="stable").reset_index(drop=True)

        train_subjects = set(inner_train["oasis_id"].astype(str))
        validation_subjects = set(inner_validation["oasis_id"].astype(str))
        outer_held_subjects = set(held["oasis_id"].astype(str))
        if train_subjects & validation_subjects or train_subjects & outer_held_subjects or validation_subjects & outer_held_subjects:
            raise RuntimeError("OOF fold subject partitions overlap.")
        held_subjects.extend(sorted(outer_held_subjects))
        plans.append({"training": training_manifest, "held": held_manifest})
        audit_folds.append({
            "fold": fold,
            "inner_train_records": int(len(inner_train)),
            "inner_validation_records": int(len(inner_validation)),
            "outer_held_records": int(len(held)),
            "inner_train_class_counts": inner_train["target_class"].value_counts()
            .reindex([0, 1, 2], fill_value=0).astype(int).tolist(),
            "inner_validation_class_counts": inner_validation["target_class"].value_counts()
            .reindex([0, 1, 2], fill_value=0).astype(int).tolist(),
            "outer_held_class_counts": held["target_class"].value_counts()
            .reindex([0, 1, 2], fill_value=0).astype(int).tolist(),
            "training_manifest_sha256": frame_sha256(training_manifest),
            "held_manifest_sha256": frame_sha256(held_manifest),
            "subject_overlap": False,
        })

    expected_subjects = sorted(ordered["oasis_id"].astype(str))
    if sorted(held_subjects) != expected_subjects or len(held_subjects) != len(set(held_subjects)):
        raise RuntimeError("Every development subject must appear in exactly one outer-held fold.")
    audit = {
        "protocol": "five_fold_subject_level_cross_fitting",
        "source_rows": int(len(ordered)),
        "source_split": "original_train_only",
        "excluded_original_validation_rows": 120,
        "excluded_original_test_rows": 120,
        "folds": folds,
        "seed": seed,
        "inner_validation_fraction": inner_validation_fraction,
        "all_subjects_held_exactly_once": True,
        "source_manifest_sha256": frame_sha256(ordered.loc[:, MRI_COLUMNS]),
        "fold_details": audit_folds,
    }
    return plans, audit


def write_oof_fold_plan(plans: list[dict[str, pd.DataFrame]], audit: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for fold, plan in enumerate(plans):
        plan["training"].to_csv(output_dir / f"fold_{fold}_training.csv", index=False)
        plan["held"].to_csv(output_dir / f"fold_{fold}_held.csv", index=False)
