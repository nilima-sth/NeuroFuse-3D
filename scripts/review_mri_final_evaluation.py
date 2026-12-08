#!/usr/bin/env python3
"""Review saved MRI evaluations and inventory local cohort candidates.

This reads aggregate evaluation reports, manifests, checkpoint bytes for hashes,
and NIfTI filenames. It does not load images, deserialize models, run inference,
or change any training or evaluation artifact. Output contains aggregates only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import NormalDist
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ("Non-Demented", "Early Impairment", "Dementia")
RUNS = (
    ("resnet34_r4_corrected_weighted_ce", "frozen_model_selection.json"),
    ("densenet121_corrected_weighted_ce", "frozen_validation_selection.json"),
)
SUBJECT_PATTERN = re.compile(r"(OAS\d+)_MR_d\d+")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_hash(path: Path, expected: str) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"Frozen artifact hash mismatch: {path.name}")
    return {"sha256": actual, "matches_frozen_record": True}


def wilson_interval(successes: int, total: int) -> list[float] | None:
    """Two-sided 95% Wilson interval for a binomial proportion."""
    if total < 0 or not 0 <= successes <= total:
        raise ValueError("Invalid binomial counts.")
    if total == 0:
        return None
    z = NormalDist().inv_cdf(0.975)
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total**2)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def summarize_matrix(matrix: list[list[int]]) -> dict[str, Any]:
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("Expected a 3-by-3 confusion matrix.")
    if any(type(value) is not int or value < 0 for row in matrix for value in row):
        raise ValueError("Confusion counts must be nonnegative integers.")
    support = [sum(row) for row in matrix]
    predicted = [sum(row[column] for row in matrix) for column in range(3)]
    total = sum(support)
    if total == 0:
        raise ValueError("Cannot summarize an empty evaluation.")
    correct = sum(matrix[index][index] for index in range(3))
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        true_positive = matrix[index][index]
        precision = true_positive / predicted[index] if predicted[index] else 0.0
        recall = true_positive / support[index] if support[index] else 0.0
        f1 = 2 * true_positive / (support[index] + predicted[index]) if support[index] + predicted[index] else 0.0
        per_class[name] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": support[index], "correct": true_positive,
            "recall_wilson_95_interval": wilson_interval(true_positive, support[index]),
        }
    return {
        "samples": total,
        "correct": correct,
        "accuracy": correct / total,
        "accuracy_wilson_95_interval": wilson_interval(correct, total),
        **{f"macro_{key}": sum(row[key] for row in per_class.values()) / 3 for key in ("precision", "recall", "f1")},
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def review_saved_metrics(report: dict[str, Any], expected_support: list[int]) -> dict[str, Any]:
    if report.get("evaluation_status") != "complete" or report.get("evaluation_runs") != 1:
        raise ValueError("Expected a completed one-time evaluation record.")
    summary = summarize_matrix(report["test_confusion_matrix"])
    if [summary["per_class"][name]["support"] for name in CLASS_NAMES] != expected_support:
        raise ValueError("Confusion-matrix support differs from the test manifest.")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        if not math.isclose(summary[key], report[f"test_{key}"], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Saved {key} disagrees with the confusion matrix.")
    for name, row in summary["per_class"].items():
        for key in ("precision", "recall", "f1", "support"):
            if not math.isclose(row[key], report["test_per_class"][name][key], rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"Saved per-class {key} disagrees with the confusion matrix.")
    for key in ("test_samples_expected", "test_samples_evaluated"):
        if report[key] != summary["samples"]:
            raise ValueError("Saved sample count differs from the confusion matrix.")
    summary.update({
        "saved_metrics_consistent": True,
        "macro_roc_auc": report["test_macro_roc_auc"],
        "auc_source": "Existing report; cannot be reconstructed from a confusion matrix.",
        "evaluation_date_utc": report["evaluated_at_utc"],
    })
    return summary


def inventory_directory(path: Path, used_subjects: set[str], original_subjects: set[str]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    new_subjects = set()
    for file in path.rglob("*") if path.is_dir() else ():
        if not file.is_file() or not file.name.endswith((".nii", ".nii.gz")):
            continue
        match = SUBJECT_PATTERN.search(file.name)
        if match is None:
            counts["unidentified_provenance"] += 1
        elif match[1] in used_subjects:
            counts["original_split_subject"] += 1
        elif match[1] in original_subjects:
            counts["excluded_original_subject"] += 1
        else:
            counts["new_subject_candidate"] += 1
            new_subjects.add(match[1])
    return {
        "directory_exists": path.is_dir(),
        "nifti_files": sum(counts.values()),
        "provenance_counts": dict(counts),
        "new_subject_candidate_count": len(new_subjects),
        "eligibility_established": False,
    }


def build_review(root: Path) -> dict[str, Any]:
    manifest = read_rows(root / "data/manifests/mri_manifest.csv")
    split_path = root / "data/manifests/mri_training_split.csv"
    split = read_rows(split_path)
    subjects = {row["oasis_id"] for row in split}
    if len(subjects) != len(split):
        raise ValueError("Expected the original one-scan-per-subject split.")
    split_counts = Counter(row["split"] for row in split)
    if split_counts != {"train": 561, "validation": 120, "test": 120}:
        raise ValueError("Original split counts changed.")
    support = [sum(row["split"] == "test" and row["target_class"] == str(index) for row in split) for index in range(3)]
    run_root = root / "data/processed/.training_runs"
    models = {}
    for name, selection_name in RUNS:
        run = run_root / name
        selection = read_json(run / selection_name)
        report = read_json(run / "final_test_evaluation.json")
        frozen = selection.get("frozen_before_test_access", selection.get("frozen_before_any_densenet_test_access"))
        if frozen is not True or selection.get("test_metrics_used_for_selection", False):
            raise ValueError("Selection record does not establish validation-only selection.")
        if report.get("test_metrics_used_for_selection", False):
            raise ValueError("Report records test-based selection.")
        if selection["selected_epoch"] != report["selected_checkpoint_epoch"]:
            raise ValueError("Selection epoch differs from test evaluation.")
        checkpoint_hash = verify_hash(run / "best_checkpoint.pt", selection["checkpoint_sha256"])
        if checkpoint_hash["sha256"] != report["selected_checkpoint_sha256"]:
            raise ValueError("Evaluation references a different checkpoint.")
        split_hash = selection.get("split_manifest_sha256", selection.get("split_sha256"))
        verify_hash(split_path, split_hash)
        if split_hash != report["split_manifest_sha256"]:
            raise ValueError("Evaluation references a different split.")
        config_verified = None
        if "config_path" in selection:
            verify_hash(root / selection["config_path"], selection["config_sha256"])
            if selection["config_sha256"] != report["config_sha256"]:
                raise ValueError("Evaluation references a different configuration.")
            config_verified = True
        summary = review_saved_metrics(report, support)
        summary.update({
            "selected_epoch": selection["selected_epoch"],
            "checkpoint_integrity": checkpoint_hash,
            "split_hash_verified": True,
            "config_hash_verified": config_verified,
            "selection_metric": selection["selection_metric"],
        })
        models[name] = summary

    fusion_dir = run_root / "mri_clinical_late_fusion_nested_cv"
    lock = read_json(fusion_dir / "model_lock.json")
    backbone = lock["external_mri_backbone"]
    verify_hash(root / backbone["new_external_cohort_checkpoint"], backbone["checkpoint_sha256"])
    fusion_artifacts = {}
    for scope in ("non_mmse", "mmse_ablation", "mri_only_control"):
        if not (fusion_dir / f"locked_{scope}_model.joblib").is_file():
            raise FileNotFoundError(f"Missing locked fusion model: {scope}")
        selected = read_json(fusion_dir / f"{scope}_full_selection.json")["selected"]
        fusion_artifacts[scope] = {
            "model_file_present": True,
            "feature_group": selected["feature_group"],
            "parameters": selected["parameters"],
        }

    original_subjects = {row["oasis_id"] for row in manifest}
    outside_split = [row for row in manifest if row["oasis_id"] not in subjects]
    inventories = {
        relative: inventory_directory(root / relative, subjects, original_subjects)
        for relative in ("mri_data_original", "data/processed", "data/raw", "data/reference", "django_app/media")
    }
    majority_index = max(range(3), key=lambda index: support[index])
    majority_matrix = [[0, 0, 0] for _ in range(3)]
    for index, count in enumerate(support):
        majority_matrix[index][majority_index] = count
    return {
        "review_type": "Aggregate saved-result review and local filename inventory; no new inference.",
        "original_split_counts": dict(split_counts),
        "subject_overlap": False,
        "models": models,
        "test_majority_class_reference": summarize_matrix(majority_matrix),
        "fusion": {
            "status": lock["status"],
            "official_scope": lock["official_task_label"],
            "development_metrics": lock["official_nested_metrics"],
            "mmse_ablation_development_metrics": lock["mmse_ablation_nested_metrics"],
            "external_test_accesses": lock["external_test_accesses"],
            "artifacts": fusion_artifacts,
            "limitations": [
                "Development estimates reuse base-CNN OOF probabilities across meta-model folds.",
                "Model file presence and metadata are checked; fusion models are not deserialized or evaluated.",
            ],
        },
        "local_cohort_inventory": {
            "directories": inventories,
            "original_manifest_scans": len(manifest),
            "original_scans_outside_split": len(outside_split),
            "outside_split_match_status": dict(Counter(row["match_status"] for row in outside_split)),
            "ready_for_final_fusion_evaluation": False,
            "reason": "No eligible untouched evaluation cohort has been established in these directories.",
            "scope_limit": "Filename inventory only; unidentified files require provenance and a cohort manifest. Other drives were not searched.",
            "required_next_input": "An untouched cohort with verified participant separation, compatible MRI preprocessing, clinical features, and CDR ground truth.",
        },
        "interpretation_limits": [
            "Wilson intervals describe binomial sampling uncertainty under independent-subject assumptions, not external validity.",
            "Aggregated confusion matrices cannot establish a paired significance test or reconstruct ROC curves.",
            "These results must not select or tune subsequent models.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(build_review(args.root.resolve()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
