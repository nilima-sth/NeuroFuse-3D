"""Decides which MRIs belong in train, validation and test"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
REQUIRED_MANIFEST_COLUMNS = {
    "oasis_id", "relative_path", "target_class", "target_label", "eligible_for_training",
}
SPLIT_COLUMNS = ["oasis_id", "relative_path", "target_class", "target_label", "split"]


@dataclass(frozen=True)
class SplitConfig:
    """Local inputs and outputs for a reproducible MRI training split."""

    manifest_path: Path
    processed_dir: Path
    split_output: Path
    report_output: Path
    seed: int = 42
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)

    @property
    def ratio_by_split(self) -> dict[str, float]:
        values = dict(zip(SPLIT_NAMES, self.ratios, strict=True))
        if any(value <= 0 for value in values.values()) or not np.isclose(sum(values.values()), 1.0):
            raise ValueError("Split ratios must be positive and sum to 1.0.")
        return values


def _production_final_paths(processed_dir: Path) -> set[str]:
    """Return only public final NIfTIs, excluding hidden local artifacts."""
    return {
        path.relative_to(processed_dir).as_posix()
        for path in processed_dir.rglob("*.nii.gz")
        if not any(part.startswith(".") for part in path.relative_to(processed_dir).parts)
    }


def _load_qc_exclusions(processed_dir: Path) -> set[str]:
    report_path = processed_dir / "preprocessing_report.json"
    if not report_path.is_file():
        raise FileNotFoundError("Missing preprocessing_report.json needed to identify preprocessing-QC exclusions.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        str(record["relative_path"])
        for record in report.get("exclusions", [])
        if record.get("preprocessing_outcome") == "EXCLUDED_QC"
    }


def load_model_ready_records(manifest_path: Path, processed_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Intersect temporal eligibility, final outputs, and explicit QC exclusions."""
    manifest = pd.read_csv(manifest_path)
    missing = REQUIRED_MANIFEST_COLUMNS.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns required for training splits: {', '.join(sorted(missing))}")
    eligible = manifest.loc[manifest["eligible_for_training"].astype("string").str.lower().isin({"true", "1"})].copy()
    if eligible["relative_path"].duplicated().any():
        raise ValueError("Eligible manifest records contain duplicate relative_path values.")
    if eligible["oasis_id"].isna().any() or eligible["target_class"].isna().any():
        raise ValueError("Eligible manifest records require non-empty OASIS IDs and CDR-derived target classes.")

    final_paths = _production_final_paths(processed_dir)
    exclusions = _load_qc_exclusions(processed_dir)
    eligible_paths = set(eligible["relative_path"].astype(str))
    unexpected_outputs = final_paths - eligible_paths
    outputs_marked_excluded = final_paths & exclusions
    unexplained_missing = eligible_paths - final_paths - exclusions
    if unexpected_outputs:
        raise ValueError("Production outputs include paths that are not temporally eligible.")
    if outputs_marked_excluded:
        raise ValueError("A preprocessing-QC exclusion has a final model-ready output.")
    if unexplained_missing:
        raise ValueError("Temporally eligible scans are missing final outputs without a QC exclusion.")

    records = eligible.loc[eligible["relative_path"].isin(final_paths - exclusions), [
        "oasis_id", "relative_path", "target_class", "target_label",
    ]].copy()
    records["oasis_id"] = records["oasis_id"].astype(str)
    records["relative_path"] = records["relative_path"].astype(str)
    records["target_class"] = records["target_class"].astype(int)
    records = records.sort_values("relative_path", kind="stable").reset_index(drop=True)
    if records.empty:
        raise ValueError("No model-ready records were found.")
    audit = {
        "temporal_eligible": int(len(eligible)),
        "preprocessing_qc_excluded": int(len(exclusions)),
        "model_ready": int(len(records)),
        "unexplained_missing": int(len(unexplained_missing)),
        "unexpected_noneligible_outputs": int(len(unexpected_outputs)),
        "excluded_outputs_present": int(len(outputs_marked_excluded)),
    }
    return records, audit


def _subject_table(records: pd.DataFrame) -> pd.DataFrame:
    classes = sorted(records["target_class"].unique().tolist())
    rows: list[dict[str, Any]] = []
    for subject, group in records.groupby("oasis_id", sort=True):
        row: dict[str, Any] = {"oasis_id": subject, "scan_count": int(len(group))}
        for target_class in classes:
            row[f"class_{target_class}"] = int((group["target_class"] == target_class).sum())
        rows.append(row)
    return pd.DataFrame(rows), classes


def _objective(
    scan_counts: dict[str, int],
    class_counts: dict[str, dict[int, int]],
    target_scans: dict[str, float],
    target_classes: dict[str, dict[int, float]],
) -> float:
    size_loss = sum(((scan_counts[name] - target_scans[name]) / max(target_scans[name], 1.0)) ** 2 for name in SPLIT_NAMES)
    class_loss = sum(
        ((class_counts[name][target] - target_classes[name][target]) / max(target_classes[name][target], 1.0)) ** 2
        for name in SPLIT_NAMES for target in target_classes[name]
    )
    return size_loss + 2.0 * class_loss


def assign_subject_splits(records: pd.DataFrame, *, seed: int, ratios: dict[str, float]) -> pd.DataFrame:
    """Assign complete subjects with deterministic greedy balancing and local moves."""
    subjects, classes = _subject_table(records)
    rng = np.random.default_rng(seed)
    subjects = subjects.assign(_tie_breaker=rng.random(len(subjects))).sort_values(
        ["scan_count", "_tie_breaker"], ascending=[False, True], kind="stable",
    ).reset_index(drop=True)
    target_scans = {name: len(records) * ratios[name] for name in SPLIT_NAMES}
    total_by_class = records["target_class"].value_counts().to_dict()
    target_classes = {
        name: {target: total_by_class[target] * ratios[name] for target in classes}
        for name in SPLIT_NAMES
    }
    scan_counts = {name: 0 for name in SPLIT_NAMES}
    class_counts = {name: {target: 0 for target in classes} for name in SPLIT_NAMES}
    assignment: dict[str, str] = {}

    for _, subject in subjects.iterrows():
        best_split: str | None = None
        best_loss: float | None = None
        for name in SPLIT_NAMES:
            candidate_scans = dict(scan_counts)
            candidate_classes = {split: dict(values) for split, values in class_counts.items()}
            candidate_scans[name] += int(subject["scan_count"])
            for target in classes:
                candidate_classes[name][target] += int(subject[f"class_{target}"])
            loss = _objective(candidate_scans, candidate_classes, target_scans, target_classes)
            if best_loss is None or loss < best_loss - 1e-12:
                best_split, best_loss = name, loss
        assert best_split is not None
        assignment[str(subject["oasis_id"])] = best_split
        scan_counts[best_split] += int(subject["scan_count"])
        for target in classes:
            class_counts[best_split][target] += int(subject[f"class_{target}"])

    # Greedily improve whole-subject assignments without ever splitting a subject.
    improved = True
    while improved:
        improved = False
        baseline = _objective(scan_counts, class_counts, target_scans, target_classes)
        for _, subject in subjects.iterrows():
            subject_id = str(subject["oasis_id"])
            source = assignment[subject_id]
            for destination in SPLIT_NAMES:
                if destination == source:
                    continue
                candidate_scans = dict(scan_counts)
                candidate_classes = {split: dict(values) for split, values in class_counts.items()}
                candidate_scans[source] -= int(subject["scan_count"])
                candidate_scans[destination] += int(subject["scan_count"])
                for target in classes:
                    amount = int(subject[f"class_{target}"])
                    candidate_classes[source][target] -= amount
                    candidate_classes[destination][target] += amount
                loss = _objective(candidate_scans, candidate_classes, target_scans, target_classes)
                if loss < baseline - 1e-12:
                    assignment[subject_id] = destination
                    scan_counts, class_counts = candidate_scans, candidate_classes
                    improved = True
                    break
            if improved:
                break

    split_records = records.copy()
    split_records["split"] = split_records["oasis_id"].map(assignment)
    return split_records[SPLIT_COLUMNS].sort_values(["split", "relative_path"], kind="stable").reset_index(drop=True)


def _subject_behavior(records: pd.DataFrame) -> dict[str, Any]:
    subject_classes = records.groupby("oasis_id")["target_class"].agg(lambda values: tuple(sorted(set(int(v) for v in values))))
    scan_counts = records.groupby("oasis_id").size()
    patterns = {
        " → ".join(map(str, pattern)): int((subject_classes == pattern).sum())
        for pattern in sorted(set(subject_classes), key=lambda value: (len(value), value))
    }
    return {
        "subjects": int(len(scan_counts)),
        "single_scan_subjects": int((scan_counts == 1).sum()),
        "multi_scan_subjects": int((scan_counts > 1).sum()),
        "minimum_scans_per_subject": int(scan_counts.min()),
        "maximum_scans_per_subject": int(scan_counts.max()),
        "mean_scans_per_subject": float(scan_counts.mean()),
        "median_scans_per_subject": float(scan_counts.median()),
        "single_class_subjects": int((subject_classes.map(len) == 1).sum()),
        "multi_class_subjects": int((subject_classes.map(len) > 1).sum()),
        "class_patterns": patterns,
    }


def validate_split(split_records: pd.DataFrame, model_ready_records: pd.DataFrame) -> dict[str, Any]:
    """Enforce subject isolation and exact model-ready scan coverage."""
    required = set(SPLIT_COLUMNS)
    if missing := required.difference(split_records.columns):
        raise ValueError(f"Split manifest is missing columns: {', '.join(sorted(missing))}")
    if not set(split_records["split"]).issubset(SPLIT_NAMES):
        raise ValueError("Split manifest contains an unsupported split name.")
    if split_records["relative_path"].duplicated().any():
        raise ValueError("A scan appears more than once in the split manifest.")
    expected = model_ready_records.set_index("relative_path")
    actual = split_records.set_index("relative_path")
    if set(actual.index) != set(expected.index):
        raise ValueError("Split manifest does not assign exactly the model-ready scans.")
    if not actual["target_class"].astype(int).eq(expected["target_class"].astype(int)).all():
        raise ValueError("Split labels do not match CDR-derived manifest targets.")
    if not actual["target_label"].astype(str).eq(expected["target_label"].astype(str)).all():
        raise ValueError("Split target labels do not match manifest labels.")
    subject_splits = split_records.groupby("oasis_id")["split"].nunique()
    if (subject_splits > 1).any():
        raise ValueError("Subject leakage detected across splits.")
    subject_sets = {name: set(split_records.loc[split_records["split"] == name, "oasis_id"]) for name in SPLIT_NAMES}
    overlaps = {
        "train_validation": len(subject_sets["train"] & subject_sets["validation"]),
        "train_test": len(subject_sets["train"] & subject_sets["test"]),
        "validation_test": len(subject_sets["validation"] & subject_sets["test"]),
    }
    if any(overlaps.values()):
        raise ValueError("Subject overlap detected across splits.")
    return {
        "assigned": int(len(split_records)),
        "duplicates": int(split_records["relative_path"].duplicated().sum()),
        "subject_overlap": overlaps,
        "all_subjects_isolated": True,
    }


def _split_statistics(split_records: pd.DataFrame, ratios: dict[str, float]) -> dict[str, Any]:
    overall = split_records["target_class"].value_counts().to_dict()
    total = len(split_records)
    statistics: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        records = split_records.loc[split_records["split"] == name]
        class_counts = {str(target): int((records["target_class"] == target).sum()) for target in (0, 1, 2)}
        statistics[name] = {
            "subjects": int(records["oasis_id"].nunique()),
            "scans": int(len(records)),
            "scan_percentage": float(100.0 * len(records) / total),
            "target_scan_percentage": float(100.0 * ratios[name]),
            "class_counts": class_counts,
            "class_proportions": {
                target: (class_counts[target] / len(records) if len(records) else 0.0)
                for target in class_counts
            },
            "class_proportion_deviation_from_overall": {
                target: (class_counts[target] / len(records) if len(records) else 0.0) - overall[int(target)] / total
                for target in class_counts
            },
        }
    return statistics


def build_training_split(config: SplitConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build, validate, and write a model-ready subject-level split manifest."""
    records, model_ready_audit = load_model_ready_records(config.manifest_path, config.processed_dir)
    split_records = assign_subject_splits(records, seed=config.seed, ratios=config.ratio_by_split)
    validation = validate_split(split_records, records)
    config.split_output.parent.mkdir(parents=True, exist_ok=True)
    split_records.to_csv(config.split_output, index=False)
    report = {
        "seed": config.seed,
        "ratios": config.ratio_by_split,
        "model_ready_audit": model_ready_audit,
        "subject_behavior": _subject_behavior(records),
        "split_statistics": _split_statistics(split_records, config.ratio_by_split),
        "validation": validation,
        "all_three_classes_in_each_split": {
            name: all((split_records.loc[split_records["split"] == name, "target_class"] == target).any() for target in (0, 1, 2))
            for name in SPLIT_NAMES
        },
    }
    config.report_output.parent.mkdir(parents=True, exist_ok=True)
    config.report_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return split_records, report


def load_training_split(path: Path) -> pd.DataFrame:
    """Load an existing split manifest without changing split assignments."""
    records = pd.read_csv(path)
    missing = set(SPLIT_COLUMNS).difference(records.columns)
    if missing:
        raise ValueError(f"Split manifest is missing columns: {', '.join(sorted(missing))}")
    return records[SPLIT_COLUMNS].copy()
