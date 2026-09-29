"""Build an auditable MRI-to-CDR manifest using nearest longitudinal visits."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


MRI_FILENAME_PATTERN = re.compile(
    r"^(?P<oasis_id>OAS\d+)_MR_d(?P<scan_days_to_visit>\d+)\.nii(?:\.gz)?$"
)
REQUIRED_CDR_COLUMNS = {"OASISID", "days_to_visit", "CDRTOT"}
MANIFEST_COLUMNS = [
    "filename",
    "relative_path",
    "source_folder",
    "oasis_id",
    "scan_days_to_visit",
    "cdr_session_label",
    "cdr_days_to_visit",
    "signed_delta_days",
    "time_delta_days",
    "cdr_total",
    "target_class",
    "target_label",
    "match_status",
    "match_reason",
    "temporal_tie",
    "eligible_for_training",
]

# Used only to audit agreement with legacy source folder names. It never affects
# temporal matching or the CDR-derived target.
SOURCE_FOLDER_TARGETS = {
    "Non_Demented": 0,
    "Very_Mild_Dementia": 1,
    "Mild_Dementia": 1,
    "Moderate_Dementia": 2,
}


@dataclass(frozen=True)
class DatasetConfig:
    """Portable paths and temporal policy for MRI manifest generation."""

    raw_mri_dir: Path
    cdr_csv: Path
    manifest_output: Path
    report_output: Path
    temporal_window_days: int = 180


def parse_mri_filename(filename: str) -> dict[str, Any]:
    """Extract OASIS subject ID and MRI visit day from a supported NIfTI filename."""
    match = MRI_FILENAME_PATTERN.fullmatch(filename)
    if match is None:
        return {
            "oasis_id": None,
            "scan_days_to_visit": None,
            "parse_reason": "Filename does not match OAS<id>_MR_d<days>.nii[.gz].",
        }
    return {
        "oasis_id": match.group("oasis_id"),
        "scan_days_to_visit": int(match.group("scan_days_to_visit")),
        "parse_reason": None,
    }


def discover_mri_files(raw_mri_dir: Path) -> list[Path]:
    """Recursively discover supported MRI NIfTI files in a deterministic order."""
    return sorted(
        path
        for path in raw_mri_dir.rglob("*")
        if path.is_file() and path.name.endswith((".nii", ".nii.gz"))
    )


def load_cdr_data(cdr_csv: Path) -> tuple[pd.DataFrame, int, set[str]]:
    """Load CDR data, valid records, invalid-row count, and all source subjects."""
    cdr_data = pd.read_csv(cdr_csv)
    missing_columns = REQUIRED_CDR_COLUMNS.difference(cdr_data.columns)
    if missing_columns:
        raise ValueError(f"CDR CSV is missing required columns: {', '.join(sorted(missing_columns))}")

    cdr_data = cdr_data.copy()
    cdr_data["_row_order"] = range(len(cdr_data))
    cdr_data["_oasis_id"] = cdr_data["OASISID"].astype("string").str.strip()
    cdr_data["_days"] = pd.to_numeric(cdr_data["days_to_visit"], errors="coerce")
    cdr_data["_cdr_total"] = pd.to_numeric(cdr_data["CDRTOT"], errors="coerce")
    source_subjects = set(cdr_data.loc[cdr_data["_oasis_id"].notna(), "_oasis_id"])
    valid = (
        cdr_data["_oasis_id"].notna()
        & cdr_data["_oasis_id"].ne("")
        & cdr_data["_days"].notna()
        & cdr_data["_cdr_total"].notna()
    )
    invalid_count = int((~valid).sum())
    return cdr_data.loc[valid].copy(), invalid_count, source_subjects


def derive_target(cdr_total: float) -> tuple[int | None, str | None]:
    """Map a valid CDR total to the project's three target classes."""
    if cdr_total == 0:
        return 0, "Non-Demented"
    if cdr_total == 0.5:
        return 1, "Early Impairment"
    if cdr_total >= 1:
        return 2, "Dementia"
    return None, None


def _base_record(mri_path: Path, raw_mri_dir: Path) -> dict[str, Any]:
    relative_path = mri_path.relative_to(raw_mri_dir)
    source_folder = "" if relative_path.parent == Path(".") else relative_path.parent.as_posix()
    return {
        "filename": mri_path.name,
        "relative_path": relative_path.as_posix(),
        "source_folder": source_folder,
        "oasis_id": None,
        "scan_days_to_visit": None,
        "cdr_session_label": None,
        "cdr_days_to_visit": None,
        "signed_delta_days": None,
        "time_delta_days": None,
        "cdr_total": None,
        "target_class": None,
        "target_label": None,
        "match_status": None,
        "match_reason": None,
        "temporal_tie": False,
        "eligible_for_training": False,
    }


def _deterministic_nearest(candidates: pd.DataFrame) -> pd.Series:
    """Select a reproducible representative after an equal-CDR temporal tie."""
    return candidates.sort_values(
        ["_days", "_session_sort", "_row_order"], kind="stable"
    ).iloc[0]


def match_mri_to_cdr(
    mri_path: Path,
    *,
    raw_mri_dir: Path,
    cdr_data: pd.DataFrame,
    source_cdr_subjects: set[str],
    temporal_window_days: int,
) -> dict[str, Any]:
    """Create one manifest record without using the source folder as a target fallback."""
    record = _base_record(mri_path, raw_mri_dir)
    identity = parse_mri_filename(mri_path.name)
    record.update({key: identity[key] for key in ("oasis_id", "scan_days_to_visit")})
    if identity["parse_reason"]:
        record.update(match_status="parse_failed", match_reason=identity["parse_reason"])
        return record

    subject_rows = cdr_data.loc[cdr_data["_oasis_id"] == record["oasis_id"]].copy()
    if subject_rows.empty:
        if record["oasis_id"] in source_cdr_subjects:
            record.update(
                match_status="no_valid_cdr",
                match_reason="CDR rows exist for this subject but have invalid day or CDRTOT values.",
            )
            return record
        record.update(
            match_status="no_subject_cdr",
            match_reason="No valid CDR record exists for this OASIS subject.",
        )
        return record

    subject_rows["_signed_delta"] = subject_rows["_days"] - record["scan_days_to_visit"]
    subject_rows["_absolute_delta"] = subject_rows["_signed_delta"].abs()
    nearest_delta = subject_rows["_absolute_delta"].min()
    nearest_rows = subject_rows.loc[subject_rows["_absolute_delta"] == nearest_delta].copy()
    cdr_totals = nearest_rows["_cdr_total"].unique()
    temporal_tie = len(nearest_rows) > 1
    record["temporal_tie"] = temporal_tie
    if temporal_tie and len(cdr_totals) > 1:
        record.update(
            match_status="ambiguous_tie",
            match_reason="Equally near CDR visits have different CDRTOT values.",
        )
        return record

    if "OASIS_session_label" in nearest_rows.columns:
        nearest_rows["_session_sort"] = nearest_rows["OASIS_session_label"].astype("string").fillna("")
    else:
        nearest_rows["_session_sort"] = ""
    selected = _deterministic_nearest(nearest_rows)
    session_label = selected.get("OASIS_session_label") if "OASIS_session_label" in selected.index else None
    record.update(
        cdr_session_label=None if pd.isna(session_label) else str(session_label),
        cdr_days_to_visit=float(selected["_days"]),
        signed_delta_days=float(selected["_signed_delta"]),
        time_delta_days=float(selected["_absolute_delta"]),
        cdr_total=float(selected["_cdr_total"]),
    )
    if nearest_delta > temporal_window_days:
        record.update(
            match_status="outside_window",
            match_reason=(
                f"Nearest valid CDR visit is {nearest_delta:g} days away; "
                f"window is ±{temporal_window_days} days."
            ),
        )
        return record

    target_class, target_label = derive_target(record["cdr_total"])
    if target_class is None:
        record.update(
            match_status="unsupported_cdr_total",
            match_reason="CDRTOT is valid but does not map to the configured three-class target.",
        )
        return record
    record.update(
        target_class=target_class,
        target_label=target_label,
        match_status="matched",
        match_reason=None,
        eligible_for_training=True,
    )
    return record


def _temporal_summary(manifest: pd.DataFrame) -> dict[str, float | None]:
    matched = manifest.loc[manifest["match_status"] == "matched", "time_delta_days"].dropna()
    if matched.empty:
        return {"min": None, "median": None, "mean": None, "max": None}
    return {
        "min": float(matched.min()),
        "median": float(matched.median()),
        "mean": float(matched.mean()),
        "max": float(matched.max()),
    }


def _portable_path(path: Path) -> str:
    """Use a repository-relative report path whenever the current directory permits it."""
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return str(path)


def _source_folder_audit(manifest: pd.DataFrame) -> dict[str, Any]:
    eligible = manifest.loc[manifest["eligible_for_training"].eq(True)].copy()
    eligible["source_folder_target"] = eligible["source_folder"].map(SOURCE_FOLDER_TARGETS)
    comparable = eligible.loc[eligible["source_folder_target"].notna()].copy()
    comparisons = comparable.assign(
        derived_target=eligible["target_class"].astype("Int64")
    ).groupby(["source_folder", "derived_target"], dropna=False).size()
    comparison_counts = {
        f"{source_folder}|{int(target_class)}": int(count)
        for (source_folder, target_class), count in comparisons.items()
    }
    agreements = int((comparable["source_folder_target"] == comparable["target_class"]).sum())
    return {
        "eligible_records_with_known_source_folder": int(len(comparable)),
        "agreements": agreements,
        "disagreements": int(len(comparable) - agreements),
        "comparison_counts": comparison_counts,
    }


def build_manifest(config: DatasetConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build and write the CSV manifest plus an aggregate-only JSON report."""
    if config.temporal_window_days < 0:
        raise ValueError("temporal_window_days must be non-negative.")
    if not config.raw_mri_dir.exists():
        raise FileNotFoundError(f"Raw MRI directory does not exist: {config.raw_mri_dir}")
    if not config.cdr_csv.exists():
        raise FileNotFoundError(f"CDR CSV does not exist: {config.cdr_csv}")

    cdr_data, invalid_cdr_records, source_cdr_subjects = load_cdr_data(config.cdr_csv)
    records = [
        match_mri_to_cdr(
            path,
            raw_mri_dir=config.raw_mri_dir,
            cdr_data=cdr_data,
            source_cdr_subjects=source_cdr_subjects,
            temporal_window_days=config.temporal_window_days,
        )
        for path in discover_mri_files(config.raw_mri_dir)
    ]
    manifest = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    config.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(config.manifest_output, index=False)

    status_counts = manifest["match_status"].value_counts(dropna=False).to_dict()
    target_counts = manifest.loc[
        manifest["eligible_for_training"].eq(True), "target_class"
    ].value_counts().to_dict()
    parse_reasons = manifest.loc[manifest["match_status"] == "parse_failed", "match_reason"].value_counts().to_dict()
    report = {
        "total_mri_scans_discovered": int(len(manifest)),
        "successfully_parsed_mri_filenames": int((manifest["match_status"] != "parse_failed").sum()),
        "parse_failures": int((manifest["match_status"] == "parse_failed").sum()),
        "matched_within_temporal_window": int((manifest["match_status"] == "matched").sum()),
        "outside_window_cases": int((manifest["match_status"] == "outside_window").sum()),
        "subjects_with_no_cdr_records": int((manifest["match_status"] == "no_subject_cdr").sum()),
        "invalid_cdr_records": invalid_cdr_records,
        "ambiguous_temporal_ties": int((manifest["match_status"] == "ambiguous_tie").sum()),
        "eligible_for_training_count": int(manifest["eligible_for_training"].sum()),
        "unmatched_or_ineligible_count": int((~manifest["eligible_for_training"]).sum()),
        "class_counts": {str(target): int(target_counts.get(target, 0)) for target in (0, 1, 2)},
        "temporal_difference_days_for_matched_cases": _temporal_summary(manifest),
        "temporal_window_days": config.temporal_window_days,
        "source_cdr_file": _portable_path(config.cdr_csv),
        "generated_manifest_path": _portable_path(config.manifest_output),
        "match_status_counts": {str(status): int(count) for status, count in status_counts.items()},
        "parse_failure_reasons": {str(reason): int(count) for reason, count in parse_reasons.items()},
        "source_folder_vs_derived_target_audit": _source_folder_audit(manifest),
    }
    config.report_output.parent.mkdir(parents=True, exist_ok=True)
    config.report_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return manifest, report
