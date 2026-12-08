"""Build a leakage-controlled clinical manifest aligned to the MRI split."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BASELINE_FEATURES = (
    "age_at_visit",
    "sex",
    "education_years",
    "apoe",
    "father_dementia_history",
    "mother_dementia_history",
)
COGNITIVE_FEATURES = (
    "mmse",
    "animal_fluency",
    "trail_making_a",
    "trail_making_b",
    "srt_free",
    "srt_total",
    "vegetable_fluency",
    "digit_symbol",
    "associative_memory",
    "mental_control",
    "depression",
)
ALL_CLINICAL_FEATURES = BASELINE_FEATURES + COGNITIVE_FEATURES

# These columns either define the target or directly disclose a diagnosis.
# They must never enter a fusion feature tensor.
FORBIDDEN_FEATURES = {
    "CDRTOT", "CDRSUM", "memory", "orient", "judgment", "commun",
    "homehobb", "perscare", "dx1_code", "dx2_code", "dx3_code",
    "dx4_code", "dx5_code", "dx1", "dx2", "dx3", "dx4", "dx5",
    "NORMCOG", "DEMENTED", "MCIAMEM", "MCIAPLUS", "PROBAD", "POSSAD",
    "alzdis",
}

MANIFEST_ID_COLUMNS = (
    "oasis_id", "relative_path", "target_class", "target_label", "split",
)
TEMPORAL_COLUMNS = (
    "scan_days_to_visit", "cdr_days_to_visit", "cognitive_signed_delta_days",
    "diagnosis_signed_delta_days",
)

DEMOGRAPHIC_RENAME = {
    "APOE": "apoe",
    "GENDER": "sex",
    "EDUC": "education_years",
    "daddem": "father_dementia_history",
    "momdem": "mother_dementia_history",
}
COGNITIVE_RENAME = {
    "ANIMALS": "animal_fluency",
    "tma": "trail_making_a",
    "tmb": "trail_making_b",
    "srtfree": "srt_free",
    "srttotal": "srt_total",
    "VEG": "vegetable_fluency",
    "digsym": "digit_symbol",
    "asscmem": "associative_memory",
    "mentcont": "mental_control",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collapse_duplicate_visits(
    frame: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Collapse same-subject/day rows only when approved values do not conflict."""
    required = {"OASISID", "days_to_visit", *feature_columns}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Clinical source is missing columns: {', '.join(sorted(missing))}")
    selected = frame[["OASISID", "days_to_visit", *feature_columns]].copy()
    selected["days_to_visit"] = pd.to_numeric(selected["days_to_visit"], errors="coerce")
    selected = selected.dropna(subset=["OASISID", "days_to_visit"])
    rows: list[dict[str, Any]] = []
    duplicate_groups = conflicting_groups = 0
    for (subject, day), group in selected.groupby(["OASISID", "days_to_visit"], sort=True):
        if len(group) > 1:
            duplicate_groups += 1
        row: dict[str, Any] = {"OASISID": subject, "days_to_visit": float(day)}
        conflict = False
        for feature in feature_columns:
            values = pd.to_numeric(group[feature], errors="coerce").dropna().unique()
            if len(values) > 1:
                conflict = True
            row[feature] = float(values[0]) if len(values) else np.nan
        if conflict:
            conflicting_groups += 1
        rows.append(row)
    if conflicting_groups:
        raise ValueError(
            f"Clinical source has {conflicting_groups} duplicate subject/day groups "
            "with conflicting approved feature values."
        )
    return pd.DataFrame(rows), {
        "duplicate_subject_day_groups": duplicate_groups,
        "conflicting_approved_feature_groups": conflicting_groups,
    }


def nearest_visit_features(
    reference: pd.DataFrame,
    source: pd.DataFrame,
    *,
    reference_day_column: str,
    feature_columns: tuple[str, ...],
    prefix: str,
    maximum_delta_days: int = 180,
    allow_future_visits: bool = False,
) -> pd.DataFrame:
    """Match the nearest eligible visit without using future information."""
    collapsed, _ = collapse_duplicate_visits(source, feature_columns=feature_columns)
    groups = {
        str(subject): group.sort_values("days_to_visit", kind="stable").reset_index(drop=True)
        for subject, group in collapsed.groupby("OASISID", sort=False)
    }
    matches: list[dict[str, Any]] = []
    for record in reference[["oasis_id", reference_day_column]].itertuples(index=False):
        subject, reference_day = str(record[0]), float(record[1])
        group = groups.get(subject)
        output: dict[str, Any] = {
            f"{prefix}_matched": False,
            f"{prefix}_signed_delta_days": np.nan,
            f"{prefix}_future_candidate_excluded": False,
        }
        output.update({feature: np.nan for feature in feature_columns})
        if group is not None and not group.empty:
            signed = group["days_to_visit"] - reference_day
            absolute = signed.abs()
            within_window = absolute <= maximum_delta_days
            output[f"{prefix}_future_candidate_excluded"] = bool(
                ((signed > 0) & within_window).any() and not allow_future_visits
            )
            eligible = within_window & ((signed <= 0) | allow_future_visits)
            if eligible.any():
                minimum = float(absolute.loc[eligible].min())
                candidates = group.loc[eligible & absolute.eq(minimum)].copy()
                candidates["_signed"] = candidates["days_to_visit"] - reference_day
                candidates["_future"] = candidates["_signed"] > 0
                chosen = candidates.sort_values(
                    ["_future", "days_to_visit"], ascending=[True, False], kind="stable",
                ).iloc[0]
                output[f"{prefix}_matched"] = True
                output[f"{prefix}_signed_delta_days"] = float(chosen["_signed"])
                for feature in feature_columns:
                    output[feature] = chosen[feature]
        matches.append(output)
    return pd.DataFrame(matches)


def _validate_subject_splits(frame: pd.DataFrame) -> dict[str, int]:
    subject_split_counts = frame.groupby("oasis_id")["split"].nunique()
    if (subject_split_counts > 1).any():
        raise ValueError("A subject appears in more than one MRI split.")
    return {
        split: int(frame.loc[frame["split"].eq(split), "oasis_id"].nunique())
        for split in ("train", "validation", "test")
    }


def _missingness(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation", "test"):
        subset = frame.loc[frame["split"].eq(split)]
        report[split] = {
            feature: {
                "missing": int(pd.to_numeric(subset[feature], errors="coerce").isna().sum()),
                "total": int(len(subset)),
                "fraction": float(pd.to_numeric(subset[feature], errors="coerce").isna().mean()),
            }
            for feature in ALL_CLINICAL_FEATURES
        }
    return report


def _temporal_summary(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy(dtype=float)
    absolute = np.abs(values)
    return {
        "matched": int(len(values)),
        "unmatched": int(len(frame) - len(values)),
        "same_day": int(np.count_nonzero(values == 0)),
        "past_visit": int(np.count_nonzero(values < 0)),
        "future_visit": int(np.count_nonzero(values > 0)),
        "median_absolute_delta_days": float(np.median(absolute)) if len(absolute) else None,
        "p95_absolute_delta_days": float(np.percentile(absolute, 95)) if len(absolute) else None,
    }


def build_fusion_manifest(
    *,
    split_path: Path,
    mri_manifest_path: Path,
    demographics_path: Path,
    cdr_path: Path,
    cognitive_path: Path,
    diagnoses_path: Path,
    maximum_delta_days: int = 180,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a local row-level fusion manifest and a de-identified audit."""
    split = pd.read_csv(split_path)
    required_split = set(MANIFEST_ID_COLUMNS)
    if missing := required_split.difference(split.columns):
        raise ValueError(f"MRI split is missing columns: {', '.join(sorted(missing))}")
    if split["relative_path"].duplicated().any():
        raise ValueError("MRI split repeats a relative_path.")

    mri = pd.read_csv(mri_manifest_path)
    required_mri = {
        "oasis_id", "relative_path", "scan_days_to_visit", "cdr_session_label",
        "cdr_days_to_visit",
    }
    if missing := required_mri.difference(mri.columns):
        raise ValueError(f"MRI manifest is missing columns: {', '.join(sorted(missing))}")
    aligned = split.merge(
        mri[list(required_mri)], on=["oasis_id", "relative_path"], how="left", validate="one_to_one",
    )
    if aligned[["scan_days_to_visit", "cdr_session_label", "cdr_days_to_visit"]].isna().any().any():
        raise ValueError("Every split row must retain its auditable MRI/CDR temporal match.")
    subject_counts = _validate_subject_splits(aligned)

    cdr = pd.read_csv(cdr_path, low_memory=False)
    cdr_columns = {"OASISID", "OASIS_session_label", "days_to_visit", "age at visit", "MMSE"}
    if missing := cdr_columns.difference(cdr.columns):
        raise ValueError(f"CDR source is missing columns: {', '.join(sorted(missing))}")
    exact = cdr[list(cdr_columns)].rename(columns={
        "OASISID": "cdr_oasis_id",
        "OASIS_session_label": "cdr_source_session_label",
        "days_to_visit": "cdr_source_days_to_visit",
        "age at visit": "age_at_visit",
        "MMSE": "mmse",
    })
    if exact.duplicated(["cdr_oasis_id", "cdr_source_session_label"]).any():
        raise ValueError("CDR source repeats a subject/session label.")
    aligned = aligned.merge(
        exact,
        left_on=["oasis_id", "cdr_session_label"],
        right_on=["cdr_oasis_id", "cdr_source_session_label"],
        how="left",
        validate="many_to_one",
    )
    if aligned["cdr_source_days_to_visit"].isna().any():
        raise ValueError("A selected CDR session could not be recovered from the source table.")
    if not np.allclose(aligned["cdr_source_days_to_visit"], aligned["cdr_days_to_visit"]):
        raise ValueError("Recovered CDR visit days disagree with the MRI manifest.")

    demographics = pd.read_csv(demographics_path, low_memory=False)
    required_demo = {"OASISID", *DEMOGRAPHIC_RENAME}
    if missing := required_demo.difference(demographics.columns):
        raise ValueError(f"Demographics source is missing columns: {', '.join(sorted(missing))}")
    if demographics["OASISID"].duplicated().any():
        raise ValueError("Demographics source repeats an OASIS subject.")
    demographics = demographics[["OASISID", *DEMOGRAPHIC_RENAME]].rename(
        columns={"OASISID": "demographic_oasis_id", **DEMOGRAPHIC_RENAME},
    )
    aligned = aligned.merge(
        demographics, left_on="oasis_id", right_on="demographic_oasis_id",
        how="left", validate="many_to_one",
    )

    cognitive = pd.read_csv(cognitive_path, low_memory=False)
    cognitive_raw = tuple(COGNITIVE_RENAME)
    cognitive_matches = nearest_visit_features(
        aligned,
        cognitive,
        reference_day_column="cdr_days_to_visit",
        feature_columns=cognitive_raw,
        prefix="cognitive",
        maximum_delta_days=maximum_delta_days,
        allow_future_visits=False,
    ).rename(columns=COGNITIVE_RENAME)
    aligned = pd.concat([aligned.reset_index(drop=True), cognitive_matches], axis=1)

    diagnoses = pd.read_csv(diagnoses_path, low_memory=False)
    diagnosis_matches = nearest_visit_features(
        aligned,
        diagnoses,
        reference_day_column="cdr_days_to_visit",
        feature_columns=("DEP",),
        prefix="diagnosis",
        maximum_delta_days=maximum_delta_days,
        allow_future_visits=False,
    ).rename(columns={"DEP": "depression"})
    aligned = pd.concat([aligned.reset_index(drop=True), diagnosis_matches], axis=1)

    forbidden_present = sorted(FORBIDDEN_FEATURES.intersection(aligned.columns))
    output_columns = [*MANIFEST_ID_COLUMNS, *TEMPORAL_COLUMNS, *ALL_CLINICAL_FEATURES]
    output = aligned[output_columns].copy()
    if FORBIDDEN_FEATURES.intersection(output.columns):
        raise RuntimeError("A target-derived or diagnosis column entered the fusion manifest.")
    for feature in ALL_CLINICAL_FEATURES:
        output[feature] = pd.to_numeric(output[feature], errors="coerce")

    _, cognitive_duplicates = collapse_duplicate_visits(cognitive, feature_columns=cognitive_raw)
    _, diagnosis_duplicates = collapse_duplicate_visits(diagnoses, feature_columns=("DEP",))
    report = {
        "rows": int(len(output)),
        "records_by_split": {
            name: int(output["split"].eq(name).sum()) for name in ("train", "validation", "test")
        },
        "subjects_by_split": subject_counts,
        "subject_overlap": False,
        "maximum_temporal_delta_days": int(maximum_delta_days),
        "reference_time_for_visit_features": "selected CDR visit matched to the MRI",
        "temporal_policy": "same-day or earlier visits only; future clinical visits are excluded",
        "baseline_features": list(BASELINE_FEATURES),
        "cognitive_features": list(COGNITIVE_FEATURES),
        "forbidden_feature_policy": sorted(FORBIDDEN_FEATURES),
        "forbidden_columns_present_in_internal_join_only": forbidden_present,
        "forbidden_columns_in_output": [],
        "test_outcomes_used_for_feature_selection": False,
        "missingness_by_split": _missingness(output),
        "temporal_matching": {
            "cognitive": {
                **_temporal_summary(output, "cognitive_signed_delta_days"),
                "rows_with_future_candidates_excluded": int(
                    aligned["cognitive_future_candidate_excluded"].sum()
                ),
            },
            "diagnosis": {
                **_temporal_summary(output, "diagnosis_signed_delta_days"),
                "rows_with_future_candidates_excluded": int(
                    aligned["diagnosis_future_candidate_excluded"].sum()
                ),
            },
        },
        "duplicate_visit_handling": {
            "cognitive": cognitive_duplicates,
            "diagnosis": diagnosis_duplicates,
        },
        "input_sha256": {
            "mri_split": file_sha256(split_path),
            "mri_manifest": file_sha256(mri_manifest_path),
            "demographics": file_sha256(demographics_path),
            "cdr": file_sha256(cdr_path),
            "cognitive": file_sha256(cognitive_path),
            "diagnoses": file_sha256(diagnoses_path),
        },
        "limitations": [
            "Clinical visits are aligned to the selected CDR visit using same-day or earlier data only.",
            "Cognitive coverage is limited under the causal temporal policy and requires a separate exploratory ablation.",
            "Missing-value imputation and scaling must be fitted on the training split only.",
            "Categorical source codes require explicit encoders and must not be treated as continuous magnitudes.",
        ],
    }
    return output, report
