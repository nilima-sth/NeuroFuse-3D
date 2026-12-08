"""Retrospective multimodal-assessment timing and native-NaN fusion inputs.

These are experiment components, not a replacement for the deployed transform.
The decision time is when both MRI and the reference cognitive assessment have
occurred. This does not establish prediction before the reference assessment.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .clinical import BASELINE_FEATURES, COGNITIVE_FEATURES, COGNITIVE_RENAME, MANIFEST_ID_COLUMNS, nearest_visit_features

MRI_PROBABILITY_COLUMNS = tuple(f"mri_probability_{i}" for i in range(3))
RAW_CLINICAL_ORDER = (
    "apoe", "age_at_visit", "sex", "education_years", "father_dementia_history", "mother_dementia_history",
    *COGNITIVE_FEATURES,
)


def rebuild_assessment_clinical(
    development: pd.DataFrame, cognitive: pd.DataFrame, diagnoses: pd.DataFrame, cdr: pd.DataFrame,
    *, maximum_days: int = 180,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Rebuild training-only clinical rows with one declared assessment cutoff.

Only the visit cutoff changes: as in the original table, the latest eligible
whole visit is used per table. No per-feature backfill, invented values, label
change, age extrapolation or source-code recoding is performed.
"""
    if maximum_days < 1 or development.empty or not development["split"].eq("train").all():
        raise ValueError("Assessment matching requires non-empty original-training rows and a positive window.")
    if development["oasis_id"].duplicated().any() or development["relative_path"].duplicated().any():
        raise ValueError("Assessment participants and scan paths must be unique.")
    dates = development[["scan_days_to_visit", "cdr_days_to_visit"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(dates.to_numpy()).all() or (dates.diff(axis=1).iloc[:, 1].abs() > maximum_days).any():
        raise ValueError("MRI/reference dates must be finite and within the approved temporal window.")
    keys = [*MANIFEST_ID_COLUMNS, "scan_days_to_visit", "cdr_days_to_visit", "cdr_session_label"]
    out = development[keys + list(BASELINE_FEATURES)].copy().reset_index(drop=True)
    out["assessment_prediction_day"] = dates.max(axis=1).to_numpy()
    identities = set(out["oasis_id"].astype(str))
    cdr_source = cdr.loc[cdr["OASISID"].astype(str).isin(identities),
                         ["OASISID", "OASIS_session_label", "days_to_visit", "MMSE"]].copy()
    if cdr_source.duplicated(["OASISID", "OASIS_session_label"]).any():
        raise ValueError("Reference CDR source has duplicate subject/session records.")
    linked = out.merge(cdr_source, left_on=["oasis_id", "cdr_session_label"],
                       right_on=["OASISID", "OASIS_session_label"], how="left", validate="one_to_one")
    if linked["days_to_visit"].isna().any() or not np.allclose(linked["days_to_visit"], out["cdr_days_to_visit"], atol=1e-6):
        raise ValueError("The exact reference MMSE/CDR visit could not be verified.")
    mmse = pd.to_numeric(linked["MMSE"], errors="coerce")
    original_mmse = pd.to_numeric(development["mmse"], errors="coerce").reset_index(drop=True)
    if not np.allclose(mmse, original_mmse, equal_nan=True, atol=1e-6):
        raise ValueError("Reference MMSE differs from the approved source value.")
    if ((mmse.dropna() < 0) | (mmse.dropna() > 30)).any():
        raise ValueError("Observed MMSE must lie between 0 and 30.")
    out["mmse"] = mmse.to_numpy()
    provenance = []
    for _, row in out.iterrows():
        observed = pd.notna(row["mmse"])
        provenance.append(dict(oasis_id=row["oasis_id"], feature="mmse", observed=observed,
            value=row["mmse"], source_day=row["cdr_days_to_visit"] if observed else np.nan,
            prediction_day=row["assessment_prediction_day"],
            lag_days=row["assessment_prediction_day"] - row["cdr_days_to_visit"] if observed else np.nan))
    for source, mapping, prefix in (
        (cognitive, COGNITIVE_RENAME, "cognitive"),
        (diagnoses, {"DEP": "depression"}, "diagnosis"),
    ):
        filtered = source.loc[source["OASISID"].astype(str).isin(identities)].copy()
        values = nearest_visit_features(out, filtered, reference_day_column="assessment_prediction_day",
            feature_columns=tuple(mapping), prefix=prefix, maximum_delta_days=maximum_days,
            allow_future_visits=False)
        source_days = out["assessment_prediction_day"] + values[f"{prefix}_signed_delta_days"]
        out[f"{prefix}_source_day"] = source_days
        out[f"{prefix}_lag_days"] = -values[f"{prefix}_signed_delta_days"]
        for raw_name, feature in mapping.items():
            out[feature] = pd.to_numeric(values[raw_name], errors="coerce")
            for index, row in out.iterrows():
                observed = pd.notna(row[feature])
                provenance.append(dict(oasis_id=row["oasis_id"], feature=feature, observed=observed,
                    value=row[feature], source_day=float(source_days.iloc[index]) if observed else np.nan,
                    prediction_day=row["assessment_prediction_day"],
                    lag_days=row["assessment_prediction_day"] - source_days.iloc[index] if observed else np.nan))
    trace = pd.DataFrame(provenance)
    observed = trace.loc[trace["observed"]]
    if not observed["lag_days"].between(0, maximum_days).all():
        raise RuntimeError("A clinical input was selected after prediction time or outside the lookback window.")
    if out[list(RAW_CLINICAL_ORDER)].shape[1] != 17:
        raise RuntimeError("The 17-feature clinical contract changed.")
    report = dict(records=len(out), policy_version="assessment-available-v1",
        prediction_time="max(MRI acquisition day, selected MMSE/CDR assessment day)",
        clinical_lookback_days=maximum_days, visit_selection="latest eligible whole visit per source table",
        reference_mmse="unchanged exact selected reference MMSE/CDR visit",
        observed_by_feature={feature: int(out[feature].notna().sum()) for feature in RAW_CLINICAL_ORDER},
        any_non_mmse_cognitive=int(out[list(COGNITIVE_RENAME.values())].notna().any(axis=1).sum()),
        observed_cells_after_prediction_time=0,
        observed_cells_after_mri=int((observed["source_day"] > observed["oasis_id"].map(out.set_index("oasis_id")["scan_days_to_visit"])).sum()),
        target_scope="Retrospective classification at multimodal assessment time; not pre-MRI or pre-assessment prediction.",
        static_feature_limit="Demographics/APOE/history source descriptors are undated; prospective availability is not established.",
        age_reference="Unchanged age at reference MMSE/CDR visit, not extrapolated to decision time.",
        labels_changed=False, non_training_rows_used=False)
    return out, trace, report


@dataclass(frozen=True)
class NativeNaNFusionTransform:
    """Twenty raw numeric inputs; native XGBoost missingness, no fitted imputer."""

    fitted_rows: int

    @property
    def feature_names(self) -> tuple[str, ...]:
        return MRI_PROBABILITY_COLUMNS + RAW_CLINICAL_ORDER

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> "NativeNaNFusionTransform":
        if frame.empty or not frame["split"].eq("train").all():
            raise ValueError("Native-NaN transform must be fitted on non-empty training rows only.")
        instance = cls(len(frame))
        instance.transform(frame)
        return instance

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        numeric = frame.loc[:, list(self.feature_names)].apply(pd.to_numeric, errors="raise")
        matrix = numeric.to_numpy(dtype=np.float32)
        if np.isinf(matrix).any():
            raise ValueError("Native-NaN inputs must not contain infinite values.")
        probabilities = matrix[:, :3]
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("All native-NaN rows must contain three valid MRI probabilities.")
        return matrix

    def to_dict(self) -> dict[str, Any]:
        return {"version": 1, "feature_group": "mri_clinical_mmse_native_nan",
                "feature_names": list(self.feature_names), "fitted_rows": self.fitted_rows,
                "imputation": None, "source_codes": "unchanged, including APOE=0 unknown code"}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "NativeNaNFusionTransform":
        instance = cls(int(payload["fitted_rows"]))
        if (payload.get("version") != 1 or payload.get("feature_group") != "mri_clinical_mmse_native_nan"
                or payload.get("feature_names") != list(instance.feature_names)
                or payload.get("imputation") is not None or instance.fitted_rows <= 0
                or payload.get("source_codes") != "unchanged, including APOE=0 unknown code"):
            raise ValueError("Native-NaN feature order or transform contract is incompatible.")
        return instance
