"""Versioned clinical matching with per-measurement dates and missingness.

This leaves the historical fusion manifests and their preprocessing unchanged.
Baseline demographic source fields are undated descriptors, not evidence that
those fields were available prospectively. Timed measurements have strict dates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .clinical import BASELINE_FEATURES, COGNITIVE_RENAME, collapse_duplicate_visits
from .preprocessing import TemporalClinicalPreprocessor


TIMED_FEATURES = (*COGNITIVE_RENAME.values(), "depression")
COGNITIVE_V2 = tuple(COGNITIVE_RENAME.values())


def match_prior_measurements(
    reference: pd.DataFrame,
    source: pd.DataFrame,
    *,
    feature_map: dict[str, str],
    maximum_days: int = 180,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use each feature's latest observed prior value, retaining its source day.

    No visit after either the MRI or the label assessment is eligible. A blank
    recent form does not hide a legitimate earlier nonblank measurement.
    Duplicate conflicts fail closed, independently of which value is selected.
    """
    if maximum_days < 1:
        raise ValueError("maximum_days must be positive.")
    required = {"oasis_id", "scan_days_to_visit", "cdr_days_to_visit"}
    if required.difference(reference):
        raise ValueError("Reference rows need subject, MRI day and CDR day.")
    if reference.oasis_id.duplicated().any():
        raise ValueError("Matching requires one development row per subject.")
    reference = reference.reset_index(drop=True)
    days = reference[["scan_days_to_visit", "cdr_days_to_visit"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(days.to_numpy(float)).all():
        raise ValueError("MRI/CDR reference days must be finite.")
    collapsed, _ = collapse_duplicate_visits(source, feature_columns=tuple(feature_map))
    groups = {str(s): g.sort_values("days_to_visit", kind="stable")
              for s, g in collapsed.groupby("OASISID")}
    records, provenance = [], []
    for index, row in reference.iterrows():
        cutoff = float(min(days.iloc[index]))
        group = groups.get(str(row.oasis_id))
        values: dict[str, Any] = {}
        for raw, feature in feature_map.items():
            selected = None
            future_count = invalid_count = 0
            if group is not None:
                numeric = pd.to_numeric(group[raw], errors="coerce")
                valid = numeric.notna() & np.isfinite(numeric) & (numeric >= 0)
                if feature == "depression":
                    valid &= numeric.isin([0, 1])
                invalid_count = int((numeric.notna() & ~valid).sum())
                eligible = valid & group.days_to_visit.between(cutoff - maximum_days, cutoff)
                future_count = int((valid & (group.days_to_visit > cutoff)
                                    & (group.days_to_visit <= cutoff + maximum_days)).sum())
                if eligible.any():
                    selected = group.loc[eligible].iloc[-1]
            value = np.nan if selected is None else float(selected[raw])
            day = np.nan if selected is None else float(selected.days_to_visit)
            values[feature] = value
            values[f"{feature}__lag_days"] = np.nan if selected is None else cutoff - day
            provenance.append(dict(oasis_id=row.oasis_id, feature=feature, source_column=raw,
                                   cutoff_day=cutoff, source_day=day,
                                   lag_days=values[f"{feature}__lag_days"], observed=selected is not None,
                                   future_candidates_excluded=future_count,
                                   invalid_source_values_excluded=invalid_count))
        records.append(values)
    return pd.DataFrame(records), pd.DataFrame(provenance)


def rebuild_development_clinical(
    development: pd.DataFrame, cognitive: pd.DataFrame, diagnoses: pd.DataFrame,
    *, maximum_days: int = 180,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Rebuild only original-training rows; never return original held-out rows."""
    if set(development.split) != {"train"}:
        raise ValueError("Clinical rebuild accepts original training rows only.")
    if development.oasis_id.duplicated().any() or development.relative_path.duplicated().any():
        raise ValueError("Development participants/scans must be unique.")
    keys = ["oasis_id", "relative_path", "target_class", "target_label", "split",
            "scan_days_to_visit", "cdr_days_to_visit"]
    out = development[keys + list(BASELINE_FEATURES)].copy().reset_index(drop=True)
    # Age is a continuous baseline descriptor; translate its reference day to
    # the earlier cutoff rather than leaving it anchored to a later CDR visit.
    cutoff = out[["scan_days_to_visit", "cdr_days_to_visit"]].min(axis=1)
    out["age_at_visit"] -= (out.cdr_days_to_visit - cutoff) / 365.25
    identities = set(out.oasis_id.astype(str))
    matches, traces = [], []
    for source, mapping in [(cognitive, COGNITIVE_RENAME), (diagnoses, {"DEP": "depression"})]:
        # Source records from other subjects cannot affect training imputation,
        # duplicate resolution or clinical candidate selection.
        filtered = source.loc[source.OASISID.astype(str).isin(identities)].copy()
        values, trace = match_prior_measurements(out, filtered, feature_map=mapping,
                                                maximum_days=maximum_days)
        matches.append(values)
        traces.append(trace)
    out = pd.concat([out, *matches], axis=1)
    provenance = pd.concat(traces, ignore_index=True)
    observed = provenance.loc[provenance.observed]
    if not observed.lag_days.between(0, maximum_days).all():
        raise RuntimeError("Clinical matching violated its temporal contract.")
    coverage = {feature: int(out[feature].notna().sum()) for feature in TIMED_FEATURES}
    report = dict(records=len(out), maximum_days=maximum_days,
                  cutoff="min(MRI day, selected reference assessment day)",
                  selection="latest observed value per feature, within the prior window",
                  cognitive_observed=int(out[list(COGNITIVE_V2)].notna().any(axis=1).sum()),
                  observed_by_feature=coverage,
                  future_measurements_used=0,
                  demographic_timing_limit="Static demographic/APOE/history source descriptors are undated; prospective availability is not established.",
                  age_reference="Approximate age at the earlier MRI/CDR cutoff, translated from the original age descriptor.",
                  removed_predictors=["mmse", "CDRTOT", "CDRSUM", "diagnosis labels"],
                  original_validation_and_test_rows_used=False)
    return out, provenance, report


@dataclass(frozen=True)
class MissingAwareClinicalTransform:
    """Train-fitted values + missingness flags + per-measurement staleness."""
    clinical: TemporalClinicalPreprocessor
    maximum_days: int = 180

    @classmethod
    def fit(cls, frame: pd.DataFrame, *, maximum_days: int = 180) -> "MissingAwareClinicalTransform":
        if maximum_days < 1:
            raise ValueError("maximum_days must be positive.")
        return cls(TemporalClinicalPreprocessor.fit(frame, continuous_features=TIMED_FEATURES), maximum_days)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        columns = [self.clinical.transform(frame)]
        for feature in TIMED_FEATURES:
            observed = frame[feature].notna().to_numpy()
            lag = pd.to_numeric(frame[f"{feature}__lag_days"], errors="coerce").to_numpy(float)
            if np.any(observed & (~np.isfinite(lag) | (lag < 0) | (lag > self.maximum_days))):
                raise ValueError("An observed clinical value lacks an eligible source date.")
            if np.any(~observed & np.isfinite(lag)):
                raise ValueError("Missing clinical measurements must not retain a source lag.")
            columns.append(np.where(observed, lag / self.maximum_days, 1).reshape(-1, 1))
        columns.append(frame[list(COGNITIVE_V2)].notna().mean(axis=1).to_numpy().reshape(-1, 1))
        result = np.column_stack(columns).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Invalid clinical transform output.")
        return result

    def to_dict(self) -> dict[str, Any]:
        return dict(version=2, clinical=self.clinical.to_dict(), maximum_days=self.maximum_days,
                    lag_features=list(TIMED_FEATURES), coverage_features=list(COGNITIVE_V2))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MissingAwareClinicalTransform":
        if payload.get("version") != 2 or payload["lag_features"] != list(TIMED_FEATURES) or payload["coverage_features"] != list(COGNITIVE_V2):
            raise ValueError("Incompatible versioned clinical transform.")
        return cls(TemporalClinicalPreprocessor.from_dict(payload["clinical"]), int(payload["maximum_days"]))
