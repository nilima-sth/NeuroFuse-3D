"""Nested cross-validation for cross-fitted MRI and temporal clinical data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from mri.training.production import validation_metrics

from .clinical import COGNITIVE_FEATURES, FORBIDDEN_FEATURES
from .oof_training import EXPECTED_CLASS_MAPPING, OOF_PROBABILITY_COLUMNS
from .preprocessing import DemographicPreprocessor, TemporalClinicalPreprocessor


NON_MMSE_COGNITIVE = tuple(feature for feature in COGNITIVE_FEATURES if feature != "mmse")
FEATURE_GROUPS = (
    "mri_only",
    "mri_plus_demographics",
    "mri_plus_demographics_timestamped_cognitive_no_mmse",
    "mri_plus_demographics_timestamped_cognitive_with_mmse",
)
MRI_ONLY_GROUPS = (FEATURE_GROUPS[0],)
NON_MMSE_GROUPS = FEATURE_GROUPS[1:-1]
MMSE_ABLATION_GROUPS = (FEATURE_GROUPS[-1],)


@dataclass(frozen=True)
class FeatureTransform:
    name: str
    preprocessor: DemographicPreprocessor | TemporalClinicalPreprocessor | None

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        probabilities = frame.loc[:, OOF_PROBABILITY_COLUMNS].to_numpy(dtype=np.float32)
        if self.preprocessor is None:
            return probabilities
        return np.column_stack((probabilities, self.preprocessor.transform(frame))).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_group": self.name,
            "preprocessor": None if self.preprocessor is None else self.preprocessor.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureTransform":
        name = str(payload["feature_group"])
        serialized = payload.get("preprocessor")
        if name == "mri_only":
            if serialized is not None:
                raise ValueError("MRI-only transform must not contain a clinical preprocessor.")
            return cls(name, None)
        if name == "mri_plus_demographics":
            return cls(name, DemographicPreprocessor.from_dict(serialized))
        if name in {
            "mri_plus_demographics_timestamped_cognitive_no_mmse",
            "mri_plus_demographics_timestamped_cognitive_with_mmse",
        }:
            return cls(name, TemporalClinicalPreprocessor.from_dict(serialized))
        raise ValueError(f"Unsupported serialized late-fusion feature group: {name}")


def fit_feature_transform(feature_group: str, frame: pd.DataFrame) -> FeatureTransform:
    if feature_group == "mri_only":
        return FeatureTransform(feature_group, None)
    if feature_group == "mri_plus_demographics":
        return FeatureTransform(feature_group, DemographicPreprocessor.fit(frame))
    if feature_group == "mri_plus_demographics_timestamped_cognitive_no_mmse":
        return FeatureTransform(
            feature_group,
            TemporalClinicalPreprocessor.fit(frame, continuous_features=NON_MMSE_COGNITIVE),
        )
    if feature_group == "mri_plus_demographics_timestamped_cognitive_with_mmse":
        return FeatureTransform(
            feature_group,
            TemporalClinicalPreprocessor.fit(frame, continuous_features=COGNITIVE_FEATURES),
        )
    raise ValueError(f"Unsupported late-fusion feature group: {feature_group}")


def aggregate_oof_probabilities(run_dir: Path) -> pd.DataFrame:
    frames = []
    for fold in range(5):
        path = run_dir / f"fold_{fold}/outer_held_probabilities.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing completed OOF probabilities: {path}")
        frame = pd.read_csv(path)
        if set(frame["oof_fold"].astype(int)) != {fold}:
            raise ValueError(f"OOF probability file has the wrong fold identifier: {path}")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def validate_and_align_oof(
    *,
    clinical_manifest: Path,
    original_split_manifest: Path,
    oof_probabilities: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    required = {
        "oasis_id", "relative_path", "target_class", "target_label", "oof_fold",
        *OOF_PROBABILITY_COLUMNS,
    }
    if missing := required.difference(oof_probabilities.columns):
        raise ValueError(f"OOF probabilities are missing columns: {', '.join(sorted(missing))}")
    if len(oof_probabilities) != 561:
        raise ValueError("Late fusion requires exactly 561 cross-fitted MRI probability rows.")
    if oof_probabilities["oasis_id"].duplicated().any() or oof_probabilities["relative_path"].duplicated().any():
        raise ValueError("Each development subject must have exactly one OOF probability row.")
    probabilities = oof_probabilities.loc[:, OOF_PROBABILITY_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("MRI OOF probabilities must be finite and sum to one.")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("MRI OOF probabilities must lie within [0, 1].")
    if set(oof_probabilities["oof_fold"].astype(int)) != set(range(5)):
        raise ValueError("All five OOF folds must be present.")

    clinical = pd.read_csv(clinical_manifest)
    original = pd.read_csv(original_split_manifest)
    training = clinical.loc[clinical["split"].eq("train")].copy()
    excluded_validation = clinical.loc[clinical["split"].eq("validation")].copy()
    if len(training) != 561 or len(excluded_validation) != 120:
        raise ValueError("Clinical development manifest no longer has the approved 561/120 contract.")
    original_counts = original["split"].value_counts().to_dict()
    if original_counts != {"train": 561, "validation": 120, "test": 120}:
        raise ValueError("Original MRI split no longer has the approved 561/120/120 contract.")
    original_train = set(original.loc[original["split"].eq("train"), "oasis_id"].astype(str))
    original_validation = set(original.loc[original["split"].eq("validation"), "oasis_id"].astype(str))
    original_test = set(original.loc[original["split"].eq("test"), "oasis_id"].astype(str))
    if set(training["oasis_id"].astype(str)) != original_train:
        raise ValueError("Clinical training subjects differ from the original MRI split.")
    if set(excluded_validation["oasis_id"].astype(str)) != original_validation:
        raise ValueError("Clinical validation subjects differ from the original MRI split.")
    if set(training["oasis_id"].astype(str)) != set(oof_probabilities["oasis_id"].astype(str)):
        raise ValueError("OOF subjects differ from the original training subjects.")
    if set(excluded_validation["oasis_id"].astype(str)) & set(oof_probabilities["oasis_id"].astype(str)):
        raise ValueError("Original validation subjects entered late-fusion development.")
    if original_test & set(oof_probabilities["oasis_id"].astype(str)):
        raise ValueError("Original test subjects entered late-fusion development.")
    if FORBIDDEN_FEATURES.intersection(training.columns):
        raise ValueError("A target-derived or diagnosis field entered the late-fusion table.")
    timestamped_cognitive = tuple(feature for feature in NON_MMSE_COGNITIVE if feature != "depression")
    cognitive_present = training.loc[:, timestamped_cognitive].notna().any(axis=1)
    cognitive_delta = pd.to_numeric(training["cognitive_signed_delta_days"], errors="coerce")
    if (cognitive_present & cognitive_delta.isna()).any() or (cognitive_delta.dropna() > 0).any():
        raise ValueError("Timestamped cognitive inputs are missing provenance or use a future visit.")
    depression_present = training["depression"].notna()
    diagnosis_delta = pd.to_numeric(training["diagnosis_signed_delta_days"], errors="coerce")
    if (depression_present & diagnosis_delta.isna()).any() or (diagnosis_delta.dropna() > 0).any():
        raise ValueError("Depression input is missing provenance or uses a future visit.")

    probability_columns = [
        "oasis_id", "relative_path", "target_class", "target_label", "oof_fold",
        *OOF_PROBABILITY_COLUMNS,
    ]
    merged = training.merge(
        oof_probabilities[probability_columns],
        on=["oasis_id", "relative_path"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_oof"),
    )
    if len(merged) != 561:
        raise ValueError("Clinical and OOF MRI rows did not align one-to-one.")
    if not np.array_equal(merged["target_class"].to_numpy(), merged["target_class_oof"].to_numpy()):
        raise ValueError("Clinical and OOF target labels disagree.")
    merged = merged.sort_values("relative_path", kind="stable").reset_index(drop=True)
    return merged, {
        "records": 561,
        "subjects": 561,
        "oof_folds": 5,
        "each_subject_predicted_once": True,
        "original_validation_records_excluded": 120,
        "original_test_records_excluded": 120,
        "future_cognitive_rows": int((cognitive_delta.dropna() > 0).sum()),
        "future_diagnosis_rows": int((diagnosis_delta.dropna() > 0).sum()),
        "mmse_role": "outcome_proximal_ablation_only",
    }


def make_classifier(candidate: dict[str, Any], *, seed: int) -> HistGradientBoostingClassifier:
    expected = {
        "learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization",
    }
    if set(candidate) != expected:
        raise ValueError("Unexpected late-fusion candidate fields.")
    return HistGradientBoostingClassifier(
        learning_rate=float(candidate["learning_rate"]),
        max_iter=int(candidate["max_iter"]),
        max_leaf_nodes=int(candidate["max_leaf_nodes"]),
        min_samples_leaf=int(candidate["min_samples_leaf"]),
        l2_regularization=float(candidate["l2_regularization"]),
        class_weight="balanced",
        early_stopping=False,
        random_state=seed,
    )


def evaluate_candidate(
    frame: pd.DataFrame,
    train_indices: np.ndarray,
    held_indices: np.ndarray,
    *,
    feature_group: str,
    candidate: dict[str, Any],
    seed: int,
) -> tuple[float, float]:
    fit_frame = frame.iloc[train_indices].copy()
    held_frame = frame.iloc[held_indices].copy()
    transform = fit_feature_transform(feature_group, fit_frame)
    model = make_classifier(candidate, seed=seed)
    targets = frame["target_class"].to_numpy(dtype=np.int64)
    model.fit(transform.transform(fit_frame), targets[train_indices])
    probabilities = model.predict_proba(transform.transform(held_frame))
    predictions = probabilities.argmax(axis=1)
    return (
        float(f1_score(targets[held_indices], predictions, labels=[0, 1, 2], average="macro", zero_division=0)),
        float(roc_auc_score(targets[held_indices], probabilities, labels=[0, 1, 2], multi_class="ovr", average="macro")),
    )


def select_candidate(
    frame: pd.DataFrame,
    indices: np.ndarray,
    *,
    feature_groups: Iterable[str],
    candidates: list[dict[str, Any]],
    folds: int,
    seed: int,
) -> dict[str, Any]:
    targets = frame["target_class"].to_numpy(dtype=np.int64)
    local_targets = targets[indices]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    results = []
    for feature_group in feature_groups:
        for candidate_index, candidate in enumerate(candidates):
            f1_values = []
            auc_values = []
            for inner_fold, (fit_local, held_local) in enumerate(splitter.split(indices, local_targets)):
                fit_indices = indices[fit_local]
                held_indices = indices[held_local]
                macro_f1, macro_auc = evaluate_candidate(
                    frame,
                    fit_indices,
                    held_indices,
                    feature_group=feature_group,
                    candidate=candidate,
                    seed=seed + inner_fold,
                )
                f1_values.append(macro_f1)
                auc_values.append(macro_auc)
            results.append({
                "feature_group": feature_group,
                "candidate_index": candidate_index,
                "parameters": candidate,
                "mean_macro_f1": float(np.mean(f1_values)),
                "std_macro_f1": float(np.std(f1_values, ddof=0)),
                "mean_macro_roc_auc": float(np.mean(auc_values)),
                "fold_macro_f1": f1_values,
                "fold_macro_roc_auc": auc_values,
            })
    selected = max(
        results,
        key=lambda result: (
            result["mean_macro_f1"],
            result["mean_macro_roc_auc"],
            -result["candidate_index"],
            -FEATURE_GROUPS.index(result["feature_group"]),
        ),
    )
    return {"selected": selected, "all_candidates": results}


def nested_cross_validation(
    frame: pd.DataFrame,
    *,
    feature_groups: Iterable[str],
    candidates: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    targets = frame["target_class"].to_numpy(dtype=np.int64)
    folds = frame["oof_fold"].to_numpy(dtype=np.int64)
    outer_probabilities = np.zeros((len(frame), 3), dtype=np.float64)
    outer_details = []
    for outer_fold in range(5):
        held_indices = np.flatnonzero(folds == outer_fold)
        train_indices = np.flatnonzero(folds != outer_fold)
        selection = select_candidate(
            frame,
            train_indices,
            feature_groups=feature_groups,
            candidates=candidates,
            folds=4,
            seed=seed + outer_fold,
        )
        selected = selection["selected"]
        fit_frame = frame.iloc[train_indices].copy()
        held_frame = frame.iloc[held_indices].copy()
        transform = fit_feature_transform(selected["feature_group"], fit_frame)
        model = make_classifier(selected["parameters"], seed=seed + outer_fold)
        model.fit(transform.transform(fit_frame), targets[train_indices])
        probabilities = model.predict_proba(transform.transform(held_frame))
        outer_probabilities[held_indices] = probabilities
        outer_details.append({
            "outer_fold": outer_fold,
            "train_records": int(len(train_indices)),
            "held_records": int(len(held_indices)),
            "selected": selected,
            "held_metrics": validation_metrics(
                targets[held_indices], probabilities, class_mapping=EXPECTED_CLASS_MAPPING,
            ),
        })
    metrics = validation_metrics(targets, outer_probabilities, class_mapping=EXPECTED_CLASS_MAPPING)
    return {
        "outer_folds": outer_details,
        "pooled_outer_metrics": metrics,
        "every_subject_held_once": bool(np.allclose(outer_probabilities.sum(axis=1), 1.0)),
        "outer_probabilities": outer_probabilities,
    }


def fit_locked_model(
    frame: pd.DataFrame,
    *,
    selected: dict[str, Any],
    seed: int,
) -> tuple[HistGradientBoostingClassifier, FeatureTransform]:
    transform = fit_feature_transform(selected["feature_group"], frame)
    model = make_classifier(selected["parameters"], seed=seed)
    model.fit(transform.transform(frame), frame["target_class"].to_numpy(dtype=np.int64))
    return model, transform
