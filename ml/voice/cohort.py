"""Score stored ADReSS test features using a model fitted on the train split.

The local audio extractor is not established as equivalent to the published
feature definitions. This research workflow therefore reads stored CSV rows.
It fits medians, a scaler and XGBoost on the training split, caches them per
process, and evaluates the separate test split. The production voice bundle
was fitted on train and test combined and is not used for this evaluation.

Outputs use raw model probabilities with a 0.5 threshold. No probability
calibration or live-audio reliability adjustment is performed here."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import (
    VOICE_DATASETS,
    VOICE_MODEL_FEATURE_COLUMNS,
    VOICE_PRIMARY_PROVIDER,
    VOICE_TARGET_COLUMN,
)

RANDOM_STATE = 42
DECISION_THRESHOLD = 0.5

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": 2,
}

_LOCK = threading.Lock()
_MODEL = None


class CohortUnavailable(RuntimeError):
    """The provider CSVs are not present, so cohort scoring cannot run."""


@dataclass
class _HeldOutModel:
    model: XGBClassifier
    scaler: StandardScaler
    medians: pd.Series
    columns: list
    test_df: pd.DataFrame
    provider: str
    accuracy: float


def _read(path):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    return frame


def _build() -> _HeldOutModel:
    provider = VOICE_PRIMARY_PROVIDER if VOICE_PRIMARY_PROVIDER in VOICE_DATASETS else "xunfei"
    paths = VOICE_DATASETS[provider]
    if not paths["train"].is_file() or not paths["test"].is_file():
        raise CohortUnavailable(
            f"Voice feature CSVs for '{provider}' were not found under the configured "
            f"VOICE_DATASET_DIR. Expected {paths['train']} and {paths['test']}."
        )

    train_df, test_df = _read(paths["train"]), _read(paths["test"])

    X_train = train_df[VOICE_MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    columns = [c for c in VOICE_MODEL_FEATURE_COLUMNS if X_train[c].notna().any()]
    X_train = X_train[columns]
    medians = X_train.median(numeric_only=True)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.fillna(medians).to_numpy(dtype=np.float32))
    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_train_scaled, train_df[VOICE_TARGET_COLUMN].astype(int).to_numpy())

    # Report the split's own accuracy so the UI can state it rather than
    # quoting a number from a document that may drift out of sync.
    X_test = test_df[columns].apply(pd.to_numeric, errors="coerce").fillna(medians)
    probs = model.predict_proba(scaler.transform(X_test.to_numpy(dtype=np.float32)))[:, 1]
    y_test = test_df[VOICE_TARGET_COLUMN].astype(int).to_numpy()
    accuracy = float(((probs >= DECISION_THRESHOLD).astype(int) == y_test).mean())

    return _HeldOutModel(model, scaler, medians, columns, test_df, provider, accuracy)


def get_cohort_model() -> _HeldOutModel:
    global _MODEL
    if _MODEL is None:
        with _LOCK:
            if _MODEL is None:
                _MODEL = _build()
    return _MODEL


def list_cohort_cases():
    """Selectable evaluation cases: id, age, sex, and MMSE for display.

    The ground-truth label is deliberately withheld here so it cannot leak
    into a selection dropdown the clinician reads before scoring.
    """
    held = get_cohort_model()
    cases = []
    for _, row in held.test_df.iterrows():
        cases.append(
            {
                "case_id": str(row["id"]),
                "age": None if pd.isna(row.get("age")) else int(row["age"]),
                "sex": "Female" if int(row.get("sex", 0)) == 1 else "Male",
                "mmse": None if pd.isna(row.get("mmse")) else int(row["mmse"]),
            }
        )
    return cases


def predict_cohort_case(case_id):
    """Score one stored evaluation row. Returns a predict_voice-shaped dict."""
    held = get_cohort_model()
    matches = held.test_df[held.test_df["id"].astype(str) == str(case_id)]
    if matches.empty:
        raise KeyError(f"Evaluation case '{case_id}' is not in the {held.provider} test split.")
    row = matches.iloc[[0]]

    X = row[held.columns].apply(pd.to_numeric, errors="coerce").fillna(held.medians)
    probability = float(
        held.model.predict_proba(held.scaler.transform(X.to_numpy(dtype=np.float32)))[0, 1]
    )
    actual = int(row[VOICE_TARGET_COLUMN].iloc[0])
    predicted_positive = probability >= DECISION_THRESHOLD

    return {
        "mode": "cohort",
        "case_id": str(case_id),
        "label": "Alzheimer's Likely" if predicted_positive else "Alzheimer's Unlikely",
        "probability": probability * 100,
        "raw_probability": probability * 100,
        "threshold": DECISION_THRESHOLD * 100,
        "decision_threshold": DECISION_THRESHOLD * 100,
        "primary_provider": held.provider,
        "provider_mode": "single",
        "provider_scores": {held.provider: probability},
        "actual_label": "Alzheimer's" if actual == 1 else "Control",
        "correct": bool(predicted_positive == bool(actual)),
        "split_accuracy": held.accuracy * 100,
        "model_source": "cohort held-out fit (train split only)",
        "features": {c: float(X[c].iloc[0]) for c in held.columns},
        "age": None if pd.isna(row["age"].iloc[0]) else int(row["age"].iloc[0]),
        "sex": "Female" if int(row["sex"].iloc[0]) == 1 else "Male",
        "mmse": None if pd.isna(row["mmse"].iloc[0]) else int(row["mmse"].iloc[0]),
        "warnings": [
            "This result was produced from the subject's stored evaluation feature row, "
            "not from live audio. It demonstrates the trained model on the cohort it was "
            "validated against and is not a diagnosis.",
        ],
    }
