import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.artifacts import verified_artifact_file

from .config import (
    VOICE_DATASETS,
    VOICE_ENSEMBLE_PATH,
    VOICE_MODEL_FEATURE_COLUMNS,
    VOICE_MODEL_REQUIRED_COLUMNS,
    VOICE_POSITIVE_LABEL_THRESHOLD,
    VOICE_PRIMARY_PROVIDER,
    VOICE_PROBABILITY_CEILING,
    VOICE_PROBABILITY_FLOOR,
    VOICE_PROBABILITY_THRESHOLD,
    VOICE_TARGET_COLUMN,
)
from .utils import clamp


class VoiceEnsemble:
    def __init__(self, provider_models=None, feature_ranges=None,
                 model_source="runtime-trained", decision_threshold=None):
        self.provider_models = provider_models or {}
        self.feature_ranges = feature_ranges or {}
        self.model_source = model_source
        self.decision_threshold = float(decision_threshold) if decision_threshold is not None else VOICE_POSITIVE_LABEL_THRESHOLD
        if not self.provider_models:
            self._fit_models()

    @classmethod
    def load(cls, path):
        with verified_artifact_file(path) as handle:
            bundle = json.load(handle)
        if bundle.get("schema_version") != 1 or not isinstance(bundle.get("providers"), dict):
            raise ValueError(f"Voice model bundle at {path} is invalid.")
        provider_models = {}
        base_directory = Path(path).resolve().parent
        for provider, provider_data in bundle["providers"].items():
            feature_columns = provider_data.get("feature_columns", [])
            scaler_mean = provider_data.get("scaler_mean", [])
            scaler_scale = provider_data.get("scaler_scale", [])
            if not feature_columns or not (
                len(feature_columns) == len(scaler_mean) == len(scaler_scale)
            ):
                raise ValueError(f"Voice provider metadata is misaligned: {provider}")
            model = XGBClassifier()
            with verified_artifact_file(base_directory / provider_data["model_file"]) as handle:
                model.load_model(bytearray(handle.read()))
            provider_models[provider] = {
                "model": model,
                "feature_columns": feature_columns,
                "medians": provider_data.get("medians", {}),
                "scaler_mean": np.asarray(scaler_mean, dtype=np.float32),
                "scaler_scale": np.asarray(scaler_scale, dtype=np.float32),
            }
        return cls(
            provider_models=provider_models,
            feature_ranges=bundle.get("feature_ranges", {}),
            model_source=bundle.get("model_source", f"saved:{path}"),
            decision_threshold=bundle.get("decision_threshold"),
        )

    def _load_provider_frame(self, provider_paths):
        frames = []
        for split_name in ("train", "test"):
            path = provider_paths[split_name]
            if not path.exists():
                raise FileNotFoundError(f"Missing voice dataset file: {path}")
            frames.append(pd.read_csv(path))
        return pd.concat(frames, ignore_index=True)

    def _record_feature_ranges(self, frame):
        numeric = frame[VOICE_MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
        for column in VOICE_MODEL_FEATURE_COLUMNS:
            series = numeric[column].dropna()
            if series.empty:
                continue
            self.feature_ranges[column] = {
                "q01": float(series.quantile(0.01)),
                "q99": float(series.quantile(0.99)),
                "median": float(series.median()),
            }

    def _sanitize_live_features(self, feature_values):
        sanitized = dict(feature_values)
        outlier_count = 0
        present_count = 0
        for column, stats in self.feature_ranges.items():
            value = sanitized.get(column)
            if value is None or pd.isna(value):
                continue
            present_count += 1
            original = float(value)
            clamped = clamp(original, stats["q01"], stats["q99"])
            if abs(clamped - original) > 1e-8:
                outlier_count += 1
            sanitized[column] = clamped
        outlier_rate = outlier_count / present_count if present_count else 1.0
        return sanitized, outlier_rate

    def _build_reliability(self, provider_scores, feature_values, outlier_rate, required_columns=None):
        disagreement = float(np.std(list(provider_scores.values()))) if provider_scores else 0.5
        required_columns = required_columns or VOICE_MODEL_REQUIRED_COLUMNS
        missing_required = sum(
            feature_values.get(c) is None or pd.isna(feature_values.get(c))
            for c in required_columns
        )
        required_coverage = 1.0 - (missing_required / len(required_columns)) if required_columns else 1.0
        reliability = (
            clamp(required_coverage, 0.25, 1.0)
            * clamp(1.0 - (disagreement / 0.20), 0.35, 1.0)
            * clamp(1.0 - outlier_rate, 0.35, 1.0)
        )
        return {
            "score": float(reliability),
            "required_coverage": float(required_coverage),
            "provider_disagreement": disagreement,
            "outlier_rate": float(outlier_rate),
        }

    def _fit_models(self):
        for provider, paths in VOICE_DATASETS.items():
            df = self._load_provider_frame(paths)
            self._record_feature_ranges(df)
            y = df[VOICE_TARGET_COLUMN].astype(int).to_numpy()
            X = df[VOICE_MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
            usable = [c for c in VOICE_MODEL_FEATURE_COLUMNS if X[c].notna().any()]
            X = X[usable]
            medians = X.median(numeric_only=True)
            X_imputed = X.fillna(medians)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_imputed.to_numpy(dtype=np.float32))
            model = XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85,
                objective="binary:logistic", eval_metric="logloss", random_state=42,
            )
            model.fit(X_scaled, y)
            self.provider_models[provider] = {
                "model": model, "feature_columns": usable,
                "medians": medians, "scaler": scaler,
            }

    def predict(self, feature_values):
        sanitized_features, outlier_rate = self._sanitize_live_features(feature_values)
        input_row = pd.DataFrame([sanitized_features])

        selected_provider = VOICE_PRIMARY_PROVIDER if VOICE_PRIMARY_PROVIDER in self.provider_models else None
        selected_models = (
            {selected_provider: self.provider_models[selected_provider]}
            if selected_provider else self.provider_models
        )

        provider_scores, provider_coverages = {}, {}
        for provider, bundle in selected_models.items():
            feature_columns = bundle["feature_columns"]
            row = input_row.reindex(columns=feature_columns)
            numeric_row = row.apply(pd.to_numeric, errors="coerce")
            coverage = int(numeric_row.notna().sum(axis=1).iloc[0]) / len(feature_columns)
            if "scaler" in bundle:
                filled_row = numeric_row.fillna(bundle["medians"])
                scaled_row = bundle["scaler"].transform(filled_row.to_numpy(dtype=np.float32))
            else:
                values = numeric_row.fillna(bundle["medians"]).to_numpy(dtype=np.float32)
                scaled_row = (values - bundle["scaler_mean"]) / bundle["scaler_scale"]
            probability = float(bundle["model"].predict_proba(scaled_row)[0, 1])
            provider_scores[provider] = probability
            provider_coverages[provider] = coverage

        active_required = sorted(set().union(*[set(b["feature_columns"]) for b in selected_models.values()]))
        raw_probability = float(np.mean(list(provider_scores.values())))
        reliability = self._build_reliability(provider_scores, sanitized_features, outlier_rate, active_required)
        ensemble_prob = clamp(
            0.5 + (raw_probability - 0.5) * reliability["score"],
            VOICE_PROBABILITY_FLOOR, VOICE_PROBABILITY_CEILING,
        )
        predicted_label = "Alzheimer's Likely" if ensemble_prob >= VOICE_PROBABILITY_THRESHOLD else "Alzheimer's Unlikely"

        return {
            "label": predicted_label,
            "probability": ensemble_prob * 100,
            "raw_probability": raw_probability * 100,
            "provider_scores": provider_scores,
            "provider_coverages": provider_coverages,
            "provider_mode": "single" if selected_provider else "ensemble",
            "primary_provider": selected_provider,
            "threshold": VOICE_PROBABILITY_THRESHOLD * 100,
            "decision_threshold": self.decision_threshold * 100,
            "reliability": reliability,
            "sanitized_features": sanitized_features,
        }


VOICE_PIPELINE = None
VOICE_PIPELINE_ERROR = None


def get_voice_pipeline():
    global VOICE_PIPELINE, VOICE_PIPELINE_ERROR
    if VOICE_PIPELINE is None and VOICE_PIPELINE_ERROR is None:
        try:
            if not VOICE_ENSEMBLE_PATH.exists():
                raise FileNotFoundError(f"Missing trained voice model bundle: {VOICE_ENSEMBLE_PATH}")
            VOICE_PIPELINE = VoiceEnsemble.load(VOICE_ENSEMBLE_PATH)
        except Exception as exc:
            VOICE_PIPELINE_ERROR = exc
    if VOICE_PIPELINE_ERROR is not None:
        raise VOICE_PIPELINE_ERROR
    return VOICE_PIPELINE
