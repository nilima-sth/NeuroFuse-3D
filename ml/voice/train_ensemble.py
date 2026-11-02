"""Trains and persists the VoiceEnsemble linguistic-feature model.

Two passes over the data, for two different purposes:
  1. Held-out evaluation: fit on the official train split only, score on
     the official test split, per ASR provider. This is the honest
     accuracy estimate the paper's train/test division was designed to
     give (VoiceEnsemble._fit_models() instead concatenates train+test
     for production training, so it can't be used to measure itself).
  2. Production fit: call VoiceEnsemble as designed (train+test combined)
     and persist the bundle to VOICE_ENSEMBLE_PATH so Django's
     get_voice_pipeline()/predict_voice() can load it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parents[2]))
from ml.voice.config import (
    VOICE_DATASETS,
    VOICE_ENSEMBLE_PATH,
    VOICE_MODEL_FEATURE_COLUMNS,
    VOICE_TARGET_COLUMN,
)
from ml.voice.ensemble import VoiceEnsemble

RANDOM_STATE = 42


def fit_and_score(train_df, test_df):
    y_train = train_df[VOICE_TARGET_COLUMN].astype(int).to_numpy()
    y_test = test_df[VOICE_TARGET_COLUMN].astype(int).to_numpy()

    X_train = train_df[VOICE_MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    usable = [c for c in VOICE_MODEL_FEATURE_COLUMNS if X_train[c].notna().any()]
    X_train = X_train[usable]
    medians = X_train.median(numeric_only=True)

    X_test = test_df[usable].apply(pd.to_numeric, errors="coerce")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.fillna(medians).to_numpy(dtype=np.float32))
    X_test_scaled = scaler.transform(X_test.fillna(medians).to_numpy(dtype=np.float32))

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    return acc, y_test, y_pred


def evaluate_providers():
    print("=== HELD-OUT EVALUATION (official train/test split, per provider) ===\n")
    results = {}
    for provider, paths in VOICE_DATASETS.items():
        train_df = pd.read_csv(paths["train"])
        test_df = pd.read_csv(paths["test"])

        acc, y_test, y_pred = fit_and_score(train_df, test_df)
        results[provider] = acc

        print(f"--- {provider} ---")
        print(f"Train: {len(train_df)} | Test: {len(test_df)}")
        print(f"Accuracy: {acc * 100:.2f}%")
        print(classification_report(y_test, y_pred, target_names=["Control", "AD"], zero_division=0))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print()

    print("=== SUMMARY ===")
    for provider, acc in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {provider}: {acc * 100:.2f}%")
    best_provider = max(results, key=results.get)
    print(f"\nBest-performing provider: {best_provider} ({results[best_provider] * 100:.2f}%)")
    return results


def save_production_bundle():
    print("\n=== PRODUCTION FIT (train+test combined, as VoiceEnsemble._fit_models designs it) ===")
    ensemble = VoiceEnsemble(model_source="train_ensemble.py")

    output_directory = VOICE_ENSEMBLE_PATH.parent
    output_directory.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema_version": 1,
        "feature_ranges": ensemble.feature_ranges,
        "model_source": ensemble.model_source,
        "decision_threshold": ensemble.decision_threshold,
        "providers": {},
    }
    for provider, provider_bundle in sorted(ensemble.provider_models.items()):
        model_file = f"{provider}.json"
        provider_bundle["model"].save_model(output_directory / model_file)
        columns = list(provider_bundle["feature_columns"])
        bundle["providers"][provider] = {
            "model_file": model_file,
            "feature_columns": columns,
            "medians": {name: float(provider_bundle["medians"][name]) for name in columns},
            "scaler_mean": [float(value) for value in provider_bundle["scaler"].mean_],
            "scaler_scale": [float(value) for value in provider_bundle["scaler"].scale_],
        }
    VOICE_ENSEMBLE_PATH.write_text(
        json.dumps(bundle, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Saved production bundle to: {VOICE_ENSEMBLE_PATH}")
    print("Update configs/model_manifest.json before loading the generated artifacts.")


def main():
    evaluate_providers()
    save_production_bundle()


if __name__ == "__main__":
    main()
