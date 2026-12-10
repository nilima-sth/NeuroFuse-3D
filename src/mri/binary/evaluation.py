"""Validation-only thresholds, paired subject intervals and fixed XGBoost models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from mri.fusion.clinical import COGNITIVE_FEATURES
from mri.fusion.preprocessing import TemporalClinicalPreprocessor


def validate_scores(y, probability):
    y, probability = np.asarray(y), np.asarray(probability, dtype=float)
    if y.ndim != 1 or probability.shape != y.shape or set(y) != {0, 1}:
        raise ValueError("Aligned predictions with both binary classes are required.")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Probabilities must be finite and lie between zero and one.")
    return y.astype(int), probability


def select_threshold(y, probability) -> float:
    y, probability = validate_scores(y, probability)
    candidates = np.unique(np.r_[0., probability, 1.])
    scores = np.array([f1_score(y, probability >= t, zero_division=0) for t in candidates])
    return float(candidates[np.isclose(scores, scores.max(), rtol=0, atol=1e-12)].max())


def binary_metrics(y, probability, prediction) -> dict:
    y, probability = validate_scores(y, probability)
    prediction = np.asarray(prediction)
    if prediction.shape != y.shape or not np.isin(prediction, [0, 1]).all():
        raise ValueError("Binary decisions must align with the subject labels.")
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return dict(roc_auc=float(roc_auc_score(y, probability)), sensitivity=float(tp / (tp + fn)),
                specificity=float(tn / (tn + fp)), f1=float(f1_score(y, prediction, zero_division=0)),
                accuracy=float(accuracy_score(y, prediction)),
                precision=float(tp / (tp + fp)) if tp + fp else 0.,
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])


def subject_intervals(predictions: pd.DataFrame, models: tuple[str, ...], *, samples: int,
                      confidence: float, seed: int) -> dict:
    """Bootstrap subjects together across repeats; never treat repeats as new people.

    Intervals are conditional on the fitted CV models. Repeat-to-repeat variation
    is reported separately and is not an independent-sample standard error.
    """
    repeats = sorted(predictions.repeat.unique())
    if predictions.duplicated(["repeat", "oasis_id"]).any():
        raise ValueError("A participant was evaluated more than once in a repeat.")
    ids = sorted(predictions.oasis_id.unique())
    tables = [predictions.loc[predictions.repeat.eq(r)].set_index("oasis_id").loc[ids] for r in repeats]
    y = tables[0].target_class.to_numpy(int)
    for frame in tables:
        if not np.array_equal(frame.target_class, y):
            raise ValueError("Repeated predictions have missing or inconsistent participants.")
    if samples < 1 or not 0 < confidence < 1:
        raise ValueError("A positive bootstrap count and valid confidence level are required.")
    rng = np.random.default_rng(seed)
    indices = [np.flatnonzero(y == label) for label in (0, 1)]
    if not all(len(group) for group in indices):
        raise ValueError("Both classes are required for subject confidence intervals.")
    keys = ("roc_auc", "sensitivity", "specificity", "f1", "accuracy", "precision")
    per_repeat = {model: [binary_metrics(y, t[f"{model}_probability"], t[f"{model}_prediction"]) for t in tables]
                  for model in models}
    draws = {model: {key: [] for key in keys} for model in models}
    for _ in range(samples):
        draw = np.concatenate([rng.choice(group, len(group), replace=True) for group in indices])
        for model in models:
            estimates = [binary_metrics(y[draw], t[f"{model}_probability"].to_numpy()[draw],
                                        t[f"{model}_prediction"].to_numpy()[draw]) for t in tables]
            for key in keys:
                draws[model][key].append(float(np.mean([m[key] for m in estimates])))
    alpha = (1 - confidence) / 2
    return {model: dict(subjects=len(ids), repeats=len(repeats), per_repeat=per_repeat[model],
        metrics={key: dict(mean=float(np.mean([m[key] for m in per_repeat[model]])),
                           confidence_interval=np.quantile(draws[model][key], [alpha, 1-alpha]).tolist()) for key in keys},
        interval_method="stratified subject bootstrap of mean repeat metrics; conditional on fitted models") for model in models}


def fit_tabular(frame: pd.DataFrame, mri_probability: np.ndarray, config: dict, seed: int):
    """Fit only fixed, predeclared classifiers; no test-guided parameter search."""
    from xgboost import XGBClassifier

    processor = TemporalClinicalPreprocessor.fit(frame, continuous_features=COGNITIVE_FEATURES)
    x = processor.transform(frame)
    mri_probability = np.asarray(mri_probability, dtype=float)
    validate_scores(frame.target_class, mri_probability)
    models = {}
    for name, values in (("clinical_only", x), ("fusion", np.column_stack((mri_probability, x)))):
        model = XGBClassifier(**config, objective="binary:logistic", eval_metric="logloss",
                              tree_method="hist", random_state=seed)
        model.fit(values, frame.target_class.to_numpy(int))
        if not np.array_equal(model.classes_, [0, 1]):
            raise RuntimeError("Unexpected binary class order.")
        models[name] = model
    return processor, models


def predict_tabular(processor, models, frame, mri_probability):
    x = processor.transform(frame)
    mri = np.asarray(mri_probability, dtype=float)
    if mri.shape != (len(frame),) or not np.isfinite(mri).all() or ((mri < 0) | (mri > 1)).any():
        raise ValueError("Every tabular prediction requires the matching MRI probability.")
    return dict(clinical_only=models["clinical_only"].predict_proba(x)[:, 1], mri_only=mri,
                fusion=models["fusion"].predict_proba(np.column_stack((mri, x)))[:, 1])
