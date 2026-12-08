"""Subject-isolated nested plans, blend selection, and gated model freezing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .clinical import file_sha256
from .temporal_matching import COGNITIVE_V2, MissingAwareClinicalTransform


MRI_COLUMNS = ["oasis_id", "relative_path", "target_class", "target_label", "split"]
PROBABILITY_COLUMNS = ["probability_0", "probability_1", "probability_2"]
CLASSES = {"0": "Non-Demented", "1": "Early Impairment", "2": "Dementia"}


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def external_workspace(path: Path, project_root: Path) -> Path:
    path, root = path.resolve(), project_root.resolve()
    if path == root or root in path.parents:
        raise ValueError("Generated training artifacts must be outside the codebase.")
    return path


def validate_development(frame: pd.DataFrame, original_split: pd.DataFrame, expected: int = 561) -> None:
    if len(frame) != expected or set(frame.split) != {"train"}:
        raise ValueError("Nested development must contain only the original training participants.")
    if frame.oasis_id.duplicated().any() or frame.relative_path.duplicated().any():
        raise ValueError("Nested development requires unique subjects and scans.")
    original = original_split.loc[original_split.split.eq("train"), MRI_COLUMNS]
    aligned = frame[MRI_COLUMNS].merge(original, on=MRI_COLUMNS, validate="one_to_one")
    forbidden = set(original_split.loc[~original_split.split.eq("train"), "oasis_id"])
    if len(aligned) != expected or forbidden & set(frame.oasis_id):
        raise ValueError("A development identity/target changed or an original held-out subject entered.")
    if set(frame.target_class) != {0, 1, 2}:
        raise ValueError("All three development classes are required.")


def build_nested_plan(frame: pd.DataFrame, *, seed: int, outer_folds: int = 5,
                      inner_folds: int = 3, validation_fraction: float = .2) -> dict[str, Any]:
    if set(frame.split) != {"train"} or frame.oasis_id.duplicated().any():
        raise ValueError("Plans accept unique original training subjects only.")
    ordered = frame.sort_values("relative_path", kind="stable").reset_index(drop=True)
    outer = StratifiedKFold(outer_folds, shuffle=True, random_state=seed)
    stages = []
    partitions = [(f"outer_{i}", fit, held) for i, (fit, held) in enumerate(outer.split(ordered, ordered.target_class))]
    partitions.append(("final", np.arange(len(ordered)), np.array([], dtype=int)))
    for stage_index, (name, fit_idx, held_idx) in enumerate(partitions):
        fit = ordered.iloc[fit_idx].reset_index(drop=True)
        held = ordered.iloc[held_idx].reset_index(drop=True)
        inner = StratifiedKFold(inner_folds, shuffle=True, random_state=seed + 100 + stage_index)
        jobs = []
        for i, (inner_fit_idx, inner_held_idx) in enumerate(inner.split(fit, fit.target_class)):
            inner_fit = fit.iloc[inner_fit_idx].reset_index(drop=True)
            inner_held = fit.iloc[inner_held_idx].reset_index(drop=True)
            model_seed = seed + 1000 + stage_index * 100 + i
            checkpoint_split = StratifiedShuffleSplit(1, test_size=validation_fraction, random_state=model_seed)
            train_idx, validation_idx = next(checkpoint_split.split(inner_fit, inner_fit.target_class))
            train = inner_fit.iloc[train_idx].copy()
            validation = inner_fit.iloc[validation_idx].copy()
            train["split"], validation["split"] = "train", "validation"
            training = pd.concat([train, validation])[MRI_COLUMNS].reset_index(drop=True)
            groups = [set(g.oasis_id) for g in [train, validation, inner_held, held]]
            if any(groups[a] & groups[b] for a in range(4) for b in range(a + 1, 4)):
                raise RuntimeError("A nested CNN train/selection/held subject partition overlaps.")
            jobs.append(dict(job_id=f"{name}_inner_{i}", seed=model_seed,
                             training=training, inner_held=inner_held[MRI_COLUMNS].copy(),
                             outer_held=held[MRI_COLUMNS].copy(),
                             inner_fit_subjects=inner_fit.oasis_id.tolist()))
        stages.append(dict(name=name, fit_subjects=fit.oasis_id.tolist(),
                           held_subjects=held.oasis_id.tolist(), jobs=jobs))
    return dict(seed=seed, outer_folds=outer_folds, inner_folds=inner_folds,
                ordered=ordered, stages=stages)


def probability_matrix(frame: pd.DataFrame, probabilities: pd.DataFrame) -> np.ndarray:
    if probabilities.oasis_id.duplicated().any() or probabilities.relative_path.duplicated().any():
        raise ValueError("Probability rows must identify each subject/scan exactly once.")
    aligned = frame[["oasis_id", "relative_path"]].merge(probabilities, on=["oasis_id", "relative_path"],
                                                        how="left", validate="one_to_one")
    if len(probabilities) != len(frame):
        raise ValueError("Probability file has missing or extra subjects.")
    values = aligned[PROBABILITY_COLUMNS].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or not np.allclose(values.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid or misaligned class probabilities.")
    return values


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    p = np.asarray(p, dtype=float)
    if p.shape != (len(y), 3) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Expected finite three-class probabilities.")
    pred = p.argmax(axis=1)
    return dict(accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
                balanced_accuracy=float(recall_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
                dementia_recall=float(recall_score(y, pred, labels=[2], average="macro", zero_division=0)),
                macro_auc=float(roc_auc_score(y, p, labels=[0, 1, 2], multi_class="ovr", average="macro")),
                confusion_matrix=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist())


def blend_probabilities(mri: np.ndarray, clinical: np.ndarray, frame: pd.DataFrame, weight: float) -> np.ndarray:
    if not 0 <= weight <= 1 or mri.shape != clinical.shape or mri.shape != (len(frame), 3):
        raise ValueError("Invalid blend shape or weight.")
    # A fixed rule declared before training: no cognitive measurements means
    # no clinical override. Missingness does not become an invented test score.
    available = frame[list(COGNITIVE_V2)].notna().any(axis=1).to_numpy()
    weights = (weight * available).reshape(-1, 1)
    return (1 - weights) * mri + weights * clinical


def fit_clinical(frame: pd.DataFrame, parameters: dict[str, Any], seed: int) -> dict[str, Any]:
    if set(frame.split) != {"train"}:
        raise ValueError("Clinical fitting accepts original training rows only.")
    processor = MissingAwareClinicalTransform.fit(frame)
    model = HistGradientBoostingClassifier(**parameters, random_state=seed)
    model.fit(processor.transform(frame), frame.target_class.to_numpy(int))
    if not np.array_equal(model.classes_, [0, 1, 2]):
        raise ValueError("Unexpected clinical class order.")
    return dict(model=model, transform=processor.to_dict())


def predict_clinical(artifact: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    return artifact["model"].predict_proba(MissingAwareClinicalTransform.from_dict(artifact["transform"]).transform(frame))


def select_blend(frame: pd.DataFrame, mri_oof: np.ndarray, clinical_oof: np.ndarray,
                 weights: list[float]) -> dict[str, Any]:
    if set(frame.split) != {"train"}:
        raise ValueError("Blend selection accepts original training rows only.")
    scores = [dict(clinical_weight=float(w), metrics=metrics(frame.target_class.to_numpy(int),
                                                           blend_probabilities(mri_oof, clinical_oof, frame, float(w))))
              for w in sorted(set(weights))]
    selected = max(scores, key=lambda x: (x["metrics"]["macro_f1"], -x["clinical_weight"]))
    return dict(selected=selected, candidates=scores, selection="macro_f1; lower clinical weight breaks ties")


def promotion_gate(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    checks = dict(higher_accuracy=candidate["accuracy"] > baseline["accuracy"],
                  higher_macro_f1=candidate["macro_f1"] > baseline["macro_f1"],
                  dementia_recall_not_lower=candidate["dementia_recall"] >= baseline["dementia_recall"])
    return dict(passed=all(checks.values()), checks=checks,
                interpretation="Development gate only; improvement is not external validation or a significance claim.")


def verify_hashes(hashes: dict[str, str]) -> None:
    for path, expected in hashes.items():
        if file_sha256(Path(path)) != expected:
            raise ValueError(f"A protected input changed: {path}")


def freeze_artifacts(workspace: Path, *, artifact_paths: list[Path], selection: dict[str, Any],
                     nested_report: dict[str, Any], development: pd.DataFrame,
                     input_hashes: dict[str, str]) -> Path:
    """The lock is written last, after validation and every artifact digest exists."""
    lock = workspace / "frozen_model.json"
    if lock.exists():
        raise FileExistsError("The v2 model is already frozen.")
    gate = promotion_gate(nested_report["mri_only"], nested_report["fusion"])
    if not gate["passed"] or selection["selected"]["clinical_weight"] <= 0:
        raise ValueError("No improved clinical blend passed the development promotion gate.")
    verify_hashes(input_hashes)
    paths = [p.resolve() for p in artifact_paths]
    if not paths or len(paths) != len(set(paths)) or any(workspace.resolve() not in p.parents or not p.is_file() for p in paths):
        raise ValueError("Frozen artifacts must be existing unique files within this run workspace.")
    hashes = {str(p.relative_to(workspace.resolve())): file_sha256(p) for p in paths}
    atomic_json(lock, dict(version=2, status="frozen_pending_untouched_external_evaluation",
                           clinical_weight=selection["selected"]["clinical_weight"],
                           class_mapping=CLASSES, artifact_sha256=hashes,
                           development_subjects=sorted(development.oasis_id.astype(str)),
                           development_records=len(development), original_validation_accesses=0,
                           original_test_accesses=0, external_evaluation_accesses=0,
                           promotion_gate=gate, input_sha256=input_hashes,
                           inference_rule="mean MRI ensemble, missing-aware clinical model, fixed soft blend; MRI-only when cognition absent"))
    return lock


def load_frozen_bundle(workspace: Path, cohort_subjects: set[str]) -> dict[str, Any]:
    """Verify every locked byte and reject known development/held-out identities."""
    lock = json.loads((workspace / "frozen_model.json").read_text())
    protocol = json.loads((workspace / "protocol.json").read_text())
    forbidden = set(lock["development_subjects"]) | set(protocol["excluded_original_subjects"])
    if forbidden & cohort_subjects:
        raise ValueError("External cohort overlaps known original development/held-out identities.")
    for relative, expected in lock["artifact_sha256"].items():
        path = (workspace / relative).resolve()
        if workspace.resolve() not in path.parents or file_sha256(path) != expected:
            raise ValueError("A frozen artifact is missing, changed or outside the bundle.")
    return lock
