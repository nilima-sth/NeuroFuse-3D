"""Fixed labels, clinical availability and independent training partitions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split

from mri.fusion.clinical import ALL_CLINICAL_FEATURES, COGNITIVE_RENAME, nearest_visit_features

KEYS = ["oasis_id", "relative_path"]
MRI_COLUMNS = [*KEYS, "target_class", "target_label", "split"]
MODELS = ("clinical_only", "mri_only", "fusion")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def external_workspace(path: Path, root: Path) -> Path:
    path, root = path.resolve(), root.resolve()
    if path == root or root in path.parents:
        raise ValueError("Generated data, predictions and models must be outside the codebase.")
    return path


def binary_labels(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Every participant requires one finite CDR value.")
    if not np.isin(values, [0, .5, 1, 2, 3]).all():
        raise ValueError("CDR must be one of 0, 0.5, 1, 2 or 3.")
    return (values >= .5).astype(np.int64)


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    if config["protocol_version"] != 1 or config["target"]["allowed_cdr"] != [0, .5, 1, 2, 3] or config["primary_model"] != "fusion":
        raise ValueError("The fixed binary label contract changed.")
    evaluation, cnn = config["evaluation"], config["cnn"]
    if evaluation["threshold_objective"] != "f1" or evaluation["threshold_tie_break"] != "highest_threshold":
        raise ValueError("Threshold selection must use the declared validation F1 rule.")
    if cnn["initialization"] != "from_scratch" or cnn["num_classes"] != 2 or cnn["architecture"] != "resnet34":
        raise ValueError("The binary CNN must be a randomly initialized two-class ResNet34.")
    if cnn["input_shape"] != [128, 128, 128] or cnn["loss"] != "unweighted_cross_entropy":
        raise ValueError("The input and loss contracts changed.")
    if cnn["physical_batch_size"] != 1 or cnn["checkpoint_selection"] != "validation_auc_then_lower_loss":
        raise ValueError("The physical batch and checkpoint-selection policy changed.")
    if min(cnn["max_epochs"], cnn["patience"], cnn["accumulation_steps"]) < 1 or cnn["num_workers"] < 0:
        raise ValueError("Epochs, patience and accumulation must be positive; workers cannot be negative.")
    if cnn["learning_rate"] <= 0 or cnn["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings.")
    if config["data"]["prediction_time"] != "later_of_mri_and_reference_assessment":
        raise ValueError("The clinical prediction-time policy changed.")
    if evaluation["original_test_role"] != "development_only_previously_inspected":
        raise ValueError("The previously inspected original test set cannot be relabelled as fresh.")
    if config["artifacts"]["keep_outer_cnn_weights"] or not config["artifacts"]["keep_final_cnn_weights"]:
        raise ValueError("Retain the final ensemble and discard completed outer-fold weights.")
    if evaluation["outer_folds"] < 2 or evaluation["repeats"] < 2 or evaluation["cnn_oof_folds"] < 2:
        raise ValueError("Repeated evaluation and inner CNN cross-fitting are required.")
    for key in ("threshold_validation_fraction", "checkpoint_validation_fraction"):
        if not 0 < evaluation[key] < .5:
            raise ValueError("Validation fractions must lie between zero and one half.")
    return config


def validate_processed_scan(processed_dir: Path, relative_path: str) -> tuple[Path, Path]:
    import nibabel as nib
    from ml.mri.fusion_contract import PREPROCESSING_FINGERPRINT

    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts or any(part.startswith(".") for part in relative.parts):
        raise ValueError("Only safe final-scan paths are allowed.")
    if not str(relative).endswith(".nii.gz"):
        raise ValueError("Final MRI scans must use the NIfTI gzip format.")
    scan = processed_dir / relative
    scan.resolve().relative_to(processed_dir.resolve())
    sidecar = processed_dir / ".metadata" / relative.parent / (relative.name.removesuffix(".nii.gz") + ".json")
    meta = json.loads(sidecar.read_text())
    if (meta.get("configuration_fingerprint") != PREPROCESSING_FINGERPRINT or
            meta.get("qc_status") not in {"PASS", "WARNING"} or
            meta.get("mask_retention", {}).get("removed_mask_voxel_count") != 0):
        raise ValueError("Only compatible, zero-loss QC-passed final scans are allowed.")
    image = nib.load(str(scan))
    if image.shape != (128, 128, 128) or image.get_data_dtype() != np.dtype("float32") or not np.allclose(image.header.get_zooms(), [1.5]*3):
        raise ValueError("Final scans must be float32 128-cubed volumes with 1.5-mm spacing.")
    return scan, sidecar


def build_cohort(root: Path, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = config["data"]
    split = pd.read_csv(root / data["original_split"])
    mri = pd.read_csv(root / data["mri_manifest"])
    clinical = pd.read_csv(root / data["clinical_manifest"])
    if split.oasis_id.duplicated().any() or split.relative_path.duplicated().any():
        raise ValueError("This protocol requires one MRI per unique participant.")
    frame = split[KEYS + ["split"]].rename(columns={"split": "original_split"}).merge(
        mri[KEYS + ["cdr_total", "cdr_session_label", "cdr_days_to_visit", "scan_days_to_visit"]],
        on=KEYS, validate="one_to_one")
    frame = frame.merge(clinical[KEYS + list(ALL_CLINICAL_FEATURES)], on=KEYS, validate="one_to_one")
    if len(frame) != len(split):
        raise ValueError("Every development participant must have the same MRI and clinical reference.")
    frame["target_class"] = binary_labels(frame.cdr_total)
    if len(frame) != config["target"]["expected_subjects"] or np.bincount(frame.target_class, minlength=2).tolist() != config["target"]["expected_class_counts"]:
        raise ValueError("The approved development cohort or binary counts changed.")
    frame["target_label"] = np.where(frame.target_class.eq(1), "Impaired", "Non-impaired")
    frame["split"] = "train"  # Original train/validation/test are now development data.
    cdr = pd.read_csv(root / data["cdr"])
    exact = frame.merge(cdr[["OASISID", "OASIS_session_label", "CDRTOT", "MMSE", "days_to_visit", "age at visit"]],
                        left_on=["oasis_id", "cdr_session_label"], right_on=["OASISID", "OASIS_session_label"],
                        how="left", validate="one_to_one")
    for left, right in (("cdr_total", "CDRTOT"), ("mmse", "MMSE"), ("age_at_visit", "age at visit"),
                        ("cdr_days_to_visit", "days_to_visit")):
        if not np.allclose(exact[left], exact[right], equal_nan=True):
            raise ValueError("Reference CDR/MMSE labels or dates differ from their source visit.")
    days = frame[["scan_days_to_visit", "cdr_days_to_visit"]].to_numpy(float)
    window = data["clinical_lookback_days"]
    if not np.isfinite(days).all() or (np.abs(days[:, 0] - days[:, 1]) > window).any():
        raise ValueError("MRI/reference dates are missing or outside the approved window.")
    if not frame.mmse.dropna().between(0, 30).all():
        raise ValueError("Observed MMSE must lie between 0 and 30.")
    frame["prediction_day"] = days.max(axis=1)
    traces = []
    for feature, source_day in (("mmse", frame.cdr_days_to_visit),):
        traces.append(pd.DataFrame(dict(oasis_id=frame.oasis_id, feature=feature, value=frame[feature],
                                        source_day=source_day, prediction_day=frame.prediction_day)))
    for source, mapping, prefix in (("cognitive", COGNITIVE_RENAME, "cognitive"),
                                     ("diagnoses", {"DEP": "depression"}, "diagnosis")):
        raw = pd.read_csv(root / data[source])
        raw = raw.loc[raw.OASISID.isin(frame.oasis_id)]
        matched = nearest_visit_features(frame, raw, reference_day_column="prediction_day",
            feature_columns=tuple(mapping), prefix=prefix, maximum_delta_days=window, allow_future_visits=False)
        source_days = frame.prediction_day + matched[f"{prefix}_signed_delta_days"]
        frame[f"{prefix}_source_day"] = source_days
        for original, feature in mapping.items():
            frame[feature] = pd.to_numeric(matched[original], errors="raise")
            traces.append(pd.DataFrame(dict(oasis_id=frame.oasis_id, feature=feature, value=frame[feature],
                                            source_day=source_days, prediction_day=frame.prediction_day)))
    provenance = pd.concat(traces, ignore_index=True)
    if np.isinf(frame[list(ALL_CLINICAL_FEATURES)].to_numpy(float)).any():
        raise ValueError("Clinical inputs must not contain infinite measurements.")
    observed = provenance.loc[provenance.value.notna()]
    if not (observed.prediction_day - observed.source_day).between(0, window).all():
        raise ValueError("A clinical measurement occurs after prediction time or is too old.")
    for relative in frame.relative_path:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or any(p.startswith(".") for p in path.parts):
            raise ValueError("Only final MRI paths may enter the binary cohort.")
        if not (root / data["processed_dir"] / path).is_file():
            raise FileNotFoundError(relative)
    return frame.sort_values("relative_path").reset_index(drop=True), provenance


def partition_plan(frame: pd.DataFrame, config: dict) -> list[dict]:
    if frame.oasis_id.duplicated().any() or frame.relative_path.duplicated().any():
        raise ValueError("Repeated MRI visits must not cross participant partitions.")
    y = frame.target_class.to_numpy(int)
    if set(y) != {0, 1}:
        raise ValueError("Both binary classes are required.")
    settings = config["evaluation"]
    outer = RepeatedStratifiedKFold(n_splits=settings["outer_folds"], n_repeats=settings["repeats"], random_state=config["seed"])
    folds = [(f"repeat_{i // settings['outer_folds']}_fold_{i % settings['outer_folds']}", fit, held)
             for i, (fit, held) in enumerate(outer.split(frame, y))]
    folds.append(("final", np.arange(len(frame)), np.array([], dtype=int)))
    stages = []
    for index, (name, fit, held) in enumerate(folds):
        seed = config["seed"] + index * 100
        meta, validation = train_test_split(fit, test_size=settings["threshold_validation_fraction"],
                                           stratify=y[fit], random_state=seed)
        jobs = []
        inner = StratifiedKFold(settings["cnn_oof_folds"], shuffle=True, random_state=seed + 1)
        for fold, (a, b) in enumerate(inner.split(meta, y[meta])):
            train, checkpoint = train_test_split(meta[a], test_size=settings["checkpoint_validation_fraction"],
                                                stratify=y[meta[a]], random_state=seed + 10 + fold)
            groups = [train, checkpoint, meta[b], validation, held]
            if any(set(groups[a]) & set(groups[b]) for a in range(5) for b in range(a + 1, 5)):
                raise RuntimeError("CNN fitting, checkpoint, OOF, threshold or outer-held subjects overlap.")
            jobs.append(dict(name=f"{name}_inner_{fold}", seed=seed + 10 + fold,
                             train=train.tolist(), checkpoint=checkpoint.tolist(), oof=meta[b].tolist()))
        if sorted(i for job in jobs for i in job["oof"]) != sorted(meta.tolist()):
            raise RuntimeError("Every meta-training participant needs exactly one held-out CNN prediction.")
        stages.append(dict(name=name, seed=seed, meta=meta.tolist(), validation=validation.tolist(),
                           held=held.tolist(), jobs=jobs))
    return stages
