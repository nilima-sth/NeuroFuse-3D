"""External-workspace preparation, repeated evaluation and one-time final testing."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from mri.fusion.clinical import ALL_CLINICAL_FEATURES, COGNITIVE_RENAME
from mri.fusion.preprocessing import TemporalClinicalPreprocessor
from .evaluation import binary_metrics, fit_tabular, predict_tabular, select_threshold, subject_intervals
from .protocol import KEYS, MODELS, MRI_COLUMNS, binary_labels, build_cohort, external_workspace, load_config, partition_plan, sha256, validate_processed_scan, write_json


def verify_hashes(hashes):
    for path, expected in hashes.items():
        if not Path(path).is_file() or sha256(Path(path)) != expected:
            raise ValueError(f"A locked input/artifact changed: {path}")


def read_protocol(workspace, *, verify=True):
    if sha256(workspace / "protocol.json") != (workspace / "protocol.sha256").read_text().strip():
        raise ValueError("The locked protocol was modified; use a new workspace before training.")
    protocol = json.loads((workspace / "protocol.json").read_text())
    if verify:
        verify_hashes(protocol["input_sha256"])
        verify_hashes({str(workspace/path):digest for path,digest in protocol["generated_sha256"].items()})
    return protocol


def prepare(root: Path, workspace: Path, config_path: Path, seen_manifests: list[Path]):
    workspace = external_workspace(workspace, root)
    if not seen_manifests:
        raise ValueError("Declare previously evaluated cohorts; they cannot become the fresh final test set.")
    if workspace.exists():
        protocol = read_protocol(workspace)
        if sha256(config_path) != protocol["config_sha256"]:
            raise ValueError("Use a new workspace for a changed protocol.")
        if sorted(str(p.resolve()) for p in seen_manifests) != protocol["prior_evaluation_manifests"]:
            raise ValueError("Previously evaluated cohorts changed; use a new workspace before training.")
        return protocol
    config = load_config(config_path)
    frame, provenance = build_cohort(root, config)
    stages = partition_plan(frame, config)
    processed = (root / config["data"]["processed_dir"]).resolve()
    inputs = [config_path.resolve(), *[root/value for key,value in config["data"].items()
               if key not in {"processed_dir", "clinical_lookback_days", "prediction_time"}],
              processed / "preprocessing_report.json", *[p.resolve() for p in seen_manifests]]
    inputs += list(Path(__file__).parent.glob("*.py"))
    inputs += [root/path for path in ("scripts/run_mri_binary.py", "src/mri/training/data.py",
               "src/mri/training/__init__.py", "src/mri/training/splits.py",
               "src/mri/fusion/clinical.py", "src/mri/fusion/preprocessing.py")]
    for relative in frame.relative_path:
        inputs += list(validate_processed_scan(processed, relative))
    excluded = set(frame.oasis_id.astype(str))
    for path in seen_manifests:
        seen = pd.read_csv(path, dtype={"oasis_id": str})
        if "oasis_id" not in seen or seen.oasis_id.isna().any():
            raise ValueError("Prior-evaluation manifests need valid participant identifiers.")
        excluded.update(seen.oasis_id)
    workspace.mkdir(parents=True, exist_ok=False)
    frame.to_csv(workspace / "cohort.csv", index=False)
    provenance.to_csv(workspace / "clinical_provenance.csv", index=False)
    write_json(workspace / "excluded_final_subjects.json", sorted(excluded))
    generated = ["cohort.csv", "clinical_provenance.csv", "excluded_final_subjects.json"]
    for stage in stages:
        for job in stage["jobs"]:
            directory = workspace / "jobs" / job["name"]
            directory.mkdir(parents=True)
            fit = pd.concat([frame.iloc[job["train"]].assign(split="train"),
                             frame.iloc[job["checkpoint"]].assign(split="validation")])
            fit[MRI_COLUMNS].to_csv(directory / "fit.csv", index=False)
            predictions = pd.concat([frame.iloc[job["oof"]].assign(role="oof"),
                                     frame.iloc[stage["validation"]].assign(role="validation"),
                                     frame.iloc[stage["held"]].assign(role="held")]).assign(split="test")
            predictions[MRI_COLUMNS + ["role"]].to_csv(directory / "predict.csv", index=False)
            generated += [str((directory/name).relative_to(workspace)) for name in ("fit.csv", "predict.csv")]
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(), config=config,
        config_sha256=sha256(config_path), root=str(root.resolve()), processed_dir=str(processed), stages=stages,
        prior_evaluation_manifests=sorted(str(p.resolve()) for p in seen_manifests),
        base_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip(),
        input_sha256={str(p.resolve()):sha256(p) for p in dict.fromkeys(inputs)},
        generated_sha256={p:sha256(workspace/p) for p in generated},
        scope="Development estimates on previously inspected participants; final cohort must be new.",
        clinical_scope="Retrospective CDR-defined impairment at max(MRI day, reference assessment day); static descriptors are undated.",
        cnn_jobs=sum(len(stage["jobs"]) for stage in stages), thresholds="F1 on separate validation subjects; highest threshold breaks ties",
        coordinator_versions={name:version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "monai")},
        final_test_accesses=0)
    write_json(workspace / "protocol.json", protocol)
    (workspace / "protocol.sha256").write_text(sha256(workspace / "protocol.json") + "\n")
    write_json(workspace / "progress.json", dict(state="prepared", cnn_jobs=protocol["cnn_jobs"],
               development_subjects=len(frame), binary_counts=frame.target_class.value_counts().sort_index().to_dict()))
    return protocol


def aligned_probability(rows, source):
    if source.oasis_id.duplicated().any() or source.relative_path.duplicated().any():
        raise ValueError("A CNN probability table repeats a participant or scan.")
    if set(rows.oasis_id) != set(source.oasis_id):
        raise ValueError("CNN predictions have missing or unexpected subjects.")
    aligned = rows[KEYS + ["target_class"]].merge(source, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_cnn"))
    if not np.array_equal(aligned.target_class, aligned.target_class_cnn):
        raise ValueError("CNN output labels or scan identities changed.")
    p = aligned.probability.to_numpy(float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid CNN probabilities.")
    return p


def completed_job(directory):
    path = directory / "completed.json"
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if record.get("job") != directory.name or record.get("trained_from_scratch") is not True:
        raise ValueError("CNN completion identity or scratch-training provenance is invalid.")
    if set(record["output_sha256"]) != {"best.pt", "probabilities.csv", "history.json"}:
        raise ValueError("The completed CNN job is missing required artifacts.")
    verify_hashes({str(directory/name):digest for name,digest in record["output_sha256"].items()})
    return True


def run_worker(protocol, workspace, python, arguments):
    # Preserve the virtual-environment interpreter path instead of resolving its symlink.
    python = Path(python).absolute()
    if not python.is_file():
        raise FileNotFoundError("The CNN Python interpreter is unavailable.")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    root = Path(protocol["root"])
    env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), str(root)])
    subprocess.run([str(python), "-B", str(root / "scripts/run_mri_binary.py"), *arguments,
                    "--workspace", str(workspace)], cwd=root, env=env, check=True)


def finish_stage(workspace, protocol, stage, frame):
    directory = workspace / "stages" / stage["name"]
    completed = directory / "completed.json"
    if completed.exists():
        result = json.loads(completed.read_text())
        verify_hashes({str(directory/name):digest for name,digest in result["artifact_sha256"].items()})
        if result["thresholds"] != json.loads((directory / "thresholds.json").read_text())["values"]:
            raise ValueError("Completed-stage thresholds were modified.")
        return result
    meta, validation, held = (frame.iloc[stage[key]].copy() for key in ("meta", "validation", "held"))
    tables = [pd.read_csv(workspace / "jobs" / job["name"] / "probabilities.csv") for job in stage["jobs"]]
    oof = pd.concat([table.loc[table.role.eq("oof")] for table in tables], ignore_index=True)
    meta_p = aligned_probability(meta, oof)
    validation_p = np.mean([aligned_probability(validation, table.loc[table.role.eq("validation")]) for table in tables], axis=0)
    processor, models = fit_tabular(meta, meta_p, protocol["config"]["xgboost"], stage["seed"])
    valid_scores = predict_tabular(processor, models, validation, validation_p)
    thresholds = {name:select_threshold(validation.target_class, valid_scores[name]) for name in MODELS}
    directory.mkdir(parents=True, exist_ok=True)
    # Persist the chosen thresholds before any outer-held labels are scored.
    write_json(directory / "thresholds.json", dict(source="separate validation participants only", values=thresholds,
               validation_subjects=validation.oasis_id.tolist(), selected_utc=datetime.now(timezone.utc).isoformat()))
    write_json(directory / "preprocessor.json", processor.to_dict())
    for name, model in models.items():
        model.save_model(directory / f"{name}.ubj")
    artifacts = ["thresholds.json", "preprocessor.json", "clinical_only.ubj", "fusion.ubj"]
    result = dict(stage=stage["name"], thresholds=thresholds, meta_subjects=len(meta),
                  validation_subjects=len(validation), outer_held_subjects=len(held))
    if len(held):
        held_p = np.mean([aligned_probability(held, table.loc[table.role.eq("held")]) for table in tables], axis=0)
        scores = predict_tabular(processor, models, held, held_p)
        output = held[KEYS + ["target_class"]].copy()
        output["repeat"] = int(stage["name"].split("_")[1])
        output["fold"] = stage["name"]
        result["metrics"] = {}
        for name in MODELS:
            output[f"{name}_probability"] = scores[name]
            output[f"{name}_prediction"] = (scores[name] >= thresholds[name]).astype(int)
            output[f"{name}_threshold"] = thresholds[name]
            result["metrics"][name] = binary_metrics(held.target_class, scores[name], output[f"{name}_prediction"])
        output.to_csv(directory / "held_predictions.csv", index=False)
        artifacts.append("held_predictions.csv")
    result["artifact_sha256"] = {name:sha256(directory/name) for name in artifacts}
    write_json(completed, result)
    return result


def freeze(workspace, protocol):
    folder = workspace / "frozen"
    if (folder / "model.json").exists():
        if sha256(folder / "model.json") != (folder / "model.sha256").read_text().strip():
            raise ValueError("The frozen model metadata was modified.")
        result = json.loads((folder / "model.json").read_text())
        verify_hashes({str(folder/name):digest for name,digest in result["artifact_sha256"].items()})
        if result["thresholds"] != json.loads((folder / "thresholds.json").read_text())["values"] or result["config"] != protocol["config"]:
            raise ValueError("Frozen thresholds or configuration were modified.")
        if (folder / "excluded_final_subjects.json").read_bytes() != (workspace / "excluded_final_subjects.json").read_bytes():
            raise ValueError("The frozen participant-exclusion registry changed.")
        return result
    stage = next(stage for stage in protocol["stages"] if stage["name"] == "final")
    directory = workspace / "stages/final"
    selected = json.loads((directory / "completed.json").read_text())
    if selected["thresholds"] != json.loads((directory / "thresholds.json").read_text())["values"]:
        raise ValueError("Final validation thresholds disagree with their selection record.")
    folder.mkdir(exist_ok=True)
    names = ["thresholds.json", "preprocessor.json", "clinical_only.ubj", "fusion.ubj"]
    for name in names:
        shutil.copy2(directory/name, folder/name)
    checkpoints = []
    for index, job in enumerate(stage["jobs"]):
        name = f"cnn_{index}.pt"
        shutil.copy2(workspace / "jobs" / job["name"] / "best.pt", folder/name)
        checkpoints.append(name)
    names += checkpoints
    shutil.copy2(workspace / "excluded_final_subjects.json", folder / "excluded_final_subjects.json")
    names.append("excluded_final_subjects.json")
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), thresholds=selected["thresholds"],
                  cnn_checkpoints=checkpoints, class_names=["Non-impaired", "Impaired"],
                  target="0 if CDR = 0; 1 if CDR >= 0.5", clinical_features=list(ALL_CLINICAL_FEATURES),
                  config=protocol["config"], independent_test_evaluated=False,
                  artifact_sha256={name:sha256(folder/name) for name in names})
    write_json(folder / "model.json", result)
    (folder / "model.sha256").write_text(sha256(folder / "model.json") + "\n")
    return result


def run(workspace, cnn_python):
    protocol = read_protocol(workspace)
    frame = pd.read_csv(workspace / "cohort.csv")
    with (workspace / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = json.loads((workspace / "progress.json").read_text())
        if progress.get("state") == "complete":
            verify_hashes({str(workspace/name):digest for name,digest in progress["artifact_sha256"].items()})
            freeze(workspace, protocol)
            return
        for stage in protocol["stages"]:
            done = workspace / "stages" / stage["name"] / "completed.json"
            if not done.exists():
                for job in stage["jobs"]:
                    directory = workspace / "jobs" / job["name"]
                    if not completed_job(directory):
                        if shutil.disk_usage(workspace).free < 4 * 1024**3:
                            raise RuntimeError("At least 4 GiB free disk space is required.")
                        write_json(workspace / "progress.json", dict(state="training", stage=stage["name"], job=job["name"]))
                        try:
                            run_worker(protocol, workspace, cnn_python, ["train-job", "--job", job["name"]])
                        except Exception as error:
                            write_json(workspace / "progress.json", dict(state="failed", stage=stage["name"],
                                       job=job["name"], error=str(error), resumable=True))
                            raise
                        if not completed_job(directory):
                            raise RuntimeError("CNN worker did not produce verified outputs.")
            finish_stage(workspace, protocol, stage, frame)
            if stage["name"] == "final":
                freeze(workspace, protocol)
            # Probabilities and training provenance remain; obsolete fold weights do not accumulate.
            for job in stage["jobs"]:
                (workspace / "jobs" / job["name"] / "best.pt").unlink(missing_ok=True)
        write_json(workspace / "progress.json", dict(state="summarizing", cnn_jobs=protocol["cnn_jobs"]))
        predictions = pd.concat([pd.read_csv(workspace / "stages" / stage["name"] / "held_predictions.csv")
                                 for stage in protocol["stages"] if stage["name"] != "final"], ignore_index=True)
        predictions.to_csv(workspace / "development_predictions.csv", index=False)
        settings = protocol["config"]["evaluation"]
        report = subject_intervals(predictions, MODELS, samples=settings["bootstrap_samples"],
                                   confidence=settings["confidence_level"], seed=protocol["config"]["seed"])
        write_json(workspace / "development_report.json", dict(models=report, primary_model="fusion", final_test_accuracy=None,
                   scope="Repeated subject-level development estimates; not untouched final test results."))
        write_json(workspace / "progress.json", dict(state="complete", cnn_jobs=protocol["cnn_jobs"],
                   final_test_evaluated=False, artifact_sha256={name:sha256(workspace/name) for name in
                   ("development_predictions.csv", "development_report.json", "frozen/model.json", "frozen/model.sha256")}))


def evaluate_once(workspace, manifest, processed_dir, cnn_python):
    protocol = read_protocol(workspace)
    frozen = freeze(workspace, protocol)
    folder = workspace / "frozen"
    ledger = workspace / "final_test_access.json"
    # Exclusive creation prevents selecting another threshold after looking at final results.
    with ledger.open("x") as handle:
        json.dump(dict(state="started", manifest=str(manifest), started_utc=datetime.now(timezone.utc).isoformat()), handle)
    try:
        frame = pd.read_csv(manifest, dtype={"oasis_id": str})
        excluded = set(json.loads((folder / "excluded_final_subjects.json").read_text()))
        if frame.oasis_id.duplicated().any() or frame.relative_path.duplicated().any() or set(frame.oasis_id) & excluded:
            raise ValueError("Final evaluation requires unique participants outside all declared previously used cohorts.")
        frame["target_class"] = binary_labels(frame.cdr_total)
        if set(frame.target_class) != {0, 1}:
            raise ValueError("The fresh final cohort must contain both classes.")
        dates = frame[["scan_days_to_visit", "cdr_days_to_visit"]].to_numpy(float)
        if not np.isfinite(dates).all() or (np.abs(dates[:, 0]-dates[:, 1]) > protocol["config"]["data"]["clinical_lookback_days"]).any():
            raise ValueError("Fresh MRI/reference dates violate the original temporal window.")
        if not frame.mmse.dropna().between(0, 30).all() or np.isinf(frame[list(ALL_CLINICAL_FEATURES)].to_numpy(float)).any():
            raise ValueError("Fresh clinical measurements are outside the accepted input contract.")
        frame["prediction_day"] = dates.max(axis=1)
        for features, column in ((("mmse",), "cdr_days_to_visit"),
                                 (tuple(COGNITIVE_RENAME.values()), "cognitive_source_day"),
                                 (("depression",), "diagnosis_source_day")):
            observed = frame[list(features)].notna().any(axis=1)
            lag = frame.prediction_day - frame[column]
            if not lag.loc[observed].between(0, protocol["config"]["data"]["clinical_lookback_days"]).all():
                raise ValueError("Fresh clinical inputs violate the fixed prediction-time availability rule.")
        for relative in frame.relative_path:
            validate_processed_scan(processed_dir, relative)
        frame["target_label"] = np.where(frame.target_class.eq(1), "Impaired", "Non-impaired")
        frame["split"] = "test"
        output_dir = workspace / "final_test"
        output_dir.mkdir(exist_ok=False)
        frame.to_csv(output_dir / "manifest.csv", index=False)
        matrices = []
        for index, name in enumerate(frozen["cnn_checkpoints"]):
            output = output_dir / f"cnn_{index}.npy"
            run_worker(protocol, workspace, cnn_python, ["predict", "--checkpoint", str(folder/name),
                       "--manifest", str(output_dir/"manifest.csv"), "--processed-dir", str(processed_dir), "--output", str(output)])
            matrices.append(np.load(output))
        from xgboost import XGBClassifier
        processor = TemporalClinicalPreprocessor.from_dict(json.loads((folder / "preprocessor.json").read_text()))
        models = {}
        for name in ("clinical_only", "fusion"):
            model = XGBClassifier()
            model.load_model(folder / f"{name}.ubj")
            models[name] = model
        scores = predict_tabular(processor, models, frame, np.mean(matrices, axis=0))
        predictions = frame[KEYS + ["target_class"]].copy()
        predictions["repeat"] = 0
        for name in MODELS:
            predictions[f"{name}_probability"] = scores[name]
            predictions[f"{name}_prediction"] = (scores[name] >= frozen["thresholds"][name]).astype(int)
        settings = protocol["config"]["evaluation"]
        report = subject_intervals(predictions, MODELS, samples=settings["bootstrap_samples"],
                                   confidence=settings["confidence_level"], seed=protocol["config"]["seed"])
        predictions.to_csv(output_dir / "predictions.csv", index=False)
        write_json(output_dir / "report.json", dict(models=report, primary_model="fusion", thresholds=frozen["thresholds"], threshold_reselected=False))
        write_json(ledger, dict(state="complete", accesses=1, manifest_sha256=sha256(manifest), threshold_reselected=False))
        return report
    except Exception as error:
        write_json(ledger, dict(state="failed_requires_review", error=str(error), automatic_retry_allowed=False))
        raise
