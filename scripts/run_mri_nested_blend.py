#!/usr/bin/env python3
"""Prepare/run/resume fresh nested MRI + clinical blending outside the repo."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from mri.fusion.clinical import file_sha256
from mri.fusion.nested_blend import (
    CLASSES, MRI_COLUMNS, PROBABILITY_COLUMNS, atomic_json, blend_probabilities,
    build_nested_plan, external_workspace, fit_clinical, freeze_artifacts, metrics,
    predict_clinical, probability_matrix, promotion_gate, select_blend,
    validate_development, verify_hashes,
)
from mri.fusion.temporal_matching import rebuild_development_clinical

DEFAULT_CONFIG = ROOT / "configs/mri_clinical_nested_blend_v2.yaml"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def source_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def status(workspace: Path, **values) -> None:
    atomic_json(workspace / "progress.json", dict(updated_at_utc=now(), **values))
    print(json.dumps(values), flush=True)


def prepare(workspace: Path, config_path: Path, exclusion_manifests: list[Path] | None = None) -> None:
    if (workspace / "protocol.json").exists():
        protocol = json.loads((workspace / "protocol.json").read_text())
        verify_hashes(protocol["input_sha256"])
        verify_hashes(protocol["generated_input_sha256"])
        return
    if workspace.exists() and any(workspace.iterdir()):
        raise FileExistsError("New run workspace is not empty and has no protocol.")
    config = yaml.safe_load(config_path.read_text())
    if config["experiment"]["name"] != "mri_clinical_nested_blend_v2":
        raise ValueError("Unexpected nested blend protocol.")
    development_path = source_path(config["data"]["development_manifest"])
    original_path = source_path(config["data"]["original_split"])
    all_development = pd.read_csv(development_path)
    development = all_development.loc[all_development.split.eq("train")].copy()
    original = pd.read_csv(original_path)
    validate_development(development, original, config["protocol"]["development_subjects"])
    input_paths = [config_path, development_path, original_path,
                   source_path(config["data"]["cognitive"]), source_path(config["data"]["diagnoses"]),
                   source_path(config["training"]["base_config"]),
                   ROOT / "src/mri/fusion/temporal_matching.py",
                   ROOT / "src/mri/fusion/nested_blend.py", Path(__file__).resolve(),
                   ROOT / "src/mri/training/production.py", ROOT / "src/mri/training/models.py",
                   ROOT / "src/mri/training/data.py", ROOT / "src/mri/fusion/preprocessing.py",
                   ROOT / "configs/mri_preprocessing.yaml",
                   source_path(config["data"]["processed_dir"]) / "preprocessing_report.json"]
    # Hash historical locked artifacts to verify this run cannot silently replace them.
    historical = ROOT / "data/processed/.training_runs"
    input_paths += [historical / "resnet34_r4_corrected_weighted_ce/best_checkpoint.pt",
                    historical / "mri_clinical_late_fusion_nested_cv/locked_non_mmse_model.joblib",
                    historical / "mri_clinical_late_fusion_nested_cv/model_lock.json"]
    exclusion_manifests = [p.resolve() for p in (exclusion_manifests or [])]
    input_paths += exclusion_manifests
    hashes = {str(p.resolve()): file_sha256(p) for p in input_paths}
    rebuilt, provenance, audit = rebuild_development_clinical(
        development, pd.read_csv(source_path(config["data"]["cognitive"]), low_memory=False),
        pd.read_csv(source_path(config["data"]["diagnoses"]), low_memory=False),
        maximum_days=config["clinical"]["maximum_prior_days"])
    training = config["training"]
    plan = build_nested_plan(rebuilt, seed=config["experiment"]["seed"],
                             outer_folds=training["outer_folds"], inner_folds=training["inner_folds"],
                             validation_fraction=training["checkpoint_validation_fraction"])
    workspace.mkdir(parents=True, exist_ok=True)
    rebuilt = plan.pop("ordered")
    rebuilt.to_csv(workspace / "development_clinical.csv", index=False)
    provenance.to_csv(workspace / "clinical_measurement_provenance.csv", index=False)
    atomic_json(workspace / "clinical_matching_audit.json", audit)
    generated = [workspace / "development_clinical.csv", workspace / "clinical_measurement_provenance.csv",
                 workspace / "clinical_matching_audit.json"]
    stages, jobs = [], []
    for stage in plan["stages"]:
        stage_record = {k: v for k, v in stage.items() if k != "jobs"}
        stage_record["job_ids"] = []
        for job in stage["jobs"]:
            directory = workspace / "jobs" / job["job_id"]
            directory.mkdir(parents=True)
            manifest_files = {}
            for kind in ["training", "inner_held", "outer_held"]:
                manifest = job[kind].copy()
                if kind != "training":
                    manifest["split"] = "validation"
                path = directory / f"{kind}.csv"
                manifest.to_csv(path, index=False)
                generated.append(path)
                manifest_files[kind] = str(path)
            record = dict(job_id=job["job_id"], seed=job["seed"], stage=stage["name"],
                          manifests=manifest_files, inner_fit_subjects=job["inner_fit_subjects"])
            atomic_json(directory / "job.json", record)
            generated.append(directory / "job.json")
            jobs.append(record)
            stage_record["job_ids"].append(job["job_id"])
        stages.append(stage_record)
    # Identity only: held-out labels are not copied into development inputs.
    excluded = sorted(original.loc[~original.split.eq("train"), "oasis_id"].astype(str))
    for path in exclusion_manifests:
        prior = pd.read_csv(path)
        if "oasis_id" not in prior or prior.oasis_id.isna().any():
            raise ValueError("Prior evaluation manifest must have explicit subject identities.")
        excluded.extend(prior.oasis_id.astype(str))
    excluded = sorted(set(excluded))
    atomic_json(workspace / "protocol.json", dict(
        version=2, recorded_at_utc=now(), config=config, input_sha256=hashes,
        generated_input_sha256={str(p): file_sha256(p) for p in generated},
        stages=stages, jobs=jobs, excluded_original_subjects=excluded,
        development_records=len(rebuilt), expected_cnn_jobs=len(jobs),
        original_validation_and_test_accesses=0,
        outer_evaluation="Fresh independent inner CNNs and clinical models for each outer fold.",
        final_model="Three fresh final cross-fit CNNs averaged at inference plus one development-fitted clinical model.",
        claim="Nested development estimate of the fixed selection procedure; untouched external evaluation still required.",
        failure_policy="Never freeze or promote a model that fails the prespecified development gate."))
    status(workspace, state="prepared", expected_cnn_jobs=len(jobs), completed_cnn_jobs=0,
           clinical_observed=audit["cognitive_observed"], development_subjects=len(rebuilt))


def job_config(protocol: dict, job: dict, workspace: Path):
    from mri.training.production import load_production_config
    from mri.training.data import calculate_class_weights
    base = load_production_config(source_path(protocol["config"]["training"]["base_config"]))
    manifest = Path(job["manifests"]["training"])
    rows = pd.read_csv(manifest)
    weights = tuple(float(v) for v in calculate_class_weights(rows.loc[rows.split.eq("train"), "target_class"].to_numpy(int)))
    raw = copy.deepcopy(base.raw)
    directory = workspace / "jobs" / job["job_id"]
    raw["experiment"] = dict(name=job["job_id"], output_dir=str(directory), random_seed=job["seed"])
    raw["data"]["split_manifest"] = str(manifest)
    raw["loss"]["class_weights"] = list(weights)
    raw["nested_blend_contract"] = dict(protocol_version=2, initialization="from_scratch",
                                        stage=job["stage"], original_held_out_prohibited=True)
    return replace(base, raw=raw, output_dir=directory, split_manifest=manifest,
                   seed=job["seed"], class_weights=weights)


def completed_job(workspace: Path, job: dict) -> bool:
    report = workspace / "jobs" / job["job_id"] / "completed.json"
    if not report.exists():
        return False
    saved = json.loads(report.read_text())
    if saved["job_id"] != job["job_id"]:
        raise ValueError("Completed nested job identity mismatch.")
    verify_hashes(saved["output_sha256"])
    return True


def worker(workspace: Path, job_id: str) -> None:
    import torch
    from mri.training.production import run_training
    from mri.training.models import build_model
    from mri.training.data import MRISplitDataset, build_transforms, create_dataloader
    from monai.utils import set_determinism
    protocol = json.loads((workspace / "protocol.json").read_text())
    verify_hashes(protocol["input_sha256"])
    verify_hashes(protocol["generated_input_sha256"])
    job = next(j for j in protocol["jobs"] if j["job_id"] == job_id)
    directory = workspace / "jobs" / job_id
    with (directory / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if completed_job(workspace, job):
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run the training command with GPU access.")
        if shutil.disk_usage(workspace).free < 4 * 1024**3:
            raise RuntimeError("Less than 4 GiB free; refusing another nested training job.")
        set_determinism(seed=job["seed"])
        torch.set_num_threads(2)
        config = job_config(protocol, job, workspace)
        result_path = directory / "training_result.json"
        last = directory / "last_checkpoint.pt"
        cap = protocol["config"]["training"]["max_epochs"]
        if not result_path.exists():
            # A process can be interrupted after its final epoch but before its
            # summary. Do not accidentally train beyond completed early stopping.
            done_state = None
            if last.exists():
                state = torch.load(last, map_location="cpu", weights_only=False)
                if state["config"] != config.raw or state["split_identifier_sha256"] != file_sha256(config.split_manifest):
                    raise ValueError("Nested resume state/config mismatch.")
                if state["epoch"] >= cap or state["epochs_without_improvement"] >= config.early_stopping_patience:
                    done_state = dict(best_validation_epoch=state["best_validation_epoch"],
                                      best_validation_macro_f1=state["best_validation_macro_f1"],
                                      stopped_early=state["epoch"] < cap, recovered_completed_state=True)
                del state
            result = done_state or run_training(config, epochs=cap, resume_path=last if last.exists() else None)
            atomic_json(result_path, {k: v for k, v in result.items() if k != "history"})
        payload = torch.load(directory / "best_checkpoint.pt", map_location="cpu", weights_only=False)
        if payload["config"] != config.raw or payload["class_mapping"] != CLASSES or payload["split_identifier_sha256"] != file_sha256(config.split_manifest):
            raise ValueError("Selected nested checkpoint provenance mismatch.")
        trained_subjects = set(pd.read_csv(config.split_manifest).oasis_id)
        model = build_model(config.model_name).to("cuda")
        model.load_state_dict(payload["model_state"])
        model.eval()
        output_paths = [result_path]
        with torch.inference_mode():
            for kind in ["inner_held", "outer_held"]:
                path = Path(job["manifests"][kind])
                rows = pd.read_csv(path)
                if rows.empty:
                    continue
                if trained_subjects & set(rows.oasis_id):
                    raise ValueError("A nested CNN prediction subject entered its fitting or selection set.")
                dataset = MRISplitDataset(path, config.processed_dir, split="validation", transform=build_transforms(training=False))
                probabilities = []
                for batch in create_dataloader(dataset, batch_size=1, num_workers=0, shuffle=False):
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.amp):
                        logits = model(batch["image"].to("cuda"))
                    probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
                values = np.concatenate(probabilities)
                if not np.isfinite(values).all() or not np.allclose(values.sum(axis=1), 1, atol=1e-5):
                    raise RuntimeError("Invalid fresh nested CNN predictions.")
                out = dataset.records[["oasis_id", "relative_path"]].copy()
                out[PROBABILITY_COLUMNS] = values
                destination = directory / f"{kind}_probabilities.csv"
                temp = destination.with_suffix(".csv.tmp")
                out.to_csv(temp, index=False)
                temp.replace(destination)
                output_paths.append(destination)
        if job["stage"] == "final":
            destination = directory / "inference_weights.pt"
            torch.save(dict(model_state=payload["model_state"], class_mapping=CLASSES,
                            model_name=config.model_name, selected_epoch=payload["epoch"],
                            training_manifest_sha256=file_sha256(config.split_manifest)), destination)
            output_paths.append(destination)
        atomic_json(directory / "completed.json", dict(job_id=job_id, completed_at_utc=now(),
                    selected_checkpoint_sha256=file_sha256(directory / "best_checkpoint.pt"),
                    selected_epoch=payload["epoch"],
                    output_sha256={str(p): file_sha256(p) for p in output_paths},
                    original_validation_and_test_accesses=0))
        # Only checkpoint files generated by THIS new completed job are removed.
        # Final inference weights and provenance remain; originals are read-only.
        for name in ["best_checkpoint.pt", "last_checkpoint.pt"]:
            (directory / name).unlink(missing_ok=True)


def stage_result(workspace: Path, protocol: dict, stage: dict, cohort: pd.DataFrame) -> tuple[dict, list[Path]]:
    fit = cohort.loc[cohort.oasis_id.isin(stage["fit_subjects"])].copy().reset_index(drop=True)
    held = cohort.loc[cohort.oasis_id.isin(stage["held_subjects"])].copy().reset_index(drop=True)
    inner_predictions, clinical_predictions, outer_predictions = [], [], []
    parameters = protocol["config"]["blend"]["clinical_classifier"]
    for job_id in stage["job_ids"]:
        job = next(j for j in protocol["jobs"] if j["job_id"] == job_id)
        if not completed_job(workspace, job):
            raise RuntimeError("Incomplete nested stage.")
        directory = workspace / "jobs" / job_id
        pred = pd.read_csv(directory / "inner_held_probabilities.csv")
        inner_fit = fit.loc[fit.oasis_id.isin(job["inner_fit_subjects"])].copy()
        inner_held = fit.loc[fit.oasis_id.isin(pred.oasis_id)].copy()
        if set(inner_fit.oasis_id) & set(inner_held.oasis_id) or set(inner_fit.oasis_id) | set(inner_held.oasis_id) != set(fit.oasis_id):
            raise ValueError("Clinical inner partitions no longer match the nested CNN fold.")
        artifact = fit_clinical(inner_fit, parameters, job["seed"])
        clin = inner_held[["oasis_id", "relative_path"]].copy()
        clin[PROBABILITY_COLUMNS] = predict_clinical(artifact, inner_held)
        clinical_predictions.append(clin)
        inner_predictions.append(pred)
        if not held.empty:
            outer_predictions.append(probability_matrix(held, pd.read_csv(directory / "outer_held_probabilities.csv")))
    mri_oof = probability_matrix(fit, pd.concat(inner_predictions, ignore_index=True))
    clinical_oof = probability_matrix(fit, pd.concat(clinical_predictions, ignore_index=True))
    selected = select_blend(fit, mri_oof, clinical_oof, protocol["config"]["blend"]["clinical_weights"])
    stage_dir = workspace / "stages" / stage["name"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    selection_path = stage_dir / "selection_before_outer_predictions.json"
    atomic_json(selection_path, selected)
    if held.empty:
        import joblib
        final_artifact = fit_clinical(fit, parameters, protocol["config"]["experiment"]["seed"])
        destination = stage_dir / "clinical_model.joblib"
        joblib.dump(final_artifact, destination)
        return selected, [selection_path, destination]
    mri = np.mean(outer_predictions, axis=0)
    artifact = fit_clinical(fit, parameters, protocol["config"]["experiment"]["seed"])
    clinical = predict_clinical(artifact, held)
    fusion = blend_probabilities(mri, clinical, held, selected["selected"]["clinical_weight"])
    out = held[["oasis_id", "relative_path", "target_class"]].copy()
    out[[f"mri_{c}" for c in range(3)]] = mri
    out[[f"fusion_{c}" for c in range(3)]] = fusion
    destination = stage_dir / "outer_predictions.csv"
    out.to_csv(destination, index=False)
    report = dict(stage=stage["name"], selected=selected["selected"], subjects=len(held),
                  mri_only=metrics(held.target_class.to_numpy(int), mri),
                  fusion=metrics(held.target_class.to_numpy(int), fusion))
    atomic_json(stage_dir / "report.json", report)
    return report, [selection_path, destination, stage_dir / "report.json"]


def run(workspace: Path) -> None:
    protocol = json.loads((workspace / "protocol.json").read_text())
    verify_hashes(protocol["input_sha256"])
    verify_hashes(protocol["generated_input_sha256"])
    if (workspace / "frozen_model.json").exists() or (workspace / "rejected_model.json").exists():
        print('This run already has a final decision; refusing to repeat evaluation.', flush=True)
        return
    cohort = pd.read_csv(workspace / "development_clinical.csv")
    artifacts = [workspace / "protocol.json", workspace / "development_clinical.csv"]
    with (workspace / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage_reports = []
        for stage in protocol["stages"]:
            if stage["name"] == "final":
                predictions = pd.concat([pd.read_csv(workspace / "stages" / s["stage"] / "outer_predictions.csv")
                                         for s in stage_reports], ignore_index=True)
                if len(predictions) != len(cohort) or predictions.oasis_id.duplicated().any() or set(predictions.oasis_id) != set(cohort.oasis_id):
                    raise ValueError("Outer folds did not evaluate each development participant exactly once.")
                y = predictions.target_class.to_numpy(int)
                nested = dict(version=2, subjects=len(predictions), outer_folds=stage_reports,
                              mri_only=metrics(y, predictions[[f"mri_{c}" for c in range(3)]].to_numpy()),
                              fusion=metrics(y, predictions[[f"fusion_{c}" for c in range(3)]].to_numpy()),
                              original_validation_accesses=0, original_test_accesses=0,
                              claim="Nested development estimate; not external or clinical validation.")
                nested["promotion_gate"] = promotion_gate(nested["mri_only"], nested["fusion"])
                atomic_json(workspace / "nested_validation_report.json", nested)
                artifacts.append(workspace / "nested_validation_report.json")
                verify_hashes(protocol["input_sha256"])
                if not nested["promotion_gate"]["passed"]:
                    atomic_json(workspace / "rejected_model.json", dict(reason="Prespecified development promotion gate failed.",
                                                                       nested_validation=nested))
                    status(workspace, state="complete_not_promoted", promotion_gate=nested["promotion_gate"])
                    return
            for job_id in stage["job_ids"]:
                job = next(j for j in protocol["jobs"] if j["job_id"] == job_id)
                if completed_job(workspace, job):
                    continue
                status(workspace, state="training", current_job=job_id,
                       completed_cnn_jobs=sum(completed_job(workspace, j) for j in protocol["jobs"]),
                       expected_cnn_jobs=protocol["expected_cnn_jobs"])
                command = [sys.executable, "-B", str(Path(__file__).resolve()), "run", "--workspace", str(workspace), "--worker", job_id]
                subprocess.run(command, cwd=ROOT, check=True)
            with threadpool_limits(limits=2):
                result, paths = stage_result(workspace, protocol, stage, cohort)
            artifacts.extend(paths)
            if stage["name"] != "final":
                stage_reports.append(result)
                status(workspace, state="outer_fold_complete", stage=stage["name"], metrics=result)
            else:
                weights = [workspace / "jobs" / j / "inference_weights.pt" for j in stage["job_ids"]]
                artifacts.extend(weights)
                artifacts.extend(workspace / "jobs" / j / "completed.json" for j in stage["job_ids"])
                if result["selected"]["clinical_weight"] <= 0:
                    atomic_json(workspace / "rejected_model.json", dict(reason="Final development selection chose MRI-only."))
                    status(workspace, state="complete_not_promoted", reason="Final selection chose MRI-only.")
                    return
                path = freeze_artifacts(workspace, artifact_paths=artifacts, selection=result,
                                        nested_report=nested, development=cohort,
                                        input_hashes=protocol["input_sha256"])
                status(workspace, state="frozen_pending_untouched_external_evaluation", frozen_model=str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "status"])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--exclude-cohort", type=Path, action="append", default=[],
                        help="Previously evaluated cohort manifest; identities barred from future external evaluation.")
    parser.add_argument("--background", action="store_true", help="Launch a durable logged training process.")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    workspace = external_workspace(args.workspace, ROOT)
    if args.command == "status":
        if not (workspace / "progress.json").exists():
            print("Not prepared.")
            return
        progress = json.loads((workspace / "progress.json").read_text())
        if progress.get("current_job"):
            history = workspace / "jobs" / progress["current_job"] / "training_history.json"
            if history.exists():
                try:
                    records = json.loads(history.read_text())
                    progress["current_training_epoch"] = records[-1]["epoch"]
                    progress["last_epoch_seconds"] = records[-1]["epoch_runtime_seconds"]
                except (json.JSONDecodeError, IndexError):
                    progress["history_update_in_progress"] = True
        process = workspace / "process.json"
        if process.exists():
            pid = json.loads(process.read_text())["pid"]
            try:
                os.kill(pid, 0)
                progress["runner_process_exists"] = True
            except ProcessLookupError:
                progress["runner_process_exists"] = False
        print(json.dumps(progress, indent=2))
        return
    if args.worker:
        worker(workspace, args.worker)
        return
    prepare(workspace, args.config.resolve(), args.exclude_cohort)
    if args.command == "run":
        if args.background:
            with (workspace / "launcher.lock").open("w") as launch_lock:
                fcntl.flock(launch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                process_path = workspace / "process.json"
                if process_path.exists():
                    pid = json.loads(process_path.read_text())["pid"]
                    # Verify command identity as well as PID to avoid treating a
                    # recycled PID as this run, or starting a duplicate process.
                    cmdline = Path(f"/proc/{pid}/cmdline")
                    if cmdline.exists() and str(workspace).encode() in cmdline.read_bytes():
                        raise RuntimeError(f"This training runner is already active (PID {pid}).")
                with (workspace / "training.log").open("a") as log:
                    process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()),
                                                "run", "--workspace", str(workspace)], cwd=ROOT,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                atomic_json(process_path, dict(pid=process.pid, launched_at_utc=now(),
                                               log=str(workspace / "training.log")))
                print(f"Training launched: PID {process.pid}; log {workspace / 'training.log'}", flush=True)
            return
        try:
            run(workspace)
        except Exception as error:
            status(workspace, state="stopped_with_error", error_type=type(error).__name__, error=str(error))
            raise


if __name__ == "__main__":
    main()
