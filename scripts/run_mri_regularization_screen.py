#!/usr/bin/env python3
"""Prepare, run and resume three matched from-scratch ResNet34 trials."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import pandas as pd
import yaml
from mri.fusion.nested_blend import atomic_json, external_workspace, verify_hashes
from mri.training.production import file_sha256
from mri.training.regularization import run_trial, training_partition, trial_config, validate_trial_plan


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def prepare(workspace: Path, config_path: Path, frozen_bundle: Path) -> None:
    if (workspace / "protocol.json").exists():
        saved = json.loads((workspace / "protocol.json").read_text())
        verify_hashes(saved["protected_input_sha256"])
        verify_hashes(saved["generated_input_sha256"])
        return
    if workspace.exists() and any(workspace.iterdir()):
        raise FileExistsError("Incomplete preparation exists; use a fresh external workspace.")
    config = yaml.safe_load(config_path.read_text())
    validate_trial_plan(config)
    from mri.fusion.nested_blend import load_frozen_bundle
    load_frozen_bundle(frozen_bundle, set())
    original_path = ROOT / "data/manifests/mri_training_split.csv"
    original = pd.read_csv(original_path)
    partition = training_partition(original, seed=config["experiment"]["split_seed"],
                                   expected=config["experiment"]["original_training_subjects"])
    sources = [config_path, Path(__file__).resolve(), original_path,
               ROOT / config["training"]["base_config"],
               ROOT / "src/mri/training/regularization.py", ROOT / "src/mri/training/production.py",
               ROOT / "src/mri/training/data.py", ROOT / "src/mri/training/models.py",
               ROOT / "data/processed/preprocessing_report.json", frozen_bundle / "frozen_model.json"]
    frozen = json.loads((frozen_bundle / "frozen_model.json").read_text())
    sources += [frozen_bundle / relative for relative in frozen["artifact_sha256"]]
    sources = list(dict.fromkeys(p.resolve() for p in sources))
    protected = {str(p): file_sha256(p) for p in sources}
    workspace.mkdir(parents=True, exist_ok=True)
    partition_path = workspace / "development_partition.csv"
    partition.to_csv(partition_path, index=False)
    effective = []
    for trial in config["trials"]:
        directory = workspace / trial["name"]
        directory.mkdir()
        validated = trial_config(ROOT / config["training"]["base_config"], partition_path, directory,
                                 trial, config["experiment"]["initialization_seed"])
        path = directory / "effective_config.json"
        atomic_json(path, validated.raw)
        effective.append(path)
    atomic_json(workspace / "protocol.json", dict(
        recorded_at_utc=utc_now(), config=config, frozen_bundle=str(frozen_bundle),
        protected_input_sha256=protected,
        generated_input_sha256={str(p): file_sha256(p) for p in [partition_path, *effective]},
        training_subjects=int(partition.split.eq("train").sum()),
        development_validation_subjects=int(partition.split.eq("validation").sum()),
        original_held_out_ids=sorted(original.loc[~original.split.eq("train"), "oasis_id"].astype(str)),
        selection="Maximum validation macro-F1 per trial; report accuracy and Dementia recall alongside.",
        promotion="No automatic promotion or test access; confirmation on additional folds required.",
        randomness="Identical initial tensor hash, separate matched shuffle and augmentation RNG streams.",
        artifact_policy="All outputs outside codebase; existing frozen bundle unchanged."))
    atomic_json(workspace / "progress.json", dict(state="prepared", completed_trials=0, total_trials=3))


def validate_completed(workspace: Path, name: str):
    path = workspace / name / "result.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    if report["trial"] != name:
        raise ValueError("Completed trial identity mismatch.")
    for checkpoint, key in [("best_checkpoint.pt", "best_checkpoint_sha256"), ("last_checkpoint.pt", "last_checkpoint_sha256")]:
        if file_sha256(workspace / name / checkpoint) != report[key]:
            raise ValueError("Completed checkpoint digest mismatch.")
    return report


def worker(workspace: Path, name: str):
    protocol = json.loads((workspace / "protocol.json").read_text())
    verify_hashes(protocol["protected_input_sha256"])
    verify_hashes(protocol["generated_input_sha256"])
    trial = next(t for t in protocol["config"]["trials"] if t["name"] == name)
    with (workspace / name / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if validate_completed(workspace, name):
            return
        if shutil.disk_usage(workspace).free < 4 * 1024**3:
            raise RuntimeError("At least 4 GiB free is required before starting a trial.")
        baseline = validate_completed(workspace, "baseline")
        expected = None if name == "baseline" else baseline["initialization_sha256"]
        config = trial_config(ROOT / protocol["config"]["training"]["base_config"],
                              workspace / "development_partition.csv", workspace / name, trial,
                              protocol["config"]["experiment"]["initialization_seed"])
        report = run_trial(config, expected_initialization=expected)
        verify_hashes(protocol["protected_input_sha256"])
        atomic_json(workspace / name / "result.json", report)


def run(workspace: Path):
    protocol = json.loads((workspace / "protocol.json").read_text())
    verify_hashes(protocol["protected_input_sha256"])
    verify_hashes(protocol["generated_input_sha256"])
    with (workspace / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (workspace / "comparison_report.json").exists():
            print("Comparison already complete; refusing repeated model selection.", flush=True)
            return
        for trial in protocol["config"]["trials"]:
            if validate_completed(workspace, trial["name"]):
                continue
            progress = dict(updated_at_utc=utc_now(), state="training", current_trial=trial["name"],
                            completed_trials=sum((workspace / t["name"] / "result.json").exists()
                                                 for t in protocol["config"]["trials"]), total_trials=3)
            atomic_json(workspace / "progress.json", progress)
            print(json.dumps(progress), flush=True)
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "run", "--workspace", str(workspace),
                            "--worker", trial["name"]], cwd=ROOT, check=True)
        reports = [validate_completed(workspace, t["name"]) for t in protocol["config"]["trials"]]
        if len({r["initialization_sha256"] for r in reports}) != 1:
            raise ValueError("Initial random weights differed between matched trials.")
        baseline = reports[0]["selected_metrics"]
        comparison = []
        for report in reports:
            m = report["selected_metrics"]
            dementia = m["validation_per_class"]["Dementia"]["recall"]
            promising = (m["validation_accuracy"] > baseline["validation_accuracy"] and
                         m["validation_macro_f1"] > baseline["validation_macro_f1"] and
                         dementia >= baseline["validation_per_class"]["Dementia"]["recall"])
            comparison.append(dict(trial=report["trial"], weight_decay=report["weight_decay"],
                                   dropout=report["classifier_dropout"], epoch=report["best_validation_epoch"],
                                   accuracy=m["validation_accuracy"], macro_f1=m["validation_macro_f1"],
                                   dementia_recall=dementia, promising_for_confirmation=promising))
        verify_hashes(protocol["protected_input_sha256"])
        atomic_json(workspace / "comparison_report.json", dict(
            completed_at_utc=utc_now(), trials=comparison, identical_random_initialization=True,
            original_validation_accesses=0, original_test_accesses=0, pretrained_weights_used=False,
            frozen_model_changed=False, promoted=False,
            claim="Single development-partition screening only; additional folds required."))
        atomic_json(workspace / "progress.json", dict(updated_at_utc=utc_now(), state="comparison_complete",
                                                      completed_trials=3, total_trials=3, promoted=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "status"])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mri_resnet34_regularization_screen.yaml")
    parser.add_argument("--frozen-bundle", type=Path)
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    workspace = external_workspace(args.workspace, ROOT)
    if args.command == "status":
        progress = json.loads((workspace / "progress.json").read_text())
        if progress.get("current_trial"):
            path = workspace / progress["current_trial"] / "training_history.json"
            if path.exists():
                try:
                    history = json.loads(path.read_text())
                    progress.update(current_epoch=history[-1]["epoch"], last_epoch_seconds=history[-1]["epoch_runtime_seconds"])
                except (json.JSONDecodeError, IndexError):
                    progress["history_update_in_progress"] = True
        if (workspace / "process.json").exists():
            pid = json.loads((workspace / "process.json").read_text())["pid"]
            path = Path(f"/proc/{pid}/cmdline")
            progress["runner_alive"] = path.exists() and str(workspace).encode() in path.read_bytes()
        print(json.dumps(progress, indent=2))
        return
    if args.worker:
        worker(workspace, args.worker)
        return
    if not (workspace / "protocol.json").exists() and args.frozen_bundle is None:
        parser.error("--frozen-bundle is required when preparing a new run.")
    prepare(workspace, args.config.resolve(), args.frozen_bundle)
    if args.command == "run":
        if args.background:
            with (workspace / "launcher.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if (workspace / "process.json").exists():
                    pid = json.loads((workspace / "process.json").read_text())["pid"]
                    path = Path(f"/proc/{pid}/cmdline")
                    if path.exists() and str(workspace).encode() in path.read_bytes():
                        raise RuntimeError("This experiment runner is already active.")
                with (workspace / "training.log").open("a") as log:
                    process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "run",
                                                "--workspace", str(workspace)], cwd=ROOT, stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                atomic_json(workspace / "process.json", dict(pid=process.pid, launched_at_utc=utc_now()))
                print(f"Training launched: PID {process.pid}; log {workspace / 'training.log'}")
            return
        try:
            run(workspace)
        except Exception as error:
            atomic_json(workspace / "progress.json", dict(updated_at_utc=utc_now(), state="stopped_with_error", error=str(error)))
            raise


if __name__ == "__main__":
    main()
