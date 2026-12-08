#!/usr/bin/env python3
"""Resume the approved full R6 batch-2 experiment from its latest checkpoint."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from continue_mri_resnet34_r4 import checkpoint_metadata  # noqa: E402
from mri.training.data import MRISplitDataset  # noqa: E402
from mri.training.production import checkpoint_loadable, file_sha256, load_production_config, run_training  # noqa: E402
from train_mri_resnet34_r4 import EXPECTED_COUNTS, EXPECTED_SPLIT_HASH, write_json  # noqa: E402
from train_mri_resnet34_r6 import R6_CONFIG, historical_snapshot, preflight  # noqa: E402


def main() -> None:
    config = load_production_config(R6_CONFIG)
    run_dir = config.output_dir
    report_path = run_dir / "full_run_report.json"
    if report_path.exists():
        raise FileExistsError("The R6 full-run report already exists; refusing to rerun the completed experiment.")

    last_path = run_dir / "last_checkpoint.pt"
    history_path = run_dir / "training_history.json"
    if not last_path.is_file() or not history_path.is_file():
        raise FileNotFoundError("R6 checkpoint/history is missing; refusing to restart from epoch 1.")
    history_before = json.loads(history_path.read_text(encoding="utf-8"))
    before = checkpoint_metadata(last_path)
    resume_epoch = int(before["epoch"])
    if not history_before or int(history_before[-1]["epoch"]) != resume_epoch:
        raise ValueError("R6 checkpoint and history epochs disagree; refusing to resume.")
    if not 2 <= resume_epoch < config.max_epochs:
        raise ValueError(f"Expected an incomplete R6 checkpoint from epoch 2-59, found epoch {resume_epoch}.")
    historical_best = max(history_before, key=lambda record: float(record["validation_macro_f1"]))
    if not np.isclose(float(before["best_validation_macro_f1"]), float(historical_best["validation_macro_f1"]), atol=1e-12):
        raise ValueError("R6 checkpoint best macro F1 disagrees with history.")
    if int(before["best_validation_epoch"]) != int(historical_best["epoch"]):
        raise ValueError("R6 checkpoint best epoch disagrees with history.")
    if before["split_identifier_sha256"] != EXPECTED_SPLIT_HASH or file_sha256(config.split_manifest) != EXPECTED_SPLIT_HASH:
        raise ValueError("R6 split hash is incompatible.")
    if before["class_mapping"] != {"0": "Non-Demented", "1": "Early Impairment", "2": "Dementia"}:
        raise ValueError("R6 class mapping is incompatible.")
    if before["random_seed"] != 42 or before["loss_mode"] != "weighted_cross_entropy_sample_mean":
        raise ValueError("R6 seed or corrected loss mode is incompatible.")
    if tuple(before["class_weights"]) != (0.605178, 1.126506, 2.174419):
        raise ValueError("R6 class weights are incompatible.")
    expected_training = {
        "physical_batch_size": 2, "gradient_accumulation_steps": 1,
        "effective_batch_size": 2, "amp": True, "max_epochs": 60,
    }
    if before["training"] != expected_training:
        raise ValueError("R6 physical-batch or accumulation configuration is incompatible.")
    if not all(before["rng_snapshots_present"].values()):
        raise ValueError("R6 checkpoint is missing RNG snapshots required for exact continuation.")

    checks = preflight(config)
    if checks["split_counts"] != EXPECTED_COUNTS or checks["expected_optimizer_updates"] != 281:
        raise ValueError("R6 split counts or optimizer-step policy changed before resume.")
    preserved = historical_snapshot()
    write_json(run_dir / "full_resume_preflight.json", {
        "resume_checkpoint": str(last_path),
        "resume_checkpoint_metadata": before,
        "expected_next_epoch": resume_epoch + 1,
        "history_records": len(history_before),
        "history_best_epoch": int(historical_best["epoch"]),
        "history_best_validation_macro_f1": float(historical_best["validation_macro_f1"]),
        "preflight": checks,
    })
    print(json.dumps({
        "resume_verified": True,
        "checkpoint_epoch": resume_epoch,
        "next_epoch": resume_epoch + 1,
        "history_best_epoch": int(historical_best["epoch"]),
        "history_best_validation_macro_f1": float(historical_best["validation_macro_f1"]),
    }), flush=True)

    original_getitem = MRISplitDataset.__getitem__
    reads = {"train": Counter(), "validation": Counter(), "test": Counter()}

    def audited_getitem(dataset, index):
        split = str(dataset.records.iloc[index]["split"])
        if split not in {"train", "validation"}:
            raise RuntimeError("Sealed test access prohibited")
        item = original_getitem(dataset, index)
        reads[split][item["relative_path"]] += 1
        return item

    with patch.object(MRISplitDataset, "__getitem__", audited_getitem):
        result = run_training(config, epochs=config.max_epochs, resume_path=last_path)

    final_epoch = int(result["history"][-1]["epoch"])
    resumed_epochs = final_epoch - resume_epoch
    accesses = {
        name: {
            "total": sum(counter.values()),
            "unique_paths": len(counter),
            "reads_per_path": sorted(set(counter.values())),
        }
        for name, counter in reads.items()
    }
    assert accesses["train"] == {
        "total": 561 * resumed_epochs, "unique_paths": 561, "reads_per_path": [resumed_epochs],
    }
    assert accesses["validation"] == {
        "total": 120 * resumed_epochs, "unique_paths": 120, "reads_per_path": [resumed_epochs],
    }
    assert accesses["test"] == {"total": 0, "unique_paths": 0, "reads_per_path": []}

    history = result["history"]
    best = max(history, key=lambda record: float(record["validation_macro_f1"]))
    final = history[-1]
    lr_changes = [
        {"epoch": int(record["epoch"]), "from": float(previous["learning_rate"]), "to": float(record["learning_rate"])}
        for previous, record in zip(history, history[1:])
        if float(record["learning_rate"]) != float(previous["learning_rate"])
    ]
    best_counts = np.asarray(best["validation_confusion_matrix"]).sum(axis=0).astype(int).tolist()
    report = {
        **result,
        "resume_checkpoint_epoch": resume_epoch,
        "expected_resume_start_epoch": resume_epoch + 1,
        "total_epochs_completed": final_epoch,
        "best_epoch_record": best,
        "final_epoch_record": final,
        "best_epoch_predicted_class_counts": best_counts,
        "best_epoch_all_classes_predicted": all(count > 0 for count in best_counts),
        "best_epoch_all_classes_nonzero_recall": all(
            metrics["recall"] > 0 for metrics in best["validation_per_class"].values()
        ),
        "lr_changes": lr_changes,
        "total_runtime_seconds": float(sum(record["epoch_runtime_seconds"] for record in history)),
        "peak_gpu_memory_bytes": int(max(record["peak_gpu_memory_bytes"] for record in history)),
        "peak_gpu_reserved_bytes": int(max(record["peak_gpu_reserved_bytes"] for record in history)),
        "training_validation_accuracy_gap": float(final["train_accuracy"] - final["validation_accuracy"]),
        "resumed_dataset_accesses": accesses,
        "all_losses_finite": all(
            record.get("train_loss_finite", np.isfinite(record["train_loss"]))
            and record.get("validation_loss_finite", np.isfinite(record["validation_loss"]))
            for record in history
        ),
        "all_gradients_finite": all(record["finite_gradients"] for record in history),
        "historical_r1_r2_r3_r4_r5_artifacts_unchanged": preserved == historical_snapshot(),
        "best_checkpoint_load_verified": checkpoint_loadable(
            run_dir / "best_checkpoint.pt", config=config, split_hash=EXPECTED_SPLIT_HASH,
        ),
        "last_checkpoint_metadata": checkpoint_metadata(run_dir / "last_checkpoint.pt"),
        "best_checkpoint_metadata": checkpoint_metadata(run_dir / "best_checkpoint.pt"),
        "test_accesses": 0,
    }
    assert report["historical_r1_r2_r3_r4_r5_artifacts_unchanged"]
    assert report["all_losses_finite"] and report["all_gradients_finite"]
    assert report["last_checkpoint_metadata"]["epoch"] == final_epoch
    assert report["best_checkpoint_metadata"]["epoch"] == int(best["epoch"])
    write_json(report_path, report)
    print(json.dumps({
        "completed": True,
        "final_epoch": final_epoch,
        "stopped_early": result["stopped_early"],
        "best_epoch": int(best["epoch"]),
        "best_validation_macro_f1": float(best["validation_macro_f1"]),
        "peak_gpu_allocated_bytes": report["peak_gpu_memory_bytes"],
        "peak_gpu_reserved_bytes": report["peak_gpu_reserved_bytes"],
        "test_accesses": 0,
    }), flush=True)


if __name__ == "__main__":
    main()
