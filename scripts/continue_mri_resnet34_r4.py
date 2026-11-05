#!/usr/bin/env python3
"""Resume the approved full R4 run from its latest compatible checkpoint."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mri.training.data import MRISplitDataset  # noqa: E402
from mri.training.production import (  # noqa: E402
    checkpoint_loadable,
    file_sha256,
    load_production_config,
    run_training,
)
from train_mri_resnet34_r4 import (  # noqa: E402
    EXPECTED_COUNTS,
    EXPECTED_SPLIT_HASH,
    R4_CONFIG,
    _artifact_snapshot,
    preflight,
    write_json,
)


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def checkpoint_metadata(path: Path) -> dict[str, object]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "epoch": int(payload["epoch"]),
        "best_validation_macro_f1": float(payload["best_validation_macro_f1"]),
        "best_validation_epoch": int(payload.get("best_validation_epoch", 0)),
        "epochs_without_improvement": int(payload.get("epochs_without_improvement", 0)),
        "split_identifier_sha256": payload["split_identifier_sha256"],
        "class_mapping": payload["class_mapping"],
        "random_seed": int(payload["random_seed"]),
        "loss_mode": payload["config"]["loss"]["mode"],
        "class_weights": payload["config"]["loss"]["class_weights"],
        "training": payload["config"]["training"],
        "optimizer_state_entries": len(payload["optimizer_state"]["state"]),
        "scheduler_state": _json_safe(payload["scheduler_state"]),
        "amp_scaler_state": _json_safe(payload["amp_scaler_state"]),
        "rng_snapshots_present": {
            name: name in payload for name in (
                "python_rng_state", "numpy_rng_state", "torch_rng_state", "cuda_rng_state_all",
            )
        },
    }


def main() -> None:
    config = load_production_config(R4_CONFIG)
    run_dir = config.output_dir
    report_path = run_dir / "full_run_report.json"
    if report_path.exists():
        raise FileExistsError("The R4 full-run report already exists; refusing to rerun the completed experiment.")

    last_path = run_dir / "last_checkpoint.pt"
    history_path = run_dir / "training_history.json"
    if not last_path.is_file() or not history_path.is_file():
        raise FileNotFoundError("R4 checkpoint/history is missing; refusing to restart from epoch 1.")
    history_before = json.loads(history_path.read_text(encoding="utf-8"))
    before = checkpoint_metadata(last_path)
    resume_epoch = int(before["epoch"])
    if not history_before or int(history_before[-1]["epoch"]) != resume_epoch:
        raise ValueError("R4 checkpoint and history epochs disagree; refusing to resume.")
    if not 2 <= resume_epoch < config.max_epochs:
        raise ValueError(f"Expected an incomplete R4 checkpoint from epoch 2-59, found epoch {resume_epoch}.")
    historical_best = max(history_before, key=lambda record: float(record["validation_macro_f1"]))
    if not np.isclose(float(before["best_validation_macro_f1"]), float(historical_best["validation_macro_f1"]), atol=1e-12):
        raise ValueError("Checkpoint best macro F1 disagrees with R4 history.")
    if before["split_identifier_sha256"] != EXPECTED_SPLIT_HASH or file_sha256(config.split_manifest) != EXPECTED_SPLIT_HASH:
        raise ValueError("R4 split hash is incompatible.")
    if before["class_mapping"] != {"0": "Non-Demented", "1": "Early Impairment", "2": "Dementia"}:
        raise ValueError("R4 class mapping is incompatible.")
    if before["random_seed"] != config.seed or before["loss_mode"] != "weighted_cross_entropy_sample_mean":
        raise ValueError("R4 seed or corrected loss mode is incompatible.")
    if tuple(before["class_weights"]) != config.class_weights or before["training"] != config.raw["training"]:
        raise ValueError("R4 class weights or accumulation configuration is incompatible.")

    checks = preflight(config)
    if checks["split_counts"] != EXPECTED_COUNTS:
        raise ValueError("R4 split counts changed before resume.")
    historical_snapshot = _artifact_snapshot()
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
        "training_validation_accuracy_gap": float(final["train_accuracy"] - final["validation_accuracy"]),
        "resumed_dataset_accesses": accesses,
        "all_losses_finite": all(
            record.get("train_loss_finite", np.isfinite(record["train_loss"]))
            and record.get("validation_loss_finite", np.isfinite(record["validation_loss"]))
            for record in history
        ),
        "all_gradients_finite": all(record["finite_gradients"] for record in history),
        "historical_r1_r2_r3_artifacts_unchanged": historical_snapshot == _artifact_snapshot(),
        "best_checkpoint_load_verified": checkpoint_loadable(
            run_dir / "best_checkpoint.pt", config=config, split_hash=EXPECTED_SPLIT_HASH,
        ),
        "last_checkpoint_metadata": checkpoint_metadata(run_dir / "last_checkpoint.pt"),
        "best_checkpoint_metadata": checkpoint_metadata(run_dir / "best_checkpoint.pt"),
        "test_accesses": 0,
    }
    assert report["historical_r1_r2_r3_artifacts_unchanged"]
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
        "test_accesses": 0,
    }), flush=True)


if __name__ == "__main__":
    main()
