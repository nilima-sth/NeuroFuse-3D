#!/usr/bin/env python3
"""Evaluate the validation-frozen DenseNet checkpoint on MRI test exactly once."""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri.training.data import MRISplitDataset, build_transforms  # noqa: E402
from mri.training.models import build_model  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    file_sha256,
    load_production_config,
    loader_for_split,
    set_training_seed,
    validate_one_epoch,
)


NAME = "densenet121_corrected_weighted_ce"
CONFIG = ROOT / "configs/mri_densenet121_corrected_weighted_ce.yaml"
RUN_DIR = ROOT / "data/processed/.training_runs" / NAME
CHECKPOINT = RUN_DIR / "best_checkpoint.pt"
SELECTION = RUN_DIR / "frozen_validation_selection.json"
FINAL_REPORT = RUN_DIR / "final_test_evaluation.json"
R4_TEST_REPORT = ROOT / "data/processed/.training_runs/resnet34_r4_corrected_weighted_ce/final_test_evaluation.json"
EXPECTED_SPLIT_HASH = "f3637f57435a231fc55881a8623cdf7c2b96e203ec8aedae60c4e0383cc9a593"
EXPECTED_CLASSES = {"0": "Non-Demented", "1": "Early Impairment", "2": "Dementia"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Write-once report already exists: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def wilson_interval(correct: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if not 0 <= correct <= total or total < 1:
        raise ValueError("Wilson interval requires 0 <= correct <= total and total >= 1.")
    observed = correct / total
    denominator = 1 + z * z / total
    center = (observed + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(observed * (1 - observed) / total + z * z / (4 * total * total)) / denominator
    return center - margin, center + margin


def main() -> None:
    if FINAL_REPORT.exists():
        raise FileExistsError("DenseNet final test report already exists; refusing repeated test evaluation.")
    config = load_production_config(CONFIG)
    selection = read_json(SELECTION)
    if not selection.get("frozen_before_any_densenet_test_access") or selection.get("test_accesses") != 0:
        raise RuntimeError("DenseNet selection was not frozen before test access.")
    if selection.get("densenet_beats_r4_macro_f1"):
        raise RuntimeError("Selection record unexpectedly says DenseNet beat R4.")
    if file_sha256(config.split_manifest) != EXPECTED_SPLIT_HASH:
        raise RuntimeError("MRI split changed; refusing test access.")
    if selection.get("split_sha256") != EXPECTED_SPLIT_HASH:
        raise RuntimeError("DenseNet frozen selection has an incompatible split hash.")
    if file_sha256(CHECKPOINT) != selection.get("checkpoint_sha256"):
        raise RuntimeError("DenseNet checkpoint changed after validation selection was frozen.")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint.get("config") != config.raw:
        raise RuntimeError("DenseNet checkpoint configuration is incompatible.")
    if checkpoint.get("class_mapping") != EXPECTED_CLASSES:
        raise RuntimeError("DenseNet checkpoint class mapping is incompatible.")
    if int(checkpoint.get("epoch", -1)) != int(selection.get("selected_epoch", -2)):
        raise RuntimeError("DenseNet checkpoint epoch differs from frozen validation selection.")
    if not R4_TEST_REPORT.is_file():
        raise FileNotFoundError("Frozen R4 test report is required for the requested comparison.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the one-time DenseNet test evaluation.")

    model = build_model(config.model_name)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    set_training_seed(config.seed)
    device = torch.device("cuda")
    model.to(device)
    criterion = build_criterion(config, device)

    # All integrity and frozen-selection checks above occur before this one and
    # only construction of a DenseNet test Dataset/loader.
    test_dataset = MRISplitDataset(
        config.split_manifest, config.processed_dir, split="test",
        transform=build_transforms(training=False),
    )
    test_loader = loader_for_split(test_dataset, config, split="test")
    metrics = validate_one_epoch(
        model, test_loader, criterion, device, amp=bool(config.amp),
        class_mapping=EXPECTED_CLASSES,
    )
    if int(metrics["samples"]) != 120 or len(test_dataset) != 120:
        raise RuntimeError("DenseNet test evaluation did not consume exactly 120 expected records.")
    correct = sum(metrics["confusion_matrix"][index][index] for index in range(3))
    interval = wilson_interval(correct, int(metrics["samples"]))
    r4 = read_json(R4_TEST_REPORT)
    if r4.get("evaluation_runs") != 1 or r4.get("test_samples_evaluated") != 120:
        raise RuntimeError("R4 comparison report is not the expected one-time 120-record evaluation.")
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_status": "complete",
        "evaluation_runs": 1,
        "reason": "user-requested one-time comparison; not eligible for future model tuning",
        "selected_experiment": NAME,
        "selected_checkpoint_epoch": int(checkpoint["epoch"]),
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "split_manifest_sha256": EXPECTED_SPLIT_HASH,
        "selection_frozen_before_test": True,
        "test_metrics_used_for_selection": False,
        "device": torch.cuda.get_device_name(device),
        "test_transform": "deterministic identity",
        "test_shuffle": False,
        "test_samples_expected": 120,
        "test_samples_evaluated": int(metrics["samples"]),
        "test_correct": int(correct),
        "test_loss": float(metrics["loss"]),
        "test_accuracy": float(metrics["accuracy"]),
        "test_accuracy_wilson_95_interval": [float(interval[0]), float(interval[1])],
        "test_macro_precision": float(metrics["macro_precision"]),
        "test_macro_recall": float(metrics["macro_recall"]),
        "test_macro_f1": float(metrics["macro_f1"]),
        "test_macro_roc_auc": float(metrics["macro_roc_auc"]),
        "test_per_class": metrics["per_class"],
        "test_confusion_matrix": metrics["confusion_matrix"],
        "r4_frozen_test_comparison": {
            "accuracy": float(r4["test_accuracy"]),
            "macro_f1": float(r4["test_macro_f1"]),
            "macro_roc_auc": float(r4["test_macro_roc_auc"]),
            "accuracy_delta_densenet_minus_r4": float(metrics["accuracy"] - r4["test_accuracy"]),
            "macro_f1_delta_densenet_minus_r4": float(metrics["macro_f1"] - r4["test_macro_f1"]),
        },
        "future_use_restriction": (
            "These test metrics may be reported but must not select or tune future MRI or fusion models. "
            "A new external or otherwise untouched cohort is required for another final claim."
        ),
        "limitations": [
            "DenseNet had already failed to beat R4 on validation before this requested comparison.",
            "The test cohort has 120 scans and only 18 Dementia-class scans.",
            "This is internal research evaluation, not external clinical validation.",
        ],
    }
    write_json_once(FINAL_REPORT, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
