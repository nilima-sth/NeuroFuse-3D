#!/usr/bin/env python3
"""Freeze R4 model selection, then evaluate the sealed MRI test split once.

The selection record is written before the test dataset is constructed. The
final report is write-once: if it exists, this script refuses to evaluate the
test split again.
"""

from __future__ import annotations

import json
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


RUN_ROOT = ROOT / "data/processed/.training_runs"
R4_NAME = "resnet34_r4_corrected_weighted_ce"
R4_CONFIG = ROOT / "configs/mri_resnet34_r4_corrected_weighted_ce.yaml"
R4_RUN_DIR = RUN_ROOT / R4_NAME
BEST_CHECKPOINT = R4_RUN_DIR / "best_checkpoint.pt"
SELECTION_RECORD = R4_RUN_DIR / "frozen_model_selection.json"
FINAL_REPORT = R4_RUN_DIR / "final_test_evaluation.json"
EXPECTED_SPLIT_HASH = "f3637f57435a231fc55881a8623cdf7c2b96e203ec8aedae60c4e0383cc9a593"
EXPECTED_CLASS_MAPPING = {"0": "Non-Demented", "1": "Early Impairment", "2": "Dementia"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def candidate_summary() -> list[dict[str, Any]]:
    """Summarize every recorded MRI training run using validation data only."""
    candidates = []
    for history_path in sorted(RUN_ROOT.glob("*/training_history.json")):
        history = read_json(history_path)
        if not history:
            continue
        best = max(history, key=lambda record: float(record["validation_macro_f1"]))
        candidates.append({
            "experiment": history_path.parent.name,
            "epochs_recorded": len(history),
            "best_epoch": int(best["epoch"]),
            "best_train_accuracy": float(best["train_accuracy"]),
            "best_validation_accuracy": float(best["validation_accuracy"]),
            "best_validation_macro_f1": float(best["validation_macro_f1"]),
            "best_validation_macro_roc_auc": float(best["validation_macro_roc_auc"]),
        })
    if not candidates:
        raise FileNotFoundError("No MRI training histories were found.")
    return candidates


def freeze_selection(config: Any) -> dict[str, Any]:
    candidates = candidate_summary()
    selected = max(candidates, key=lambda item: item["best_validation_macro_f1"])
    if selected["experiment"] != R4_NAME:
        raise RuntimeError(
            f"Validation-only selection no longer chooses R4; found {selected['experiment']}."
        )
    payload = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_before_test_access": True,
        "selection_metric": "maximum validation_macro_f1",
        "selected_experiment": R4_NAME,
        "selected_epoch": selected["best_epoch"],
        "selected_validation_metrics": selected,
        "candidate_validation_metrics": candidates,
        "config_path": str(R4_CONFIG.relative_to(ROOT)),
        "config_sha256": file_sha256(R4_CONFIG),
        "split_manifest": str(config.split_manifest.relative_to(ROOT)),
        "split_manifest_sha256": file_sha256(config.split_manifest),
        "checkpoint_path": str(BEST_CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": file_sha256(BEST_CHECKPOINT),
        "test_metrics_used_for_selection": False,
    }
    if SELECTION_RECORD.exists():
        existing = read_json(SELECTION_RECORD)
        stable_keys = set(payload) - {"frozen_at_utc"}
        if any(existing.get(key) != payload.get(key) for key in stable_keys):
            raise RuntimeError("Existing frozen selection record does not match current artifacts.")
        return existing
    write_json(SELECTION_RECORD, payload)
    return payload


def load_selected_checkpoint(config: Any, selection: dict[str, Any]) -> tuple[torch.nn.Module, dict[str, Any]]:
    if file_sha256(BEST_CHECKPOINT) != selection["checkpoint_sha256"]:
        raise RuntimeError("R4 checkpoint changed after model selection was frozen.")
    checkpoint = torch.load(BEST_CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint["config"] != config.raw:
        raise RuntimeError("R4 checkpoint configuration does not match the frozen configuration.")
    if checkpoint["split_identifier_sha256"] != EXPECTED_SPLIT_HASH:
        raise RuntimeError("R4 checkpoint split identifier is incompatible.")
    if checkpoint["class_mapping"] != EXPECTED_CLASS_MAPPING:
        raise RuntimeError("R4 checkpoint class mapping is incompatible.")
    if int(checkpoint["epoch"]) != int(selection["selected_epoch"]):
        raise RuntimeError("R4 checkpoint epoch does not match validation-only selection.")
    model = build_model(config.model_name)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model, checkpoint


def main() -> None:
    if FINAL_REPORT.exists():
        raise FileExistsError(
            "Final R4 test report already exists; refusing repeated test-set evaluation."
        )
    config = load_production_config(R4_CONFIG)
    if file_sha256(config.split_manifest) != EXPECTED_SPLIT_HASH:
        raise RuntimeError("MRI split manifest changed; refusing to open the test split.")
    selection = freeze_selection(config)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the one-time final MRI test evaluation.")

    model, checkpoint = load_selected_checkpoint(config, selection)
    set_training_seed(config.seed)
    device = torch.device("cuda")
    model = model.to(device)
    criterion = build_criterion(config, device)

    # This is deliberately the first point at which this script constructs a
    # test dataset. All model-selection and integrity checks happen above.
    test_dataset = MRISplitDataset(
        config.split_manifest,
        config.processed_dir,
        split="test",
        transform=build_transforms(training=False),
    )
    test_loader = loader_for_split(test_dataset, config, split="test")
    metrics = validate_one_epoch(
        model,
        test_loader,
        criterion,
        device,
        amp=bool(config.amp),
        class_mapping=EXPECTED_CLASS_MAPPING,
    )
    if int(metrics["samples"]) != len(test_dataset):
        raise RuntimeError("Final evaluation did not consume the test split exactly once.")

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_status": "complete",
        "evaluation_runs": 1,
        "selection_record": str(SELECTION_RECORD.relative_to(ROOT)),
        "selected_experiment": R4_NAME,
        "selected_checkpoint_epoch": int(checkpoint["epoch"]),
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "config_sha256": selection["config_sha256"],
        "split_manifest_sha256": EXPECTED_SPLIT_HASH,
        "class_mapping": EXPECTED_CLASS_MAPPING,
        "device": torch.cuda.get_device_name(device),
        "test_transform": "deterministic identity",
        "test_shuffle": False,
        "test_samples_expected": len(test_dataset),
        "test_samples_evaluated": int(metrics["samples"]),
        "test_loss": float(metrics["loss"]),
        "test_accuracy": float(metrics["accuracy"]),
        "test_macro_precision": float(metrics["macro_precision"]),
        "test_macro_recall": float(metrics["macro_recall"]),
        "test_macro_f1": float(metrics["macro_f1"]),
        "test_macro_roc_auc": float(metrics["macro_roc_auc"]),
        "test_per_class": metrics["per_class"],
        "test_confusion_matrix": metrics["confusion_matrix"],
        "limitations": [
            "This is a research evaluation, not clinical validation.",
            "The held-out test set contains 120 scans and only 18 Dementia-class scans.",
            "No confidence interval or external-site validation is included.",
        ],
    }
    write_json(FINAL_REPORT, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
