#!/usr/bin/env python3
"""Guard and run the corrected-loss DenseNet121 comparison without test access."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri.training.data import MRISplitDataset  # noqa: E402
from mri.training.models import build_model, parameter_count  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    checkpoint_loadable,
    criterion_loss,
    file_sha256,
    load_production_config,
    memory_forward_backward_test,
    run_training,
    set_training_seed,
)


CONFIG = ROOT / "configs/mri_densenet121_corrected_weighted_ce.yaml"
LEGACY_CONFIG = ROOT / "configs/mri_densenet121_training.yaml"
R4_CONFIG = ROOT / "configs/mri_resnet34_r4_corrected_weighted_ce.yaml"
R4_SELECTION = ROOT / "data/processed/.training_runs/resnet34_r4_corrected_weighted_ce/frozen_model_selection.json"
EXPECTED_SPLIT_HASH = "f3637f57435a231fc55881a8623cdf7c2b96e203ec8aedae60c4e0383cc9a593"
EXPECTED_COUNTS = {"train": [309, 166, 86], "validation": [67, 35, 18], "test": [67, 35, 18]}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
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
        "scheduler_state": json_safe(payload["scheduler_state"]),
        "amp_scaler_state": json_safe(payload["amp_scaler_state"]),
    }


def loss_weighting_diagnostic(config) -> list[dict[str, float | int]]:
    criterion = build_criterion(config, torch.device("cpu"))
    plain = torch.nn.CrossEntropyLoss()
    rows = []
    for target, expected in enumerate(config.class_weights):
        target_tensor = torch.tensor([target])
        logits_plain = torch.zeros((1, 3), requires_grad=True)
        plain_loss = criterion_loss(plain, logits_plain, target_tensor)
        plain_loss.backward()
        logits_weighted = torch.zeros((1, 3), requires_grad=True)
        weighted_loss = criterion_loss(criterion, logits_weighted, target_tensor)
        weighted_loss.backward()
        loss_ratio = float((weighted_loss / plain_loss).detach())
        gradient_ratio = float(logits_weighted.grad.norm() / logits_plain.grad.norm())
        if not np.isclose(loss_ratio, expected, rtol=2e-6) or not np.isclose(gradient_ratio, expected, rtol=2e-6):
            raise RuntimeError("Corrected DenseNet class weighting is ineffective.")
        rows.append({
            "target_class": target, "expected_weight": expected,
            "loss_ratio": loss_ratio, "gradient_ratio": gradient_ratio,
        })
    return rows


def preflight(config) -> dict[str, object]:
    legacy = load_production_config(LEGACY_CONFIG)
    r4 = load_production_config(R4_CONFIG)
    without_run_and_loss = lambda raw: {  # noqa: E731
        key: value for key, value in raw.items() if key not in {"experiment", "loss"}
    }
    without_run_and_model = lambda raw: {  # noqa: E731
        key: value for key, value in raw.items() if key not in {"experiment", "model"}
    }
    if without_run_and_loss(config.raw) != without_run_and_loss(legacy.raw):
        raise ValueError("Corrected DenseNet differs from its legacy baseline outside loss and run identity.")
    if without_run_and_model(config.raw) != without_run_and_model(r4.raw):
        raise ValueError("Corrected DenseNet differs from R4 outside model and run identity.")
    if config.loss_mode != "weighted_cross_entropy_sample_mean":
        raise ValueError("Corrected DenseNet must preserve class weights at physical batch size one.")
    if file_sha256(config.split_manifest) != EXPECTED_SPLIT_HASH:
        raise ValueError("Corrected DenseNet split hash is incompatible.")
    split = pd.read_csv(config.split_manifest)
    counts = {
        name: group["target_class"].value_counts().reindex([0, 1, 2], fill_value=0).astype(int).tolist()
        for name, group in split.groupby("split")
    }
    if counts != EXPECTED_COUNTS or split.groupby("oasis_id")["split"].nunique().max() != 1:
        raise ValueError("Corrected DenseNet requires the unchanged subject-separated split.")
    set_training_seed(config.seed)
    legacy_model = build_model("densenet121")
    set_training_seed(config.seed)
    corrected_model = build_model("densenet121")
    if not all(torch.equal(legacy_model.state_dict()[key], corrected_model.state_dict()[key])
               for key in legacy_model.state_dict()):
        raise RuntimeError("DenseNet initialization changed relative to the legacy comparison.")
    parameters = parameter_count(corrected_model)
    return {
        "split_sha256": EXPECTED_SPLIT_HASH,
        "split_counts": counts,
        "subject_overlap": False,
        "seed": config.seed,
        "model": config.model_name,
        "model_parameters": parameters,
        "initialization_matches_legacy_for_seed": True,
        "only_meaningful_changes_from_legacy": ["run identity", "corrected weighted-loss reduction"],
        "only_meaningful_change_from_r4": "DenseNet121 architecture replaces ResNet34",
        "test_accesses": 0,
    }


def audited_run(config, *, epochs: int, resume_path: Path | None = None):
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
        result = run_training(config, epochs=epochs, resume_path=resume_path)
    accesses = {
        name: {"total": sum(counter.values()), "unique_paths": len(counter)}
        for name, counter in reads.items()
    }
    if accesses["test"] != {"total": 0, "unique_paths": 0}:
        raise RuntimeError("Corrected DenseNet accessed the sealed test split.")
    return result, accesses


def sanity_config(config):
    raw = copy.deepcopy(config.raw)
    raw["experiment"] = {
        **raw["experiment"],
        "name": "densenet121_corrected_weighted_ce_sanity",
        "output_dir": "data/processed/.training_runs/densenet121_corrected_weighted_ce_sanity",
    }
    return replace(
        config,
        raw=raw,
        output_dir=ROOT / raw["experiment"]["output_dir"],
    )


def run_sanity(config) -> None:
    config = sanity_config(config)
    if config.output_dir.exists() and any(config.output_dir.iterdir()):
        raise FileExistsError("Corrected DenseNet sanity artifacts already exist; refusing to overwrite them.")
    checks = preflight(config)
    diagnostic = loss_weighting_diagnostic(config)
    memory = memory_forward_backward_test(config, batch_sizes=(1, 2))
    result, accesses = audited_run(config, epochs=2)
    history = result["history"]
    if len(history) != 2 or not all(row["finite_gradients"] for row in history):
        raise RuntimeError("Corrected DenseNet sanity run failed its finite-gradient gate.")
    report = {
        "status": "passed", "scope": "two_epoch_sanity_only",
        "preflight": checks, "loss_weighting_diagnostic": diagnostic,
        "memory_test": memory, "training": result, "dataset_accesses": accesses,
        "all_losses_finite": all(row["train_loss_finite"] and row["validation_loss_finite"] for row in history),
        "test_accesses": 0,
    }
    write_json(config.output_dir / "sanity_report.json", report)
    print(json.dumps({
        "sanity_passed": True,
        "epoch_2_train_accuracy": history[-1]["train_accuracy"],
        "epoch_2_validation_accuracy": history[-1]["validation_accuracy"],
        "best_validation_macro_f1": result["best_validation_macro_f1"],
        "test_accesses": 0,
    }), flush=True)


def run_full(config) -> None:
    report_path = config.output_dir / "full_run_report.json"
    if report_path.exists():
        raise FileExistsError("Corrected DenseNet full-run report already exists; refusing repeated training.")
    checks = preflight(config)
    resume_path = None
    if (config.output_dir / "last_checkpoint.pt").exists():
        if not (config.output_dir / "training_history.json").exists():
            raise FileNotFoundError("DenseNet checkpoint exists without connected history.")
        resume_path = config.output_dir / "last_checkpoint.pt"
    result, accesses = audited_run(config, epochs=config.max_epochs, resume_path=resume_path)
    history = result["history"]
    best = max(history, key=lambda row: float(row["validation_macro_f1"]))
    final = history[-1]
    r4 = json.loads(R4_SELECTION.read_text(encoding="utf-8"))["selected_validation_metrics"]
    comparison = {
        "r4": {
            "best_epoch": r4["best_epoch"], "validation_accuracy": r4["best_validation_accuracy"],
            "validation_macro_f1": r4["best_validation_macro_f1"],
            "validation_macro_roc_auc": r4["best_validation_macro_roc_auc"],
        },
        "densenet121": {
            "best_epoch": int(best["epoch"]), "validation_accuracy": best["validation_accuracy"],
            "validation_macro_f1": best["validation_macro_f1"],
            "validation_macro_roc_auc": best["validation_macro_roc_auc"],
        },
    }
    comparison["densenet_beats_r4_macro_f1"] = (
        comparison["densenet121"]["validation_macro_f1"] > comparison["r4"]["validation_macro_f1"]
    )
    report = {
        **result,
        "preflight": checks,
        "best_epoch_record": best,
        "final_epoch_record": final,
        "validation_only_comparison": comparison,
        "dataset_accesses_this_invocation": accesses,
        "total_runtime_seconds": float(sum(row["epoch_runtime_seconds"] for row in history)),
        "peak_gpu_memory_bytes": int(max(row["peak_gpu_memory_bytes"] for row in history)),
        "all_losses_finite": all(row["train_loss_finite"] and row["validation_loss_finite"] for row in history),
        "all_gradients_finite": all(row["finite_gradients"] for row in history),
        "best_checkpoint_sha256": file_sha256(config.output_dir / "best_checkpoint.pt"),
        "best_checkpoint_load_verified": checkpoint_loadable(
            config.output_dir / "best_checkpoint.pt", config=config, split_hash=EXPECTED_SPLIT_HASH,
        ),
        "best_checkpoint_metadata": checkpoint_metadata(config.output_dir / "best_checkpoint.pt"),
        "last_checkpoint_metadata": checkpoint_metadata(config.output_dir / "last_checkpoint.pt"),
        "test_dataset_constructed": False, "test_loader_constructed": False, "test_accesses": 0,
    }
    if not report["all_losses_finite"] or not report["all_gradients_finite"]:
        raise RuntimeError("Corrected DenseNet full run produced non-finite training state.")
    write_json(report_path, report)
    write_json(config.output_dir / "frozen_validation_selection.json", {
        "frozen_before_any_densenet_test_access": True,
        "selection_metric": "maximum validation_macro_f1",
        "selected_epoch": int(best["epoch"]),
        "selected_validation_metrics": comparison["densenet121"],
        "r4_validation_comparison": comparison["r4"],
        "densenet_beats_r4_macro_f1": comparison["densenet_beats_r4_macro_f1"],
        "checkpoint_sha256": report["best_checkpoint_sha256"],
        "split_sha256": EXPECTED_SPLIT_HASH,
        "test_accesses": 0,
    })
    print(json.dumps({
        "completed": True, "final_epoch": int(final["epoch"]),
        "stopped_early": result["stopped_early"], "best_epoch": int(best["epoch"]),
        "best_validation_accuracy": best["validation_accuracy"],
        "best_validation_macro_f1": best["validation_macro_f1"],
        "densenet_beats_r4_macro_f1": comparison["densenet_beats_r4_macro_f1"],
        "test_accesses": 0,
    }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-run", action="store_true")
    args = parser.parse_args()
    config = load_production_config(CONFIG)
    if config.model_name != "densenet121":
        raise ValueError("Corrected DenseNet runner requires DenseNet121.")
    if args.full_run:
        run_full(config)
    else:
        run_sanity(config)


if __name__ == "__main__":
    main()
