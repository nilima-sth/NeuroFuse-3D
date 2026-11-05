"""CPU-only tests for production training metrics and configuration safeguards."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, SequentialSampler, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mri.training.models import build_model  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    file_sha256,
    inverse_frequency_sampler,
    loader_for_split,
    load_checkpoint_for_resume,
    load_production_config,
    validate_imbalance_policy,
    validation_metrics,
)


@pytest.mark.parametrize("name", ["resnet34", "densenet121"])
def test_models_return_three_class_logits(name: str):
    model = build_model(name).eval()
    with torch.inference_mode():
        logits = model(torch.randn(1, 1, 32, 32, 32))
    assert logits.shape == (1, 3)


def test_validation_metrics_use_probability_roc_auc_and_report_every_class():
    targets = np.array([0, 0, 1, 1, 2, 2])
    probabilities = np.array([
        [0.92, 0.04, 0.04], [0.84, 0.12, 0.04], [0.04, 0.91, 0.05],
        [0.10, 0.82, 0.08], [0.03, 0.07, 0.90], [0.08, 0.06, 0.86],
    ])
    metrics = validation_metrics(targets, probabilities, class_mapping={
        "0": "Non-Demented", "1": "Early Impairment", "2": "Dementia",
    })
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["macro_roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert set(metrics["per_class"]) == {"Non-Demented", "Early Impairment", "Dementia"}


def test_resume_rejects_mismatched_config(tmp_path: Path):
    model = build_model("resnet34")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min")
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({
        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(), "amp_scaler_state": scaler.state_dict(),
        "epoch": 2, "best_validation_macro_f1": 0.3, "config": {"lr": 1e-4},
        "class_mapping": {"0": "a", "1": "b", "2": "c"},
        "split_identifier_sha256": "split", "random_seed": 42,
    }, checkpoint)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint_for_resume(
            checkpoint, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            expected_split_hash="split", expected_seed=42, expected_config={"lr": 3e-4},
            expected_class_mapping={"0": "a", "1": "b", "2": "c"},
        )


def test_densenet_baseline_configuration_is_approved_shape_and_policy():
    config = load_production_config(PROJECT_ROOT / "configs/mri_densenet121_training.yaml")
    assert config.model_name == "densenet121"
    assert config.batch_size == 1
    assert config.accumulation_steps == 2
    assert config.class_weights == (0.605178, 1.126506, 2.174419)


class _TargetDataset(Dataset):
    def __init__(self, targets: list[int]):
        self._targets = np.asarray(targets, dtype=np.int64)

    @property
    def targets(self):
        return self._targets.copy()

    def __len__(self):
        return len(self._targets)

    def __getitem__(self, index: int):
        return {"image": torch.tensor([float(index)]), "target": torch.tensor(int(self._targets[index]))}


def test_r2_sampler_uses_train_counts_inverse_frequency_replacement_and_561_samples():
    targets = np.array([0] * 309 + [1] * 166 + [2] * 86)
    sampler, report = inverse_frequency_sampler(targets, seed=42)
    assert isinstance(sampler, WeightedRandomSampler)
    assert sampler.replacement is True
    assert sampler.num_samples == 561
    assert report["labels_source"] == "train_only"
    assert report["class_counts"] == [309, 166, 86]
    assert report["raw_inverse_frequency_weights"] == pytest.approx([1 / 309, 1 / 166, 1 / 86])
    assert sampler.weights[:309].unique().item() == pytest.approx(1 / 309)
    assert sampler.weights[309:475].unique().item() == pytest.approx(1 / 166)
    assert sampler.weights[475:].unique().item() == pytest.approx(1 / 86)


def test_r2_sampler_attaches_only_to_train_and_validation_test_are_sequential():
    config = load_production_config(PROJECT_ROOT / "configs/mri_resnet34_r2_sampler.yaml")
    train = _TargetDataset([0] * 309 + [1] * 166 + [2] * 86)
    validation = _TargetDataset([0] * 67 + [1] * 35 + [2] * 18)
    test = _TargetDataset([0] * 67 + [1] * 35 + [2] * 18)
    assert isinstance(loader_for_split(train, config, split="train").sampler, WeightedRandomSampler)
    assert isinstance(loader_for_split(validation, config, split="validation").sampler, SequentialSampler)
    assert isinstance(loader_for_split(test, config, split="test").sampler, SequentialSampler)


def test_r2_plain_loss_r1_weighted_loss_and_combination_guard():
    r1 = load_production_config(PROJECT_ROOT / "configs/mri_resnet34_training.yaml")
    r2 = load_production_config(PROJECT_ROOT / "configs/mri_resnet34_r2_sampler.yaml")
    assert build_criterion(r1, torch.device("cpu")).weight is not None
    assert build_criterion(r2, torch.device("cpu")).weight is None
    with pytest.raises(ValueError, match="must not be combined"):
        validate_imbalance_policy("weighted_random_sampler", True)


def test_r2_preserves_r1_split_and_architecture():
    r1 = load_production_config(PROJECT_ROOT / "configs/mri_resnet34_training.yaml")
    r2 = load_production_config(PROJECT_ROOT / "configs/mri_resnet34_r2_sampler.yaml")
    assert r1.model_name == r2.model_name == "resnet34"
    assert file_sha256(r1.split_manifest) == file_sha256(r2.split_manifest)
