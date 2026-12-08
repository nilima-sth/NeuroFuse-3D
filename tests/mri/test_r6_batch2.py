"""R6 controls: physical batch two replaces accumulation without other changes."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.training.data import AugmentationConfig, MRISplitDataset, build_transforms  # noqa: E402
from mri.training.models import build_model, parameter_count  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    criterion_loss,
    file_sha256,
    loader_for_split,
    load_production_config,
)
from test_training_data import make_dataset_fixture  # noqa: E402


CONFIG_NAMES = (
    "mri_resnet34_training.yaml",
    "mri_resnet34_r2_sampler.yaml",
    "mri_resnet34_r3_augmentation.yaml",
    "mri_resnet34_r4_corrected_weighted_ce.yaml",
    "mri_resnet34_r5_corrected_ce_aug.yaml",
    "mri_resnet34_r6_batch2.yaml",
)


def configs():
    return [load_production_config(ROOT / "configs" / name) for name in CONFIG_NAMES]


def test_r6_only_changes_r4_batch_and_accumulation_policy():
    *_, r4, _, r6 = configs()
    fixed = lambda raw: {key: value for key, value in raw.items() if key not in {"experiment", "training"}}
    assert fixed(r6.raw) == fixed(r4.raw)
    r4_training = dict(r4.raw["training"])
    r6_training = dict(r6.raw["training"])
    assert {key: value for key, value in r6_training.items() if key not in {
        "physical_batch_size", "gradient_accumulation_steps", "effective_batch_size",
    }} == {key: value for key, value in r4_training.items() if key not in {
        "physical_batch_size", "gradient_accumulation_steps", "effective_batch_size",
    }}
    assert (r4.batch_size, r4.accumulation_steps) == (1, 2)
    assert (r6.batch_size, r6.accumulation_steps) == (2, 1)
    assert r4.batch_size * r4.accumulation_steps == r6.batch_size * r6.accumulation_steps == 2
    assert r6.augmentation == r4.augmentation == AugmentationConfig()
    assert r6.output_dir != r4.output_dir


def test_r6_corrected_weighted_ce_retains_mixed_batch_per_sample_weights():
    *_, r4, _, r6 = configs()
    assert r6.loss_mode == r4.loss_mode == "weighted_cross_entropy_sample_mean"
    criterion = build_criterion(r6, torch.device("cpu"))
    assert criterion.reduction == "none"
    logits = torch.zeros((2, 3), requires_grad=True)
    targets = torch.tensor([0, 2])
    per_sample = criterion(logits, targets)
    base = torch.nn.functional.cross_entropy(logits.detach(), targets, reduction="none")
    assert float((per_sample[0] / base[0]).detach()) == pytest.approx(0.605178, rel=2e-6)
    assert float((per_sample[1] / base[1]).detach()) == pytest.approx(2.174419, rel=2e-6)
    criterion_loss(criterion, logits, targets).backward()
    plain_logits = torch.zeros((2, 3), requires_grad=True)
    torch.nn.functional.cross_entropy(plain_logits, targets, reduction="mean").backward()
    assert float(logits.grad[0].norm() / plain_logits.grad[0].norm()) == pytest.approx(0.605178, rel=2e-6)
    assert float(logits.grad[1].norm() / plain_logits.grad[1].norm()) == pytest.approx(2.174419, rel=2e-6)


def test_r6_normal_sampler_batch_count_and_r4_architecture(tmp_path):
    *_, r4, _, r6 = configs()
    manifest, processed = make_dataset_fixture(tmp_path)
    train = MRISplitDataset(
        manifest, processed, split="train",
        transform=build_transforms(training=True, config=r6.augmentation),
    )
    loader = loader_for_split(train, r6, split="train")
    assert isinstance(loader.sampler, RandomSampler) and not loader.sampler.replacement
    assert loader.batch_size == 2
    assert r6.model_name == r4.model_name == "resnet34"
    assert parameter_count(build_model(r6.model_name)) == parameter_count(build_model(r4.model_name))


@pytest.mark.parametrize("split", ["validation", "test"])
def test_r6_evaluation_is_deterministic_and_sequential(tmp_path, split):
    *_, r6 = configs()
    manifest, processed = make_dataset_fixture(tmp_path)
    transform = build_transforms(training=False, config=r6.augmentation)
    dataset = MRISplitDataset(manifest, processed, split=split, transform=transform)
    loader = loader_for_split(dataset, r6, split=split)
    assert loader.batch_size == 2
    assert len(transform.transforms) == 0
    assert isinstance(loader.sampler, SequentialSampler)
    first = dataset[0]
    for _ in range(3):
        assert torch.equal(first["image"], dataset[0]["image"])
        assert torch.equal(first["target"], dataset[0]["target"])


def test_r1_through_r6_configs_load_and_r6_policy_matches_r4():
    loaded = configs()
    assert len(loaded) == 6
    r4, r6 = loaded[3], loaded[5]
    assert r6.seed == r4.seed == 42
    assert r6.class_weights == r4.class_weights
    assert r6.imbalance_strategy == r4.imbalance_strategy == "weighted_loss"
    assert r6.learning_rate == r4.learning_rate == 1e-4
    assert r6.weight_decay == r4.weight_decay == 1e-4
    assert r6.amp == r4.amp
    assert r6.scheduler_factor == r4.scheduler_factor == 0.5
    assert r6.scheduler_patience == r4.scheduler_patience == 3
    assert r6.scheduler_min_lr == r4.scheduler_min_lr == 1e-6
    assert r6.early_stopping_patience == r4.early_stopping_patience == 10
    assert file_sha256(r6.split_manifest) == file_sha256(r4.split_manifest)
