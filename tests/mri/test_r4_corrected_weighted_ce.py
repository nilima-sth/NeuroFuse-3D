"""R4 controls: effective class weighting at physical batch size one."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import pytest
import pandas as pd
import torch
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.training.data import AugmentationConfig, MRISplitDataset, build_transforms  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    criterion_loss,
    loader_for_split,
    load_production_config,
)
from test_training_data import make_dataset_fixture  # noqa: E402


CONFIG_NAMES = (
    "mri_resnet34_training.yaml",
    "mri_resnet34_r2_sampler.yaml",
    "mri_resnet34_r3_augmentation.yaml",
    "mri_resnet34_r4_corrected_weighted_ce.yaml",
)


def configs():
    return [load_production_config(ROOT / "configs" / name) for name in CONFIG_NAMES]


def _loss_and_gradient(criterion, target: int, *, accumulation_steps: int = 1):
    logits = torch.zeros((1, 3), requires_grad=True)
    loss = criterion_loss(criterion, logits, torch.tensor([target]))
    (loss / accumulation_steps).backward()
    return float(loss.detach()), logits.grad.detach().clone()


def test_loss_modes_preserve_historical_semantics_and_select_r4_sample_mean():
    r1, r2, r3, r4 = configs()
    assert r1.loss_mode == r3.loss_mode == "weighted_cross_entropy_mean"
    assert r2.loss_mode == "plain_cross_entropy"
    assert r4.loss_mode == "weighted_cross_entropy_sample_mean"
    assert build_criterion(r1, torch.device("cpu")).reduction == "mean"
    assert build_criterion(r2, torch.device("cpu")).reduction == "mean"
    assert build_criterion(r3, torch.device("cpu")).reduction == "mean"
    assert build_criterion(r4, torch.device("cpu")).reduction == "none"


def test_r4_is_r1_except_run_identity_and_corrected_loss_mode():
    r1, _, _, r4 = configs()
    normalize = lambda raw: {  # noqa: E731
        key: value for key, value in raw.items() if key not in {"experiment", "loss"}
    }
    assert normalize(r4.raw) == normalize(r1.raw)
    assert r4.seed == r1.seed == 42
    assert r4.augmentation == r1.augmentation == AugmentationConfig()
    assert r4.class_weights == r1.class_weights == (0.605178, 1.126506, 2.174419)
    assert r4.output_dir != r1.output_dir
    assert r4.split_manifest == r1.split_manifest


def test_r4_class_weights_are_derived_from_training_counts_only(tmp_path):
    _, _, _, r4 = configs()
    rows = [
        {"split": partition, "target_class": target}
        for partition, counts in (("train", (309, 166, 86)), ("validation", (67, 35, 18)))
        for target, count in enumerate(counts)
        for _ in range(count)
    ]
    manifest = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    split = pd.read_csv(manifest)
    train_counts = split.loc[split["split"] == "train", "target_class"].value_counts().sort_index()
    expected = 561 / (3 * train_counts.to_numpy())
    validation_counts = split.loc[split["split"] == "validation", "target_class"].value_counts().sort_index()
    validation_derived = 120 / (3 * validation_counts.to_numpy())
    assert r4.class_weights == pytest.approx(expected, abs=5e-7)
    assert tuple(r4.class_weights) != pytest.approx(validation_derived, abs=5e-7)


@pytest.mark.parametrize("target,weight", tuple(enumerate((0.605178, 1.126506, 2.174419))))
def test_r4_single_sample_loss_and_gradient_are_scaled_by_class_weight(target, weight):
    r1, r2, _, r4 = configs()
    plain_loss, plain_gradient = _loss_and_gradient(build_criterion(r2, torch.device("cpu")), target)
    r4_loss, r4_gradient = _loss_and_gradient(build_criterion(r4, torch.device("cpu")), target)
    legacy_loss, legacy_gradient = _loss_and_gradient(build_criterion(r1, torch.device("cpu")), target)
    assert r4_loss / plain_loss == pytest.approx(weight, rel=2e-6)
    assert r4_gradient.norm() / plain_gradient.norm() == pytest.approx(weight, rel=2e-6)
    assert legacy_loss / plain_loss == pytest.approx(1.0, rel=2e-6)
    assert legacy_gradient.norm() / plain_gradient.norm() == pytest.approx(1.0, rel=2e-6)


@pytest.mark.parametrize("target,weight", tuple(enumerate((0.605178, 1.126506, 2.174419))))
def test_gradient_accumulation_preserves_r4_relative_weighting(target, weight):
    _, r2, _, r4 = configs()
    target_tensor = torch.tensor([target])

    def accumulated_gradient(criterion):
        logits = torch.zeros((1, 3), requires_grad=True)
        for _ in range(2):
            (criterion_loss(criterion, logits, target_tensor) / 2).backward()
        return logits.grad

    plain_gradient = accumulated_gradient(build_criterion(r2, torch.device("cpu")))
    r4_gradient = accumulated_gradient(build_criterion(r4, torch.device("cpu")))
    assert r4_gradient.norm() / plain_gradient.norm() == pytest.approx(weight, rel=2e-6)


def test_r4_uses_normal_sampling_and_r1_augmentation(tmp_path):
    _, _, _, r4 = configs()
    manifest, processed = make_dataset_fixture(tmp_path)
    train = MRISplitDataset(
        manifest, processed, split="train",
        transform=build_transforms(training=True, config=r4.augmentation),
    )
    assert isinstance(loader_for_split(train, r4, split="train").sampler, RandomSampler)
    assert not loader_for_split(train, r4, split="train").sampler.replacement
    assert asdict(r4.augmentation) == asdict(AugmentationConfig())


@pytest.mark.parametrize("split", ["validation", "test"])
def test_r4_evaluation_is_deterministic_and_sequential(tmp_path, split):
    _, _, _, r4 = configs()
    manifest, processed = make_dataset_fixture(tmp_path)
    transform = build_transforms(training=False, config=r4.augmentation)
    dataset = MRISplitDataset(manifest, processed, split=split, transform=transform)
    assert len(transform.transforms) == 0
    assert isinstance(loader_for_split(dataset, r4, split=split).sampler, SequentialSampler)
    first = dataset[0]
    for _ in range(3):
        assert torch.equal(first["image"], dataset[0]["image"])
        assert torch.equal(first["target"], dataset[0]["target"])
