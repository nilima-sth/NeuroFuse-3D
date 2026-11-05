"""R7 controls: cosine scheduling is the only change from R4."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.training.data import AugmentationConfig, MRISplitDataset, build_transforms  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    build_scheduler,
    file_sha256,
    loader_for_split,
    load_production_config,
    step_scheduler,
)
from test_training_data import make_dataset_fixture  # noqa: E402


CONFIG_NAMES = (
    "mri_resnet34_training.yaml",
    "mri_resnet34_r2_sampler.yaml",
    "mri_resnet34_r3_augmentation.yaml",
    "mri_resnet34_r4_corrected_weighted_ce.yaml",
    "mri_resnet34_r5_corrected_ce_aug.yaml",
    "mri_resnet34_r6_batch2.yaml",
    "mri_resnet34_r7_cosine.yaml",
)


def configs():
    return [load_production_config(ROOT / "configs" / name) for name in CONFIG_NAMES]


def test_r7_only_changes_r4_experiment_identity_and_scheduler():
    *_, r4, _, _, r7 = configs()
    without_identity_scheduler = lambda raw: {  # noqa: E731
        key: value for key, value in raw.items() if key not in {"experiment", "scheduler"}
    }
    assert without_identity_scheduler(r7.raw) == without_identity_scheduler(r4.raw)
    assert r7.raw["experiment"]["random_seed"] == r4.raw["experiment"]["random_seed"] == 42
    assert r7.output_dir != r4.output_dir
    assert r7.raw["scheduler"] == {
        "name": "CosineAnnealingLR", "T_max": 60, "eta_min": 1e-6,
    }
    assert r4.raw["scheduler"]["name"] == "ReduceLROnPlateau"
    assert file_sha256(r7.split_manifest) == file_sha256(r4.split_manifest)


def test_r7_scheduler_type_parameters_and_metric_free_epoch_steps():
    *_, r7 = configs()
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.AdamW([parameter], lr=r7.learning_rate, weight_decay=r7.weight_decay)
    scheduler = build_scheduler(r7, optimizer)
    assert isinstance(scheduler, CosineAnnealingLR)
    assert scheduler.T_max == 60
    assert scheduler.eta_min == pytest.approx(1e-6)
    assert scheduler.last_epoch == 0

    observed = []
    for validation_loss in (123.0, 0.001):
        optimizer.step()
        before = optimizer.param_groups[0]["lr"]
        monitor = step_scheduler(scheduler, r7, validation_loss=validation_loss)
        observed.append((before, optimizer.param_groups[0]["lr"], monitor))
    assert scheduler.last_epoch == 2
    assert all(monitor is None for _, _, monitor in observed)
    assert observed[0][0] == pytest.approx(1e-4)
    assert observed[0][1] == pytest.approx(9.993215281214616e-05)
    assert observed[1][0] == pytest.approx(observed[0][1])
    assert observed[1][1] == pytest.approx(9.972883759469037e-05)


def test_r7_retains_corrected_weighted_ce_batch_accumulation_and_sampling(tmp_path):
    *_, r4, _, _, r7 = configs()
    criterion = build_criterion(r7, torch.device("cpu"))
    assert r7.loss_mode == r4.loss_mode == "weighted_cross_entropy_sample_mean"
    assert criterion.reduction == "none"
    assert criterion.weight.tolist() == pytest.approx([0.605178, 1.126506, 2.174419])
    assert (r7.batch_size, r7.accumulation_steps) == (1, 2)
    assert r7.batch_size * r7.accumulation_steps == 2
    assert r7.imbalance_strategy == "weighted_loss"

    manifest, processed = make_dataset_fixture(tmp_path)
    train = MRISplitDataset(
        manifest, processed, split="train",
        transform=build_transforms(training=True, config=r7.augmentation),
    )
    loader = loader_for_split(train, r7, split="train")
    assert isinstance(loader.sampler, RandomSampler) and not loader.sampler.replacement
    assert loader.batch_size == 1
    assert asdict(r7.augmentation) == asdict(r4.augmentation) == asdict(AugmentationConfig())


@pytest.mark.parametrize("split", ["validation", "test"])
def test_r7_validation_and_test_transforms_remain_deterministic(tmp_path, split):
    *_, r7 = configs()
    manifest, processed = make_dataset_fixture(tmp_path)
    transform = build_transforms(training=False, config=r7.augmentation)
    dataset = MRISplitDataset(manifest, processed, split=split, transform=transform)
    loader = loader_for_split(dataset, r7, split=split)
    assert len(transform.transforms) == 0
    assert isinstance(loader.sampler, SequentialSampler)
    first = dataset[0]
    for _ in range(3):
        assert torch.equal(first["image"], dataset[0]["image"])
        assert torch.equal(first["target"], dataset[0]["target"])


def test_r1_through_r7_configs_load_and_r7_matches_r4_fixed_policy():
    loaded = configs()
    assert len(loaded) == 7
    r4, r7 = loaded[3], loaded[6]
    assert r7.model_name == r4.model_name == "resnet34"
    assert r7.seed == r4.seed == 42
    assert r7.class_weights == r4.class_weights
    assert r7.learning_rate == r4.learning_rate == 1e-4
    assert r7.weight_decay == r4.weight_decay == 1e-4
    assert r7.amp == r4.amp
    assert r7.max_epochs == r4.max_epochs == 60
    assert r7.early_stopping_patience == r4.early_stopping_patience == 10
    assert r7.scheduler_name == "CosineAnnealingLR"
    assert r7.scheduler_t_max == 60
    assert r7.scheduler_min_lr == 1e-6
    assert r7.scheduler_monitor is None
