"""R5 controls: only stronger training augmentation differs from R4."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.training.data import MRISplitDataset, build_transforms  # noqa: E402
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
)


def configs():
    return [load_production_config(ROOT / "configs" / name) for name in CONFIG_NAMES]


def test_r5_only_changes_r4_training_augmentation_and_run_identity():
    _, _, r3, r4, r5 = configs()
    fixed = lambda raw: {key: value for key, value in raw.items() if key not in {"experiment", "augmentation"}}
    assert fixed(r5.raw) == fixed(r4.raw)
    assert r5.augmentation == r3.augmentation
    assert asdict(r5.augmentation) == {
        "affine_probability": 0.5,
        "rotation_degrees": 7.0,
        "translation_voxels": 3.0,
        "scale_fraction": 0.04,
        "intensity_shift_probability": 0.2,
        "intensity_shift_offset": 0.05,
        "noise_probability": 0.2,
        "noise_std": 0.02,
    }
    assert r5.output_dir != r4.output_dir
    assert r5.seed == r4.seed == 42
    assert file_sha256(r5.split_manifest) == file_sha256(r4.split_manifest)


@pytest.mark.parametrize("target,weight", tuple(enumerate((0.605178, 1.126506, 2.174419))))
def test_r5_corrected_weighted_ce_scales_batch_one_gradients(target, weight):
    *_, r4, r5 = configs()
    assert r5.loss_mode == r4.loss_mode == "weighted_cross_entropy_sample_mean"
    criterion = build_criterion(r5, torch.device("cpu"))
    assert criterion.reduction == "none"
    plain = torch.nn.CrossEntropyLoss()
    target_tensor = torch.tensor([target])

    def gradient(loss_function):
        logits = torch.zeros((1, 3), requires_grad=True)
        loss = criterion_loss(loss_function, logits, target_tensor)
        loss.backward()
        return float(loss.detach()), logits.grad

    plain_loss, plain_gradient = gradient(plain)
    weighted_loss, weighted_gradient = gradient(criterion)
    assert weighted_loss / plain_loss == pytest.approx(weight, rel=2e-6)
    assert weighted_gradient.norm() / plain_gradient.norm() == pytest.approx(weight, rel=2e-6)


def test_r5_uses_normal_sampling_and_matches_r4_architecture(tmp_path):
    *_, r4, r5 = configs()
    manifest, processed = make_dataset_fixture(tmp_path)
    train = MRISplitDataset(
        manifest, processed, split="train",
        transform=build_transforms(training=True, config=r5.augmentation),
    )
    sampler = loader_for_split(train, r5, split="train").sampler
    assert isinstance(sampler, RandomSampler) and not sampler.replacement
    assert r5.model_name == r4.model_name == "resnet34"
    assert parameter_count(build_model(r5.model_name)) == parameter_count(build_model(r4.model_name))


@pytest.mark.parametrize("split", ["validation", "test"])
def test_r5_evaluation_is_deterministic_and_sequential(tmp_path, split):
    *_, r5 = configs()
    manifest, processed = make_dataset_fixture(tmp_path)
    transform = build_transforms(training=False, config=r5.augmentation)
    dataset = MRISplitDataset(manifest, processed, split=split, transform=transform)
    assert len(transform.transforms) == 0
    assert isinstance(loader_for_split(dataset, r5, split=split).sampler, SequentialSampler)
    first = dataset[0]
    for _ in range(3):
        assert torch.equal(first["image"], dataset[0]["image"])
        assert torch.equal(first["target"], dataset[0]["target"])


def test_r1_through_r5_configs_load_and_r5_optimizer_scheduler_match_r4():
    loaded = configs()
    assert len(loaded) == 5
    r4, r5 = loaded[-2:]
    assert r5.learning_rate == r4.learning_rate == 1e-4
    assert r5.weight_decay == r4.weight_decay == 1e-4
    assert r5.batch_size == r4.batch_size == 1
    assert r5.accumulation_steps == r4.accumulation_steps == 2
    assert r5.amp == r4.amp
    assert r5.scheduler_factor == r4.scheduler_factor == 0.5
    assert r5.scheduler_patience == r4.scheduler_patience == 3
    assert r5.scheduler_min_lr == r4.scheduler_min_lr == 1e-6
    assert r5.early_stopping_patience == r4.early_stopping_patience == 10
