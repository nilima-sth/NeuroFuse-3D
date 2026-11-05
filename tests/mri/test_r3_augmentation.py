"""R3 controls: configurable training transforms and untouched evaluation data."""
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mri.training.data import AugmentationConfig, MRISplitDataset, build_transforms
from mri.training.production import build_criterion, file_sha256, loader_for_split, load_production_config
from test_training_data import make_dataset_fixture


def configs():
    return [load_production_config(ROOT / "configs" / name) for name in
            ("mri_resnet34_training.yaml", "mri_resnet34_r2_sampler.yaml", "mri_resnet34_r3_augmentation.yaml")]


def test_r3_only_changes_augmentation_and_run_identity():
    r1, r2, r3 = configs()
    fixed = lambda raw: {k: v for k, v in raw.items() if k not in {"augmentation", "experiment"}}
    assert fixed(r1.raw) == fixed(r3.raw)
    assert r1.seed == r3.seed
    assert r1.augmentation == r2.augmentation == AugmentationConfig()
    assert asdict(r3.augmentation) == dict(affine_probability=0.5, rotation_degrees=7.0,
        translation_voxels=3.0, scale_fraction=0.04, intensity_shift_probability=0.2,
        intensity_shift_offset=0.05, noise_probability=0.2, noise_std=0.02)
    assert r1.model_name == r2.model_name == r3.model_name == "resnet34"
    assert r1.split_manifest == r3.split_manifest
    assert file_sha256(r1.split_manifest) == file_sha256(r3.split_manifest)
    assert torch.equal(build_criterion(r1, torch.device("cpu")).weight,
                       build_criterion(r3, torch.device("cpu")).weight)
    assert build_criterion(r2, torch.device("cpu")).weight is None


@pytest.mark.parametrize("split", ["validation", "test"])
def test_r3_evaluation_is_sequential_bitwise_identity_on_synthetic_data(tmp_path, split):
    manifest, processed = make_dataset_fixture(tmp_path)
    r3 = configs()[2]
    transform = build_transforms(training=False, config=r3.augmentation)
    dataset = MRISplitDataset(manifest, processed, split=split, transform=transform)
    assert len(transform.transforms) == 0
    assert isinstance(loader_for_split(dataset, r3, split=split).sampler, SequentialSampler)
    first = dataset[0]
    for _ in range(3):
        assert torch.equal(first["image"], dataset[0]["image"])
        assert torch.equal(first["target"], dataset[0]["target"])


def test_r3_train_randomness_shape_finiteness_and_sampling(tmp_path):
    manifest, processed = make_dataset_fixture(tmp_path)
    r3 = configs()[2]
    transform = build_transforms(training=True, config=r3.augmentation)
    transform.set_random_state(seed=r3.seed)
    dataset = MRISplitDataset(manifest, processed, split="train", transform=transform)
    sampler = loader_for_split(dataset, r3, split="train").sampler
    assert isinstance(sampler, RandomSampler) and not sampler.replacement
    assert sorted(list(sampler)) == list(range(len(dataset)))
    samples = [dataset[0] for _ in range(5)]
    assert any(not torch.equal(samples[0]["image"], item["image"]) for item in samples[1:])
    for item in samples:
        assert item["image"].shape == (1, 128, 128, 128)
        assert item["image"].dtype == torch.float32
        assert torch.isfinite(item["image"]).all() and torch.any(item["image"] != 0)
        assert item["target"].item() == 2


def test_explicit_empty_transform_disables_augmentation_for_training_audit(tmp_path):
    import nibabel as nib
    manifest, processed = make_dataset_fixture(tmp_path)
    transform = build_transforms(training=False)
    dataset = MRISplitDataset(manifest, processed, split="train", transform=transform)
    assert dataset.transform is transform
    first = dataset[0]
    original = torch.from_numpy(np.asarray(nib.load(processed / first["relative_path"]).dataobj)).unsqueeze(0)
    for _ in range(4):
        assert torch.equal(original, dataset[0]["image"])


def test_spatial_audit_detects_foreground_moved_out_of_field():
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_mri_resnet34_r3 import geometric_foreground_loss
    from monai.data import MetaTensor
    before = torch.zeros(1, 8, 8, 8)
    before[0, 2:6, 2:6, 2:6] = 1
    after = MetaTensor(before.clone())
    matrix = torch.eye(4)
    after.applied_operations.append({"do_transforms": True, "extra_info": {"extra_info": {"affine": matrix}}})
    assert geometric_foreground_loss(before, after) == 0
    matrix[0, 3] = 20
    assert geometric_foreground_loss(before, after) == 1
