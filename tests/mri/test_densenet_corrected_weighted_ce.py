"""DenseNet comparison uses R4's corrected loss and otherwise fixed policy."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.training.models import build_model  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion,
    criterion_loss,
    file_sha256,
    load_production_config,
    set_training_seed,
)


CORRECTED = ROOT / "configs/mri_densenet121_corrected_weighted_ce.yaml"
LEGACY_DENSE = ROOT / "configs/mri_densenet121_training.yaml"
R4 = ROOT / "configs/mri_resnet34_r4_corrected_weighted_ce.yaml"


def test_corrected_densenet_changes_only_legacy_loss_and_run_identity():
    corrected = load_production_config(CORRECTED)
    legacy = load_production_config(LEGACY_DENSE)
    normalize = lambda raw: {key: value for key, value in raw.items() if key not in {"experiment", "loss"}}  # noqa: E731
    assert normalize(corrected.raw) == normalize(legacy.raw)
    assert corrected.model_name == legacy.model_name == "densenet121"
    assert corrected.loss_mode == "weighted_cross_entropy_sample_mean"
    assert legacy.loss_mode == "weighted_cross_entropy_mean"
    assert corrected.output_dir != legacy.output_dir


def test_corrected_densenet_matches_r4_training_policy_and_split():
    corrected = load_production_config(CORRECTED)
    r4 = load_production_config(R4)
    normalize = lambda raw: {key: value for key, value in raw.items() if key not in {"experiment", "model"}}  # noqa: E731
    assert normalize(corrected.raw) == normalize(r4.raw)
    assert corrected.model_name == "densenet121" and r4.model_name == "resnet34"
    assert file_sha256(corrected.split_manifest) == file_sha256(r4.split_manifest)


@pytest.mark.parametrize("target,weight", tuple(enumerate((0.605178, 1.126506, 2.174419))))
def test_corrected_densenet_preserves_class_weight_at_batch_one(target, weight):
    config = load_production_config(CORRECTED)
    weighted = build_criterion(config, torch.device("cpu"))
    plain = torch.nn.CrossEntropyLoss()
    target_tensor = torch.tensor([target])
    logits_plain = torch.zeros((1, 3), requires_grad=True)
    plain_loss = criterion_loss(plain, logits_plain, target_tensor)
    plain_loss.backward()
    logits_weighted = torch.zeros((1, 3), requires_grad=True)
    weighted_loss = criterion_loss(weighted, logits_weighted, target_tensor)
    weighted_loss.backward()
    assert float((weighted_loss / plain_loss).detach()) == pytest.approx(weight, rel=2e-6)
    assert float(logits_weighted.grad.norm() / logits_plain.grad.norm()) == pytest.approx(weight, rel=2e-6)


def test_corrected_and_legacy_densenet_initialization_matches_for_seed():
    set_training_seed(42)
    legacy = build_model("densenet121")
    set_training_seed(42)
    corrected = build_model("densenet121")
    assert legacy.state_dict().keys() == corrected.state_dict().keys()
    assert all(torch.equal(legacy.state_dict()[key], corrected.state_dict()[key]) for key in legacy.state_dict())
