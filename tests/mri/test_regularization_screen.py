"""Scratch initialization, temporal split isolation and resume randomness."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mri.training import regularization as research
from mri.training.data import AugmentationConfig, build_transforms


def test_plan_accepts_only_scratch_initialization_and_the_predeclared_trials():
    plan = yaml.safe_load((ROOT / "configs/mri_resnet34_regularization_screen.yaml").read_text())
    research.validate_trial_plan(plan)
    for field, value in [("initialization", "pretrained"), ("external_pretrained_weights", "allowed"),
                         ("checkpoint_initialization", "old_r4_checkpoint")]:
        invalid = copy.deepcopy(plan)
        invalid["training"][field] = value
        with pytest.raises(ValueError):
            research.validate_trial_plan(invalid)
    invalid = copy.deepcopy(plan)
    invalid["trials"][1]["weight_decay"] = .1
    with pytest.raises(ValueError, match="predeclared"):
        research.validate_trial_plan(invalid)


def test_partition_contains_only_original_training_and_is_repeatable():
    original = pd.DataFrame([dict(oasis_id=f"subject-{i}", relative_path=f"c/{i}.nii.gz",
                                 target_class=i % 3, target_label=str(i % 3), split="train") for i in range(90)])
    held = original.iloc[:6].copy()
    held["oasis_id"] = "held-" + held.oasis_id
    held["relative_path"] = "held/" + held.relative_path
    held["split"] = ["test", "validation"] * 3
    source = pd.concat([original, held])
    a = research.training_partition(source, seed=42, expected=90)
    b = research.training_partition(source, seed=42, expected=90)
    assert a.equals(b)
    assert a.split.value_counts().to_dict() == {"train": 72, "validation": 18}
    assert not set(a.oasis_id) & set(held.oasis_id)
    assert not set(a.loc[a.split.eq("train"), "oasis_id"]) & set(a.loc[a.split.eq("validation"), "oasis_id"])
    with pytest.raises(ValueError, match="unique"):
        research.training_partition(pd.concat([source, source.iloc[:1]]), seed=42, expected=90)


def test_dropout_wrapper_retains_identical_initial_weights_and_disables_pretraining(monkeypatch):
    calls = []
    class TinyClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 3)
        def forward(self, x):
            return self.fc(x)
    def factory(**kwargs):
        calls.append(kwargs)
        return TinyClassifier()
    monkeypatch.setattr(research, "resnet34", factory)
    torch.manual_seed(42)
    plain = research.scratch_model(0.)
    torch.manual_seed(42)
    dropout = research.scratch_model(.2)
    assert research.initialization_sha256(plain) == research.initialization_sha256(dropout)
    assert isinstance(dropout.fc[0], nn.Dropout) and dropout.fc[0].p == .2
    assert all(c["pretrained"] is False for c in calls)
    assert all(c["spatial_dims"] == 3 and c["n_input_channels"] == 1 and c["num_classes"] == 3 for c in calls)
    plain.eval(); dropout.eval()
    x = torch.randn(3, 4)
    assert torch.equal(plain(x), dropout(x))


def test_augmentation_state_restores_exact_next_samples_independently_of_torch_rng():
    transform = build_transforms(training=True, config=AugmentationConfig(
        affine_probability=1., intensity_shift_probability=1., noise_probability=1.))
    transform.set_random_state(seed=43)
    image = torch.arange(8**3, dtype=torch.float32).reshape(1, 8, 8, 8)
    states = research.augmentation_rng_states(transform)
    assert len(states) > 3  # Root + wrappers + their internal random generators.
    expected = [transform({"image": image.clone()})["image"] for _ in range(2)]
    torch.manual_seed(987)
    research.restore_augmentation_rng(transform, states)
    actual = [transform({"image": image.clone()})["image"] for _ in range(2)]
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    bad = dict(states)
    bad.pop(next(iter(bad)))
    with pytest.raises(ValueError, match="layout changed"):
        research.restore_augmentation_rng(transform, bad)


def test_trial_configuration_changes_only_regularization_and_uses_train_weights(tmp_path):
    rows = pd.DataFrame([dict(oasis_id=str(i), relative_path=f"c/{i}.nii.gz", target_class=c,
                             target_label=str(c), split="train") for i,c in enumerate([0]*12+[1]*6+[2]*3)])
    validation = rows.iloc[:3].copy().assign(oasis_id=["v1", "v2", "v3"], split="validation")
    path = tmp_path / "partition.csv"
    pd.concat([rows, validation]).to_csv(path, index=False)
    configs = [research.trial_config(ROOT / "configs/mri_resnet34_r4_corrected_weighted_ce.yaml",
                                     path, tmp_path/name,
                                     dict(name=name, weight_decay=wd, classifier_dropout=p),42)
               for name,wd,p in research.APPROVED_TRIALS]
    assert [c.weight_decay for c in configs] == [.0001, .001, .001]
    assert all(c.learning_rate == 1e-4 and c.seed == 42 and c.accumulation_steps == 2 for c in configs)
    assert all(np.allclose(c.class_weights, [21/36, 21/18, 21/9]) for c in configs)
    normalized = []
    for config in configs:
        raw = copy.deepcopy(config.raw)
        raw.pop("experiment")
        raw["optimizer"].pop("weight_decay")
        raw["model"].pop("classifier_dropout")
        normalized.append(raw)
    assert normalized[0] == normalized[1] == normalized[2]


def test_runner_orders_three_trials_and_requires_confirmation_before_promotion(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("regularization_runner_test", ROOT / "scripts/run_mri_regularization_screen.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    workspace = tmp_path / "research"
    workspace.mkdir()
    plan = yaml.safe_load((ROOT / "configs/mri_resnet34_regularization_screen.yaml").read_text())
    (workspace / "protocol.json").write_text(json.dumps(dict(config=plan, protected_input_sha256={}, generated_input_sha256={})))
    called = []
    def fake_training(command, **kwargs):
        name = command[-1]
        trial = next(t for t in plan["trials"] if t["name"] == name)
        directory = workspace / name
        directory.mkdir()
        checkpoint = directory / "best_checkpoint.pt"
        last = directory / "last_checkpoint.pt"
        checkpoint.write_bytes(b"expensive GPU training stub")
        last.write_bytes(b"resumable state stub")
        improved = name == "stronger_decay"
        report = dict(trial=name, initialization_sha256="matched-random-tensors",
                      weight_decay=trial["weight_decay"], classifier_dropout=trial["classifier_dropout"],
                      best_validation_epoch=3, best_checkpoint_sha256=runner.file_sha256(checkpoint),
                      last_checkpoint_sha256=runner.file_sha256(last), selected_metrics=dict(
                          validation_accuracy=.65 if improved else .6,
                          validation_macro_f1=.55 if improved else .5,
                          validation_per_class={"Dementia": {"recall": .4}}))
        (directory / "result.json").write_text(json.dumps(report))
        called.append(name)
    monkeypatch.setattr(runner.subprocess, "run", fake_training)
    runner.run(workspace)
    assert called == ["baseline", "stronger_decay", "stronger_decay_dropout"]
    comparison = json.loads((workspace / "comparison_report.json").read_text())
    assert not comparison["promoted"] and not comparison["pretrained_weights_used"]
    assert comparison["original_test_accesses"] == 0
    assert [r["trial"] for r in comparison["trials"] if r["promising_for_confirmation"]] == ["stronger_decay"]
    runner.run(workspace)
    assert len(called) == 3  # Completed comparisons cannot silently rerun selection.
