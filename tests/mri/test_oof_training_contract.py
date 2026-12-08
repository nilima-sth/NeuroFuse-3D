"""Contract tests for guarded R4 OOF training configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.oof import build_oof_fold_plan  # noqa: E402
from mri.fusion.oof_training import (  # noqa: E402
    build_fold_training_config,
    load_oof_protocol,
    validate_fold_manifests,
)
from mri.training.data import calculate_class_weights  # noqa: E402


def source_frame() -> pd.DataFrame:
    rows = []
    for target, count in enumerate((309, 166, 86)):
        for index in range(count):
            subject = f"c{target}-{index}"
            rows.append({
                "oasis_id": subject,
                "relative_path": f"c{target}/{subject}.nii.gz",
                "target_class": target,
                "target_label": ("Non-Demented", "Early Impairment", "Dementia")[target],
                "split": "train",
            })
    return pd.DataFrame(rows)


def test_fold_training_config_keeps_r4_policy_and_uses_fold_only_weights(tmp_path: Path):
    plans, _ = build_oof_fold_plan(source_frame())
    manifest = tmp_path / "fold.csv"
    plans[0]["training"].to_csv(manifest, index=False)
    config = build_fold_training_config(
        base_config_path=ROOT / "configs/mri_resnet34_r4_corrected_weighted_ce.yaml",
        training_manifest=manifest,
        output_dir=tmp_path / "run",
        fold=0,
    )
    assert config.model_name == "resnet34"
    assert config.loss_mode == "weighted_cross_entropy_sample_mean"
    assert config.seed == 4200
    assert config.raw["oof_contract"]["initialization"] == "from_scratch"
    assert config.raw["oof_contract"]["outer_held_not_in_this_manifest"]
    inner_targets = plans[0]["training"].loc[
        plans[0]["training"]["split"].eq("train"), "target_class"
    ].to_numpy()
    expected = calculate_class_weights(inner_targets)
    assert torch.allclose(torch.tensor(config.class_weights), expected, rtol=0, atol=1e-7)


def test_manifest_guard_rejects_original_validation_subject(tmp_path: Path):
    source = source_frame()
    original_validation = source.iloc[:120].copy()
    original_validation["oasis_id"] = "validation-" + original_validation["oasis_id"]
    original_validation["relative_path"] = "validation/" + original_validation["relative_path"]
    original_validation["split"] = "validation"
    development = pd.concat((source, original_validation), ignore_index=True)
    original_test = source.iloc[:120].copy()
    original_test["oasis_id"] = "test-" + original_test["oasis_id"]
    original_test["relative_path"] = "test/" + original_test["relative_path"]
    original_test["split"] = "test"
    original = pd.concat((source, original_validation, original_test), ignore_index=True)
    plans, _ = build_oof_fold_plan(source)
    training = plans[0]["training"].copy()
    held = plans[0]["held"].copy()
    training.loc[0, "oasis_id"] = original_validation.loc[0, "oasis_id"]
    development_path = tmp_path / "development.csv"
    original_path = tmp_path / "original.csv"
    training_path = tmp_path / "training.csv"
    held_path = tmp_path / "held.csv"
    development.to_csv(development_path, index=False)
    original.to_csv(original_path, index=False)
    training.to_csv(training_path, index=False)
    held.to_csv(held_path, index=False)
    with pytest.raises(ValueError, match="do not partition"):
        validate_fold_manifests(
            development_manifest=development_path,
            original_split_manifest=original_path,
            training_manifest=training_path,
            held_manifest=held_path,
            fold=0,
        )


def test_repository_oof_protocol_is_strict(tmp_path: Path):
    development = tmp_path / "data/processed/fusion/mri_clinical_fusion_development.csv"
    original = tmp_path / "data/manifests/mri_training_split.csv"
    development.parent.mkdir(parents=True)
    original.parent.mkdir(parents=True)
    pd.DataFrame({"split": ["train"] * 561 + ["validation"] * 120}).to_csv(development, index=False)
    pd.DataFrame({"split": ["train"] * 561 + ["validation"] * 120 + ["test"] * 120}).to_csv(original, index=False)
    raw = load_oof_protocol(
        ROOT / "configs/mri_clinical_oof_r4.yaml",
        project_root=tmp_path,
    )
    assert raw["protocol"]["original_validation_prohibited"]
    assert raw["protocol"]["original_test_prohibited"]
    assert raw["backbone"]["pretrained_checkpoint_prohibited"]
    pd.DataFrame({"split": ["train"] * 561}).to_csv(original, index=False)
    with pytest.raises(ValueError, match="Original MRI split"):
        load_oof_protocol(ROOT / "configs/mri_clinical_oof_r4.yaml", project_root=tmp_path)
