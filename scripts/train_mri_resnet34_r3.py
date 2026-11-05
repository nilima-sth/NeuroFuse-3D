#!/usr/bin/env python3
"""Audit the R3 augmentation ablation and run at most two sanity epochs."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mri.training.data import MRISplitDataset, build_transforms  # noqa: E402
from mri.training.production import (  # noqa: E402
    build_criterion, file_sha256, load_production_config, loader_for_split, run_training,
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summary(image):
    array = image.detach().cpu().numpy()
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "finite": bool(np.isfinite(array).all()), "min": float(array.min()),
            "max": float(array.max()), "mean": float(array.mean()), "std": float(array.std()),
            "nonzero_voxels": int(np.count_nonzero(array))}


def geometric_foreground_loss(before, after):
    """Fraction of source nonzero voxel centers outside the affine output FOV.

    This is a geometric proxy from final image support, not HD-BET retention QC.
    MONAI's recorded affine maps centered output coordinates to input coordinates.
    """
    operation = after.applied_operations[-1]
    if not operation["do_transforms"]:
        return 0.0
    matrix = operation["extra_info"]["extra_info"]["affine"].cpu().numpy()
    points = np.argwhere(before[0].cpu().numpy() != 0).astype(np.float64)
    center = (np.asarray(before.shape[1:]) - 1) / 2
    inverse = np.linalg.inv(matrix)
    mapped = (points - center) @ inverse[:3, :3].T + inverse[:3, 3] + center
    return float(np.any((mapped < 0) | (mapped > np.asarray(before.shape[1:]) - 1), axis=1).mean())


def augmentation_audit(config):
    dataset = MRISplitDataset(config.split_manifest, config.processed_dir, split="train",
                              transform=build_transforms(training=False))
    indices = [int(i) for c in range(3) for i in np.flatnonzero(dataset.targets == c)[:2]]
    records = []
    for index in indices:
        original = dataset[index]
        before = summary(original["image"])
        for trial in range(4):
            # The final draw forces the affine to exercise geometry regardless
            # of the three production-probability draws. Production is unchanged.
            settings = replace(config.augmentation, affine_probability=1.0) if trial == 3 else config.augmentation
            transform = build_transforms(training=True, config=settings)
            transform.set_random_state(seed=config.seed + index * 4 + trial)
            transformed = transform({**original, "image": original["image"].clone()})
            after = summary(transformed["image"])
            outside = geometric_foreground_loss(original["image"], transformed["image"])
            std_ratio = after["std"] / before["std"]
            assert after["shape"] == [1, 128, 128, 128] and after["dtype"] == "float32"
            assert after["finite"] and after["nonzero_voxels"] > 0
            assert 0.5 <= std_ratio <= 1.5, "Unexpected intensity distribution change"
            assert outside < 0.05, "More than 5% source foreground outside augmented field of view"
            assert torch.equal(transformed["target"], original["target"])
            records.append({"relative_path": original["relative_path"], "target_class": int(original["target"]),
                            "trial": trial, "forced_affine_diagnostic": trial == 3,
                            "before": before, "after": after, "std_ratio": std_ratio,
                            "geometric_foreground_outside_fraction": outside})
    return {"training_scans": len(indices), "draws": records,
            "max_geometric_foreground_outside_fraction": max(r["geometric_foreground_outside_fraction"] for r in records),
            "limitation": "Finite sample; source intensity support is a proxy, not HD-BET mask QC. Noise/shift may make background nonzero."}


def preflight(config):
    r1 = load_production_config(ROOT / "configs/mri_resnet34_training.yaml")
    fixed = lambda raw: {k: v for k, v in raw.items() if k not in {"experiment", "augmentation"}}
    assert fixed(config.raw) == fixed(r1.raw), "Non-augmentation policy differs from R1"
    assert config.seed == r1.seed and config.model_name == "resnet34"
    assert config.imbalance_strategy == "weighted_loss" and config.loss_weighted
    assert config.output_dir != r1.output_dir
    checkpoint = torch.load(r1.output_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    split_hash = file_sha256(config.split_manifest)
    assert checkpoint["config"] == r1.raw and checkpoint["split_identifier_sha256"] == split_hash
    del checkpoint
    split = pd.read_csv(config.split_manifest)
    assert len(split) == 801 and not split.relative_path.duplicated().any()
    assert split.groupby("oasis_id").split.nunique().max() == 1
    counts = {name: group.target_class.value_counts().reindex([0, 1, 2], fill_value=0).tolist()
              for name, group in split.groupby("split")}
    assert counts == {"train": [309, 166, 86], "validation": [67, 35, 18], "test": [67, 35, 18]}
    source = pd.read_csv(ROOT / "data/manifests/mri_manifest.csv").set_index("relative_path")
    aligned = source.loc[split.relative_path]
    assert np.array_equal(aligned.target_class.to_numpy(), split.target_class.to_numpy())
    assert np.array_equal(aligned.target_label.to_numpy(), split.target_label.to_numpy())
    # Directory entries only: the sealed test volumes are never opened.
    final_paths = {p.relative_to(config.processed_dir).as_posix() for p in config.processed_dir.rglob("*.nii.gz")
                   if not any(part.startswith(".") for part in p.relative_to(config.processed_dir).parts)}
    assert final_paths == set(split.relative_path)
    datasets = {name: MRISplitDataset(config.split_manifest, config.processed_dir, split=name,
                transform=build_transforms(training=name == "train", config=config.augmentation))
                for name in ("train", "validation")}
    assert isinstance(loader_for_split(datasets["train"], config, split="train").sampler, RandomSampler)
    assert isinstance(loader_for_split(datasets["validation"], config, split="validation").sampler, SequentialSampler)
    assert torch.equal(build_criterion(config, torch.device("cpu")).weight,
                       build_criterion(r1, torch.device("cpu")).weight)
    preserved = [ROOT / "configs/mri_resnet34_training.yaml", ROOT / "configs/mri_resnet34_r2_sampler.yaml",
                 config.split_manifest, ROOT / "configs/mri_preprocessing.yaml",
                 ROOT / "data/manifests/mri_manifest.csv", config.processed_dir / "preprocessing_report.json"]
    for name in ("resnet34_baseline", "resnet34_r2_sampler"):
        preserved.extend(p for p in (config.processed_dir / ".training_runs" / name).rglob("*") if p.is_file())
    return {"only_train_augmentation_policy_changed": True, "seed": config.seed,
            "augmentation": asdict(config.augmentation), "split_sha256": split_hash,
            "counts": counts, "model_ready_paths": len(final_paths),
            "normal_sampling": True, "weighted_cross_entropy": True,
            "validation_test_transform": "identity (test verified with synthetic data only)",
            "preserved_sha256": {str(p): file_sha256(p) for p in preserved}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config = load_production_config(ROOT / "configs/mri_resnet34_r3_augmentation.yaml")
    if any((config.output_dir / name).exists() for name in ("last_checkpoint.pt", "training_history.json")):
        raise FileExistsError("R3 results already exist; refusing to overwrite or continue them.")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    checks = preflight(config)
    write_json(config.output_dir / "preflight.json", checks)
    audit = augmentation_audit(config)
    write_json(config.output_dir / "augmentation_sanity.json", audit)
    print(json.dumps({"preflight_passed": True, "augmentation_draws": len(audit["draws"]),
                      "max_geometric_foreground_outside_fraction": audit["max_geometric_foreground_outside_fraction"]}), flush=True)
    if args.preflight_only:
        return
    original_getitem = MRISplitDataset.__getitem__
    reads = {"train": Counter(), "validation": Counter(), "test": Counter()}
    validation_digests = {}

    def audited_getitem(dataset, index):
        row = dataset.records.iloc[index]
        split = str(row["split"])
        if split not in {"train", "validation"}:
            raise RuntimeError("Sealed test access prohibited")
        item = original_getitem(dataset, index)
        assert torch.any(item["image"] != 0), "Empty augmented image"
        path = item["relative_path"]
        reads[split][path] += 1
        if split == "validation":
            digest = hashlib.sha256(item["image"].cpu().numpy().tobytes()).hexdigest()
            assert digest == validation_digests.setdefault(path, digest), "Validation tensor changed across epochs"
        return item

    with patch.object(MRISplitDataset, "__getitem__", audited_getitem):
        result = run_training(config, epochs=2, stop_on_prediction_collapse=True)
    result["dataset_accesses"] = {name: {"total": sum(c.values()), "unique_paths": len(c),
                                        "reads_per_path": sorted(set(c.values()))} for name, c in reads.items()}
    result["validation_tensors_identical_across_epochs"] = True
    result["preserved_artifacts_unchanged"] = all(file_sha256(Path(p)) == digest for p, digest in checks["preserved_sha256"].items())
    assert result["preserved_artifacts_unchanged"]
    write_json(config.output_dir / "sanity_report.json", result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
