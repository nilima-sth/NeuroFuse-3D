#!/usr/bin/env python3
"""Run a guarded two-epoch MRI plus demographics early-fusion sanity check."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri.fusion.model import (  # noqa: E402
    DemographicEarlyFusionClassifier,
    load_frozen_resnet34_encoder,
    trainable_parameter_count,
)
from mri.fusion.preprocessing import DemographicPreprocessor  # noqa: E402
from mri.fusion.training import (  # noqa: E402
    align_clinical_to_mri_records,
    load_fusion_sanity_config,
    tensor_loader,
    train_fusion_epoch,
    validate_development_manifest,
    validate_fusion_epoch,
    write_json,
)
from mri.training.data import MRISplitDataset, build_transforms, create_dataloader  # noqa: E402
from mri.training.production import file_sha256, set_training_seed  # noqa: E402


CONFIG = ROOT / "configs/mri_early_fusion_demographics_sanity.yaml"


@torch.inference_mode()
def extract_embeddings(encoder, dataset, device: torch.device, *, split: str) -> np.ndarray:
    """Extract deterministic R4 embeddings from one explicitly development-only split."""
    loader = create_dataloader(dataset, batch_size=1, num_workers=0, shuffle=False)
    values: list[np.ndarray] = []
    started = time.monotonic()
    for index, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            embedding = encoder(images)
        if embedding.shape != (images.shape[0], 512) or not torch.isfinite(embedding).all():
            raise RuntimeError("Frozen R4 encoder produced an invalid embedding.")
        values.append(embedding.float().cpu().numpy())
        if index == 1 or index % 50 == 0 or index == len(loader):
            print(json.dumps({
                "stage": "embedding_extraction", "split": split, "completed": index,
                "total": len(loader), "elapsed_seconds": round(time.monotonic() - started, 1),
            }), flush=True)
    return np.concatenate(values, axis=0).astype(np.float32, copy=False)


def main() -> None:
    config = load_fusion_sanity_config(CONFIG)
    forbidden = ("best_checkpoint.pt", "training_history.json", "sanity_report.json")
    if any((config.output_dir / name).exists() for name in forbidden):
        raise FileExistsError("Fusion sanity artifacts already exist; refusing to overwrite them.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the 3D R4 embedding extraction sanity run.")
    if file_sha256(config.split_manifest) != config.split_sha256:
        raise ValueError("MRI split manifest hash differs from the frozen R4 contract.")
    if file_sha256(config.checkpoint_path) != config.checkpoint_sha256:
        raise ValueError("R4 checkpoint hash differs from the selected frozen artifact.")

    clinical = pd.read_csv(config.development_manifest)
    development_audit = validate_development_manifest(clinical)
    if clinical["split"].eq("test").any():
        raise RuntimeError("Test rows are prohibited in the early-fusion development manifest.")

    train_dataset = MRISplitDataset(
        config.development_manifest, config.processed_dir, split="train",
        transform=build_transforms(training=False),
    )
    validation_dataset = MRISplitDataset(
        config.development_manifest, config.processed_dir, split="validation",
        transform=build_transforms(training=False),
    )
    train_clinical = align_clinical_to_mri_records(clinical, train_dataset.records)
    validation_clinical = align_clinical_to_mri_records(clinical, validation_dataset.records)
    preprocessor = DemographicPreprocessor.fit(train_clinical)
    train_features = preprocessor.transform(train_clinical)
    validation_features = preprocessor.transform(validation_clinical)

    set_training_seed(config.seed)
    device = torch.device("cuda")
    encoder, backbone_checkpoint = load_frozen_resnet34_encoder(
        config.checkpoint_path,
        expected_split_hash=config.split_sha256,
        expected_epoch=config.checkpoint_epoch,
    )
    encoder.to(device)
    if any(parameter.requires_grad for parameter in encoder.parameters()):
        raise RuntimeError("R4 encoder must be entirely frozen.")
    train_embeddings = extract_embeddings(encoder, train_dataset, device, split="train")
    validation_embeddings = extract_embeddings(encoder, validation_dataset, device, split="validation")
    del encoder
    torch.cuda.empty_cache()

    train_targets = train_dataset.targets
    validation_targets = validation_dataset.targets
    train_loader = tensor_loader(
        train_embeddings, train_features, train_targets,
        batch_size=config.batch_size, shuffle=True, seed=config.seed,
    )
    validation_loader = tensor_loader(
        validation_embeddings, validation_features, validation_targets,
        batch_size=config.batch_size, shuffle=False, seed=config.seed,
    )
    set_training_seed(config.seed)
    model = DemographicEarlyFusionClassifier(
        clinical_input_dim=preprocessor.output_dim,
        mri_embedding_dim=512,
        **config.model_options,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(config.class_weights, dtype=torch.float32, device=device),
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, object]] = []
    best_macro_f1 = -1.0
    best_epoch = 0
    for epoch in range(1, config.epochs + 1):
        train_result = train_fusion_epoch(model, train_loader, criterion, optimizer, device)
        validation_result = validate_fusion_epoch(model, validation_loader, criterion, device)
        record = {"epoch": epoch, "train": train_result, "validation": validation_result}
        history.append(record)
        print(json.dumps(record, allow_nan=False), flush=True)
        macro_f1 = float(validation_result["macro_f1"])
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_epoch = epoch
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "validation_macro_f1": macro_f1,
                "preprocessor": preprocessor.to_dict(),
                "class_mapping": backbone_checkpoint["class_mapping"],
                "r4_checkpoint_sha256": config.checkpoint_sha256,
                "split_identifier_sha256": config.split_sha256,
                "clinical_feature_group": "demographics_only",
                "test_accesses": 0,
                "config": config.raw,
            }, config.output_dir / "best_checkpoint.pt")

    write_json(config.output_dir / "training_history.json", history)
    report = {
        "status": "completed",
        "scope": "bounded two-epoch frozen-backbone sanity run; not final training",
        "device": str(device),
        "development_manifest": development_audit,
        "dataset_manifest_parsed_by_training": "development_only",
        "test_dataset_constructed": False,
        "test_loader_constructed": False,
        "test_accesses": 0,
        "backbone": {
            "name": "resnet34_r4_corrected_weighted_ce",
            "frozen": True,
            "selected_epoch": config.checkpoint_epoch,
            "checkpoint_sha256": config.checkpoint_sha256,
            "split_sha256": config.split_sha256,
            "embedding_dim": 512,
        },
        "clinical": {
            "preprocessor_fit_split": "train",
            "preprocessor_fitted_rows": preprocessor.fitted_rows,
            "input_features": list(preprocessor.to_dict()["continuous_features"])
            + list(preprocessor.to_dict()["categorical_features"]),
            "encoded_feature_count": preprocessor.output_dim,
            "encoded_feature_names": list(preprocessor.feature_names),
        },
        "fusion_head": {
            "trainable_parameters": trainable_parameter_count(model),
            "optimizer": "AdamW",
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "class_weights": list(config.class_weights),
        },
        "epochs": config.epochs,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1,
        "history": history,
    }
    write_json(config.output_dir / "sanity_report.json", report)
    print(json.dumps({
        "status": "completed", "best_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1, "test_accesses": 0,
        "report": str(config.output_dir / "sanity_report.json"),
    }), flush=True)


if __name__ == "__main__":
    main()
