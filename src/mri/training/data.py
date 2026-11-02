"""Model-ready MRI dataset, transforms, and class-balance utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.transforms import Compose, RandAffined, RandGaussianNoised, RandShiftIntensityd
from torch.utils.data import DataLoader, Dataset, Sampler


SPLIT_COLUMNS = {"oasis_id", "relative_path", "target_class", "target_label", "split"}
VALID_SPLITS = {"train", "validation", "test"}


@dataclass(frozen=True)
class AugmentationConfig:
    """Conservative full-field MRI augmentation settings for training only."""

    affine_probability: float = 0.35
    rotation_degrees: float = 3.0
    translation_voxels: float = 2.0
    scale_fraction: float = 0.02
    intensity_shift_probability: float = 0.20
    intensity_shift_offset: float = 0.05
    noise_probability: float = 0.15
    noise_std: float = 0.01


def build_transforms(*, training: bool, config: AugmentationConfig | None = None) -> Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Return training augmentation or deterministic identity for validation/test."""
    if not training:
        return Compose([])
    config = config or AugmentationConfig()
    radians = float(np.deg2rad(config.rotation_degrees))
    return Compose([
        RandAffined(
            keys="image",
            prob=config.affine_probability,
            rotate_range=(radians, radians, radians),
            translate_range=(config.translation_voxels,) * 3,
            scale_range=(config.scale_fraction,) * 3,
            mode="bilinear",
            padding_mode="border",
        ),
        RandShiftIntensityd(
            keys="image", prob=config.intensity_shift_probability, offsets=config.intensity_shift_offset,
        ),
        RandGaussianNoised(keys="image", prob=config.noise_probability, mean=0.0, std=config.noise_std),
    ])


def _load_qc_exclusions(processed_dir: Path) -> set[str]:
    report_path = processed_dir / "preprocessing_report.json"
    if not report_path.is_file():
        raise FileNotFoundError("Missing preprocessing_report.json required to reject QC exclusions.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        str(record["relative_path"])
        for record in report.get("exclusions", [])
        if record.get("preprocessing_outcome") == "EXCLUDED_QC"
    }


class MRISplitDataset(Dataset[dict[str, Any]]):
    """Read only final model-ready NIfTIs using split-manifest CDR targets."""

    def __init__(
        self,
        split_manifest: Path,
        processed_dir: Path,
        *,
        split: str,
        transform: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; expected one of {sorted(VALID_SPLITS)}.")
        records = pd.read_csv(split_manifest)
        missing = SPLIT_COLUMNS.difference(records.columns)
        if missing:
            raise ValueError(f"Split manifest is missing columns: {', '.join(sorted(missing))}")
        records = records.loc[records["split"] == split].copy()
        if records.empty:
            raise ValueError(f"Split manifest has no records for {split!r}.")
        if records["relative_path"].duplicated().any():
            raise ValueError("Split manifest repeats a relative_path within a split.")
        records["target_class"] = pd.to_numeric(records["target_class"], errors="raise").astype(int)
        if not records["target_class"].isin({0, 1, 2}).all():
            raise ValueError("Split manifest target_class values must be 0, 1, or 2.")
        exclusions = _load_qc_exclusions(processed_dir)
        if set(records["relative_path"].astype(str)) & exclusions:
            raise ValueError("A preprocessing-QC-excluded scan cannot enter an MRI Dataset.")
        for relative in records["relative_path"].astype(str):
            relative_path = Path(relative)
            if relative_path.is_absolute() or ".." in relative_path.parts or not relative.endswith(".nii.gz"):
                raise ValueError(f"Unsafe or unsupported final MRI relative_path: {relative}")
            if any(part.startswith(".") for part in relative_path.parts):
                raise ValueError(f"Hidden/intermediate path cannot enter an MRI Dataset: {relative}")
            if not (processed_dir / relative_path).is_file():
                raise FileNotFoundError(f"Missing final model-ready MRI: {processed_dir / relative_path}")
        self.records = records.reset_index(drop=True)
        self.processed_dir = processed_dir
        self.transform = transform if transform is not None else build_transforms(training=split == "train")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        '''reads the split csv then load data then checks and prepares tensor and target class'''
        row = self.records.iloc[index]
        relative_path = Path(str(row["relative_path"]))
        image_path = self.processed_dir / relative_path
        try:
            image = nib.load(str(image_path))
            volume = np.asarray(image.dataobj, dtype=np.float32)
        except Exception as error:
            raise RuntimeError(f"Unreadable final model-ready MRI: {image_path}") from error
        if image.ndim != 3 or volume.shape != (128, 128, 128):
            raise ValueError(f"Final MRI must be 3D 128³: {image_path} has shape {volume.shape}.")
        if not np.isfinite(volume).all():
            raise ValueError(f"Final MRI contains NaN or Inf: {image_path}")
        if not np.any(volume != 0):
            raise ValueError(f"Final MRI has an empty brain region: {image_path}")
        sample: dict[str, Any] = {
            "image": torch.from_numpy(np.ascontiguousarray(volume)).unsqueeze(0),
            "target": torch.tensor(int(row["target_class"]), dtype=torch.long),
            "relative_path": str(row["relative_path"]),
            "oasis_id": str(row["oasis_id"]),
        }
        sample = self.transform(sample)
        image_tensor = sample["image"]
        if tuple(image_tensor.shape) != (1, 128, 128, 128):
            raise RuntimeError("MRI transform changed the required [1, 128, 128, 128] shape.")
        if image_tensor.dtype != torch.float32 or not torch.isfinite(image_tensor).all():
            raise RuntimeError("MRI transform produced a non-finite or non-float32 tensor.")
        return sample

    @property
    def targets(self) -> np.ndarray:
        return self.records["target_class"].to_numpy(dtype=np.int64, copy=True)


def create_dataloader(
    dataset: MRISplitDataset,
    *,
    batch_size: int = 1,
    num_workers: int = 0,
    shuffle: bool | None = None,
    pin_memory: bool | None = None,
    sampler: Sampler[int] | None = None,
) -> DataLoader[dict[str, Any]]:
    """Create a small, predictable DataLoader; only training is shuffled by default."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least one.")
    if shuffle is None:
        shuffle = dataset.records["split"].iloc[0] == "train"
    if sampler is not None and shuffle:
        raise ValueError("A DataLoader cannot combine explicit sampling with shuffle=True.")
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                      num_workers=num_workers, pin_memory=pin_memory)


def calculate_class_weights(targets: np.ndarray | list[int], *, num_classes: int = 3) -> torch.Tensor:
    """Return balanced cross-entropy weights: N / (K × count_class)."""
    values = np.asarray(targets, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Class weights require a non-empty one-dimensional target array.")
    counts = np.bincount(values, minlength=num_classes)
    if len(counts) != num_classes or np.any(counts == 0):
        raise ValueError("Every class must appear in training targets before calculating class weights.")
    return torch.tensor(values.size / (num_classes * counts), dtype=torch.float32)
