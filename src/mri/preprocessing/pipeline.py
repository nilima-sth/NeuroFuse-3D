"""Manifest-driven Phase 1B MRI preprocessing and quality control."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from monai.transforms import NormalizeIntensity, ScaleIntensityRangePercentiles, SpatialCrop, SpatialPad
from tqdm import tqdm


PIPELINE_VERSION = "phase1b-manifest-v2-bbox-crop"
MANIFEST_REQUIRED_COLUMNS = {"relative_path", "eligible_for_training"}


@dataclass(frozen=True)
class PreprocessingConfig:
    """Parameters and local paths for the Phase 1B preprocessing pipeline."""

    raw_mri_dir: Path
    manifest_path: Path
    output_dir: Path
    intermediate_dir: Path
    target_spacing: tuple[float, float, float] = (1.5, 1.5, 1.5)
    output_shape: tuple[int, int, int] = (128, 128, 128)
    crop_center_method: str = "hdbet_mask_bbox_center"
    lower_percentile: float = 0.5
    upper_percentile: float = 99.5
    n4_shrink_factor: int = 4
    n4_maximum_iterations: tuple[int, int, int, int] = (50, 50, 50, 50)
    hdbet_device: str = "cpu"
    disable_hdbet_tta: bool = True
    hdbet_batch_size: int = 16
    centroid_offset_warn_voxels: float = 8.0
    boundary_margin_voxels: int = 2
    normalized_mean_tolerance: float = 0.05
    normalized_std_tolerance: float = 0.05
    foreground_fraction_warning_range: tuple[float, float] = (0.01, 0.75)

    def as_report_dict(self) -> dict[str, Any]:
        """Return JSON-compatible effective parameters without fixed system paths."""
        values = asdict(self)
        for key in ("raw_mri_dir", "manifest_path", "output_dir", "intermediate_dir"):
            values[key] = str(values[key])
        return values

    def fingerprint(self) -> str:
        """Hash values that define a reproducible model-input representation."""
        values = self.as_report_dict()
        for key in ("raw_mri_dir", "manifest_path", "output_dir", "intermediate_dir"):
            values.pop(key)
        # Batch size changes HD-BET launch efficiency, not the image transformation.
        values.pop("hdbet_batch_size")
        payload = json.dumps({"pipeline_version": PIPELINE_VERSION, **values}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def require_hdbet() -> str:
    """Return the HD-BET executable or raise an actionable dependency error."""
    executable = shutil.which("hd-bet")
    if executable is None:
        raise RuntimeError(
            "HD-BET executable was not found. Install/configure HD-BET before running "
            "MRI preprocessing (for example: python -m pip install hd-bet)."
        )
    return executable


def _nii_gz_path(path: Path) -> Path:
    """Normalize an intermediate filename to the .nii.gz suffix required by HD-BET."""
    if path.name.endswith(".nii.gz"):
        return path
    if path.name.endswith(".nii"):
        return path.with_name(f"{path.name[:-4]}.nii.gz")
    raise ValueError(f"Unsupported NIfTI filename: {path.name}")


def _hdbet_mask_path(brain_path: Path) -> Path:
    if not brain_path.name.endswith(".nii.gz"):
        raise ValueError(f"HD-BET output must end with .nii.gz: {brain_path.name}")
    return brain_path.with_name(f"{brain_path.name[:-7]}_bet.nii.gz")


def load_and_canonicalize(source_path: Path, destination_path: Path) -> None:
    """Load a NIfTI image, reorient it to canonical RAS, and save it as .nii.gz."""
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_image = nib.as_closest_canonical(nib.load(str(source_path)))
    nib.save(canonical_image, str(destination_path))


def run_hdbet(
    canonical_path: Path,
    brain_path: Path,
    *,
    device: str,
    disable_tta: bool,
) -> tuple[Path, Path]:
    """Run HD-BET's file-input CLI and verify both brain and mask outputs."""
    executable = require_hdbet()
    if not canonical_path.name.endswith(".nii.gz") or not brain_path.name.endswith(".nii.gz"):
        raise ValueError("HD-BET file input and output must use .nii.gz filenames.")
    brain_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "-i",
        str(canonical_path),
        "-o",
        str(brain_path),
        "-device",
        device,
        "--save_bet_mask",
    ]
    if disable_tta:
        command.append("--disable_tta")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or "HD-BET exited unsuccessfully.").strip()
        raise RuntimeError(f"HD-BET failed for {canonical_path.name}: {detail[-1000:]}") from error
    mask_path = _hdbet_mask_path(brain_path)
    if not brain_path.is_file() or not mask_path.is_file():
        raise RuntimeError(
            "HD-BET completed without both expected outputs: "
            f"brain={brain_path}, mask={mask_path}."
        )
    return brain_path, mask_path


def run_hdbet_batch(
    input_dir: Path,
    output_dir: Path,
    *,
    device: str,
    disable_tta: bool,
) -> None:
    """Run HD-BET once on a flat folder of canonical NIfTI inputs."""
    executable = require_hdbet()
    if not input_dir.is_dir() or not any(input_dir.glob("*.nii.gz")):
        raise ValueError("HD-BET batch input directory must contain at least one .nii.gz file.")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        executable, "-i", str(input_dir), "-o", str(output_dir), "-device", device, "--save_bet_mask",
    ]
    if disable_tta:
        command.append("--disable_tta")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or "HD-BET exited unsuccessfully.").strip()
        raise RuntimeError(f"HD-BET batch failed for {input_dir}: {detail[-1000:]}") from error


def n4_bias_correction(
    brain_path: Path,
    mask_path: Path,
    *,
    shrink_factor: int,
    maximum_iterations: tuple[int, ...],
) -> sitk.Image:
    """Estimate N4 on a shrunk HD-BET-mask-guided image and apply it at full resolution."""
    image = sitk.ReadImage(str(brain_path), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(mask_path), sitk.sitkUInt8)
    shrink = [shrink_factor] * image.GetDimension()
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations(list(maximum_iterations))
    corrector.Execute(sitk.Shrink(image, shrink), sitk.Shrink(mask, shrink))
    return image / sitk.Exp(corrector.GetLogBiasFieldAsImage(image))


def resample_to_spacing(image: sitk.Image, target_spacing: tuple[float, float, float]) -> sitk.Image:
    """Linearly resample MRI intensities to the target isotropic spacing."""
    new_size = [
        max(1, int(round(size * spacing / target)))
        for size, spacing, target in zip(image.GetSize(), image.GetSpacing(), target_spacing)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(sitk.sitkLinear)
    return resampler.Execute(image)


def resample_binary_mask_to_reference(mask: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Resample a binary HD-BET mask to a target image grid with nearest-neighbour interpolation."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    return sitk.Cast(resampler.Execute(sitk.Cast(mask > 0, sitk.sitkUInt8)) > 0, sitk.sitkUInt8)


def compute_foreground_centroid(volume: np.ndarray) -> np.ndarray:
    """Return the nonzero brain-foreground centroid in x/y/z voxel coordinates."""
    coordinates = np.argwhere(volume != 0)
    if coordinates.size == 0:
        raise ValueError("Empty foreground: HD-BET likely produced an empty brain mask.")
    return coordinates.mean(axis=0)


def compute_mask_bounding_box_center(mask: np.ndarray) -> np.ndarray:
    """Return the HD-BET foreground bounding-box centre in x/y/z voxel coordinates."""
    coordinates = np.argwhere(mask.astype(bool))
    if coordinates.size == 0:
        raise ValueError("Empty HD-BET mask: cannot compute a crop centre.")
    return (coordinates.min(axis=0) + coordinates.max(axis=0)) / 2.0


def foreground_centered_crop_and_pad(
    volume: np.ndarray,
    centroid: np.ndarray,
    output_shape: tuple[int, int, int],
) -> np.ndarray:
    """Crop around brain mass, then symmetrically pad to the exact output shape."""
    tensor = torch.from_numpy(volume.astype(np.float32, copy=False)).unsqueeze(0)
    cropped = SpatialCrop(
        roi_center=[int(round(value)) for value in centroid], roi_size=output_shape
    )(tensor)
    return SpatialPad(spatial_size=output_shape, method="symmetric")(cropped).squeeze(0).numpy()


def inspect_mask_retention(
    pre_crop_mask: np.ndarray,
    cropped_mask: np.ndarray,
    *,
    boundary_warning_margin: int,
) -> dict[str, Any]:
    """Quantify direct HD-BET mask retention after a crop/pad operation.

    This is intentionally independent of image intensities: one lost binary mask
    voxel is a hard failure, while retained masks at or near an edge are warnings.
    """
    source = pre_crop_mask.astype(bool)
    cropped = cropped_mask.astype(bool)
    source_coordinates = np.argwhere(source)
    if source_coordinates.size == 0:
        raise ValueError("Empty resampled HD-BET mask: cannot evaluate crop retention.")
    before = int(source.sum())
    retained = int(cropped.sum())
    if retained > before:
        raise RuntimeError("Cropped HD-BET mask contains more foreground than its pre-crop mask.")
    removed = before - retained
    source_extent = source_coordinates.max(axis=0) - source_coordinates.min(axis=0) + 1
    cropped_coordinates = np.argwhere(cropped)
    if cropped_coordinates.size == 0:
        low_margin = high_margin = np.full(3, -1, dtype=int)
        touches_boundary = True
    else:
        minimum = cropped_coordinates.min(axis=0)
        maximum = cropped_coordinates.max(axis=0)
        low_margin = minimum
        high_margin = np.asarray(cropped.shape) - 1 - maximum
        touches_boundary = bool(np.any(low_margin == 0) or np.any(high_margin == 0))
    minimum_margin = int(min(low_margin.min(), high_margin.min()))
    if removed > 0:
        status, reason = "FAIL", "mask_foreground_clipped"
    elif touches_boundary or minimum_margin <= boundary_warning_margin:
        status, reason = "WARNING", "mask_foreground_near_crop_boundary"
    else:
        status, reason = "PASS", None
    return {
        "pre_crop_mask_voxel_count": before,
        "retained_mask_voxel_count": retained,
        "removed_mask_voxel_count": removed,
        "removed_mask_percentage": float(100.0 * removed / before),
        "bounding_box_extent_voxels_xyz": [int(value) for value in source_extent],
        "low_margin_voxels_xyz": [int(value) for value in low_margin],
        "high_margin_voxels_xyz": [int(value) for value in high_margin],
        "minimum_boundary_margin_voxels": minimum_margin,
        "touches_boundary": touches_boundary,
        "mask_retention_qc_status": status,
        "mask_retention_qc_reason": reason,
    }


def scale_intensity_and_normalize(
    volume: np.ndarray,
    *,
    lower_percentile: float,
    upper_percentile: float,
) -> np.ndarray:
    """Percentile-scale to [0, 1], then z-score only nonzero brain voxels."""
    tensor = torch.from_numpy(volume.astype(np.float32, copy=False)).unsqueeze(0)
    tensor = ScaleIntensityRangePercentiles(
        lower=lower_percentile,
        upper=upper_percentile,
        b_min=0.0,
        b_max=1.0,
        clip=True,
    )(tensor)
    return NormalizeIntensity(nonzero=True, channel_wise=True)(tensor).squeeze(0).numpy()


def inspect_volume(
    volume: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    config: PreprocessingConfig,
    mask_retention: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate detailed per-volume QC statistics and classify PASS, WARNING, or FAIL."""
    reasons: list[str] = []
    stats: dict[str, Any] = {
        "shape": list(volume.shape),
        "spacing": list(spacing),
        "n_nan": int(np.isnan(volume).sum()),
        "n_inf": int(np.isinf(volume).sum()),
        "total_voxel_count": int(volume.size),
    }
    if tuple(volume.shape) != config.output_shape:
        reasons.append("wrong_output_shape")
    if not np.allclose(spacing, config.target_spacing, rtol=0, atol=1e-4):
        reasons.append("wrong_output_spacing")
    if stats["n_nan"] or stats["n_inf"]:
        reasons.append("non_finite_values")
    if mask_retention is not None:
        stats["mask_retention"] = mask_retention
        if mask_retention["mask_retention_qc_status"] == "FAIL":
            reasons.append("mask_foreground_clipped")
        elif mask_retention["mask_retention_qc_status"] == "WARNING":
            reasons.append("mask_foreground_near_crop_boundary")
    foreground = volume != 0
    coordinates = np.argwhere(foreground)
    count = int(foreground.sum())
    stats["nonzero_voxel_count"] = count
    stats["foreground_fraction"] = float(count / volume.size) if volume.size else 0.0
    if count == 0:
        reasons.append("empty_foreground")
        stats.update(
            mean_nonzero=None, std_nonzero=None, foreground_centroid=None,
            centroid_offset_voxels=None, foreground_min_coordinate=None,
            foreground_max_coordinate=None, boundary_touch_axes=None,
            centroid_ok=False, boundary_ok=False,
        )
    else:
        values = volume[foreground]
        centroid = coordinates.mean(axis=0)
        minimums, maximums = coordinates.min(axis=0), coordinates.max(axis=0)
        offset = float(np.linalg.norm(centroid - (np.asarray(volume.shape) - 1) / 2.0))
        boundary_axes = [
            axis for axis, size in enumerate(volume.shape)
            if minimums[axis] <= config.boundary_margin_voxels
            or maximums[axis] >= size - 1 - config.boundary_margin_voxels
        ]
        stats.update(
            mean_nonzero=float(values.mean()), std_nonzero=float(values.std()),
            foreground_centroid=[float(value) for value in centroid],
            centroid_offset_voxels=offset,
            foreground_min_coordinate=[int(value) for value in minimums],
            foreground_max_coordinate=[int(value) for value in maximums],
            boundary_touch_axes=boundary_axes,
            centroid_ok=offset <= config.centroid_offset_warn_voxels,
            boundary_ok=not boundary_axes,
        )
        if stats["std_nonzero"] == 0:
            reasons.append("zero_foreground_standard_deviation")
        if not stats["centroid_ok"]:
            reasons.append("centroid_offset_warning")
        if not stats["boundary_ok"]:
            reasons.append("foreground_touches_crop_boundary")
        lower_fraction, upper_fraction = config.foreground_fraction_warning_range
        if not lower_fraction <= stats["foreground_fraction"] <= upper_fraction:
            reasons.append("unusual_foreground_fraction")
        if (
            abs(stats["mean_nonzero"]) > config.normalized_mean_tolerance
            or abs(stats["std_nonzero"] - 1.0) > config.normalized_std_tolerance
        ):
            reasons.append("normalization_distribution_warning")
    fatal = {
        "wrong_output_shape", "wrong_output_spacing", "non_finite_values",
        "empty_foreground", "zero_foreground_standard_deviation", "mask_foreground_clipped",
    }
    status = "FAIL" if any(reason in fatal for reason in reasons) else "WARNING" if reasons else "PASS"
    return {**stats, "qc_status": status, "qc_reasons": reasons}


def output_path_for(relative_path: Path, output_dir: Path) -> Path:
    return output_dir / relative_path


def metadata_path_for(relative_path: Path, output_dir: Path) -> Path:
    """Keep provenance out of image folders while preserving source hierarchy."""
    normalized = _nii_gz_path(relative_path)
    stem = normalized.name[:-7]
    return output_dir / ".metadata" / normalized.parent / f"{stem}.json"


def _legacy_sidecar_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.name}.metadata.json")


def _validate_final_nifti(output_path: Path, config: PreprocessingConfig) -> None:
    """Raise when a purported final output cannot safely be reused."""
    try:
        image = nib.load(str(output_path))
        volume = np.asarray(image.dataobj, dtype=np.float32)
    except Exception as error:
        raise RuntimeError("Existing output is not a readable NIfTI; rerun from valid intermediates.") from error
    if image.ndim != 3 or tuple(image.shape) != config.output_shape:
        raise RuntimeError("Existing output has the wrong shape; rerun from valid intermediates.")
    if np.dtype(image.get_data_dtype()) != np.dtype(np.float32):
        raise RuntimeError("Existing output is not float32; rerun from valid intermediates.")
    if not np.allclose(image.header.get_zooms()[:3], config.target_spacing, rtol=0, atol=1e-4):
        raise RuntimeError("Existing output has the wrong spacing; rerun from valid intermediates.")
    if not np.isfinite(volume).all():
        raise RuntimeError("Existing output contains NaN or Inf; rerun from valid intermediates.")
    foreground = volume[volume != 0]
    if foreground.size == 0:
        raise RuntimeError("Existing output has an empty foreground; rerun from valid intermediates.")
    if (
        abs(float(foreground.mean())) > config.normalized_mean_tolerance
        or abs(float(foreground.std()) - 1.0) > config.normalized_std_tolerance
    ):
        raise RuntimeError("Existing output fails normalization validation; rerun from valid intermediates.")


def _existing_output_status(
    output_path: Path, metadata_path: Path, config: PreprocessingConfig,
) -> dict[str, Any] | None:
    if not output_path.exists():
        return None
    sidecar = metadata_path
    legacy_sidecar = _legacy_sidecar_path(output_path)
    if not sidecar.exists() and legacy_sidecar.exists():
        # One-time, non-destructive provenance migration for already valid outputs.
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy_sidecar), str(sidecar))
    if not sidecar.exists():
        raise RuntimeError("Existing output has no provenance sidecar; rerun with --force to replace it.")
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError("Existing output provenance sidecar is unreadable; rerun with --force.") from error
    if metadata.get("configuration_fingerprint") != config.fingerprint():
        raise RuntimeError("Existing output uses a different preprocessing configuration; rerun with --force.")
    if metadata.get("qc_status") not in {"PASS", "WARNING"}:
        raise RuntimeError("Existing output has an unacceptable prior QC status; rerun from valid intermediates.")
    retention = metadata.get("mask_retention")
    if not isinstance(retention, dict) or retention.get("removed_mask_voxel_count") != 0:
        raise RuntimeError("Existing output lacks acceptable zero-loss mask-retention provenance; rerun from valid intermediates.")
    _validate_final_nifti(output_path, config)
    return {
        "reason": "existing output matches current configuration and validation",
        "qc": {
            "qc_status": metadata["qc_status"],
            "qc_reasons": metadata.get("qc_reasons", []),
            "mask_retention": retention,
        },
        "mask_retention": retention,
    }


def _validate_hdbet_intermediates(brain_path: Path, mask_path: Path) -> None:
    """Verify reusable HD-BET outputs before skipping the expensive segmentation stage."""
    try:
        brain = nib.load(str(brain_path))
        mask = nib.load(str(mask_path))
        brain_data = np.asarray(brain.dataobj, dtype=np.float32)
        mask_data = np.asarray(mask.dataobj, dtype=np.float32)
    except Exception as error:
        raise RuntimeError("Reusable HD-BET outputs are unreadable.") from error
    if brain.ndim != 3 or mask.ndim != 3 or brain.shape != mask.shape:
        raise RuntimeError("Reusable HD-BET brain and mask shapes are incompatible.")
    if not np.allclose(brain.affine, mask.affine, rtol=0, atol=1e-4):
        raise RuntimeError("Reusable HD-BET brain and mask grids are incompatible.")
    if not np.isfinite(brain_data).all() or not np.isfinite(mask_data).all():
        raise RuntimeError("Reusable HD-BET outputs contain NaN or Inf.")
    if not np.any(brain_data != 0) or not np.any(mask_data > 0):
        raise RuntimeError("Reusable HD-BET outputs have empty foreground.")


def _scan_paths(relative_path: Path, config: PreprocessingConfig) -> dict[str, Path]:
    canonical_path = config.intermediate_dir / "canonical_ras" / _nii_gz_path(relative_path)
    brain_path = config.intermediate_dir / "skullstripped" / _nii_gz_path(relative_path)
    output_path = output_path_for(relative_path, config.output_dir)
    return {
        "canonical_file": canonical_path,
        "brain_file": brain_path,
        "brain_mask_file": _hdbet_mask_path(brain_path),
        "resampled_brain_mask_file": config.intermediate_dir / "resampled_masks" / _nii_gz_path(relative_path),
        "output_file": output_path,
        "metadata_file": metadata_path_for(relative_path, config.output_dir),
    }


def _scan_record(relative_path: Path, config: PreprocessingConfig) -> dict[str, Any]:
    paths = _scan_paths(relative_path, config)
    return {
        "relative_path": relative_path.as_posix(), "source_file": str(config.raw_mri_dir / relative_path),
        **{key: str(value) for key, value in paths.items()},
    }


def _attach_manifest_fields(record: dict[str, Any], manifest_row: pd.Series | None) -> dict[str, Any]:
    """Attach CDR-derived manifest fields without ever using source folders as labels."""
    if manifest_row is None:
        return record
    target_class = manifest_row.get("target_class")
    target_label = manifest_row.get("target_label")
    return {
        **record,
        "target_class": None if pd.isna(target_class) else int(target_class),
        "target_label": None if pd.isna(target_label) else str(target_label),
    }


def _prepare_canonical(relative_path: Path, config: PreprocessingConfig, *, force: bool) -> Path:
    paths = _scan_paths(relative_path, config)
    source_path = config.raw_mri_dir / relative_path
    if not source_path.is_file():
        raise FileNotFoundError("missing_manifest_selected_raw_mri")
    if force or not paths["canonical_file"].is_file():
        load_and_canonicalize(source_path, paths["canonical_file"])
    return paths["canonical_file"]


def _retention_exclusion_from_existing_mask(
    relative_path: Path, config: PreprocessingConfig,
) -> dict[str, Any] | None:
    """Classify an existing resampled mask without rerunning N4 or HD-BET.

    A failed retention check is an explicit model-ready exclusion, not a change to
    temporal eligibility. Returning ``None`` means normal post-processing is
    still needed.
    """
    paths = _scan_paths(relative_path, config)
    mask_path = paths["resampled_brain_mask_file"]
    if not mask_path.is_file():
        return None
    try:
        mask_image = sitk.ReadImage(str(mask_path), sitk.sitkUInt8)
        if mask_image.GetDimension() != 3:
            return None
        mask_volume = sitk.GetArrayFromImage(mask_image).transpose(2, 1, 0).astype(bool)
        crop_center = compute_mask_bounding_box_center(mask_volume)
        cropped_mask = foreground_centered_crop_and_pad(mask_volume, crop_center, config.output_shape).astype(bool)
        retention = inspect_mask_retention(
            mask_volume, cropped_mask, boundary_warning_margin=config.boundary_margin_voxels,
        )
    except Exception:
        return None
    if retention["mask_retention_qc_status"] != "FAIL":
        return None
    return {
        **_scan_record(relative_path, config),
        "status": "failed",
        "preprocessing_outcome": "EXCLUDED_QC",
        "exclusion_reason": "brain_mask_not_fully_retainable_in_128_crop",
        "failure_reason": "brain_mask_not_fully_retainable_in_128_crop",
        "hdbet_status": "reused_existing",
        "mask_retention": retention,
        "qc": {
            "qc_status": "FAIL",
            "qc_reasons": ["mask_foreground_clipped"],
            "mask_retention": retention,
        },
        "crop_center_from_resampled_mask_bbox_xyz": [float(value) for value in crop_center],
    }


def _batch_stage_name(relative_path: Path) -> str:
    digest = hashlib.sha256(relative_path.as_posix().encode("utf-8")).hexdigest()[:16]
    return f"{digest}.nii.gz"


def prepare_hdbet_batch(
    relative_paths: list[Path], config: PreprocessingConfig, *, batch_index: int, force: bool,
) -> dict[Path, dict[str, Any]]:
    """Canonicalize pending scans, run one HD-BET folder job, and map outputs back safely."""
    if not relative_paths:
        return {}
    batch_dir = config.intermediate_dir / "hdbet_batches" / f"batch_{batch_index:04d}"
    input_dir, output_dir = batch_dir / "input", batch_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[Path, dict[str, Any]] = {}
    for relative_path in relative_paths:
        canonical_path = _prepare_canonical(relative_path, config, force=force)
        staged_name = _batch_stage_name(relative_path)
        staged_input = input_dir / staged_name
        staged_input.parent.mkdir(parents=True, exist_ok=True)
        # Staging is disposable diagnostic orchestration; canonical source intermediates remain authoritative.
        shutil.copy2(canonical_path, staged_input)
        paths = _scan_paths(relative_path, config)
        mapping[relative_path] = {
            "staged_input": str(staged_input), "staged_output": str(output_dir / staged_name),
            "brain_file": str(paths["brain_file"]), "brain_mask_file": str(paths["brain_mask_file"]),
        }
    (batch_dir / "mapping.json").write_text(
        json.dumps({path.as_posix(): details for path, details in mapping.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    run_hdbet_batch(input_dir, output_dir, device=config.hdbet_device, disable_tta=config.disable_hdbet_tta)
    for relative_path, details in mapping.items():
        staged_brain = Path(details["staged_output"])
        staged_mask = _hdbet_mask_path(staged_brain)
        if not staged_brain.is_file() or not staged_mask.is_file():
            raise RuntimeError(f"HD-BET batch output missing for {relative_path.as_posix()}.")
        paths = _scan_paths(relative_path, config)
        paths["brain_file"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(staged_brain, paths["brain_file"])
        shutil.copy2(staged_mask, paths["brain_mask_file"])
        _validate_hdbet_intermediates(paths["brain_file"], paths["brain_mask_file"])
        details["hdbet_status"] = "batched_recomputed"
        details["batch_directory"] = str(batch_dir)
    return mapping


def _postprocess_hdbet_outputs(
    relative_path: Path, config: PreprocessingConfig, *, hdbet_status: str,
) -> dict[str, Any]:
    """Run unchanged post-HD-BET stages for a prepared brain image and mask."""
    record = _scan_record(relative_path, config)
    paths = _scan_paths(relative_path, config)
    try:
        if config.crop_center_method != "hdbet_mask_bbox_center":
            raise ValueError(f"Unsupported crop_center_method: {config.crop_center_method}")
        if not paths["brain_file"].is_file() or not paths["brain_mask_file"].is_file():
            raise RuntimeError("Missing prepared HD-BET brain image or mask.")
        n4_image = n4_bias_correction(
            paths["brain_file"], paths["brain_mask_file"], shrink_factor=config.n4_shrink_factor,
            maximum_iterations=config.n4_maximum_iterations,
        )
        resampled = resample_to_spacing(n4_image, config.target_spacing)
        if not np.allclose(resampled.GetSpacing(), config.target_spacing, rtol=0, atol=1e-6):
            raise RuntimeError(f"Resampling did not produce target spacing {config.target_spacing}.")
        resampled_mask = resample_binary_mask_to_reference(
            sitk.ReadImage(str(paths["brain_mask_file"]), sitk.sitkUInt8), resampled,
        )
        paths["resampled_brain_mask_file"].parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(resampled_mask, str(paths["resampled_brain_mask_file"]))
        volume = sitk.GetArrayFromImage(resampled).transpose(2, 1, 0).astype(np.float32)
        mask_volume = sitk.GetArrayFromImage(resampled_mask).transpose(2, 1, 0).astype(bool)
        crop_center = compute_mask_bounding_box_center(mask_volume)
        cropped_mask = foreground_centered_crop_and_pad(mask_volume, crop_center, config.output_shape).astype(bool)
        mask_retention = inspect_mask_retention(
            mask_volume, cropped_mask, boundary_warning_margin=config.boundary_margin_voxels,
        )
        volume = foreground_centered_crop_and_pad(volume, crop_center, config.output_shape)
        volume = scale_intensity_and_normalize(
            volume, lower_percentile=config.lower_percentile, upper_percentile=config.upper_percentile,
        )
        qc = inspect_volume(volume, spacing=config.target_spacing, config=config, mask_retention=mask_retention)
        if qc["qc_status"] == "FAIL":
            if mask_retention["mask_retention_qc_status"] == "FAIL":
                return {
                    **record,
                    "status": "failed",
                    "preprocessing_outcome": "EXCLUDED_QC",
                    "exclusion_reason": "brain_mask_not_fully_retainable_in_128_crop",
                    "failure_reason": "brain_mask_not_fully_retainable_in_128_crop",
                    "hdbet_status": hdbet_status,
                    "qc": qc,
                    "mask_retention": mask_retention,
                    "crop_center_from_resampled_mask_bbox_xyz": [float(value) for value in crop_center],
                }
            raise RuntimeError(f"Output QC failed: {', '.join(qc['qc_reasons'])}")
        paths["output_file"].parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(volume.astype(np.float32), np.diag([*config.target_spacing, 1.0])), str(paths["output_file"]))
        paths["metadata_file"].parent.mkdir(parents=True, exist_ok=True)
        paths["metadata_file"].write_text(
            json.dumps({
                "pipeline_version": PIPELINE_VERSION,
                "configuration_fingerprint": config.fingerprint(),
                "crop_center_method": config.crop_center_method,
                "hdbet_status": hdbet_status,
                "mask_retention": mask_retention,
                "qc_status": qc["qc_status"], "qc_reasons": qc["qc_reasons"],
            }, indent=2) + "\n", encoding="utf-8",
        )
        return {**record, "status": "success", "preprocessing_outcome": "SUCCESS", "qc": qc, "hdbet_status": hdbet_status,
                "crop_center_from_resampled_mask_bbox_xyz": [float(value) for value in crop_center],
                "mask_retention": mask_retention}
    except Exception as error:
        return {
            **record, "status": "failed", "preprocessing_outcome": "FAILED_TECHNICAL",
            "hdbet_status": hdbet_status, "failure_reason": str(error),
        }


def process_scan(relative_path: Path, config: PreprocessingConfig, *, force: bool = False) -> dict[str, Any]:
    """Process one scan directly; dataset execution uses :func:`prepare_hdbet_batch` instead."""
    if relative_path.is_absolute() or ".." in relative_path.parts:
        return {"relative_path": str(relative_path), "status": "failed", "failure_reason": "unsafe_manifest_path"}
    record = _scan_record(relative_path, config)
    paths = _scan_paths(relative_path, config)
    if not (config.raw_mri_dir / relative_path).is_file():
        return {**record, "status": "failed", "failure_reason": "missing_manifest_selected_raw_mri"}
    try:
        if paths["output_file"].exists() and not force:
            existing = _existing_output_status(paths["output_file"], paths["metadata_file"], config)
            return {
                **record, "status": "skipped", "preprocessing_outcome": "REUSED",
                "reason": existing["reason"], "qc": existing["qc"], "mask_retention": existing["mask_retention"],
            }
        if not force and paths["brain_file"].is_file() and paths["brain_mask_file"].is_file():
            _validate_hdbet_intermediates(paths["brain_file"], paths["brain_mask_file"])
            exclusion = _retention_exclusion_from_existing_mask(relative_path, config)
            if exclusion is not None:
                return exclusion
            return _postprocess_hdbet_outputs(relative_path, config, hdbet_status="reused_existing")
        canonical = _prepare_canonical(relative_path, config, force=force)
        _, mask_path = run_hdbet(canonical, paths["brain_file"], device=config.hdbet_device, disable_tta=config.disable_hdbet_tta)
        if mask_path != paths["brain_mask_file"]:
            raise RuntimeError("Unexpected HD-BET mask path.")
        return _postprocess_hdbet_outputs(relative_path, config, hdbet_status="single_scan_recomputed")
    except Exception as error:
        return {**record, "status": "failed", "preprocessing_outcome": "FAILED_TECHNICAL", "failure_reason": str(error)}


def load_eligible_manifest_dataframe(manifest_path: Path) -> pd.DataFrame:
    """Return safe, eligible manifest rows while retaining CDR-derived targets."""
    manifest = pd.read_csv(manifest_path)
    missing = MANIFEST_REQUIRED_COLUMNS.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")
    eligible = manifest["eligible_for_training"].astype("string").str.lower().isin({"true", "1"})
    selected = manifest.loc[eligible].copy()
    selected = selected.loc[selected["relative_path"].notna()].copy()
    if selected.empty:
        raise ValueError("Manifest contains zero eligible_for_training records.")
    paths = selected["relative_path"].astype(str).map(Path)
    if any(path.is_absolute() or ".." in path.parts for path in paths):
        raise ValueError("Manifest contains an unsafe eligible relative_path.")
    if paths.duplicated().any():
        raise ValueError("Manifest contains duplicate eligible relative_path values.")
    selected["_relative_path"] = paths
    return selected.sort_values("relative_path", kind="stable").reset_index(drop=True)


def load_eligible_manifest_records(manifest_path: Path) -> list[Path]:
    """Return only safe, eligible relative MRI paths from the Phase 1A manifest."""
    return list(load_eligible_manifest_dataframe(manifest_path)["_relative_path"])


def _aggregate_qc(scan_records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [record for record in scan_records if record["status"] == "success"]
    warnings = [record for record in successful if record["qc"]["qc_status"] == "WARNING"]
    failures = [record for record in scan_records if record["status"] == "failed"]

    def summary(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"mean": None, "median": None, "min": None, "max": None}
        series = pd.Series(values)
        return {"mean": float(series.mean()), "median": float(series.median()),
                "min": float(series.min()), "max": float(series.max())}

    warning_reasons = pd.Series([reason for record in warnings for reason in record["qc"]["qc_reasons"]], dtype="string").value_counts().to_dict()
    failure_reasons = pd.Series([record["failure_reason"] for record in failures], dtype="string").value_counts().to_dict()
    return {
        "qc_pass": sum(record["qc"]["qc_status"] == "PASS" for record in successful),
        "qc_warning": len(warnings), "qc_fail": 0,
        "foreground_fraction": summary([record["qc"]["foreground_fraction"] for record in successful]),
        "centroid_offset_voxels": summary([record["qc"]["centroid_offset_voxels"] for record in successful]),
        "common_qc_warning_reasons": {str(key): int(value) for key, value in warning_reasons.items()},
        "common_failure_reasons": {str(key): int(value) for key, value in failure_reasons.items()},
    }


def write_run_report(report_path: Path, report: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def process_dataset(
    config: PreprocessingConfig, *, force: bool = False, limit: int | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Process manifest-selected scans and emit detailed local plus aggregate QC reports."""
    report_path = report_path or config.output_dir / "preprocessing_report.json"
    report: dict[str, Any] = {
        "pipeline_version": PIPELINE_VERSION, "configuration_fingerprint": config.fingerprint(),
        "effective_configuration": config.as_report_dict(), "manifest_path": str(config.manifest_path), "scans": [],
    }
    try:
        manifest = pd.read_csv(config.manifest_path)
        eligible_manifest = load_eligible_manifest_dataframe(config.manifest_path)
    except Exception as error:
        report.update(status="failed", failure_reason=str(error), summary={"manifest_eligible_scans": 0})
        write_run_report(report_path, report)
        return report
    selected_manifest = eligible_manifest.iloc[:limit] if limit is not None else eligible_manifest
    selected_paths = list(selected_manifest["_relative_path"])
    manifest_rows = {path: row for path, (_, row) in zip(selected_paths, selected_manifest.iterrows())}
    temporal_eligible = len(eligible_manifest)
    report["manifest_eligible_scans"] = temporal_eligible
    report["attempted_scans"] = len(selected_paths)
    postprocess_pending: list[Path] = []
    hdbet_pending: list[Path] = []

    def append_record(record: dict[str, Any], relative_path: Path) -> None:
        record.setdefault("preprocessing_outcome", {
            "success": "SUCCESS", "skipped": "REUSED", "failed": "FAILED_TECHNICAL",
        }.get(record.get("status"), "FAILED_TECHNICAL"))
        report["scans"].append(_attach_manifest_fields(record, manifest_rows.get(relative_path)))

    for relative_path in selected_paths:
        source_path = config.raw_mri_dir / relative_path
        paths = _scan_paths(relative_path, config)
        if not source_path.is_file():
            append_record(process_scan(relative_path, config, force=force), relative_path)
        elif paths["output_file"].exists() and not force:
            try:
                existing = _existing_output_status(paths["output_file"], paths["metadata_file"], config)
            except RuntimeError:
                # A corrupt or stale final is never silently reused. Fall through to
                # the latest validated intermediate, or recompute HD-BET if needed.
                if paths["brain_file"].is_file() and paths["brain_mask_file"].is_file():
                    try:
                        _validate_hdbet_intermediates(paths["brain_file"], paths["brain_mask_file"])
                    except RuntimeError:
                        hdbet_pending.append(relative_path)
                    else:
                        exclusion = _retention_exclusion_from_existing_mask(relative_path, config)
                        if exclusion is not None:
                            append_record(exclusion, relative_path)
                        else:
                            postprocess_pending.append(relative_path)
                else:
                    hdbet_pending.append(relative_path)
            else:
                append_record({
                    **_scan_record(relative_path, config), "status": "skipped", "preprocessing_outcome": "REUSED",
                    "reason": existing["reason"], "qc": existing["qc"], "mask_retention": existing["mask_retention"],
                }, relative_path)
        elif not force and paths["brain_file"].is_file() and paths["brain_mask_file"].is_file():
            try:
                _validate_hdbet_intermediates(paths["brain_file"], paths["brain_mask_file"])
            except RuntimeError:
                hdbet_pending.append(relative_path)
            else:
                exclusion = _retention_exclusion_from_existing_mask(relative_path, config)
                if exclusion is not None:
                    append_record(exclusion, relative_path)
                else:
                    postprocess_pending.append(relative_path)
        else:
            hdbet_pending.append(relative_path)
    for relative_path in postprocess_pending:
        append_record(_postprocess_hdbet_outputs(
            relative_path, config, hdbet_status="reused_existing"), relative_path)
    report["hdbet_batches"] = []
    if hdbet_pending:
        try:
            require_hdbet()
        except Exception as error:
            report["preflight_failure"] = str(error)
            for path in hdbet_pending:
                append_record({"relative_path": path.as_posix(), "status": "failed",
                               "preprocessing_outcome": "FAILED_TECHNICAL",
                               "failure_reason": "hdbet_dependency_unavailable"}, path)
        else:
            batch_size = config.hdbet_batch_size
            if batch_size < 1:
                raise ValueError("hdbet_batch_size must be at least one.")
            batches = [hdbet_pending[start:start + batch_size] for start in range(0, len(hdbet_pending), batch_size)]
            for batch_index, batch_paths in enumerate(tqdm(batches, desc="HD-BET batches"), start=1):
                try:
                    mapping = prepare_hdbet_batch(batch_paths, config, batch_index=batch_index, force=force)
                except Exception as error:
                    for path in batch_paths:
                        append_record({"relative_path": path.as_posix(), "status": "failed",
                                       "preprocessing_outcome": "FAILED_TECHNICAL",
                                       "failure_reason": f"hdbet_batch_failed: {error}"}, path)
                    report["hdbet_batches"].append({
                        "batch_index": batch_index, "scan_count": len(batch_paths), "status": "failed",
                        "failure_reason": str(error),
                    })
                    continue
                report["hdbet_batches"].append({
                    "batch_index": batch_index, "scan_count": len(batch_paths), "status": "success",
                    "batch_directory": next(iter(mapping.values()))["batch_directory"],
                })
                for path in batch_paths:
                    append_record(_postprocess_hdbet_outputs(
                        path, config, hdbet_status=mapping[path]["hdbet_status"],
                    ), path)
    outcomes = pd.Series([record["preprocessing_outcome"] for record in report["scans"]], dtype="string")
    model_ready_records = [record for record in report["scans"] if record["preprocessing_outcome"] in {"SUCCESS", "REUSED"}]
    excluded_records = [record for record in report["scans"] if record["preprocessing_outcome"] == "EXCLUDED_QC"]
    technical_records = [record for record in report["scans"] if record["preprocessing_outcome"] == "FAILED_TECHNICAL"]
    qc_pass = sum(record.get("qc", {}).get("qc_status") == "PASS" for record in model_ready_records)
    qc_warning = sum(record.get("qc", {}).get("qc_status") == "WARNING" for record in model_ready_records)
    successful = sum(record["preprocessing_outcome"] == "SUCCESS" for record in report["scans"])
    skipped = sum(record["preprocessing_outcome"] == "REUSED" for record in report["scans"])
    if technical_records:
        status = "completed_with_failures" if successful or skipped else "failed"
    elif excluded_records:
        status = "completed_with_qc_exclusions"
    elif qc_warning:
        status = "completed_with_warnings"
    else:
        status = "completed"
    target_values = (
        eligible_manifest["target_class"]
        if "target_class" in eligible_manifest.columns
        else pd.Series([None] * len(eligible_manifest))
    )
    temporal_class_counts = {
        str(target): int((target_values == target).sum())
        for target in (0, 1, 2)
    }
    model_ready_class_counts = {
        str(target): sum(record.get("target_class") == target for record in model_ready_records)
        for target in (0, 1, 2)
    }
    report["status"] = status
    report["summary"] = {
        "total_discovered": int(len(manifest)),
        "temporal_eligible": temporal_eligible,
        "temporal_excluded": int(len(manifest) - temporal_eligible),
        "preprocessing_accounted_for": len(report["scans"]),
        "model_ready": len(model_ready_records),
        "preprocessing_excluded_qc": len(excluded_records),
        "technical_failures": len(technical_records),
        "qc_pass": qc_pass,
        "qc_warning": qc_warning,
        "qc_fail_written_output": 0,
        "qc_excluded_before_output": len(excluded_records),
        "temporal_eligible_class_counts": temporal_class_counts,
        "model_ready_class_counts": model_ready_class_counts,
        "successfully_processed": successful,
        "reused": skipped,
        "preprocessing_failures": len(excluded_records) + len(technical_records),
        "missing_source_files": sum(record.get("failure_reason") == "missing_manifest_selected_raw_mri" for record in report["scans"]),
        "outcome_counts": {str(key): int(value) for key, value in outcomes.value_counts().items()},
    }
    report["exclusions"] = excluded_records
    report["technical_failures"] = technical_records
    write_run_report(report_path, report)
    write_run_report(config.output_dir / "qc_report.json", {
        "pipeline_version": PIPELINE_VERSION, "configuration_fingerprint": config.fingerprint(),
        "status": status, "exclusions": excluded_records, "technical_failures": technical_records,
        **report["summary"],
    })
    return report
