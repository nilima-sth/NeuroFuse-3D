"""Bounded 100-scan diagnostic validation of 128³ mask-bbox-centred cropping."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from .crop_diagnostics import _mask_geometry, _nii_gz_path, analyze_crop_candidate, resample_binary_mask
from .pipeline import (
    PreprocessingConfig,
    _hdbet_mask_path,
    compute_foreground_centroid,
    load_and_canonicalize,
    n4_bias_correction,
    resample_to_spacing,
    run_hdbet,
)


TARGET_QUOTAS = {0: 34, 1: 33, 2: 33}
CORE_SCREEN_PER_CLASS = 10
FIXED_SIZE = 128


def _write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def _eligible_manifest(manifest_path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path).copy()
    required = {"relative_path", "eligible_for_training", "target_class"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")
    manifest.insert(0, "manifest_row_index", manifest.index.astype(int))
    eligible = manifest["eligible_for_training"].astype("string").str.lower().isin({"true", "1"})
    records = manifest.loc[eligible].copy()
    records["target_class"] = pd.to_numeric(records["target_class"], errors="raise").astype(int)
    return records


def _pilot_records(pilot_dir: Path) -> dict[int, dict[str, Any]]:
    report_path = pilot_dir / "crop_size_pilot_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing required 20-scan pilot report: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = {
        int(record["manifest_row_index"]): record
        for record in report.get("records", [])
        if record.get("status") == "success"
    }
    if len(records) != 20:
        raise ValueError(f"Expected 20 successful pilot records; found {len(records)}.")
    return records


def _native_geometry(records: pd.DataFrame, raw_mri_dir: Path) -> pd.DataFrame:
    """Read NIfTI headers only to form a bounded, geometry-stressed screen pool."""
    values: list[dict[str, Any]] = []
    for _, row in records.iterrows():
        relative_path = Path(str(row["relative_path"]))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            continue
        source = raw_mri_dir / relative_path
        if not source.is_file():
            continue
        image = nib.load(str(source), mmap=True)
        shape = np.asarray(image.shape[:3], dtype=float)
        spacing = np.asarray(image.header.get_zooms()[:3], dtype=float)
        fov = shape * spacing
        values.append({
            "manifest_row_index": int(row["manifest_row_index"]),
            "native_fov_volume_mm3": float(np.prod(fov)),
            "native_aspect_ratio": float(fov.max() / fov.min()) if fov.min() else float("inf"),
        })
    geometry = pd.DataFrame(values)
    if len(geometry) != len(records):
        raise RuntimeError("Could not read a native NIfTI header for every eligible screening candidate.")
    return geometry


def _choose_screen_pool(
    records: pd.DataFrame,
    raw_mri_dir: Path,
    existing_indices: set[int],
    *,
    seed: int,
) -> tuple[pd.DataFrame, dict[int, dict[str, list[int]]]]:
    """Pick 10 new/class: high native FOV, high aspect ratio, then seeded random."""
    remaining = records.loc[~records["manifest_row_index"].isin(existing_indices)].copy()
    geometry = _native_geometry(remaining, raw_mri_dir)
    remaining = remaining.merge(geometry, on="manifest_row_index", validate="one_to_one")
    generator = np.random.default_rng(seed)
    chosen_frames: list[pd.DataFrame] = []
    details: dict[int, dict[str, list[int]]] = {}
    for target_class in TARGET_QUOTAS:
        group = remaining.loc[remaining["target_class"] == target_class].copy()
        selected: list[int] = []

        def pick_sorted(column: str, count: int) -> list[int]:
            picks: list[int] = []
            for _, candidate in group.sort_values([column, "manifest_row_index"], ascending=[False, True]).iterrows():
                index = int(candidate["manifest_row_index"])
                if index not in selected:
                    selected.append(index)
                    picks.append(index)
                if len(picks) == count:
                    break
            return picks

        high_fov = pick_sorted("native_fov_volume_mm3", 4)
        high_aspect = pick_sorted("native_aspect_ratio", 3)
        available = group.loc[~group["manifest_row_index"].isin(selected), "manifest_row_index"].to_numpy()
        random_count = CORE_SCREEN_PER_CLASS - len(selected)
        random_indices = generator.choice(available, size=random_count, replace=False).astype(int).tolist()
        selected.extend(random_indices)
        if len(selected) != CORE_SCREEN_PER_CLASS:
            raise RuntimeError(f"Could not choose {CORE_SCREEN_PER_CLASS} screen candidates for class {target_class}.")
        chosen_frames.append(group.loc[group["manifest_row_index"].isin(selected)].copy())
        details[target_class] = {
            "high_native_fov": high_fov,
            "high_native_aspect": high_aspect,
            "seeded_random": random_indices,
        }
    return pd.concat(chosen_frames, axis=0), details


def _diagnostic_paths(diagnostic_dir: Path, relative_path: Path) -> dict[str, Path]:
    canonical = diagnostic_dir / "canonical_ras" / _nii_gz_path(relative_path)
    brain = diagnostic_dir / "skullstripped" / _nii_gz_path(relative_path)
    return {
        "canonical_mri": canonical,
        "skullstripped_mri": brain,
        "original_hdbet_mask": _hdbet_mask_path(brain),
        "resampled_mri": diagnostic_dir / "resampled" / _nii_gz_path(relative_path),
        "resampled_hdbet_mask": diagnostic_dir / "resampled_masks" / _nii_gz_path(relative_path),
    }


def _process_new_precrop(row: dict[str, Any], config: PreprocessingConfig, diagnostic_dir: Path) -> dict[str, Any]:
    """Create or reuse only diagnostic canonical/HD-BET/N4/resampled artifacts."""
    relative_path = Path(str(row["relative_path"]))
    record = {
        "manifest_row_index": int(row["manifest_row_index"]),
        "target_class": int(row["target_class"]),
        "relative_path": relative_path.as_posix(),
        "source": "new_validation_preprocessing",
    }
    try:
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("unsafe_manifest_path")
        source_path = config.raw_mri_dir / relative_path
        if not source_path.is_file():
            raise FileNotFoundError("missing_manifest_selected_raw_mri")
        paths = _diagnostic_paths(diagnostic_dir, relative_path)
        if not all(path.is_file() for path in paths.values()):
            load_and_canonicalize(source_path, paths["canonical_mri"])
            _, mask_path = run_hdbet(
                paths["canonical_mri"], paths["skullstripped_mri"], device=config.hdbet_device,
                disable_tta=config.disable_hdbet_tta,
            )
            n4_image = n4_bias_correction(
                paths["skullstripped_mri"], mask_path, shrink_factor=config.n4_shrink_factor,
                maximum_iterations=config.n4_maximum_iterations,
            )
            resampled = resample_to_spacing(n4_image, config.target_spacing)
            if not np.allclose(resampled.GetSpacing(), config.target_spacing, rtol=0, atol=1e-6):
                raise RuntimeError("Resampling did not produce 1.5 mm isotropic spacing.")
            paths["resampled_mri"].parent.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(resampled, str(paths["resampled_mri"]))
            resampled_mask = resample_binary_mask(
                sitk.ReadImage(str(mask_path), sitk.sitkUInt8), resampled,
            )
            paths["resampled_hdbet_mask"].parent.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(resampled_mask, str(paths["resampled_hdbet_mask"]))
        record.update(status="success", diagnostic_files={key: str(value) for key, value in paths.items()})
    except Exception as error:
        record.update(status="failed", failure_reason=str(error))
    return record


def _analyze_record(record: dict[str, Any]) -> dict[str, Any]:
    """Calculate required 128³ bbox-centred mask-retention metrics from stored files."""
    if record.get("status") != "success":
        return record
    try:
        files = record["diagnostic_files"]
        image = sitk.ReadImage(str(files["resampled_mri"]), sitk.sitkFloat32)
        mask_image = sitk.ReadImage(str(files["resampled_hdbet_mask"]), sitk.sitkUInt8)
        if not np.allclose(image.GetSpacing(), (1.5, 1.5, 1.5), rtol=0, atol=1e-6):
            raise RuntimeError("Pre-crop image spacing is not 1.5 mm isotropic.")
        image_volume = sitk.GetArrayFromImage(image).transpose(2, 1, 0).astype(np.float32)
        mask_volume = sitk.GetArrayFromImage(mask_image).transpose(2, 1, 0).astype(bool)
        geometry = _mask_geometry(mask_volume, tuple(float(value) for value in image.GetSpacing()))
        bbox_center = np.asarray(geometry["bbox_center_xyz"], dtype=float)
        intensity_centroid = compute_foreground_centroid(image_volume)
        candidate = analyze_crop_candidate(
            mask_volume, crop_centroid=bbox_center, candidate_size=FIXED_SIZE, boundary_warning_margin=2,
        )
        if candidate["removed_voxels"]:
            boundary_category = "CLIPPED"
        elif candidate["minimum_margin_voxels"] >= 3:
            boundary_category = "SAFE"
        elif candidate["minimum_margin_voxels"] in {1, 2}:
            boundary_category = "NEAR_BOUNDARY"
        else:
            boundary_category = "TOUCHING_BOUNDARY"
        record.update(
            status="success",
            pre_crop_image_shape_xyz=[int(value) for value in image_volume.shape],
            pre_crop_mask_shape_xyz=[int(value) for value in mask_volume.shape],
            mask_geometry=geometry,
            mask_centroid_xyz=geometry["foreground_centroid_xyz"],
            bbox_center_xyz=geometry["bbox_center_xyz"],
            intensity_centroid_xyz=[float(value) for value in intensity_centroid],
            intensity_centroid_to_bbox_center_voxels=float(np.linalg.norm(intensity_centroid - bbox_center)),
            intensity_centroid_to_bbox_center_mm=float(np.linalg.norm((intensity_centroid - bbox_center) * 1.5)),
            bbox_centered_128=candidate,
            boundary_category=boundary_category,
        )
    except Exception as error:
        record.update(status="failed", failure_reason=str(error))
    return record


def _run_new_records(
    rows: pd.DataFrame, config: PreprocessingConfig, diagnostic_dir: Path, workers: int,
) -> list[dict[str, Any]]:
    """Process a bounded set of new records, allowing modest HD-BET concurrency."""
    inputs = [row.to_dict() for _, row in rows.iterrows()]
    outputs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_process_new_precrop, row, config, diagnostic_dir) for row in inputs]
        for future in as_completed(futures):
            outputs.append(_analyze_record(future.result()))
    return outputs


def _pilot_as_record(record: dict[str, Any]) -> dict[str, Any]:
    """Adapt a successful prior pilot record without copying or regenerating its files."""
    files = record["diagnostic_files"]
    return _analyze_record({
        "manifest_row_index": int(record["manifest_row_index"]),
        "target_class": int(record["target_class"]),
        "relative_path": record["relative_path"],
        "source": "existing_20_scan_pilot",
        "status": "success",
        "diagnostic_files": {
            "resampled_mri": files["resampled_mri"],
            "resampled_hdbet_mask": files["resampled_hdbet_mask"],
        },
    })


def _stress_representatives(records: list[dict[str, Any]]) -> dict[int, dict[str, int]]:
    """Select distinct A/B/C stress exemplars from the already included 50-scan core."""
    result: dict[int, dict[str, int]] = {}
    for target_class in TARGET_QUOTAS:
        group = [record for record in records if record.get("status") == "success" and record["target_class"] == target_class]
        used: set[int] = set()

        def choose(metric) -> int:
            ordered = sorted(group, key=lambda record: (-metric(record), record["manifest_row_index"]))
            selected = next((record for record in ordered if record["manifest_row_index"] not in used), ordered[0])
            used.add(selected["manifest_row_index"])
            return int(selected["manifest_row_index"])

        result[target_class] = {
            "A_largest_mask_physical_extent": choose(
                lambda record: max(record["mask_geometry"]["foreground_extent_mm_xyz"])
            ),
            "B_largest_intensity_centroid_bbox_offset": choose(
                lambda record: record["intensity_centroid_to_bbox_center_voxels"]
            ),
            "C_most_unusual_mask_aspect_ratio": choose(
                lambda record: max(record["mask_geometry"]["foreground_extent_voxels_xyz"])
                / min(record["mask_geometry"]["foreground_extent_voxels_xyz"])
            ),
        }
    return result


def _random_completion(records: pd.DataFrame, selected_indices: set[int], *, seed: int) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    for target_class, quota in TARGET_QUOTAS.items():
        already = sum(
            int(target) == target_class
            for target in records.loc[records["manifest_row_index"].isin(selected_indices), "target_class"]
        )
        needed = quota - already
        pool = records.loc[
            (records["target_class"] == target_class)
            & ~records["manifest_row_index"].isin(selected_indices)
        ]
        indices = generator.choice(pool.index.to_numpy(), size=needed, replace=False)
        frames.append(pool.loc[indices].copy())
    return pd.concat(frames, axis=0)


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [record for record in records if record.get("status") == "success"]
    candidates = [record["bbox_centered_128"] for record in successful]
    losses = np.asarray([candidate["removed_percentage"] for candidate in candidates], dtype=float)
    extents = np.asarray([record["mask_geometry"]["foreground_extent_mm_xyz"] for record in successful], dtype=float)
    offsets = np.asarray([record["intensity_centroid_to_bbox_center_voxels"] for record in successful], dtype=float)
    category_counts = {category: sum(record["boundary_category"] == category for record in successful)
                       for category in ("SAFE", "NEAR_BOUNDARY", "TOUCHING_BOUNDARY", "CLIPPED")}
    class_results = {}
    for target_class in TARGET_QUOTAS:
        group = [record for record in successful if record["target_class"] == target_class]
        class_results[str(target_class)] = {
            "analyzed": len(group),
            "fully_retained": sum(record["bbox_centered_128"]["fully_retained"] for record in group),
            "clipped": sum(not record["bbox_centered_128"]["fully_retained"] for record in group),
            "boundary_risk_counts": {
                category: sum(record["boundary_category"] == category for record in group)
                for category in ("SAFE", "NEAR_BOUNDARY", "TOUCHING_BOUNDARY", "CLIPPED")
            },
        }
    worst = max(
        successful,
        key=lambda record: (
            record["bbox_centered_128"]["removed_percentage"],
            -record["bbox_centered_128"]["minimum_margin_voxels"],
            record["intensity_centroid_to_bbox_center_voxels"],
        ),
        default=None,
    )
    return {
        "attempted_scans": len(records),
        "successful_scans": len(successful),
        "failed_scans": len(records) - len(successful),
        "fully_retained": sum(candidate["fully_retained"] for candidate in candidates),
        "clipped": sum(not candidate["fully_retained"] for candidate in candidates),
        **category_counts,
        "maximum_removed_percentage": float(losses.max()) if len(losses) else None,
        "mean_removed_percentage": float(losses.mean()) if len(losses) else None,
        "median_removed_percentage": float(np.median(losses)) if len(losses) else None,
        "minimum_observed_margin_voxels": min(
            (candidate["minimum_margin_voxels"] for candidate in candidates), default=None
        ),
        "class_wise_results": class_results,
        "maximum_mask_physical_extent_mm_xyz": extents.max(axis=0).tolist() if len(extents) else None,
        "p95_mask_physical_extent_mm_xyz": np.quantile(extents, 0.95, axis=0).tolist() if len(extents) else None,
        "maximum_intensity_centroid_to_bbox_offset_voxels": float(offsets.max()) if len(offsets) else None,
        "worst_candidate": {
            "manifest_row_index": worst["manifest_row_index"],
            "target_class": worst["target_class"],
            "boundary_category": worst["boundary_category"],
            "minimum_margin_voxels": worst["bbox_centered_128"]["minimum_margin_voxels"],
            "removed_voxels": worst["bbox_centered_128"]["removed_voxels"],
            "removed_percentage": worst["bbox_centered_128"]["removed_percentage"],
        } if worst else None,
    }


def run_bbox_128_validation(
    config: PreprocessingConfig,
    *,
    pilot_dir: Path,
    diagnostic_dir: Path,
    seed: int = 42,
    workers: int = 2,
) -> dict[str, Any]:
    """Run the bounded 100-scan validation without producing final model inputs."""
    if workers < 1:
        raise ValueError("workers must be at least one.")
    eligible = _eligible_manifest(config.manifest_path)
    pilot = _pilot_records(pilot_dir)
    existing_indices = set(pilot)
    pilot_rows = eligible.loc[eligible["manifest_row_index"].isin(existing_indices)]
    if len(pilot_rows) != 20:
        raise RuntimeError("The stored pilot scan indices no longer match eligible manifest records.")
    screen_rows, screen_details = _choose_screen_pool(
        eligible, config.raw_mri_dir, existing_indices, seed=seed,
    )
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    pilot_records = [_pilot_as_record(pilot[index]) for index in sorted(pilot)]
    screen_records = _run_new_records(screen_rows, config, diagnostic_dir, workers)
    core_records = pilot_records + screen_records
    if any(record.get("status") != "success" for record in core_records):
        failures = [record for record in core_records if record.get("status") != "success"]
        _write_json(diagnostic_dir / "bbox_128_validation_progress.json", {"status": "failed_core", "failures": failures})
        return {"status": "failed_core", "records": core_records}
    stress_representatives = _stress_representatives(core_records)
    core_indices = {record["manifest_row_index"] for record in core_records}
    completion_rows = _random_completion(eligible, core_indices, seed=seed)
    completion_records = _run_new_records(completion_rows, config, diagnostic_dir, workers)
    all_records = core_records + completion_records
    all_records.sort(key=lambda record: int(record["manifest_row_index"]))
    csv_rows = []
    for record in all_records:
        if record.get("status") != "success":
            continue
        candidate = record["bbox_centered_128"]
        geometry = record["mask_geometry"]
        csv_rows.append({
            "manifest_row_index": record["manifest_row_index"], "target_class": record["target_class"],
            "selection_source": record["source"], "pre_crop_image_shape_xyz": record["pre_crop_image_shape_xyz"],
            "pre_crop_mask_shape_xyz": record["pre_crop_mask_shape_xyz"],
            "mask_foreground_voxels": geometry["foreground_voxel_count"],
            "mask_bbox_extent_voxels_xyz": geometry["foreground_extent_voxels_xyz"],
            "mask_physical_extent_mm_xyz": geometry["foreground_extent_mm_xyz"],
            "mask_centroid_xyz": record["mask_centroid_xyz"], "bbox_center_xyz": record["bbox_center_xyz"],
            "intensity_centroid_xyz": record["intensity_centroid_xyz"],
            "centroid_to_bbox_center_distance_voxels": record["intensity_centroid_to_bbox_center_voxels"],
            "centroid_to_bbox_center_distance_mm": record["intensity_centroid_to_bbox_center_mm"],
            "boundary_category": record["boundary_category"], **candidate,
        })
    pd.DataFrame(csv_rows).to_csv(diagnostic_dir / "bbox_128_validation_results.csv", index=False)
    report = {
        "purpose": "Diagnostic-only 100-scan validation of 128³ HD-BET-mask-bbox-centred crop placement.",
        "seed": seed, "target_spacing": list(config.target_spacing), "candidate_size": FIXED_SIZE,
        "production_output_shape_unchanged": list(config.output_shape),
        "selection_methodology": {
            "existing_pilot": "All 20 prior diagnostics were retained.",
            "new_screening": "10 new records/class: four largest native-header FOV volumes, three largest native-header aspect ratios, and seeded-random fill.",
            "mask_stress_representatives": stress_representatives,
            "random_completion": "Seeded-random eligible records from the remaining pool, after excluding the 50-record core.",
            "screening_manifest_row_indices": screen_details,
        },
        "records": all_records,
        "summary": _summary(all_records),
    }
    _write_json(diagnostic_dir / "bbox_128_validation_report.json", report)
    return report
