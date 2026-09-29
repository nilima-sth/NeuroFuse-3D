"""Diagnostic-only crop-retention analysis for Phase 1B MRI preprocessing.

This module deliberately stops before final crop/intensity normalization and writes
only beneath a caller-provided diagnostic directory.  It must not be used to create
production model inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk

from .pipeline import (
    PreprocessingConfig,
    _hdbet_mask_path,
    _nii_gz_path,
    compute_foreground_centroid,
    foreground_centered_crop_and_pad,
    load_and_canonicalize,
    n4_bias_correction,
    resample_to_spacing,
    run_hdbet,
)


CANDIDATE_SIZES = (96, 104, 112, 128)
CLASS_QUOTAS = {0: 7, 1: 7, 2: 6}
SMOKE_SCAN_ID = "OAS30007_MR_d3807"


def select_pilot_records(
    manifest_path: Path,
    *,
    seed: int = 42,
    smoke_scan_id: str = SMOKE_SCAN_ID,
) -> pd.DataFrame:
    """Return the reproducible 7/7/6 CDR-class sample, including the smoke scan.

    If it was not drawn in its class quota, the smoke scan replaces the selected
    record with the largest manifest row index in that class.  This preserves both
    the sample size and the requested class balance without using folder labels.
    """
    manifest = pd.read_csv(manifest_path).copy()
    required = {"relative_path", "eligible_for_training", "target_class"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")
    manifest.insert(0, "manifest_row_index", manifest.index.astype(int))
    eligible = manifest["eligible_for_training"].astype("string").str.lower().isin({"true", "1"})
    records = manifest.loc[eligible].copy()
    records["target_class"] = pd.to_numeric(records["target_class"], errors="coerce")
    if records["target_class"].isna().any():
        raise ValueError("Eligible manifest records contain non-numeric target_class values.")
    records["target_class"] = records["target_class"].astype(int)

    generator = np.random.default_rng(seed)
    chosen: dict[int, pd.DataFrame] = {}
    for target_class, quota in CLASS_QUOTAS.items():
        group = records.loc[records["target_class"] == target_class]
        if len(group) < quota:
            raise ValueError(f"target_class {target_class} has {len(group)} eligible records; need {quota}.")
        indices = generator.choice(group.index.to_numpy(), size=quota, replace=False)
        chosen[target_class] = group.loc[indices].copy()

    smoke_matches = records.loc[records["relative_path"].astype(str).str.contains(smoke_scan_id, regex=False)]
    if len(smoke_matches) != 1:
        raise ValueError(f"Expected exactly one eligible smoke scan matching {smoke_scan_id}; found {len(smoke_matches)}.")
    smoke = smoke_matches.iloc[[0]].copy()
    smoke_class = int(smoke.iloc[0]["target_class"])
    selected_class = chosen.get(smoke_class)
    if selected_class is None:
        raise ValueError(f"Smoke scan has unconfigured target_class {smoke_class}.")
    if smoke.index[0] not in selected_class.index:
        replacement_index = int(selected_class["manifest_row_index"].idxmax())
        chosen[smoke_class] = pd.concat(
            [selected_class.drop(index=replacement_index), smoke], axis=0,
        )

    selected = pd.concat(chosen.values(), axis=0).sort_values(["target_class", "manifest_row_index"])
    selected = selected.reset_index(drop=True)
    observed = selected["target_class"].value_counts().to_dict()
    if len(selected) != 20 or observed != CLASS_QUOTAS:
        raise RuntimeError(f"Pilot selection invariant failed: rows={len(selected)}, classes={observed}.")
    if not selected["relative_path"].astype(str).str.contains(smoke_scan_id, regex=False).any():
        raise RuntimeError("Pilot selection invariant failed: smoke scan is absent.")
    return selected


def resample_binary_mask(mask: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Resample a binary HD-BET mask to an image grid with nearest-neighbour interpolation."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    result = resampler.Execute(sitk.Cast(mask > 0, sitk.sitkUInt8))
    return sitk.Cast(result > 0, sitk.sitkUInt8)


def _mask_geometry(mask: np.ndarray, spacing: tuple[float, float, float]) -> dict[str, Any]:
    foreground = mask.astype(bool)
    coordinates = np.argwhere(foreground)
    if coordinates.size == 0:
        raise ValueError("Resampled HD-BET mask has no foreground voxels.")
    minimum = coordinates.min(axis=0)
    maximum = coordinates.max(axis=0)
    extent = maximum - minimum + 1
    centroid = coordinates.mean(axis=0)
    bbox_center = (minimum + maximum) / 2.0
    spacing_array = np.asarray(spacing, dtype=float)
    return {
        "shape": [int(value) for value in mask.shape],
        "spacing": [float(value) for value in spacing],
        "foreground_voxel_count": int(foreground.sum()),
        "foreground_bbox_min_xyz": [int(value) for value in minimum],
        "foreground_bbox_max_xyz": [int(value) for value in maximum],
        "foreground_extent_voxels_xyz": [int(value) for value in extent],
        # This is the occupied voxel-grid width (not the centre-to-centre span).
        "foreground_extent_mm_xyz": [float(value) for value in extent * spacing_array],
        "foreground_centroid_xyz": [float(value) for value in centroid],
        "bbox_center_xyz": [float(value) for value in bbox_center],
        "centroid_to_bbox_center_voxels": float(np.linalg.norm(centroid - bbox_center)),
        "centroid_to_bbox_center_mm": float(np.linalg.norm((centroid - bbox_center) * spacing_array)),
    }


def analyze_crop_candidate(
    mask: np.ndarray,
    *,
    crop_centroid: np.ndarray,
    candidate_size: int,
    boundary_warning_margin: int,
) -> dict[str, Any]:
    """Measure direct binary-mask retention under the current crop/pad transform."""
    source_mask = mask.astype(bool)
    before = int(source_mask.sum())
    simulated = foreground_centered_crop_and_pad(
        source_mask.astype(np.float32), crop_centroid, (candidate_size,) * 3
    ).astype(bool)
    retained = int(simulated.sum())
    if retained > before:
        raise RuntimeError("Crop simulation retained more mask voxels than the pre-crop mask.")
    removed = before - retained
    coordinates = np.argwhere(simulated)
    if coordinates.size == 0:
        minimum = maximum = np.full(3, -1, dtype=int)
        low_margin = high_margin = np.full(3, -1, dtype=int)
        boundary_axes = near_boundary_axes = [0, 1, 2]
    else:
        minimum, maximum = coordinates.min(axis=0), coordinates.max(axis=0)
        low_margin = minimum
        high_margin = candidate_size - 1 - maximum
        boundary_axes = [
            axis for axis in range(3) if low_margin[axis] == 0 or high_margin[axis] == 0
        ]
        near_boundary_axes = [
            axis
            for axis in range(3)
            if low_margin[axis] <= boundary_warning_margin or high_margin[axis] <= boundary_warning_margin
        ]
    return {
        "candidate_size": candidate_size,
        "fov_mm": float(candidate_size * 1.5),
        "pre_crop_foreground_voxels": before,
        "retained_voxels": retained,
        "removed_voxels": removed,
        "removed_percentage": float(100.0 * removed / before) if before else None,
        "touches_boundary": bool(boundary_axes),
        "boundary_touch_axes": boundary_axes,
        "near_boundary": bool(near_boundary_axes),
        "near_boundary_axes": near_boundary_axes,
        "low_margin_voxels_xyz": [int(value) for value in low_margin],
        "high_margin_voxels_xyz": [int(value) for value in high_margin],
        "minimum_margin_voxels": int(min(low_margin.min(), high_margin.min())),
        "fully_retained": removed == 0,
    }


def _write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def _aggregate(records: list[dict[str, Any]], successful_ids: set[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for candidate_size in CANDIDATE_SIZES:
        rows = [
            candidate
            for record in records
            if record.get("status") == "success"
            for candidate in record["candidates"]
            if candidate["candidate_size"] == candidate_size
        ]
        losses = np.asarray([row["removed_percentage"] for row in rows], dtype=float)
        class_clipped = {
            str(target_class): int(sum(
                record.get("status") == "success"
                and int(record["target_class"]) == target_class
                and next(item for item in record["candidates"] if item["candidate_size"] == candidate_size)["removed_voxels"] > 0
                for record in records
            ))
            for target_class in CLASS_QUOTAS
        }
        result[str(candidate_size)] = {
            "analyzed_scans": len(rows),
            "fully_retained": int(sum(row["fully_retained"] for row in rows)),
            "clipped": int(sum(not row["fully_retained"] for row in rows)),
            "not_analyzed": 20 - len(rows),
            "maximum_removed_percentage": float(losses.max()) if len(losses) else None,
            "mean_removed_percentage": float(losses.mean()) if len(losses) else None,
            "median_removed_percentage": float(np.median(losses)) if len(losses) else None,
            "p95_removed_percentage": float(np.quantile(losses, 0.95)) if len(losses) else None,
            "minimum_observed_boundary_margin_voxels": min(
                (row["minimum_margin_voxels"] for row in rows), default=None
            ),
            "class_wise_clipped_counts": class_clipped,
        }
    per_scan: list[dict[str, Any]] = []
    for record in records:
        if record.get("status") != "success":
            continue
        smallest = next(
            (item["candidate_size"] for item in record["candidates"] if item["fully_retained"]), None
        )
        per_scan.append({
            "diagnostic_scan_id": record["diagnostic_scan_id"],
            "target_class": record["target_class"],
            "smallest_fully_retaining_candidate": smallest,
        })
    return {"candidates": result, "smallest_fully_retaining_candidate_by_scan": per_scan}


def _aggregate_placement_method(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize one fixed-size placement method without treating touching as loss."""
    losses = np.asarray([row["removed_percentage"] for row in rows], dtype=float)
    return {
        "analyzed_scans": len(rows),
        "fully_retained": int(sum(row["fully_retained"] for row in rows)),
        "clipped": int(sum(not row["fully_retained"] for row in rows)),
        "maximum_removed_percentage": float(losses.max()) if len(losses) else None,
        "mean_removed_percentage": float(losses.mean()) if len(losses) else None,
        "minimum_observed_boundary_margin_voxels": min(
            (row["minimum_margin_voxels"] for row in rows), default=None
        ),
    }


def run_bbox_placement_audit(diagnostic_dir: Path) -> dict[str, Any]:
    """Compare existing-pilot 128³ intensity-centred and mask-bbox-centred crops.

    This audit is deliberately read-only with respect to MRI preprocessing: it
    consumes the existing resampled image and binary mask files, creates no image
    outputs, and never calls HD-BET.
    """
    pilot_report_path = diagnostic_dir / "crop_size_pilot_report.json"
    if not pilot_report_path.is_file():
        raise FileNotFoundError(f"Missing existing pilot report: {pilot_report_path}")
    pilot_report = json.loads(pilot_report_path.read_text(encoding="utf-8"))
    source_records = pilot_report.get("records", [])
    audit: dict[str, Any] = {
        "purpose": "Diagnostic-only 128³ crop-placement comparison using existing pilot intermediates.",
        "input_pilot_report": str(pilot_report_path),
        "candidate_size": 128,
        "spacing_mm": [1.5, 1.5, 1.5],
        "current_method": {
            "description": "Centroid of nonzero resampled N4-corrected skull-stripped intensity volume.",
            "implementation": "compute_foreground_centroid(image_volume), where foreground is image_volume != 0.",
        },
        "bbox_method": {
            "description": "Centre of the resampled binary HD-BET mask bounding box: (min + max) / 2 per axis.",
            "implementation": "The same production crop/pad transform is simulated with that centre.",
        },
        "records": [],
    }
    for source_record in source_records:
        record = {
            "manifest_row_index": source_record.get("manifest_row_index"),
            "diagnostic_scan_id": source_record.get("diagnostic_scan_id"),
            "target_class": source_record.get("target_class"),
        }
        try:
            files = source_record.get("diagnostic_files", {})
            image_path = Path(files["resampled_mri"])
            mask_path = Path(files["resampled_hdbet_mask"])
            if not image_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError("missing_existing_resampled_mri_or_mask")
            image = sitk.ReadImage(str(image_path), sitk.sitkFloat32)
            mask_image = sitk.ReadImage(str(mask_path), sitk.sitkUInt8)
            if not np.allclose(image.GetSpacing(), (1.5, 1.5, 1.5), rtol=0, atol=1e-6):
                raise RuntimeError("Existing resampled MRI spacing is not 1.5 mm isotropic.")
            image_volume = sitk.GetArrayFromImage(image).transpose(2, 1, 0).astype(np.float32)
            mask_volume = sitk.GetArrayFromImage(mask_image).transpose(2, 1, 0).astype(bool)
            current_center = compute_foreground_centroid(image_volume)
            geometry = _mask_geometry(mask_volume, tuple(float(value) for value in image.GetSpacing()))
            bbox_center = np.asarray(geometry["bbox_center_xyz"], dtype=float)
            current = analyze_crop_candidate(
                mask_volume, crop_centroid=current_center, candidate_size=128, boundary_warning_margin=2,
            )
            bbox = analyze_crop_candidate(
                mask_volume, crop_centroid=bbox_center, candidate_size=128, boundary_warning_margin=2,
            )
            prior_128 = next(
                (item for item in source_record.get("candidates", []) if item.get("candidate_size") == 128), None
            )
            reproduction_matches = prior_128 is not None and all(
                current[key] == prior_128[key]
                for key in ("pre_crop_foreground_voxels", "retained_voxels", "removed_voxels")
            )
            record.update(
                status="success",
                pre_crop_mask_geometry=geometry,
                current_intensity_centroid_xyz=[float(value) for value in current_center],
                bbox_center_xyz=[float(value) for value in bbox_center],
                center_difference_xyz_voxels=[float(value) for value in current_center - bbox_center],
                center_distance_voxels=float(np.linalg.norm(current_center - bbox_center)),
                center_distance_mm=float(np.linalg.norm((current_center - bbox_center) * 1.5)),
                current_centroid_128=current,
                bbox_centered_128=bbox,
                reproduces_existing_128_result=reproduction_matches,
            )
        except Exception as error:
            record.update(status="failed", failure_reason=str(error))
        audit["records"].append(record)

    successful = [record for record in audit["records"] if record["status"] == "success"]
    csv_rows = []
    for record in successful:
        common = {
            "diagnostic_scan_id": record["diagnostic_scan_id"],
            "manifest_row_index": record["manifest_row_index"],
            "target_class": record["target_class"],
            "current_intensity_centroid_xyz": record["current_intensity_centroid_xyz"],
            "bbox_center_xyz": record["bbox_center_xyz"],
            "center_difference_xyz_voxels": record["center_difference_xyz_voxels"],
            "center_distance_voxels": record["center_distance_voxels"],
            "center_distance_mm": record["center_distance_mm"],
        }
        for method, candidate in (
            ("current_nonzero_intensity_centroid", record["current_centroid_128"]),
            ("hdbet_mask_bounding_box_center", record["bbox_centered_128"]),
        ):
            csv_rows.append({**common, "method": method, **candidate})
    pd.DataFrame(csv_rows).to_csv(diagnostic_dir / "bbox_placement_comparison.csv", index=False)

    current_rows = [record["current_centroid_128"] for record in successful]
    bbox_rows = [record["bbox_centered_128"] for record in successful]
    prior_failure = next(
        (
            record for record in successful
            if record["current_centroid_128"]["removed_voxels"] == 165
        ),
        None,
    )
    audit["summary"] = {
        "attempted_scans": len(source_records),
        "successful_scans": len(successful),
        "failed_scans": len(source_records) - len(successful),
        "current_centroid_128": _aggregate_placement_method(current_rows),
        "bbox_centered_128": _aggregate_placement_method(bbox_rows),
        "current_reproduction_matches_existing_pilot": all(
            record["reproduces_existing_128_result"] for record in successful
        ),
        "previous_165_voxel_failure": prior_failure,
    }
    _write_json(diagnostic_dir / "bbox_placement_comparison_report.json", audit)
    return audit


def run_crop_size_pilot(
    config: PreprocessingConfig,
    *,
    diagnostic_dir: Path,
    seed: int = 42,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Run the diagnostic-only canonical/HD-BET/N4/resample/crop simulation pilot."""
    selected = select_pilot_records(config.manifest_path, seed=seed)
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "purpose": "Diagnostic-only binary HD-BET mask crop-retention analysis; no production outputs are written.",
        "seed": seed,
        "candidate_sizes": list(CANDIDATE_SIZES),
        "target_spacing": list(config.target_spacing),
        "production_output_shape_unchanged": list(config.output_shape),
        "boundary_warning_margin_voxels": config.boundary_margin_voxels,
        "selection_policy": "Seeded CDR-derived target_class sample (7/7/6); forced smoke scan replaces the largest manifest row index in its class if absent.",
        "selected_records": [],
        "records": [],
    }
    for _, row in selected.iterrows():
        relative_path = Path(str(row["relative_path"]))
        diagnostic_scan_id = relative_path.name.removesuffix(".nii.gz").removesuffix(".nii")
        selection_record = {
            "manifest_row_index": int(row["manifest_row_index"]),
            "diagnostic_scan_id": diagnostic_scan_id,
            "target_class": int(row["target_class"]),
        }
        report["selected_records"].append(selection_record)
        record: dict[str, Any] = {**selection_record, "relative_path": relative_path.as_posix()}
        if relative_path.is_absolute() or ".." in relative_path.parts:
            record.update(status="failed", failure_reason="unsafe_manifest_path")
            report["records"].append(record)
            continue
        source_path = config.raw_mri_dir / relative_path
        canonical_path = diagnostic_dir / "canonical_ras" / _nii_gz_path(relative_path)
        brain_path = diagnostic_dir / "skullstripped" / _nii_gz_path(relative_path)
        mask_path = _hdbet_mask_path(brain_path)
        resampled_path = diagnostic_dir / "resampled" / _nii_gz_path(relative_path)
        resampled_mask_path = diagnostic_dir / "resampled_masks" / _nii_gz_path(relative_path)
        record["diagnostic_files"] = {
            "canonical_mri": str(canonical_path), "skullstripped_mri": str(brain_path),
            "original_hdbet_mask": str(mask_path), "resampled_mri": str(resampled_path),
            "resampled_hdbet_mask": str(resampled_mask_path),
        }
        try:
            if not source_path.is_file():
                raise FileNotFoundError("missing_manifest_selected_raw_mri")
            all_existing = all(path.is_file() for path in (
                canonical_path, brain_path, mask_path, resampled_path, resampled_mask_path,
            ))
            if not (reuse_existing and all_existing):
                load_and_canonicalize(source_path, canonical_path)
                _, mask_path = run_hdbet(
                    canonical_path, brain_path, device=config.hdbet_device,
                    disable_tta=config.disable_hdbet_tta,
                )
                n4_image = n4_bias_correction(
                    brain_path, mask_path, shrink_factor=config.n4_shrink_factor,
                    maximum_iterations=config.n4_maximum_iterations,
                )
                resampled = resample_to_spacing(n4_image, config.target_spacing)
                if not np.allclose(resampled.GetSpacing(), config.target_spacing, rtol=0, atol=1e-6):
                    raise RuntimeError(f"Resampling did not produce target spacing {config.target_spacing}.")
                resampled_path.parent.mkdir(parents=True, exist_ok=True)
                sitk.WriteImage(resampled, str(resampled_path))
                resampled_mask = resample_binary_mask(sitk.ReadImage(str(mask_path), sitk.sitkUInt8), resampled)
                resampled_mask_path.parent.mkdir(parents=True, exist_ok=True)
                sitk.WriteImage(resampled_mask, str(resampled_mask_path))
            resampled = sitk.ReadImage(str(resampled_path), sitk.sitkFloat32)
            resampled_mask = sitk.ReadImage(str(resampled_mask_path), sitk.sitkUInt8)
            if not np.allclose(resampled.GetSpacing(), config.target_spacing, rtol=0, atol=1e-6):
                raise RuntimeError("Cached diagnostic MRI does not have the configured target spacing.")
            image_volume = sitk.GetArrayFromImage(resampled).transpose(2, 1, 0).astype(np.float32)
            mask_volume = sitk.GetArrayFromImage(resampled_mask).transpose(2, 1, 0).astype(bool)
            # The production transform centres the crop on intensity foreground; retention is measured on the mask.
            crop_centroid = compute_foreground_centroid(image_volume)
            geometry = _mask_geometry(mask_volume, tuple(float(value) for value in resampled.GetSpacing()))
            candidates = [
                analyze_crop_candidate(
                    mask_volume, crop_centroid=crop_centroid, candidate_size=size,
                    boundary_warning_margin=config.boundary_margin_voxels,
                )
                for size in CANDIDATE_SIZES
            ]
            record.update(
                status="success",
                crop_centroid_from_resampled_intensity_xyz=[float(value) for value in crop_centroid],
                pre_crop_mask_geometry=geometry,
                candidates=candidates,
            )
        except Exception as error:
            record.update(status="failed", failure_reason=str(error))
        report["records"].append(record)

    success_count = sum(record["status"] == "success" for record in report["records"])
    failed_records = [record for record in report["records"] if record["status"] == "failed"]
    csv_rows = [
        {
            "diagnostic_scan_id": record["diagnostic_scan_id"],
            "target_class": record["target_class"],
            **candidate,
        }
        for record in report["records"] if record["status"] == "success"
        for candidate in record["candidates"]
    ]
    pd.DataFrame(csv_rows).to_csv(diagnostic_dir / "crop_size_results.csv", index=False)
    report["summary"] = {
        "selected_scans": len(selected), "successful_scans": success_count,
        "failed_scans": len(failed_records),
        "selected_by_target_class": {str(key): int(value) for key, value in selected["target_class"].value_counts().sort_index().items()},
        "failed_records": [
            {"manifest_row_index": item["manifest_row_index"], "diagnostic_scan_id": item["diagnostic_scan_id"], "failure_reason": item["failure_reason"]}
            for item in failed_records
        ],
        **_aggregate(report["records"], {record["diagnostic_scan_id"] for record in report["records"] if record["status"] == "success"}),
    }
    smoke_record = next((record for record in report["records"] if record["diagnostic_scan_id"] == SMOKE_SCAN_ID), None)
    report["smoke_scan_results"] = smoke_record.get("candidates") if smoke_record and smoke_record["status"] == "success" else None
    _write_json(diagnostic_dir / "crop_size_pilot_report.json", report)
    return report
