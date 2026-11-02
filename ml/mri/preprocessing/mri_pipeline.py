"""Preprocess one T1 NIfTI scan for inference.

Shared batch-pipeline transforms perform reorientation, brain extraction, N4
correction, 1.5 mm resampling, centroid crop/pad to 96 cubed, percentile clipping
and nonzero z-score normalization. Intermediates use a temporary directory."""

import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from monai.transforms import NormalizeIntensity, ScaleIntensityRangePercentiles

from ml.mri.preprocessing.preprocess_v3 import (
    TARGET_SHAPE,
    VOXEL_SPACING,
    centroid_crop_and_pad,
    compute_foreground_centroid,
    n4_bias_correction,
    reorient_single_file,
    resample_to_spacing,
    run_hdbet_batch,
)


def preprocess_single_scan(
    raw_nii_path: str | Path,
    target_shape: tuple = TARGET_SHAPE,
    voxel_spacing: tuple = VOXEL_SPACING,
    disable_tta: bool = False,
) -> np.ndarray:
    """Raw T1w .nii/.nii.gz -> (96, 96, 96) float32 z-scored array.

    Same stage order and same stage functions as preprocess_v3.py's
    process_single_file(), just returning the array instead of writing
    a labeled training example to disk. Creates and removes its own
    temp directory so repeated calls (e.g. from a Django view handling
    many requests) never leak HD-BET intermediate files.
    """
    raw_nii_path = Path(raw_nii_path)
    if not raw_nii_path.exists():
        raise FileNotFoundError(f"Raw scan not found: {raw_nii_path}")

    with tempfile.TemporaryDirectory(prefix="mri_preprocess_") as tmp:
        tmp_dir = Path(tmp)
        reoriented_dir = tmp_dir / "reoriented"
        skullstripped_dir = tmp_dir / "skullstripped"
        reoriented_dir.mkdir()
        skullstripped_dir.mkdir()

        # nib.save always writes a .nii.gz-compatible name; HD-BET/mask
        # lookups below assume a ".nii.gz" filename, so normalize it.
        name = raw_nii_path.name
        if not name.endswith(".nii.gz"):
            name = raw_nii_path.stem.removesuffix(".nii") + ".nii.gz"

        # Stage 1: reorient to canonical RAS
        reorient_result = reorient_single_file(str(raw_nii_path), str(reoriented_dir / name))
        if reorient_result["status"] != "success":
            raise RuntimeError(f"Reorient failed: {reorient_result.get('error')}")

        # Stage 2: HD-BET skull stripping (GPU if available)
        hdbet_ok = run_hdbet_batch([name], reoriented_dir, skullstripped_dir, disable_tta)
        bet_path = skullstripped_dir / name
        mask_path = skullstripped_dir / name.replace(".nii.gz", "_bet.nii.gz")
        if not hdbet_ok or not bet_path.exists() or not mask_path.exists():
            raise RuntimeError(f"HD-BET produced no output for {name} (hdbet_ok={hdbet_ok})")

        # Stages 3-4: N4 bias correction, isotropic resample
        n4_img = n4_bias_correction(bet_path, mask_path)
        resampled_img = resample_to_spacing(n4_img, voxel_spacing)
        arr = sitk.GetArrayFromImage(resampled_img).transpose(2, 1, 0).astype(np.float32)

        # Stage 5: centroid-anchored crop + pad -> exactly target_shape
        centroid = compute_foreground_centroid(arr)
        tensor = torch.from_numpy(arr).unsqueeze(0)
        tensor = centroid_crop_and_pad(tensor, centroid, target_shape)

        # Stage 6: percentile intensity clip
        tensor = ScaleIntensityRangePercentiles(
            lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
        )(tensor)

        # Stage 7: z-score normalize (nonzero brain voxels only)
        tensor = NormalizeIntensity(nonzero=True, channel_wise=True)(tensor)

        out_arr = tensor.numpy().squeeze()
        if out_arr.shape != tuple(target_shape):
            raise ValueError(f"unexpected output shape {out_arr.shape}")
        if np.isnan(out_arr).any() or np.isinf(out_arr).any():
            raise ValueError("NaN/Inf in preprocessed output")

        return out_arr.astype(np.float32)
