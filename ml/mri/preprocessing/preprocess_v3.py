"""
=======================================================================
OASIS-3 MRI PREPROCESSING PIPELINE v3
=======================================================================
Turns raw OASIS-3 T1w scans into normalized 96x96x96 .nii.gz tensors
for 3D CNN training (DenseNet121 / ResNet), through:

  1. Canonical reorientation      (nibabel.as_closest_canonical)
  2. HD-BET skull-stripping       (GPU, batched CLI)
  3. N4 bias field correction     (SimpleITK, HD-BET-mask-guided,
                                    computed on a 4x-shrunk image then
                                    applied at full resolution)
  4. Isotropic resample           (-> 1.5mm^3)
  5. Centroid-anchored crop/pad   (-> exactly 96^3, see "THE FIX" below)
  6. Percentile intensity clip    ([0.5, 99.5])
  7. Z-score normalization        (nonzero brain voxels only)
  8. Export                       (.nii.gz)

-----------------------------------------------------------------------
THE FIX -- centroid-anchored crop (step 5)
-----------------------------------------------------------------------
A prior version of this script used MONAI's ResizeWithPadOrCrop directly
on the resampled image. That transform is SpatialPad+CenterSpatialCrop
internally -- i.e. it pads/crops around the CURRENT ARRAY'S OWN
geometric center. The resampled array still carries whatever amount of
neck/cervical-spine tissue the raw scan's field of view happened to
include below the brain, and that tail drags the array's geometric
center down. A statistical audit (verify_preprocessed.py) measured the
result directly: 362/567 files (64%) had brain tissue clipped on one
edge while unused space sat on the opposite edge -- worst on the
superior-inferior axis (272/567, 48%) -- consistent with the neck tail
pulling the crop anchor down and chopping the top of the skull
(superior parietal lobule, motor cortex -- exactly the cortical regions
most relevant to Alzheimer's-related thinning).

The fix: compute the foreground (brain) centroid from the resampled,
skull-stripped image (HD-BET already zeroed everything outside the
brain, so "nonzero" IS the brain mask here -- no need to separately
resample and re-threshold the binary HD-BET mask), then:
    SpatialCrop(roi_center=centroid, roi_size=96^3)  -- crop centered
        on brain mass, not array geometry. MONAI clamps to valid array
        bounds rather than erroring near an edge, so in the common case
        (brain smaller than the crop box) this is an exact, symmetric,
        mass-centered crop; only when the true centroid sits close
        enough to the physical edge of the resampled volume that the
        window can't fully fit does the result come out smaller than
        96^3 on that axis -- shifted to retain as much brain as
        physically possible rather than truncated at a fixed point.
    SpatialPad(spatial_size=96^3, method="symmetric")  -- brings
        anything smaller back up to exactly 96^3, symmetrically.
See compute_foreground_centroid() / centroid_crop_and_pad() below.

-----------------------------------------------------------------------
Output layout
-----------------------------------------------------------------------
Source (--input_dir, default mri_data/) is organized by the raw
4-class OASIS-3 CDR labels:
    Non_Demented / Very_Mild_Dementia / Mild_Dementia / Moderate_Dementia
Output (--output_dir, default preprocessed_v3_3class/) is written
DIRECTLY in the 3-class scheme this project trains on (see CLASS_MAP):
    Non_Demented / Early_Impairment / Moderate_Severe
There is only ever one preprocessed folder -- a prior version wrote a
4-class intermediate folder that a separate script then symlink-merged
into a 3-class one; that split was confusing and had drifted out of
sync, so it was removed in favor of merging at the source, here.

-----------------------------------------------------------------------
Performance / reliability
-----------------------------------------------------------------------
- HD-BET (GPU, stage 2) processes one --batch_size chunk of files per
  CLI invocation -- small enough to bound peak GPU memory and
  intermediate disk usage, large enough to amortize CLI startup cost.
  Only ever one hd-bet subprocess runs at a time (GPU is not shared).
- Stage 1 (reorient) and stage 3 (N4 -> ... -> save) are CPU-bound and
  independent per file, so they run across --num_workers processes.
- Every per-file operation is wrapped in try/except: a corrupted or
  unusual scan is logged and marked failed without stopping the batch.
- Already-done files are skipped on re-run (per-stage, keyed off
  intermediate/output file existence) unless --force is passed.

Run:
    cd ~/oasis3_project
    source venv/bin/activate
    python3 preprocess_v3.py                                  # defaults
    python3 preprocess_v3.py --force                           # reprocess everything
    python3 preprocess_v3.py --limit 10                        # first 10 files/class (testing)
    python3 preprocess_v3.py --batch_size 32 --num_workers 8
    python3 preprocess_v3.py --input_dir /path/to/raw --output_dir /path/to/out
=======================================================================
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")

import numpy as np
import nibabel as nib
import SimpleITK as sitk
import torch
from tqdm import tqdm

from monai.transforms import (
    ScaleIntensityRangePercentiles,
    SpatialCrop,
    SpatialPad,
    NormalizeIntensity,
)

# ═══════════════════════════════════════════════════════════════
# DOMAIN CONFIG (fixed to this project's scheme -- not CLI-configurable)
# ═══════════════════════════════════════════════════════════════
PROJECT = Path(os.path.expanduser("~/oasis3_project"))

TARGET_SHAPE = (96, 96, 96)
VOXEL_SPACING = (1.5, 1.5, 1.5)

# Raw source classes -- matches mri_data/'s 4 folders (CDR-derived labels).
CLASSES = [
    "Non_Demented",
    "Very_Mild_Dementia",
    "Mild_Dementia",
    "Moderate_Dementia",
]

# Output classes this project trains on: Very_Mild + Mild merge into
# "Early_Impairment" (see train_v3_3class.py).
CLASS_MAP = {
    "Non_Demented": "Non_Demented",
    "Very_Mild_Dementia": "Early_Impairment",
    "Mild_Dementia": "Early_Impairment",
    "Moderate_Dementia": "Moderate_Severe",
}
OUTPUT_CLASSES = ["Non_Demented", "Early_Impairment", "Moderate_Severe"]


# ═══════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════
def setup_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "preprocess_v3.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(processName)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path)],
        force=True,
    )
    logger = logging.getLogger("preprocess_v3")
    logger.info(f"Logging to {log_path}")
    return logger


# ═══════════════════════════════════════════════════════════════
# CONFIG OBJECT (plain/picklable -- passed into worker processes)
# ═══════════════════════════════════════════════════════════════
@dataclass
class PipelineConfig:
    input_dir: Path
    output_dir: Path
    intermediate_dir: Path
    target_shape: tuple = TARGET_SHAPE
    voxel_spacing: tuple = VOXEL_SPACING
    force: bool = False

    @property
    def reoriented_dir(self) -> Path:
        return self.intermediate_dir / "reoriented"

    @property
    def skullstripped_dir(self) -> Path:
        return self.intermediate_dir / "skullstripped"


# ═══════════════════════════════════════════════════════════════
# ENVIRONMENT CHECK
# ═══════════════════════════════════════════════════════════════
def check_environment(input_dir: Path) -> bool:
    logger = logging.getLogger("preprocess_v3")
    logger.info("=" * 60)
    logger.info("ENVIRONMENT CHECK")
    logger.info("=" * 60)
    all_ok = True

    try:
        import monai
        logger.info(f"  OK  MONAI      : {monai.__version__}")
    except ImportError:
        logger.error("  FAIL  MONAI missing")
        all_ok = False
    logger.info(f"  OK  NiBabel    : {nib.__version__}")
    logger.info(f"  OK  SimpleITK  : {sitk.Version_VersionString()}")
    if shutil.which("hd-bet") is None:
        logger.error("  FAIL  hd-bet CLI not found -> pip install hd-bet")
        all_ok = False
    else:
        logger.info(f"  OK  hd-bet CLI : {shutil.which('hd-bet')}")
    logger.info(f"  OK  PyTorch    : {torch.__version__}")
    logger.info(f"  OK  CUDA       : {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        logger.warning("  CUDA not available -- HD-BET will run (slowly) on CPU")

    logger.info("Source data:")
    for cls in CLASSES:
        folder = input_dir / cls
        count = len(list(folder.glob("*.nii.gz"))) if folder.exists() else 0
        status = "OK" if count > 0 else "EMPTY"
        logger.info(f"  [{status}] {cls:25s}: {count} files")

    return all_ok


# ═══════════════════════════════════════════════════════════════
# STAGE 1: reorient to canonical RAS (parallel, per file)
# ═══════════════════════════════════════════════════════════════
def reorient_single_file(src_path_str: str, dst_path_str: str) -> dict:
    name = Path(src_path_str).name
    try:
        img = nib.load(src_path_str)
        canon = nib.as_closest_canonical(img)
        nib.save(canon, dst_path_str)
        return {"file": name, "status": "success"}
    except Exception as e:
        logging.getLogger("preprocess_v3").exception(f"Reorient FAILED for {name}")
        return {"file": name, "status": "failed", "error": str(e)}


# ═══════════════════════════════════════════════════════════════
# STAGE 2: HD-BET skull stripping (GPU, one batched CLI call per chunk)
# ═══════════════════════════════════════════════════════════════
def resolve_hdbet_executable() -> str:
    """Absolute path to the `hd-bet` CLI, or the bare name as a last resort.

    HD-BET pulls in nnU-Net and numpy>=2, which conflict with this project's
    pinned numpy 1.26.4, so it is installed into its own virtualenv rather than
    alongside the models. Nothing here imports it -- it is only ever invoked as
    a subprocess -- so a separate environment is sufficient, provided we can
    find the executable. Search order:

        1. $HDBET_EXECUTABLE          -- explicit override
        2. whatever is already on PATH -- honours an activated venv
        3. the known side-install locations below

    Returning the bare "hd-bet" when nothing matches keeps the failure inside
    run_hdbet_batch (which reports it per-file) rather than at import time.
    """
    override = os.environ.get("HDBET_EXECUTABLE", "").strip()
    if override:
        return override

    found = shutil.which("hd-bet")
    if found:
        return found

    for candidate in (
        Path.home() / ".hdbet-venv" / "bin" / "hd-bet",
        Path.home() / ".venvs" / "hdbet" / "bin" / "hd-bet",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    return "hd-bet"


def run_hdbet_batch(filenames: list[str], reoriented_dir: Path,
                     skullstripped_dir: Path, disable_tta: bool) -> bool:
    logger = logging.getLogger("preprocess_v3")
    if not filenames:
        return True

    pending_dir = skullstripped_dir.parent / "pending_bet_input"
    if pending_dir.exists():
        shutil.rmtree(pending_dir)
    pending_dir.mkdir(parents=True)
    for name in filenames:
        os.symlink((reoriented_dir / name).resolve(), pending_dir / name)

    cmd = [resolve_hdbet_executable(), "-i", str(pending_dir), "-o", str(skullstripped_dir), "--save_bet_mask"]
    if disable_tta:
        cmd.append("--disable_tta")
    logger.info(f"HD-BET on {len(filenames)} files: {' '.join(cmd)}")

    t0 = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - t0
    logger.info(f"HD-BET finished in {elapsed/60:.1f} min ({elapsed/max(len(filenames),1):.1f}s/file)")

    ok = result.returncode == 0
    if not ok:
        logger.warning("hd-bet exited non-zero -- any missing per-file output will be "
                        "caught and logged individually at the finalize stage")

    shutil.rmtree(pending_dir, ignore_errors=True)
    return ok


# ═══════════════════════════════════════════════════════════════
# STAGE 3 helpers: N4, resample, centroid crop/pad
# ═══════════════════════════════════════════════════════════════
def n4_bias_correction(image_path: Path, mask_path: Path) -> sitk.Image:
    """N4-corrected image, full resolution, original spacing/origin/
    direction metadata intact (needed for correct resampling next)."""
    img = sitk.ReadImage(str(image_path), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(mask_path), sitk.sitkUInt8)

    shrink_factor = 4
    img_small = sitk.Shrink(img, [shrink_factor] * img.GetDimension())
    mask_small = sitk.Shrink(mask, [shrink_factor] * img.GetDimension())

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50] * 4)
    corrector.Execute(img_small, mask_small)

    log_bias_field_full = corrector.GetLogBiasFieldAsImage(img)
    return img / sitk.Exp(log_bias_field_full)


def resample_to_spacing(image: sitk.Image, target_spacing: tuple) -> sitk.Image:
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [
        int(round(osz * ospc / tspc))
        for osz, ospc, tspc in zip(original_size, original_spacing, target_spacing)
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


def compute_foreground_centroid(arr: np.ndarray) -> np.ndarray:
    """Center of mass (voxel-index coords) of the nonzero (brain)
    region. HD-BET already zeroed everything outside the brain, so
    "nonzero in the intensity image" IS the brain mask here -- no need
    to separately resample and re-threshold the binary HD-BET mask.
    """
    coords = np.argwhere(arr != 0)
    if coords.size == 0:
        raise ValueError("Empty foreground -- HD-BET likely produced an empty brain mask")
    return coords.mean(axis=0)


def centroid_crop_and_pad(tensor: torch.Tensor, centroid: np.ndarray,
                           target_shape: tuple) -> torch.Tensor:
    """Crop a target_shape box centered on `centroid`, then pad
    symmetrically so the output is EXACTLY target_shape. See the
    "THE FIX" note in the module docstring for why this replaces a
    plain ResizeWithPadOrCrop call."""
    center = [int(round(c)) for c in centroid]
    cropped = SpatialCrop(roi_center=center, roi_size=target_shape)(tensor)
    return SpatialPad(spatial_size=target_shape, method="symmetric")(cropped)


# ═══════════════════════════════════════════════════════════════
# STAGE 3: per-file finalize (N4 -> resample -> crop/pad -> clip ->
# z-score -> save). Runs in a worker process; never raises.
# ═══════════════════════════════════════════════════════════════
def process_single_file(name: str, raw_cls: str, cfg: PipelineConfig) -> dict:
    logger = logging.getLogger("preprocess_v3")
    out_cls = CLASS_MAP[raw_cls]
    out_path = cfg.output_dir / out_cls / name

    if out_path.exists() and not cfg.force:
        return {"file": name, "status": "skipped", "class": raw_cls, "output_class": out_cls}

    bet_path = cfg.skullstripped_dir / name
    mask_path = cfg.skullstripped_dir / name.replace(".nii.gz", "_bet.nii.gz")
    if not bet_path.exists() or not mask_path.exists():
        msg = "missing HD-BET output"
        logger.warning(f"{name}: {msg}")
        return {"file": name, "status": "failed", "class": raw_cls,
                "output_class": out_cls, "error": msg}

    t0 = time.time()
    try:
        # Steps 3-4: N4 correction, isotropic resample
        n4_img = n4_bias_correction(bet_path, mask_path)
        resampled_img = resample_to_spacing(n4_img, cfg.voxel_spacing)
        arr = sitk.GetArrayFromImage(resampled_img).transpose(2, 1, 0).astype(np.float32)

        # Step 5: centroid-anchored crop + pad -> exactly target_shape (THE FIX)
        centroid = compute_foreground_centroid(arr)
        tensor = torch.from_numpy(arr).unsqueeze(0)
        tensor = centroid_crop_and_pad(tensor, centroid, cfg.target_shape)

        # Step 6: percentile intensity clip
        tensor = ScaleIntensityRangePercentiles(
            lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
        )(tensor)

        # Step 7: z-score normalize (nonzero brain voxels only)
        tensor = NormalizeIntensity(nonzero=True, channel_wise=True)(tensor)

        out_arr = tensor.numpy().squeeze()
        if out_arr.shape != tuple(cfg.target_shape):
            raise ValueError(f"unexpected output shape {out_arr.shape}")
        if np.isnan(out_arr).any() or np.isinf(out_arr).any():
            raise ValueError("NaN/Inf in output tensor")

        # Step 8: export
        (cfg.output_dir / out_cls).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(out_arr.astype(np.float32), affine=np.eye(4)), str(out_path))

        elapsed = time.time() - t0
        nz = out_arr[out_arr != 0]
        return {
            "file": name, "status": "success", "class": raw_cls, "output_class": out_cls,
            "shape": list(out_arr.shape),
            "mean_nonzero": float(nz.mean()) if nz.size else 0.0,
            "std_nonzero": float(nz.std()) if nz.size else 0.0,
            "centroid_offset_voxels": float(np.linalg.norm(
                centroid - (np.array(arr.shape) - 1) / 2.0)),
            "time_sec": round(elapsed, 2),
        }
    except Exception as e:
        logger.exception(f"FAILED processing {name}")
        return {"file": name, "status": "failed", "class": raw_cls,
                "output_class": out_cls, "error": str(e)}


# ═══════════════════════════════════════════════════════════════
# ORCHESTRATION
# ═══════════════════════════════════════════════════════════════
def discover_source_files(cfg: PipelineConfig, limit: Optional[int]) -> dict[str, str]:
    file_class_map = {}
    for cls in CLASSES:
        folder = cfg.input_dir / cls
        if not folder.exists():
            continue
        files = sorted(folder.glob("*.nii.gz"))
        if limit:
            files = files[:limit]
        for f in files:
            file_class_map[f.name] = cls
    return file_class_map


def run_pipeline(cfg: PipelineConfig, num_workers: int, batch_size: int,
                  limit: Optional[int], disable_tta: bool) -> list[dict]:
    logger = logging.getLogger("preprocess_v3")

    file_class_map = discover_source_files(cfg, limit)
    logger.info(f"Discovered {len(file_class_map)} source files")
    if not file_class_map:
        logger.error(f"No source files found under {cfg.input_dir}")
        return []

    for out_cls in OUTPUT_CLASSES:
        (cfg.output_dir / out_cls).mkdir(parents=True, exist_ok=True)
    cfg.reoriented_dir.mkdir(parents=True, exist_ok=True)
    cfg.skullstripped_dir.mkdir(parents=True, exist_ok=True)

    # ---- Stage 1: reorient (parallel across num_workers) ----
    reorient_todo = [
        (str(cfg.input_dir / cls / name), str(cfg.reoriented_dir / name))
        for name, cls in file_class_map.items()
        if not (cfg.reoriented_dir / name).exists()
    ]
    logger.info(f"Stage 1 (reorient): {len(reorient_todo)} to do, "
                f"{len(file_class_map) - len(reorient_todo)} already done")
    if reorient_todo:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(reorient_single_file, s, d) for s, d in reorient_todo]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Reorient"):
                r = fut.result()
                if r["status"] == "failed":
                    logger.warning(f"Reorient failed: {r['file']}: {r['error']}")

    # ---- Stage 2 + 3, chunked by batch_size ----
    names = list(file_class_map.keys())
    chunks = [names[i:i + batch_size] for i in range(0, len(names), batch_size)]
    logger.info(f"Stage 2+3: {len(names)} files in {len(chunks)} batches "
                f"of up to {batch_size}, {num_workers} finalize workers")

    all_results = []
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        for batch_idx, chunk in enumerate(chunks, 1):
            logger.info(f"--- Batch {batch_idx}/{len(chunks)} ({len(chunk)} files) ---")

            pending_bet = [
                n for n in chunk
                if not (cfg.skullstripped_dir / n).exists()
                and (cfg.reoriented_dir / n).exists()
            ]
            run_hdbet_batch(pending_bet, cfg.reoriented_dir, cfg.skullstripped_dir, disable_tta)

            futures = {
                pool.submit(process_single_file, name, file_class_map[name], cfg): name
                for name in chunk
            }
            for fut in tqdm(as_completed(futures), total=len(futures),
                             desc=f"Finalize batch {batch_idx}/{len(chunks)}"):
                result = fut.result()
                all_results.append(result)
                if result["status"] == "failed":
                    logger.warning(f"{result['file']}: {result.get('error')}")

    return all_results


def summarize(results: list[dict], cfg: PipelineConfig) -> None:
    logger = logging.getLogger("preprocess_v3")
    ok = [r for r in results if r["status"] == "success"]
    skipped = [r for r in results if r["status"] == "skipped"]
    failed = [r for r in results if r["status"] == "failed"]

    logger.info("=" * 60)
    logger.info("PREPROCESSING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Successful : {len(ok)}")
    logger.info(f"  Skipped    : {len(skipped)}")
    logger.info(f"  Failed     : {len(failed)}")
    if failed:
        logger.info("Failed files:")
        for r in failed[:20]:
            logger.info(f"    {r['file']}: {r.get('error')}")
        if len(failed) > 20:
            logger.info(f"    ... and {len(failed) - 20} more (see JSON report)")

    logger.info("Files per output class:")
    for out_cls in OUTPUT_CLASSES:
        count = len(list((cfg.output_dir / out_cls).glob("*.nii.gz")))
        logger.info(f"    {out_cls:25s}: {count}")

    report_path = cfg.output_dir / "preprocessing_report_v3.json"
    with open(report_path, "w") as f:
        json.dump({r["file"]: r for r in results}, f, indent=2)
    logger.info(f"Report -> {report_path}")


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OASIS-3 T1w preprocessing: HD-BET + N4 + centroid-anchored crop/pad to 96^3"
    )
    parser.add_argument("--input_dir", type=Path, default=PROJECT / "mri_data",
                         help="Raw scans as <input_dir>/<class>/*.nii.gz "
                              "(4-class OASIS-3 CDR labels). Default: mri_data/")
    parser.add_argument("--output_dir", type=Path, default=PROJECT / "preprocessed_v3_3class",
                         help="Output root, written directly in the 3-class scheme "
                              "(Non_Demented/Early_Impairment/Moderate_Severe). "
                              "Default: preprocessed_v3_3class/")
    parser.add_argument("--intermediate_dir", type=Path,
                         default=PROJECT / "preprocess_v3_intermediate",
                         help="Scratch space for reoriented/skull-stripped intermediates")
    parser.add_argument("--batch_size", type=int, default=64,
                         help="Files per HD-BET GPU batch / finalize chunk -- bounds peak "
                              "GPU memory and intermediate disk usage (default: 64)")
    parser.add_argument("--num_workers", type=int,
                         default=max(1, (os.cpu_count() or 4) - 1),
                         help="Parallel worker processes for reorient/N4/resample/crop "
                              "(CPU-bound; default: cpu_count - 1)")
    parser.add_argument("--force", action="store_true",
                         help="Reprocess files even if final output already exists")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only process the first N files per class (for testing)")
    parser.add_argument("--keep_tta", action="store_true",
                         help="Keep HD-BET's test-time augmentation on (slower, ~2.4x, "
                              "slightly higher mask quality)")
    return parser


def main():
    args = build_arg_parser().parse_args()
    logger = setup_logging(args.output_dir)

    logger.info("OASIS-3 MRI PREPROCESSING v3 -- centroid-anchored crop")
    logger.info(f"input_dir={args.input_dir}  output_dir={args.output_dir}")
    logger.info(f"batch_size={args.batch_size}  num_workers={args.num_workers}  "
                f"force={args.force}  limit={args.limit}")

    if not check_environment(args.input_dir):
        logger.error("Fix environment issues above before preprocessing.")
        sys.exit(1)

    cfg = PipelineConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        intermediate_dir=args.intermediate_dir,
        target_shape=TARGET_SHAPE,
        voxel_spacing=VOXEL_SPACING,
        force=args.force,
    )

    results = run_pipeline(
        cfg, num_workers=args.num_workers, batch_size=args.batch_size,
        limit=args.limit, disable_tta=not args.keep_tta,
    )
    summarize(results, cfg)


if __name__ == "__main__":
    main()
