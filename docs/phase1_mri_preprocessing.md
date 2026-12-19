# MRI dataset preparation and preprocessing

This document explains how the OASIS MRI inputs were prepared. The resulting model-ready cohort
feeds the [binary development workflow](results/binary-development-evaluation.md).

## Phase 1A — Dataset preparation

```text
raw MRI + OASIS CDR
→ subject/day extraction
→ nearest same-subject clinical visit
→ ±180-day temporal alignment
→ CDRTOT-derived target
→ mri_manifest.csv
```

The local Phase 1A run discovered 915 scans and produced 803 `eligible_for_training` records. The manifest is the sole source of truth for Phase 1B; source-folder names are audit metadata only and never set a target.

Build or regenerate the local manifest with:

```bash
python scripts/build_mri_manifest.py --config configs/mri_preprocessing.yaml
```

## Phase 1B — MRI preprocessing

```text
→ canonical RAS orientation
→ HD-BET skull stripping + mask
→ mask-guided N4 bias correction
→ 1.5 mm isotropic resampling
→ nearest-neighbour HD-BET-mask resampling to the same grid
→ HD-BET mask bounding-box-centred 128 × 128 × 128 crop/pad
→ 0.5–99.5 percentile scaling
→ nonzero z-score normalization
→ PASS / WARNING / FAIL QC
→ processed MRI
```


### Crop-size and placement decision

A 20-scan CDR-stratified diagnostic found that the former 96³ crop clipped HD-BET brain-mask foreground.
Experiment:
Candidate retention was 0/20 for 96³, 0/20 for 104³, 2/20 for 112³, and 19/20 for 128³ when the crop was centred on nonzero intensity. The remaining 128³ loss was caused by asymmetric intensity-centroid placement rather than nominal field-of-view size. Repeating the 128³ simulation with the resampled HD-BET mask bounding-box centre retained all 20 masks with zero removed mask voxels.

The completed 803-scan preprocessing audit found two eligible scans whose brain masks could not
be completely retained in the fixed 128³ field of view. The recorded losses were 22,604 mask voxels
(6.433%) and 94 voxels (0.0177%). The preparation manifest remains 803 eligible
records and the model-ready cohort contains 801 scans.

Every production scan now performs direct binary mask-retention QC after crop/pad: any removed mask voxel is a `FAIL`; complete retention at a boundary or within two voxels is a `WARNING`; only complete retention with a margin greater than two voxels is mask-retention `PASS`.

The final NIfTI uses a standardized array-space affine with 1.5 mm voxel spacing.

## Local configuration and outputs

[`configs/mri_preprocessing.yaml`](../configs/mri_preprocessing.yaml) defines all repository-relative paths and parameters, including HD-BET device, N4 iterations, spacing, shape, normalization tolerances, and QC thresholds.

Local-only outputs are written under `data/processed/`:

- processed NIfTI images;
- resampled HD-BET masks used for crop-retention provenance;
- per-scan provenance under `.metadata/<source hierarchy>/<scan>.json`, rather than beside final NIfTI files;
- per-scan provenance sidecars with a pipeline configuration fingerprint;
- `preprocessing_report.json` with local detailed scan outcomes;
- `qc_report.json` with aggregate QC statistics.

Existing final outputs are reused only after opening the NIfTI and checking shape, spacing, float32 dtype, finite/nonempty normalized foreground, zero-loss retention provenance, acceptable QC status. Reusable HD-BET brain/mask pairs are also checked for readable, compatible, finite, nonempty grids.

## Dependencies and HD-BET

Install the Python dependencies into the project virtual environment:

```bash
python -m pip install -r requirements.txt
```

HD-BET is an external runtime dependency. The official installation command is `python -m pip install hd-bet`; after installation, inspect the installed CLI with `hd-bet --help`.
