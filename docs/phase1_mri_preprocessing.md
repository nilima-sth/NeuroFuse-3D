# MRI Phase 1

Phase 1 prepares MRI data only. Model training, splits, clinical fusion, voice processing, and application work are outside this phase.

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

## Phase 1B — Manifest-driven MRI preprocessing

```text
eligible manifest records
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

Only manifest records with `eligible_for_training == true` are selected. The configured `temporal_window_days` and targets are not recalculated during preprocessing.

### Crop-size and placement decision

A 20-scan CDR-stratified diagnostic found that the former 96³ crop clipped HD-BET brain-mask foreground. Candidate retention was 0/20 for 96³, 0/20 for 104³, 2/20 for 112³, and 19/20 for 128³ when the crop was centred on nonzero intensity. The remaining 128³ loss was caused by asymmetric intensity-centroid placement rather than nominal field-of-view size. Repeating the 128³ simulation with the resampled HD-BET mask bounding-box centre retained all 20 masks with zero removed mask voxels.

The current Phase 1 engineering choice is therefore 128³ plus HD-BET mask bounding-box centring. A larger 100-scan diagnostic was started but intentionally cancelled because CPU HD-BET runtime was disproportionate to the Phase 1 timeline; it is not evidence of a completed 100-scan validation. This is not a claim of suitability across all 803 eligible scans.

Every production scan now performs direct binary mask-retention QC after crop/pad: any removed mask voxel is a `FAIL`; complete retention at a boundary or within two voxels is a `WARNING`; only complete retention with a margin greater than two voxels is mask-retention `PASS`. This QC remains mandatory until broader validation establishes full-dataset sufficiency.

The final NIfTI uses a standardized array-space affine with 1.5 mm voxel spacing. Its cropping and recentring mean that it does not preserve original scanner/world coordinates.

## Local configuration and outputs

[`configs/mri_preprocessing.yaml`](../configs/mri_preprocessing.yaml) defines all repository-relative paths and parameters, including HD-BET device, N4 iterations, spacing, shape, normalization tolerances, and QC thresholds.

Local-only outputs are written under `data/processed/`:

- processed NIfTI images;
- resampled HD-BET masks used for crop-retention provenance;
- per-scan provenance under `.metadata/<source hierarchy>/<scan>.json`, rather than beside final NIfTI files;
- per-scan provenance sidecars with a pipeline configuration fingerprint;
- `preprocessing_report.json` with local detailed scan outcomes;
- `qc_report.json` with aggregate QC statistics.

Existing outputs are skipped only when their provenance fingerprint matches the current effective configuration. Use `--force` to deliberately replace stale outputs.

## HD-BET batching and resume behaviour

Dataset execution canonicalizes only scans that require HD-BET, stages collision-safe flat input folders, and invokes HD-BET once per configured folder batch (`hdbet_batch_size`, default 16). The generated brain image and mask are mapped back to the normal source-relative intermediate hierarchy before N4/resampling/crop/QC continues per scan. Existing valid brain/mask pairs are reused; `--force` is required to rerun HD-BET for them. Batch staging folders are retained locally for provenance and resume auditing.

## Dependencies and HD-BET

Install the Python dependencies into the project virtual environment:

```bash
python -m pip install -r requirements.txt
```

HD-BET is an external runtime dependency and is not silently substituted. The official installation command is `python -m pip install hd-bet`; after installation, inspect the installed CLI with `hd-bet --help`. The pipeline invokes HD-BET with an explicit input file, output file, `-device`, `--save_bet_mask`, and optional `--disable_tta` flag, matching the current official v2 CLI. See the [HD-BET documentation](https://github.com/MIC-DKFZ/HD-BET).

## Run order

Run tests first:

```bash
python -m pytest tests/mri -q
```

Run exactly one eligible scan as a smoke test:

```bash
python scripts/preprocess_mri.py --config configs/mri_preprocessing.yaml --limit 1
```

After a successful smoke test, inspect the original, canonical RAS, skull-stripped brain, brain mask, and final processed NIfTI paths from the local preprocessing report in ITK-SNAP.

Prepare—but do not automatically run—a small pilot with:

```bash
python scripts/preprocess_mri.py --config configs/mri_preprocessing.yaml --limit 10
```

Then inspect processed outputs with:

```bash
python scripts/validate_preprocessing.py --config configs/mri_preprocessing.yaml
```

QC hard-fails unreadable volumes, wrong shape or spacing, NaN/Inf values, empty foreground, zero foreground variance, and any crop-induced HD-BET mask-voxel loss. Complete mask retention at a boundary or within two voxels is a warning, as are centroid offset, intensity boundary contact, unusual foreground fraction, and normalization-distribution drift.
