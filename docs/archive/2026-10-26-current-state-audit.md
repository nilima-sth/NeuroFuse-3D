# NeuroFuse-3D Current State Audit

**Audit date:** 2026-10-26 (Asia/Kathmandu)

**Audited checkout:** `<repository-root>`

**Branch / commit:** `feature/mri-preprocessing` at `9de2f602f64acd63c95f18c5d6ab99e51e959dff` (`finalize MRI preprocessing QC and exclusions`)

**Method:** read-only review of tracked and local files, Git metadata, source code, manifests, aggregate reports, training histories, checkpoint metadata, and lightweight tests. No training, preprocessing, dataset download, remote access, or sealed-test inference was performed.

## Evidence vocabulary

- **Observed** — directly verified in code, a local artifact, Git metadata, or the audit's lightweight checks.
- **Documented** — stated by a project document but not independently established by code/artifacts.
- **Inferred** — a bounded conclusion from observed evidence.
- **Unknown** — unavailable in this checkout and not safe to invent.

---

# Part A — Executive Summary

## A.1 Concise project definition

**Observed:** The repository calls the project **NeuroFuse-3D**. Its two-line README describes a multimodal Alzheimer's disease assessment system intended to combine 3D brain MRI, structured clinical data, and speech/voice (`README.md:1-2`).

**Actual current implementation:** this checkout is a local **MRI-only research pipeline**. It:

1. discovers locally supplied OASIS-3-derived NIfTI scans;
2. matches each MRI to the nearest valid same-subject CDR visit within ±180 days;
3. derives a three-class **dementia-severity** target from `CDRTOT`;
4. preprocesses accepted MRIs to one-channel `128×128×128`, 1.5 mm isotropic float32 volumes;
5. creates a deterministic subject-isolated 70/15/15 split;
6. trains and validates MONAI 3D ResNet34 and DenseNet121 classifiers; and
7. stores local checkpoints and validation histories.

It does **not** contain a Django/backend/frontend/database application, authentication, patient management, speech processing, clinical-feature model, multimodal fusion model, inference service, report generator, or final test evaluator.

The intended end users appear to be clinicians only in the audit brief; the available repository itself does not specify users, clinical roles, or a user workflow. Current machine-generated outputs are research artifacts—CSV/JSON manifests and reports, processed NIfTIs, training histories, and PyTorch checkpoints—not clinician-facing assessments.

## A.2 What clinical task is actually learned?

The implemented target is not an etiologically specific Alzheimer's diagnosis. It is a three-class discretization of the nearest **global Clinical Dementia Rating** value:

| Class | Code rule | Implemented label | Meaning in this code |
|---:|---|---|---|
| 0 | `CDRTOT == 0` | Non-Demented | no global CDR impairment |
| 1 | `CDRTOT == 0.5` | Early Impairment | very mild/early clinical impairment |
| 2 | `CDRTOT >= 1` | Dementia | all CDR dementia severities merged |

Evidence: `src/mri/dataset/manifest.py:106-114`.

Therefore the defensible description is: **MRI-based three-class CDR severity classification in a local OASIS-3-derived cohort.** Calling the implemented model “Alzheimer's disease classification” overstates the label semantics because diagnosis fields are not used to form the target.

## A.3 Intended end-to-end architecture versus actual architecture

**Intended/documented at a very high level:**

```text
3D MRI ───────────────┐
structured clinical ──┼─> multimodal Alzheimer's assessment
speech / voice ───────┘
```

That is all the available README establishes (`README.md:2`). The requested proposal, submitted FYP report, architecture documents, and prior full application source are **not present**. The terms “Stream 1” and “Stream 2” are not defined anywhere in this checkout. Their exact mapping and the proposed fusion method are **UNKNOWN**.

**Actually implemented:**

```text
local OASIS-derived NIfTI + OASIS3_UDSb4_cdr.csv
  -> same-subject nearest-visit CDR match (±180 days)
  -> CDR-derived 3-class manifest
  -> RAS / HD-BET / N4 / 1.5 mm / 128³ / normalization / QC
  -> subject-isolated 70/15/15 split
  -> MONAI 3D ResNet34 or DenseNet121
  -> validation metrics and checkpoints
```

## A.4 Report-versus-code discrepancy table

Because the submitted FYP report is absent, “report” below means the available README/phase document or the historical assumptions supplied with this audit.

| Claim or expectation | Actual finding | Evidence | Impact |
|---|---|---|---|
| Multimodal Alzheimer's assessment exists | Only the MRI preparation/training research path exists | `README.md:2`; repository-wide source search; `docs/phase1_mri_preprocessing.md:3` | Product-level claims must be framed as intent, not current capability |
| Target is Alzheimer's disease | Target is global CDR severity; no diagnosis column is used | `manifest.py:17`, `106-114`, `147-227` | The scientific task must be described as dementia-severity classification |
| Stream 1 / Stream 2 and fusion are implemented | No definitions or implementation found | no matching source/config/route/model | UNKNOWN rather than absent from the historical FYP; absent from this checkout |
| Four MRI folders directly define four classes | Folder names are retained only for audit; labels come from CDR and collapse to three classes | `manifest.py:37-44`, `251-268`; dataset report shows 237 folder/target disagreements | Prevents legacy folder-label leakage; folder names cannot be used as ground truth |
| Phase document says model training is outside Phase 1 | True for the committed branch, but extensive training code exists locally and is untracked | `docs/phase1_mri_preprocessing.md:3`; `git status`; `src/mri/training/` | Documentation describes the committed milestone, not the entire local working copy |
| R4 is the final tested model | R4 is validation-selected only; sealed test MRI was not evaluated | R4 `full_run_report.json`, `test_accesses: 0`; `production.py:516-531` | No final/generalization or clinical-performance claim is justified |

## A.5 Honest completion assessment

| Area | Status | Assessment |
|---|---|---|
| MRI-to-CDR manifest | **Implemented and artifact-verified** | 915 discovered; 803 temporally eligible; reproducible code and aggregate report exist |
| MRI preprocessing | **Implemented and artifact-verified** | 801 final outputs; 2 explicit crop-retention exclusions; aggregate/full validation reports exist |
| Split and DataLoader | **Implemented and verified** | 561/120/120, no subject overlap, loader tests pass |
| ResNet34 training foundation | **Implemented and verified locally** | R1-R7 code/tests/artifacts exist, but all training source/configs remain untracked |
| Selected ResNet model | **Validation-selected, not test-evaluated** | R4 best checkpoint at epoch 12; validation macro F1 0.560398 |
| DenseNet121 | **Pilot only / incomplete** | two epochs, collapsed to class 0 on validation; no full experiment |
| Final evaluation | **Not implemented/performed** | no test evaluation entry point or test metrics artifact |
| Clinical/speech streams and fusion | **Planned/documented only at README level** | no implementation in checkout |
| Web application | **Missing from this checkout** | no Django project, routes, templates, frontend, API, or database models |
| Clinical validation | **Not performed** | validation metrics are research metrics only |

---

# Part B — Actual Repository Architecture

## B.1 Scope and annotated tree

```text
NeuroFuse-3D/
├── README.md                         # two-line multimodal aspiration
├── requirements.txt                 # unpinned Python dependencies
├── configs/
│   ├── mri_preprocessing.yaml        # committed Phase 1 paths/parameters
│   ├── mri_resnet34_training.yaml    # untracked R1 configuration
│   ├── mri_resnet34_r2_sampler.yaml  # untracked R2
│   ├── mri_resnet34_r3_augmentation.yaml
│   ├── mri_resnet34_r4_corrected_weighted_ce.yaml
│   ├── mri_resnet34_r5_corrected_ce_aug.yaml
│   ├── mri_resnet34_r6_batch2.yaml
│   ├── mri_resnet34_r7_cosine.yaml
│   └── mri_densenet121_training.yaml # untracked two-epoch DenseNet pilot
├── src/mri/
│   ├── dataset/manifest.py           # MRI discovery, CDR match, labels, manifest
│   ├── preprocessing/pipeline.py     # production preprocessing and QC
│   ├── preprocessing/crop_diagnostics.py
│   ├── preprocessing/bbox_validation.py
│   └── training/                     # entirely untracked local training package
│       ├── splits.py                 # model-ready audit and group-aware split
│       ├── data.py                   # Dataset, MONAI augmentation, DataLoader, weights
│       ├── models.py                 # MONAI ResNet34/DenseNet121 factories
│       ├── engine.py                 # bounded smoke diagnostics, not production loop
│       └── production.py             # production train/validation/checkpoint loop
├── scripts/
│   ├── build_mri_manifest.py         # Phase 1A CLI
│   ├── preprocess_mri.py             # Phase 1B CLI
│   ├── validate_preprocessing.py     # final-volume validator
│   ├── create_mri_splits.py          # untracked split CLI
│   ├── smoke_mri_training.py         # bounded smoke/memory checks
│   ├── deterministic_mri_overfit.py  # six-scan memorization diagnostic
│   ├── train_mri_resnet34.py         # generic R1 runner
│   ├── train_mri_resnet34_r2.py ... r7.py
│   ├── continue_mri_resnet34_r4.py   # guarded R4 full continuation
│   ├── continue_mri_resnet34_r6.py   # guarded R6 full continuation
│   └── train_mri_densenet121.py      # guarded DenseNet runner
├── tests/mri/                        # manifest, preprocessing, split, data, model,
│                                      # training-policy and experiment tests
├── data/
│   ├── source_metadata/              # ignored/restricted local OASIS CSVs
│   ├── manifests/                    # ignored generated manifests/reports
│   └── processed/                    # ignored MRI outputs, provenance, checkpoints
├── mri_data_original/                # ignored local raw NIfTI hierarchy
├── docs/
│   ├── phase1_mri_preprocessing.md   # committed Phase 1 narrative
│   └── reference/exploration_report.md
└── reports/mri/                      # currently empty
```

There is no `training/` top-level directory, no backend/frontend package, and no application or inference module.

## B.2 Real execution entry points

| Operation | Entry point | Core implementation | Current evidence |
|---|---|---|---|
| Build MRI manifest | `scripts/build_mri_manifest.py:43-59` | `build_manifest`, `manifest.py:271-322` | report + CSV present |
| Match MRI/clinical records | same CLI | `match_mri_to_cdr`, `manifest.py:147-228` | 803 matched |
| Preprocess dataset | `scripts/preprocess_mri.py:52-85` | `process_dataset`, `pipeline.py:778-949` | 801 outputs |
| Validate outputs | `scripts/validate_preprocessing.py:84-102` | `validate_directory`, lines 55-81 | 801 checked; 0 fail |
| Generate split | `scripts/create_mri_splits.py:19-43` | `build_training_split`, `splits.py:282-303` | split/report present |
| Load tensors | training runners | `MRISplitDataset`, `data.py:71-145` | exercised by tests/artifacts |
| Train ResNet34 | R1-R7 scripts | `run_training`, `production.py:516-676` | R1/R4 full histories; ablations/pilots |
| Train DenseNet121 | `scripts/train_mri_densenet121.py:17-39` | same production loop | two epochs only |
| Validation metrics | internal per epoch | `validation_metrics`, `production.py:362-387` | histories contain metrics |
| Final/test evaluation | none | none | not implemented |
| Prediction/inference | none | none | not implemented |
| Multimodal fusion | none | none | not implemented |
| Clinical/speech reports | none | none | not implemented |

## B.3 Technology stack

Observed local environment: Python 3.12.3; PyTorch 2.14.0 with CUDA 13.0 build; MONAI 1.6.0; nibabel 5.4.2; SimpleITK 2.5.6; NumPy 2.5.3; pandas 3.0.6; scikit-learn 1.9.1; PyYAML 6.0.3; pytest 9.1.1; HD-BET 2.0.1. `requirements.txt:1-11` names but does not pin these packages. CUDA was unavailable in the audit process, so GPU training was not rerun.

## B.4 Git state and implementation phase

- **Branch:** `feature/mri-preprocessing`, tracking `origin/feature/mri-preprocessing`.
- **HEAD:** `9de2f60`, same as the recorded remote-tracking ref; no fetch was performed.
- **Remotes:** `origin` = `https://github.com/fuseai-fellowship/Alzheimer-s-disease-Detection.git`; `personal` = `https://github.com/nilima-sth/NeuroFuse-3D.git` (fetch and push URLs match for each).
- **Recorded branches:** `main`, `develop`, and `feature/mri-preprocessing`; main/develop remain at the initial commit.
- **Recent commits:** `4836e23` implemented Phase 1; `6367b5f` changed HD-BET to GPU; `9de2f60` finalized QC/exclusions.
- **Tracked modification:** only `requirements.txt`, adding `scikit-learn`.
- **Untracked source:** all training configs, `src/mri/training/`, split/training runners, continuation scripts, and training tests.
- **Ignored local artifacts:** raw/processed medical data, manifests, metadata and checkpoints. They do not appear in ordinary `git status` because `.gitignore:10-38` excludes them.

**Conclusion:** the committed phase is MRI dataset preparation/preprocessing. The active local phase is ResNet experimentation plus initial DenseNet work. The latest training implementation has **not been committed**.

---

# Part C — Dataset and Label Provenance

## C.1 Available sources and what can be established

The local raw hierarchy contains 915 `.nii.gz` files in four legacy folders: 395 `Non_Demented`, 203 `Very_Mild_Dementia`, 172 `Moderate_Dementia`, and 145 `Mild_Dementia`. Filenames and metadata names identify the source family as **OASIS-3**. The primary CDR file is `data/source_metadata/OASIS3_UDSb4_cdr.csv`, containing 8,626 rows and 23 columns.

**Unknown:** the exact OASIS release/download transaction, source URL, conversion process, MRI sequence-selection criteria, and license/access procedure are not recorded in code or a data card. The safest claim is “a local OASIS-3-derived NIfTI subset,” not a fully reproducible raw OASIS-3 extraction.

Only these CDR columns affect matching/labels:

- `OASISID` — subject identity;
- `days_to_visit` — longitudinal visit time;
- `CDRTOT` — global CDR target source;
- `OASIS_session_label` — retained for provenance and deterministic tie sorting when available.

The other local demographic, cognitive and diagnosis CSVs were explored but are not consumed by the implemented manifest or model.

## C.2 Exact data flow

```text
MRI filename
  `OAS<digits>_MR_d<nonnegative-days>.nii[.gz]`
        |
        v
parse oasis_id + scan_days_to_visit
        |
        v
filter CDR rows to same OASISID only
        |
        v
absolute delta = |cdr.days_to_visit - scan day|
        |
        v
choose minimum delta
  - unequal-CDRTOT equal-distance tie -> ineligible ambiguous_tie
  - equal-CDRTOT tie -> sort by day, session label, original row order
        |
        v
require delta <= 180 days
        |
        v
CDRTOT 0 -> 0; 0.5 -> 1; >=1 -> 2
        |
        v
write one row to data/manifests/mri_manifest.csv
```

### Code walkthrough

1. `MRI_FILENAME_PATTERN` accepts the filename format and captures subject/day (`manifest.py:14-16`). `parse_mri_filename` returns a reason rather than guessing if parsing fails (`58-71`).
2. `discover_mri_files` recursively finds `.nii`/`.nii.gz` in deterministic sorted order (`74-80`).
3. `load_cdr_data` coerces day/CDR values numerically and removes rows with blank subject, invalid day, or invalid `CDRTOT` (`83-103`). There is one invalid CDR record in the source aggregate report.
4. `match_mri_to_cdr` restricts candidates to the same subject (`163`), calculates signed/absolute day differences (`177-180`), handles ties (`181-195`), rejects distances above the window (`204-212`), then derives the label (`214-227`).
5. No source-folder fallback exists (`155`). The folder is audit metadata only (`37-44`, `251-268`).
6. `build_manifest` writes the CSV and aggregate-only report (`271-322`).

## C.3 Tie, missing and invalid-value behavior

- No valid rows for a known subject -> `no_valid_cdr`.
- Subject absent from CDR source -> `no_subject_cdr`.
- Equal temporal distance with different `CDRTOT` -> `ambiguous_tie`, excluded.
- Equal distance with the same `CDRTOT` -> deterministic earliest day/session/original-row selection.
- Nearest valid assessment more than 180 days away -> `outside_window`, excluded.
- Valid CDR values below 0 other than supported mappings -> `unsupported_cdr_total`.
- One benign temporal tie is flagged in the manifest, but there are zero ambiguous ties.

## C.4 Verified counts

Evidence: `data/manifests/dataset_preparation_report.json` and the 915-row manifest.

| Item | Count |
|---|---:|
| Raw MRI scans discovered | 915 |
| Successfully parsed filenames | 915 |
| Same-subject CDR match within ±180 days | 803 |
| Outside-window exclusions | 112 |
| No-subject / no-valid-CDR / ambiguous exclusions | 0 / 0 / 0 |
| Invalid source CDR rows | 1 |
| Eligible classes 0 / 1 / 2 | 443 / 237 / 123 |
| Matched delta min / median / mean / max | 0 / 85 / 86.356 / 180 days |

The remembered 915/803/112 figures are correct.

## C.5 What `mri_manifest.csv` contains

The 16 fields are defined at `manifest.py:18-35`: filename, repository-relative path, legacy source folder, subject ID, MRI day, selected CDR session/day, signed and absolute temporal delta, CDR total, target class/label, match status/reason, tie flag, and eligibility flag.

## C.6 Label leakage safeguards and residual risks

Implemented safeguards:

- source-folder labels cannot determine targets;
- CDR matching is same-subject only;
- split labels must exactly agree with the manifest (`splits.py:230-237`);
- complete subjects are assigned to only one split (`238-248`);
- preprocessing-QC exclusions cannot enter the Dataset (`data.py:96-106`).

Residual limitations:

- CDR within ±180 days may not represent the exact MRI-day state;
- 237 of 803 eligible records disagree with the mapped legacy folder label, confirming that folder labels are unreliable but also highlighting historical label conflict;
- labels measure severity, not confirmed Alzheimer's etiology;
- no scanner/site/confounder audit is implemented;
- repeated use of the same validation set across R1-R7 risks validation-set overfitting even though the test MRI files remain sealed.

---

# Part D — MRI Preprocessing

## D.1 Execution-order flowchart

```text
eligible manifest row
  -> nibabel load
  -> nibabel canonical RAS orientation
  -> HD-BET brain extraction + binary mask (GPU config, TTA disabled)
  -> SimpleITK float32 masked N4 bias-field correction
  -> linear image resampling to 1.5 mm isotropic
  -> nearest-neighbour binary-mask resampling to identical grid
  -> mask bounding-box centre
  -> crop/pad image and mask to 128³
  -> exact mask-retention QC
  -> 0.5–99.5 percentile scale to [0,1]
  -> nonzero-voxel z-score normalization
  -> shape/spacing/finiteness/foreground/distribution QC
  -> float32 NIfTI + separate provenance JSON
```

Configuration: `configs/mri_preprocessing.yaml:1-27`. Core pipeline version: `phase1b-manifest-v2-bbox-crop` (`pipeline.py:22`).

## D.2 Stage-by-stage walkthrough

| Stage | Implementation | Input -> output | Parameters / failure behavior | Why it exists |
|---|---|---|---|---|
| Load + orient | `load_and_canonicalize`, `pipeline.py:94-99`; nibabel | source 3D NIfTI, source dtype/shape -> canonical NIfTI | `nib.as_closest_canonical`; load/save error becomes technical failure | makes voxel axes consistently RAS-oriented |
| Skull strip | `run_hdbet[_batch]`, `101-160`; HD-BET | canonical image -> brain image + mask | config device `cuda`, `--save_bet_mask`, `--disable_tta`, batch 16 | removes non-brain anatomy and supplies the brain mask |
| N4 correction | `n4_bias_correction`, `163-177`; SimpleITK | brain read as float32 + uint8 mask -> float32 corrected image | shrink 4; iterations `[50,50,50,50]`; mask-guided | reduces low-frequency intensity inhomogeneity |
| Image resampling | `resample_to_spacing`, `180-194` | corrected image -> isotropic grid | 1.5 mm; linear interpolation; size rounded from physical extent | standardizes physical resolution while preserving continuous intensity behavior |
| Mask resampling | `resample_binary_mask_to_reference`, `197-204` | binary mask -> image reference grid | nearest neighbour; re-binarized | prevents fractional mask labels and aligns image/mask |
| Centre | `compute_mask_bounding_box_center`, `215-220` | resampled bool mask -> XYZ centre | midpoint of min/max foreground coordinates; empty mask raises | stable placement based on full mask extent |
| Crop/pad | `foreground_centered_crop_and_pad`, `223-233`; MONAI | variable XYZ float/bool -> exact `128³` | `SpatialCrop`, then symmetric `SpatialPad` | fixed CNN input field of view |
| Retention QC | `inspect_mask_retention`, `236-287` | pre/post mask -> counts/margins/status | any lost voxel = FAIL; retained mask at/within 2 voxels of boundary = WARNING | prevents silent brain clipping |
| Intensity scaling | `scale_intensity_and_normalize`, `290-305`; MONAI | cropped float32 -> float32 | 0.5th–99.5th percentile -> `[0,1]`, clipped | suppresses extreme outliers and standardizes range |
| Normalization | same function | scaled volume -> z-scored brain | `NormalizeIntensity(nonzero=True, channel_wise=True)` | makes nonzero foreground approximately mean 0/std 1; background remains zero |
| QC | `inspect_volume`, `308-388` | final array + spacing + retention -> PASS/WARNING/FAIL | exact shape, spacing tolerance `1e-4`, finite/nonempty/nonzero variance; centroid, boundary, foreground fraction, mean/std warnings | rejects invalid model inputs and records softer anomalies |
| Write | `_postprocess_hdbet_outputs`, `622-691` | accepted array -> NIfTI + JSON | float32; affine `diag(1.5,1.5,1.5,1)`; fingerprinted provenance | persistent standardized representation and traceability |

Input shape/dtype vary by source and are not summarized in a source data card. After SimpleITK load the corrected image is float32; masks are uint8/bool; final arrays and tensors are float32. The standardized affine means scanner/world coordinates are not preserved (`docs/phase1_mri_preprocessing.md:54-55`).

## D.3 Failure and resume behavior

- Missing source, unreadable intermediates, HD-BET/N4/resampling/QC exceptions -> `FAILED_TECHNICAL` (`pipeline.py:687-691`, `720-721`).
- Mask foreground that cannot fit in `128³` -> `EXCLUDED_QC`, and no final model input is written (`657-669`).
- Existing outputs are reused only after checking readable 3D `128³`, float32, spacing, finite/nonempty normalized foreground, current configuration fingerprint, acceptable prior QC, and zero mask loss (`406-464`).
- HD-BET brain/mask intermediates are independently checked for matching grid, finite values and nonempty foreground (`467-483`).
- Dataset processing batches pending HD-BET work and maps collision-safe hashed staging names back to the source hierarchy (`580-619`, `810-890`).

## D.4 Why 128³ replaced 96³

**Documented and artifact-supported:** the 20-scan crop diagnostic found complete retention for 0/20 at 96³, 0/20 at 104³, 2/20 at 112³, and 19/20 at 128³ with intensity-centroid placement. Recentring 128³ on the mask bounding-box retained all 20. The attempted 100-scan validation was cancelled and must not be represented as completed (`docs/phase1_mri_preprocessing.md:29-42`; diagnostic JSON under `data/processed/.diagnostics/`).

Full-dataset processing then identified two scans that still could not be represented with zero mask loss:

- one lost 22,604/351,366 mask voxels (6.433%);
- one lost 94/530,942 (0.0177%).

Their participant paths are deliberately not repeated here; aggregate provenance remains in `data/processed/qc_report.json`.

## D.5 Verified preprocessing result

| Measure | Value |
|---|---:|
| Temporally eligible | 803 |
| Model-ready final NIfTIs | 801 |
| Pre-output QC exclusions | 2 |
| Technical failures | 0 |
| Accepted PASS | 774 |
| Accepted WARNING | 27 |
| Written FAIL outputs | 0 |

Yes: the 27 warnings are included in the 801 accepted/model-ready outputs. The latest run reused all 801 already-valid outputs; `successfully_processed: 0` in that report means “none recomputed during this resume/audit pass,” not that preprocessing never succeeded.

## D.6 Validator coverage and limits

`validate_preprocessing.py:23-81` checks readability, exact shape, spacing, float32, finiteness, foreground validity/statistics, expected-versus-present paths, and unexpected noneligible outputs. The current `validation_report.json` says 801 checked, 774 PASS, 27 WARNING, 0 FAIL, 2 expected missing (the explicit QC exclusions), and 0 unexpected outputs.

The separate reuse gate checks provenance metadata and mask-retention history. The standalone directory validator does **not** itself re-read sidecars or resampled masks, verify configuration fingerprints, compare image content hashes for duplicate volumes, or preserve original-world-coordinate validity. Those are coverage limits, not evidence of corrupted outputs.

---

# Part E — Training Implementation

## E.1 One MRI's journey into the network

1. The split CSV supplies a repository-relative final path and manifest-derived integer target.
2. `MRISplitDataset.__getitem__` loads the NIfTI as NumPy float32 (`data.py:114-126`).
3. It checks 3D `128³`, finite and nonempty, then adds a channel dimension, producing `[1,128,128,128]`; the target is scalar `torch.long` (`129-134`).
4. Training-only MONAI transforms run inside `__getitem__`, before DataLoader collation/GPU transfer (`36-56`, `135`). Validation/test transforms are an empty deterministic `Compose` (`37-40`). There is no second normalization step.
5. DataLoader adds batch dimension: R4 produces image `[1,1,128,128,128]`; R6 produces `[2,1,128,128,128]` (`148-167`).
6. The training loop transfers images and targets to CUDA (`production.py:326-330`), and the 3D CNN returns `[B,3]` logits.

## E.2 Training augmentation

Default/R1/R4 policy (`data.py:22-56`): probability 0.35 affine with ±3° rotations, ±2-voxel translations and ±2% scaling; probability 0.20 intensity shift up to 0.05; probability 0.15 Gaussian noise with std 0.01. R3/R5 use 0.5, 7°, 3 voxels, 4%, and noise probability/std 0.2/0.02. `padding_mode="border"` is used for affine transforms. Validation and test have no augmentation.

## E.3 Actual production iteration, in execution order

Key code (`production.py:307-359`):

```python
model.train()
optimizer.zero_grad(set_to_none=True)
for batch_index, batch in enumerate(loader, start=1):
    images = batch["image"].to(device, non_blocking=True)
    targets = batch["target"].to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        logits = model(images)
        raw_loss = criterion_loss(criterion, logits, targets)
    scaler.scale(raw_loss / accumulation_steps).backward()
    if batch_index % accumulation_steps == 0 or batch_index == len(loader):
        scaler.unscale_(optimizer)
        _assert_finite_gradients(model)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
```

Plain-English explanation:

1. `model.train()` enables training behavior such as BatchNorm updates.
2. Gradients are cleared before the epoch.
3. A DataLoader batch is copied to GPU.
4. AMP autocast performs eligible operations in float16 to reduce memory/time while retaining other operations in safer precision.
5. The network transforms each MRI into three unnormalized scores (logits).
6. Cross-entropy compares those scores with the integer class target.
7. The loss is divided by accumulation steps so two microbatch gradients approximate the average gradient of an effective batch of two.
8. `backward()` uses the chain rule to accumulate parameter gradients.
9. `GradScaler` starts at 1024, scales the loss for float16 numerical range, unscales before checking gradients, skips/adjusts on internal overflow behavior, then updates its scale (`production.py:543-544`).
10. All gradients must be finite (`204-206`). No gradient clipping is implemented.
11. AdamW applies an optimizer update at each accumulation boundary, then gradients are reset.

### Important accumulation edge case

R4 has 561 single-sample batches and accumulation 2. The final accumulation group contains only one microbatch but is still divided by 2 (`334`, `339`), so that last sample contributes half the gradient magnitude of a full two-microbatch group. The optimizer-step count is correct (281), but exact sample weighting is slightly uneven. This is a real implementation limitation not covered by the stated “effective batch size 2” simplification.

## E.4 Weighted-loss defect and correction

Historical mode used:

```python
CrossEntropyLoss(weight=class_weights, reduction="mean")
```

For a batch, PyTorch's weighted mean is approximately

`sum_i(w[y_i] * loss_i) / sum_i(w[y_i])`.

With physical batch size one this becomes `w[y] * loss / w[y] = loss`, so the intended class multiplier cancels. R1, R3, and the DenseNet pilot use this legacy mode because their configs omit an explicit corrected mode. R2 uses plain cross-entropy with weighted sampling, so it does not claim weighted loss. R4-R7 use:

```python
CrossEntropyLoss(weight=class_weights, reduction="none")
raw_loss = per_sample_loss.mean()
```

Evidence: `production.py:246-255`; R4 diagnostic `scripts/train_mri_resnet34_r4.py:57-120`; `loss_weighting_diagnostic.json`. The diagnostic directly verifies class-scaled loss/gradient ratios and confirms the batch-one legacy cancellation.

## E.5 Hyperparameters and controls

| Policy | R4 selected run |
|---|---|
| Model | MONAI 3D ResNet34, random initialization |
| Input / output | `[B,1,128,128,128]` -> `[B,3]` |
| Sampling | ordinary shuffled training sampling |
| Loss | weighted cross-entropy, `reduction=none`, sample mean |
| Train-only weights | `[0.605178, 1.126506, 2.174419]`, computed as `N/(3*n_class)` |
| Physical / effective batch | 1 / 2 |
| Gradient accumulation | 2 |
| Optimizer | AdamW, lr `1e-4`, weight decay `1e-4` |
| AMP | enabled on CUDA, float16 autocast, GradScaler initial scale 1024 |
| Gradient clipping | none |
| Epoch cap | 60 |
| Scheduler | ReduceLROnPlateau on validation loss, factor 0.5, patience 3, minimum lr `1e-6` |
| Checkpoint metric | maximum validation macro F1 |
| Early stopping | validation macro F1, patience 10 |
| Seed | 42 |
| Workers | 0 |

Weights are re-derived from train targets and must equal the configured values (`production.py:534-538`; formula `data.py:170-178`).

## E.6 Validation, scheduler, checkpoints and resume

- `@torch.no_grad()` and `model.eval()` prevent gradient construction and parameter updates during validation (`production.py:390-413`).
- Softmax probabilities are retained for AUC; argmax supplies predictions.
- ReduceLROnPlateau steps once after each epoch using validation loss; R7's cosine scheduler steps once without a validation metric (`258-293`, `600-604`).
- Both `last_checkpoint.pt` and the best-by-macro-F1 checkpoint are written, followed by JSON/CSV history (`590-650`).
- Payloads contain model, optimizer, scheduler, scaler, early-stopping state, config, class mapping, split hash, seed and RNG snapshots (`421-445`).
- Resume rejects split/seed/config/class-map mismatch and restores all saved states (`453-485`, `551-586`).
- Early stopping fires after 10 epochs without a strict macro-F1 improvement (`605-611`, `659-661`).

Reproducibility is good but not absolute: seeds and cuDNN benchmarking policy are set (`180-186`), and resume snapshots are extensive. However `torch.use_deterministic_algorithms`, MONAI's deterministic utility, and an explicit DataLoader worker generator are absent. Exact rerun equivalence is therefore not guaranteed across hardware/library versions.

---

# Part F — Models and Experiments

## F.1 Implemented model factories

`src/mri/training/models.py:9-20` creates:

| Model | Source | Dimensionality | Inputs | Classes | Trainable parameters | Pretrained? |
|---|---|---|---|---:|---:|---|
| ResNet34 | `monai.networks.nets.resnet34` | 3D | 1 channel | 3 | 63,472,067 | No pretrained argument; random init |
| DenseNet121 | `monai.networks.nets.DenseNet121` | 3D | 1 channel | 3 | 11,245,699 | No pretrained argument; random init |

Conceptually, successive 3D convolutions learn local-to-global anatomical features, downsampling expands the receptive field, global feature aggregation removes spatial dimensions, and the final classifier emits three logits.

## F.2 Genuine experiment inventory

Metrics below are **validation**, never test metrics. Evidence is each run's `training_history.json`; status is cross-checked against checkpoint metadata and run reports.

| Run | Architecture | Change from baseline | Status | Best epoch | Val accuracy | Macro F1 | Macro AUC | Accepted/rejected rationale |
|---|---|---|---|---:|---:|---:|---:|---|
| R1 `resnet34_baseline` | ResNet34 | original weighted-mean CE | completed 28 epochs; early-stop counter 10 | 18 | 0.591667 | 0.466560 | 0.659163 | rejected: weighted loss cancels at batch 1; lower validation result |
| DenseNet baseline | DenseNet121 | architecture comparison | 2-epoch sanity only | 2 | 0.558333 | 0.238859 | 0.498480 | incomplete; predicts every validation case as class 0 |
| R2 `resnet34_r2_sampler` | ResNet34 | replacement weighted sampler + plain CE | 2-epoch pilot | 1 | 0.291667 | 0.150538 | 0.566609 | rejected: one-class prediction collapse and weak pilot |
| R3 `resnet34_r3_augmentation` | ResNet34 | stronger augmentation | 2-epoch pilot | 1 | 0.466667 | 0.297173 | 0.452213 | rejected: legacy weighted-mean defect remains; no dementia predictions at best epoch |
| R4 `resnet34_r4_corrected_weighted_ce` | ResNet34 | corrected sample-mean weighted CE | **full run; early stopped at 22** | **12** | **0.666667** | **0.560398** | **0.720950** | **selected**: strongest verified macro F1/AUC among eligible completed comparisons |
| R5 `resnet34_r5_corrected_ce_aug` | ResNet34 | R4 + stronger augmentation | stopped after 1 pilot epoch | 1 | 0.150000 | 0.086957 | 0.532610 | rejected: exact one-class collapse to dementia |
| R6 `resnet34_r6_batch2` | ResNet34 | physical batch 2, accumulation 1 | failed during attempted epoch 24; 23 durable epochs | 22 | 0.566667 | 0.509810 | 0.680100 | rejected: below R4 and non-finite gradient failure |
| R7 `resnet34_r7_cosine` | ResNet34 | R4 + cosine scheduler | stopped after 1 pilot epoch | 1 | 0.150000 | 0.086957 | 0.427287 | rejected: exact one-class collapse |

R6 failure evidence: `full_run_failure_report.json` reports a finite loss but non-finite gradients after AMP unscale during attempted epoch 24; no optimizer step/checkpoint/history record was written for that epoch and no automatic retry changed policy.

## F.3 Selected R4 checkpoint and validation details

Current best supported choice: `data/processed/.training_runs/resnet34_r4_corrected_weighted_ce/best_checkpoint.pt`.

- Best epoch 12; run ended at epoch 22 through early stopping.
- Validation loss 1.003020; accuracy 66.67%; macro precision 0.627083; macro recall 0.543055; macro F1 0.560398; one-vs-rest macro ROC-AUC 0.720950.
- Confusion matrix, with rows=true and columns=predicted classes `[Non-Demented, Early Impairment, Dementia]`:

```text
[[58,  7, 2],
 [17, 17, 1],
 [ 5,  8, 5]]
```

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Non-Demented | 0.7250 | 0.8657 | 0.7891 | 67 |
| Early Impairment | 0.5313 | 0.4857 | 0.5075 | 35 |
| Dementia | 0.6250 | 0.2778 | 0.3846 | 18 |

The dementia recall is only 27.78%. These values are not clinical validation and do not establish diagnostic safety.

## F.4 Current model-development status

- **ResNet:** R4 is the validation-selected research checkpoint. Its source/config and artifacts are local, not committed. It has not been evaluated on the sealed test split.
- **DenseNet:** only a two-epoch pilot exists. Full training is not finished, and its current pilot checkpoint is not a credible competitor.
- **Fusion:** no training code or artifact exists.
- **Final evaluation:** not started; no final inference/evaluation script exists.

---

# Part G — Application and Multimodal Integration

## G.1 Feature audit

| Feature | Status in this checkout | Evidence |
|---|---|---|
| Login/authentication | Missing/unknown | no application framework or auth code |
| Clinician dashboard | Missing/unknown | no frontend/templates |
| Patient management/evaluations | Missing/unknown | no database models/routes |
| MRI upload | Missing/unknown | preprocessing accepts filesystem paths/manifest only |
| In-app MRI preprocessing | Not implemented | only CLI scripts |
| MRI inference/prediction UI | Not implemented | no inference loader/endpoint |
| Structured clinical stream | Planned only | README mention; source CSVs are not modeling inputs |
| Speech/audio stream | Planned only | README mention; no audio code/data contract |
| Multimodal fusion | Planned only | no fusion architecture/trainer/checkpoint |
| Evidence review/report export | Missing/unknown | no report service/UI |
| Historical evaluations/database persistence | Missing/unknown | no database |

## G.2 End-to-end clinician workflow

No clinician workflow can be traced because the required layers are absent. The only executable workflow ends at offline validation checkpoints. There is no evidence that a previous FYP application uses these fellowship models or preprocessing steps.

## G.3 Previous FYP versus fellowship implementation

The repository history begins with only `.gitignore` and the two-line README; no historical Django or FYP implementation exists in any visible commit. Consequently:

- the previous FYP system, users, Stream 1/2 design, fusion method and reported results are **UNKNOWN** here;
- current fellowship MRI experiments must not be merged with any prior report results;
- the current code cannot prove compatibility with a previous deployed application.

---

# Part H — Verification and Reliability

## H.1 Automated tests

The audit ran `.venv/bin/python -m pytest -q` on 2026-10-26: **99 passed, 5 subtests passed, 4 warnings, 0 failures in 14.71 s**. This was a lightweight unit/policy suite; it did not preprocess the real dataset, train a model, or access test MRI data.

Coverage includes:

- parsing, same-subject matching, time windows, tie behavior, source-folder independence (`tests/mri/test_manifest.py`);
- RAS helper, crop/pad, normalization, QC, HD-BET mocking/batching/reuse/provenance (`test_preprocessing.py`);
- final-directory validation (`test_validation.py`);
- crop-size/retention logic (`test_crop_diagnostics.py`);
- model-ready intersection and subject isolation (`test_training_splits.py`);
- Dataset shape/dtype/labels, deterministic validation/test transforms, model logits, weights (`test_training_data.py`);
- metrics, resume guards, samplers and configurations (`test_production_training.py`);
- R3-R7 experiment policy differences and corrected-loss behavior (corresponding experiment tests);
- bounded deterministic overfit selection (`test_deterministic_overfit.py`).

Historical run reports record progressively 79, 87, 93 and 99 passing tests, but those are saved claims. The 99-pass result above was independently rerun in this audit.

## H.2 Metric implementation

`production.py:362-387` uses scikit-learn:

- accuracy from argmax predictions;
- per-class precision/recall/F1/support with fixed labels 0/1/2 and `zero_division=0`;
- unweighted macro precision/recall/F1;
- confusion matrix with every class represented;
- `roc_auc_score(..., multi_class="ovr", average="macro")` using softmax probabilities, which is appropriate for three-class one-vs-rest macro AUC when all classes exist.

Weighted-average precision/recall/F1 are not calculated. If a validation truth class were absent, ROC-AUC could raise; the fixed split has all three classes, and split generation explicitly checks this (`splits.py:296-299`). Prediction-absent classes receive zero precision/recall/F1 rather than an exception.

The primary selection/early-stop metric is **validation macro F1**; scheduler monitoring is separately validation loss for R1-R6.

## H.3 Reproducibility strengths

- repository-relative configuration paths;
- deterministic file discovery and split seed 42;
- subject-level split and exact split SHA-256 (`f3637f...a593`);
- train-only class-weight verification;
- preprocessing fingerprint/provenance;
- full optimizer/scheduler/scaler/RNG checkpoint state;
- explicit no-test-loader production training design;
- local artifacts preserve histories, checkpoints and failure reports.

## H.4 Reliability risks and missing coverage

1. Training implementation/config/tests are untracked and could be lost or diverge.
2. Dependencies are unpinned; checkpoint/source compatibility across versions is not guaranteed.
3. Audit host exposes no CUDA; current GPU execution was artifact-verified, not rerun.
4. No final-test evaluator, calibration analysis, confidence intervals, external validation, scanner/site analysis or clinical validation exists.
5. Repeated validation-driven experimentation introduces selection bias.
6. No gradient clipping exists; R6 demonstrated a real non-finite gradient event.
7. R4's odd final accumulation group is under-scaled by one half.
8. Full preprocessing validation does not hash-detect duplicate image content or independently reconstruct mask retention from masks.
9. The standardized affine discards original scanner/world coordinates, limiting downstream spatial interpretation/registration.
10. Labels are CDR severity, temporally approximate, and not Alzheimer-specific.
11. No hardcoded patient records were found in source, but local ignored reports/manifests/checkpoints remain sensitive and must not be published casually.

---

# Part I — Corrections to Previous Understanding

| Previous assumption/document claim | Actual finding | Evidence | Impact |
|---|---|---|---|
| 915 raw scans | Correct | dataset report; manifest length | none |
| `OASIS3_UDSb4_cdr.csv`, `OASISID`, `days_to_visit`, `CDRTOT` | Correct | config `23-27`; `manifest.py:17`, `83-103` | label provenance confirmed |
| ±180-day matching; 803 eligible and 112 excluded | Correct | dataset report; `manifest.py:204-212` | temporal policy confirmed |
| Three classes 0 / 0.5 / ≥1 | Correct | `manifest.py:106-114` | task is severity classification |
| Historical MRI folders were merged into target classes | Incorrect for current code | folder is audit-only; 237 disagreements | current targets are newly CDR-derived |
| 96³ was production representation | Outdated | current config is 128³ and mask-bbox centered | do not teach or deploy 96³ |
| 803 preprocessing outputs | Incorrect | 803 temporally eligible; 801 model-ready; 2 QC exclusions | distinguish clinical eligibility from image suitability |
| 774 PASS + 27 WARNING + 0 failure | Incomplete wording | those are 801 accepted outputs; two additional scans were excluded before output | warnings are usable, exclusions are separate |
| 561/120/120 split | Correct | split report and CSV | all 801 scans assigned |
| Group-aware split was necessary for repeat scans | Implemented, but current model-ready set has exactly 801 unique subjects/801 scans | split report | safeguards are sound; current overlap risk is structurally absent too |
| Weighted CE in baseline handled imbalance | Incorrect at physical batch 1 | weighted-mean denominator cancels weight; R4 diagnostic | R1/R3/DenseNet loss policy did not deliver intended weighting |
| R4 corrected loss is active | Correct for R4-R7 | R4 config `22-26`; `production.py:246-255` | selected model uses intended class multipliers |
| R4 values are final performance | Incorrect | they are validation values; test accesses 0 | must not call them test accuracy or final performance |
| R6 completed | Incorrect | failed at attempted epoch 24 after 23 durable epochs | failure must be disclosed; R4 remains preferred |
| DenseNet training is complete | Incorrect | two-epoch sanity run only, validation one-class collapse | DenseNet status is incomplete |
| Multimodal fusion/application exists | Unsupported in this checkout | no implementation | describe as intended future scope only |
| Training implementation is on the branch | Incorrect | all training code/config/tests are untracked | commit/review is necessary before reproducible collaboration |

---

# Part J — Current Project Status

## J.1 Complete

- MRI discovery and CDR-based manifest generation.
- 803-scan temporal eligibility audit.
- 128³ preprocessing pipeline and full local pass with 801 model-ready volumes.
- Explicit two-scan retention exclusions and final-output validation.
- Deterministic 561/120/120 subject-isolated split.
- Reusable ResNet/DenseNet factories, Dataset/DataLoader and train/validation engine.
- R4 full ResNet training with validation-selected checkpoint.
- Extensive local automated tests (99 passing now).

## J.2 Actively in progress

- Model experimentation: R5-R7 are pilots/ablation attempts, and DenseNet has only a pilot.
- Training work is local/untracked, suggesting it has not reached a stable shared repository milestone.

## J.3 Blocked or reliability-limited

- GPU training cannot be verified in the current audit environment because CUDA is unavailable to this process.
- A scientifically final result is blocked by the absence of a frozen evaluation procedure and completed model comparison—not by lack of test rows.
- Multimodal/application continuation is blocked by missing specifications/source for the previous FYP and absent clinical/speech implementation.

## J.4 Remaining work, in responsible order

1. Review and commit the local training implementation, configs and tests without committing restricted data/artifacts.
2. Decide whether R4 is frozen as the MRI candidate or whether a predeclared, limited DenseNet/ResNet experiment plan is still required; avoid indefinite validation tuning.
3. Fix/explicitly accept the last-partial-accumulation behavior and establish a numerical-instability policy before any retraining.
4. Complete the chosen architecture's training under a frozen configuration.
5. Implement a dedicated, read-only final evaluator with checkpoint/config/split-hash verification, per-class metrics, confusion matrix and prediction export controls.
6. Only after model/config freeze, evaluate the sealed test split once and clearly label it test performance.
7. Add uncertainty/calibration, confidence intervals, error analysis and external/site-aware validation before clinical claims.
8. Recover the actual FYP report/application repository and define Stream 1/2, contracts and fusion before implementing multimodal integration.

These are recommendations only; this audit implemented none of them.

---

# Part K — Learning and Supervisor Defense Roadmap

## K.1 Dependency-ordered study guide

| Topic | What to understand and why | Actual code | Inputs -> outputs | Likely supervisor question |
|---|---|---|---|---|
| 1. NIfTI/metadata | 3D voxel array, affine, spacing, orientation; prevents confusing array coordinates with physical anatomy | `pipeline.py:94-99`, `672` | source NIfTI -> canonical/final NIfTI | “What did you preserve or lose when reorienting/cropping?” |
| 2. Label matching | longitudinal visits and temporal tolerance; this defines ground truth | `manifest.py:58-228` | filename + CDR rows -> target | “Why is the label valid for that MRI date?” |
| 3. Preprocessing | skull stripping, bias correction, resampling, crop, normalization and QC | `pipeline.py:163-388`, `622-691` | variable MRI -> float32 128³ | “Why linear for image but nearest for mask?” |
| 4. Split | subject isolation and class balance | `splits.py:107-303` | 801 records -> 561/120/120 | “How did you prevent patient leakage?” |
| 5. Dataset/DataLoader | lazy file load, channel/batch axes, dtype and target representation | `data.py:71-167` | NIfTI -> `[B,1,128,128,128]` + long target | “Where is the channel dimension added?” |
| 6. Augmentation | realistic variation only in training | `data.py:22-56` | tensor -> randomized same-shape tensor | “Why no augmentation in validation?” |
| 7. 3D CNN/ResNet | 3D filters use volumetric context; residual paths help deep optimization | `models.py:9-16` | volume -> learned feature hierarchy | “Why 3D rather than slice-wise 2D?” |
| 8. Forward/logits | logits are scores, not probabilities | `production.py:326-331` | MRI batch -> `[B,3]` | “Why not apply softmax before cross-entropy?” |
| 9. Softmax/cross-entropy | CE internally handles logits; softmax is used for AUC/reporting | `362-418` | logits + class -> loss/probabilities | “What does a lower CE mean?” |
| 10. Imbalance | majority class can dominate; train-only weights avoid leakage | `data.py:170-178`, `production.py:209-255` | class counts -> weights | “Why those exact weights?” |
| 11. Backpropagation | chain rule computes gradients; no parameter changes until optimizer step | `production.py:334-346` | scalar loss -> gradients | “What exactly does `backward()` do?” |
| 12. AdamW | adaptive updates plus decoupled weight decay | `production.py:541` | gradients -> updated parameters | “Why AdamW and what is weight decay?” |
| 13. Accumulation | fits effective batch 2 in memory; disclose odd-final-group limitation | `307-359` | two microbatch gradients -> one step | “Why divide by accumulation steps?” |
| 14. AMP | float16 saves GPU memory; scaling protects small gradients | `329-345`, `543-544` | mixed precision forward/backward | “How did you detect overflow?” |
| 15. Epoch/validation | one full training pass followed by frozen validation | `594-604`, `390-418` | epoch -> train/val record | “Does validation update weights?” (No.) |
| 16. Metrics | macro metrics weight each class equally; AUC uses probabilities | `362-387` | targets/probabilities -> metrics | “Why macro F1 for imbalance?” |
| 17. Scheduler | plateau reduces LR from val loss; cosine is R7-only pilot | `258-293` | epoch/val loss -> next LR | “Why is scheduler metric different from checkpoint metric?” |
| 18. Checkpoints | best is selected by macro F1; last is resumability | `421-512`, `590-650` | training state -> `.pt` | “Why not select by accuracy?” |
| 19. Early stopping | limits overfitting after 10 non-improving macro-F1 epochs | `605-661` | validation history -> stop | “Why did R4 end at 22?” |
| 20. Overfitting | train/validation gaps and repeated validation tuning | histories; R4 report | performance trends -> risk judgment | “How do you know it generalizes?” (You do not yet.) |
| 21. Experiments | one controlled change per R run, but distinguish pilots from full runs | R1-R7 configs/scripts | policy -> comparable artifact | “Which run is trustworthy and why?” |
| 22. Final evaluation | not implemented; sealed test must be one-time after freeze | absent | frozen checkpoint + test -> final metrics | “What is test accuracy?” (Unknown/not evaluated.) |
| 23. Inference/fusion | not implemented; needs contracts, preprocessing parity and modality policy | absent | future inputs -> clinical output | “Does the app use this model?” (No evidence.) |

## K.2 Core defense points to memorize

1. The label is CDR severity, not a pathology-confirmed Alzheimer's label.
2. Folder names do not create targets; nearest same-subject CDR within 180 days does.
3. Two distinct filters exist: temporal eligibility (803) and preprocessing suitability (801).
4. Every accepted input is float32, one channel, `128³`, 1.5 mm isotropic; warnings are retained, clipping failures are excluded.
5. Splits are subject-isolated and currently also one scan per subject.
6. R4 fixed a mathematically real batch-one weighted-loss cancellation.
7. R4's 66.67% accuracy and 0.5604 macro F1 are validation metrics only.
8. Dementia recall at the selected epoch is low (27.78%).
9. DenseNet and fusion are unfinished; the web application is not in this repository.
10. Passing unit tests supports implementation consistency, not clinical validity.

---

# Part L — AI Context Transfer Summary

Use this section as the standalone context for another assistant.

**Authoritative state.** Audit `<repository-root>` on branch `feature/mri-preprocessing`, HEAD `9de2f602f64acd63c95f18c5d6ab99e51e959dff`. The committed branch contains MRI dataset/preprocessing work only. `requirements.txt` is modified locally to add scikit-learn. All split/training code, configs, experiment scripts and training tests are untracked. Raw data, manifests, processed volumes and checkpoints are ignored local artifacts. Do not commit or expose restricted participant-level OASIS material.

**Objective.** README intent is multimodal Alzheimer's assessment from 3D MRI, structured clinical data and speech/voice. Actual implementation is MRI-only three-class CDR severity classification. There is no current Django/frontend/backend/database, clinical model, speech pipeline, multimodal fusion, inference service, final evaluator, or report export. Stream 1/2 and the submitted FYP architecture/report are unavailable and UNKNOWN.

**Dataset truth.** Raw local subset: 915 OASIS-3-derived NIfTIs. `src/mri/dataset/manifest.py` parses `OAS<id>_MR_d<day>`, restricts matching to identical `OASISID`, chooses nearest `OASIS3_UDSb4_cdr.csv` `days_to_visit`, accepts ≤180 days, and labels from `CDRTOT`: 0 -> Non-Demented, 0.5 -> Early Impairment, ≥1 -> Dementia. Folder names are audit metadata only. Results: 803 eligible, 112 outside window; eligible counts 443/237/123. Exact source download/sequence selection is unknown.

**Preprocessing truth.** `src/mri/preprocessing/pipeline.py`, config `configs/mri_preprocessing.yaml`: nibabel canonical RAS; HD-BET with mask, configured CUDA and TTA disabled; mask-guided N4 (shrink 4, iterations 50×4); linear image and nearest-mask resampling to 1.5 mm; mask bounding-box-centred `128³` crop/pad; exact retention QC; 0.5–99.5 percentile `[0,1]`; nonzero z-score; float32 NIfTI with standardized affine and provenance. Final: 801 model-ready; 2 mask-clipping exclusions; accepted 774 PASS + 27 WARNING; 0 technical failure; validator 801 checked/0 fail.

**Split/data truth.** `src/mri/training/splits.py` creates seed-42 subject-isolated 70/15/15 split. Current data have 801 scans from 801 unique subjects. Counts: train 561 = 309/166/86; validation 120 = 67/35/18; test 120 = 67/35/18. Split SHA-256 `f3637f57435a231fc55881a8623cdf7c2b96e203ec8aedae60c4e0383cc9a593`. `MRISplitDataset` loads final NIfTI to float32 `[1,128,128,128]`, target long; train augments, val/test identity; no second normalization.

**Models.** `src/mri/training/models.py` uses randomly initialized MONAI 3D ResNet34 (63,472,067 parameters) and DenseNet121 (11,245,699), one input channel, three logits.

**Training truth.** Core loop is `src/mri/training/production.py`. AdamW lr/weight decay `1e-4`; AMP float16 + GradScaler init 1024; non-finite loss/gradient checks; no clipping; scheduler and checkpointing; early stop/checkpoint selection on validation macro F1. R4 policy: physical batch 1, accumulation 2, weighted CE `[0.605178,1.126506,2.174419]` with `reduction=none` then sample mean. Legacy R1/R3/DenseNet used weighted `reduction=mean`; at batch 1 the denominator cancels the class multiplier. R2 instead used weighted replacement sampling and plain CE. R4-R7 use corrected loss. Known subtlety: R4's 561st/final single microbatch is still divided by 2.

**Experiments.** R1 completed 28 epochs but used defective weighting; best val macro F1 0.466560. DenseNet is only two epochs and predicts all validation scans as class 0. R2/R3 are two-epoch pilots. R4 completed by early stopping at epoch 22; selected checkpoint epoch 12: val accuracy 0.666667, macro F1 0.560398, OVR macro AUC 0.720950, confusion matrix `[[58,7,2],[17,17,1],[5,8,5]]`. R5 stopped after one-class collapse at epoch 1. R6 has 23 durable epochs, best epoch 22 macro F1 0.509810, then failed in attempted epoch 24 with non-finite gradients; its report explicitly prefers R4. R7 stopped at epoch 1 one-class collapse. Current best checkpoint: `data/processed/.training_runs/resnet34_r4_corrected_weighted_ce/best_checkpoint.pt`.

**Evaluation truth.** All reported numbers are validation metrics. Training code constructs no test Dataset/loader; run audits report zero test MRI accesses. There is no final test evaluator or test-metric artifact. Do not state a test accuracy or completed clinical validation.

**Verification.** Current lightweight suite: 99 passed + 5 subtests, 4 warnings, 0 failures on 2026-10-26. Installed versions are not pinned. CUDA was unavailable to the audit process, so GPU training was not rerun. Tests verify code policies but not clinical validity or full raw-to-model reproducibility.

**What remains.** Commit/review local training work; resolve or document accumulation and numerical-stability policy; finish a predeclared model comparison (DenseNet is incomplete); freeze a checkpoint/config; build a guarded final evaluator; evaluate the sealed test once; add calibration/confidence intervals/external validation; recover the actual FYP report/application before defining Stream 1/2 or fusion.

**Teach next.** Start with NIfTI affine/orientation and why final world coordinates are reset; then walk through `manifest.py` label provenance; then `pipeline.py`; then split/Dataset tensor shapes; then logits/cross-entropy and the weighted-mean cancellation; then backpropagation/accumulation/AMP; finally interpret R4's per-class validation metrics and explain why test and clinical claims remain unavailable.
