# Fusion Model in Django

The MRI assessment page uses **Fusion Model** for new cases when
`MRI_FUSION_ENABLED=1`. This is the selected frozen 128³ ResNet34 R4 (epoch 12,
trained from scratch) followed by XGBoost combining its three probabilities
with 17 clinical variables, **including MMSE**. It is prediction-level late
fusion. No weights are fitted or adjusted by the application.

The selected version is `fusion-v1-r4-xgb-mmse`; the pipeline is
`resnet34-128-xgboost-mmse-v1`. Expected classifier, transform and feature-order
hashes are pinned in `ml/mri/fusion_contract.py`. The adapter rejects missing or
incompatible artifacts and never falls back to the legacy classifier. Existing
historical cases keep their original model identity and results.

## Local configuration and starting

Set these in the ignored `django_app/.env`:

```dotenv
MRI_FUSION_ENABLED=1
MRI_FUSION_ARTIFACT_DIR=/absolute/path/to/xgboost_mmse_comparison_v1
MRI_FUSION_PREPROCESS_PYTHON=/absolute/path/to/NeuroFuse-3D/.venv/bin/python
MRI_FUSION_WORK_DIR=/absolute/path/to/private/fusion_model_runtime
```

The artifact directory must contain the original selected files:

- `mri_clinical_mmse_model.ubj`
- `mri_clinical_mmse_transform.json`
- `mri_clinical_mmse_feature_names.json`

`MRI_RESEARCH_128_CHECKPOINT` and its SHA-256 setting identify the original R4
backbone. The existing default checkpoint path is retained. Model artifacts,
generated checks and research reports stay outside the codebase; the local
configuration points to them. The app environment requires the existing ML
dependencies, including XGBoost 3.1.2. Raw-scan preparation additionally requires
the configured research Python environment, HD-BET and its installed weights.

Restart any existing `./run.sh` process, then run `./run.sh` from the project
root. Both server and inference worker must reload; restarting only a browser
does not reload the queued-job worker. No new database migration is required.

## MRI page workflow

1. Open Screening → MRI analysis. The page displays **Fusion Model**.
2. Select a patient and upload a 3D T1 NIfTI, or choose a local prepared demo.
3. Review Clinical inputs. Matching stored values remain editable. MMSE uses
   its 0–30 scale. Missing inputs use the exact saved training preprocessing;
   real zeroes are preserved. Missing MMSE is explicitly recorded as missing,
   rather than silently removing the MMSE feature from the model.
4. Start analysis and open the case. The worker records Fusion Model's class
   probabilities, clinical-input coverage, model hashes and preprocessing QC.
5. Complete the clinician report, sign it and explicitly release it if
   appropriate. New model results remain hidden from patients until that flow
   is completed.

## Input parity

An exact copy of a local research-prepared scan is recognized by its original
session filename **and content SHA-256**, with compatible preprocessing
metadata, 1.5-mm spacing, normalization and zero-loss brain-mask QC. Shape alone
does not establish preprocessing. The existing original-subject manifest is
used only for lookup, never as a source of model predictors or labels.

Raw uploads are processed in a separate research-environment subprocess through
the existing RAS → HD-BET → N4 → 1.5-mm resampling → brain-mask bounding-box
128³ crop → percentile scaling/nonzero normalization → QC pipeline. Technical
failures and failed QC prevent classification. Prepared files and metadata are
kept under `MRI_FUSION_WORK_DIR` for private operational provenance and retry.

Legacy 96³ demos can use an existing verified 128³ scan of the same session.
They are never padded or resized into the new model. An unidentified normalized
96³/128³ crop is rejected: supply its original raw scan or the verified
NeuroFuse-prepared file instead.

## Performance and verification

The saved development estimate is **69.52% (390/561)**. The user-requested
original120 internal test is **68.33% (82/120)**, macro-F1 0.6277; class correct
counts are 56/67 Non-Demented, 14/35 Early Impairment and 12/18 Dementia.
That test cohort had already been inspected; this is a post hoc internal result,
not an untouched external or clinically validated accuracy claim.

The production clinical-name adapter reproduced all 120 saved fusion probability
vectors within 1e-7. A real-model Django upload/worker/result-page check used an
isolated in-memory database, consumed MMSE, matched the cached result, recorded
QC and retained pending clinician review. This is implementation parity
verification; it does not create a new independent evaluation.

Run the focused application regressions with:

```bash
NEUROFUSE_ENV=test .venv-django/bin/python -B django_app/manage.py test \
  core.test_fusion_model core.test_mri_upload_autofill \
  core.test_mri_label_contract core.test_result_release \
  core.test_phase1.InferenceJobTests --noinput
```
