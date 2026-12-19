# MRI + clinical blend v2

This is a separate research run. Historical models, manifests and test results
remain unchanged. An improvement is a hypothesis to validate, not a guaranteed
accuracy increase.

## Clinical matching

Only the original 561 training subjects enter development. For each timed
clinical feature, select the latest observed value recorded within 180 days
before **both** MRI and selected reference CDR assessment. A blank recent form
does not hide an earlier valid measurement. Each value retains its source day,
cutoff and lag. Conflicting duplicate subject/day values fail closed. Depression
accepts only 0/1; unknown codes remain missing. MMSE and CDR/diagnosis labels
are excluded from model inputs.

Imputation, scaling, category vocabularies and missingness indicators are fitted
inside each clinical training fold. The model also receives measurement lag
and cognitive coverage. If every cognitive measurement is absent, the final
blend uses MRI alone. This fallback is fixed before validation.

The first prepared run has 117/561 people with any eligible cognitive values,
compared with 114 under historical matching. Most people still lack these
measurements; matching does not manufacture clinical data. Depression is
observed in 474 rather than 538 people because the new cutoff also excludes
post-MRI measurements. Baseline demographic/APOE/history descriptors remain
undated source data. Their prospective availability is not established, and
this experiment must not be described as a validated prospective workflow.

## Independent nested validation

- Five stratified outer subject folds evaluate the selection procedure.
- Each outer-training partition generates three **fresh** inner CNNs, each
  initialized from scratch. A separate 20% partition selects each CNN checkpoint
  by macro-F1. Neither inner-held nor outer-held subjects can enter that fitting
  or checkpoint-selection partition.
- Clinical predictions are cross-fitted on the same inner partitions, with
  their preprocessing fitted only on the corresponding clinical training rows.
- Inner predictions select a clinical weight from 0, 0.25, 0.5, 0.75 and 1 by
  macro-F1; ties prefer less clinical influence. Clinical boosting parameters
  are fixed. No old CNN OOF predictions are read.
- The three inner CNNs are averaged for outer-held MRI predictions. The clinical
  classifier is fitted on the outer-training partition and combined at the
  inner-selected weight. Each original training person is outer-held once.
- If the pooled gate passes, three final CNNs repeat the same construction on
  all 561 development participants. Their ensemble, the final clinical model
  and the development-selected weight form the frozen candidate.

There are 15 outer-stage CNN jobs and three conditional final-stage jobs. Each
uses the R4 training policy (up to 60 epochs with validation early stopping).
Three inner folds are declared explicitly to bound compute; this is a new
protocol, not a claim that the old five-fold OOF results were fully nested.
Fresh initialization and smaller training partitions can still yield weak
CNNs. Runtime is several hours on the laptop GPU.

## Promotion and external evaluation

The pooled nested candidate must improve accuracy **and** macro-F1 over its
matched nested MRI ensemble, without reducing Dementia recall. This is a
development promotion gate, not a significance test or external validation.
If it fails, `rejected_model.json` is written and no new fusion model is frozen.
A final selection of zero clinical weight is also rejected for fusion promotion.

The freeze record is written last, only after the required reports, three
inference checkpoints and clinical artifact exist and receive SHA-256 hashes.
`load_frozen_bundle` verifies the locked bytes and rejects known original or
previously evaluated participant identities. The original 120 validation and
120 test subjects are excluded throughout training and tuning. The previously
evaluated additional 418 OASIS subjects are excluded from future untouched-cohort
claims through an explicit exclusion manifest.

An external evaluation needs a separate provenance/duplicate review, compatible
clinical measurement definitions and timing, MRI preprocessing/QC, reference
labels and a frozen evaluation protocol. Different ADNI/OASIS identifiers alone
do not prove cross-study identity independence; no re-identification is attempted.
No external evaluation is launched automatically by this training command.

## Run and resume

Generated manifests, provenance, checkpoints, logs and reports must be outside
the repository. The CLI rejects an output directory inside the codebase.

From `<repository-root>`:

```bash
.venv/bin/python -B scripts/run_mri_nested_blend.py prepare \
  --workspace <external-workspace>/fusion_blend_v2 \
  --exclude-cohort <external-workspace>/additional418_evaluation/evaluation_manifest.csv

.venv/bin/python -B scripts/run_mri_nested_blend.py run \
  --workspace <external-workspace>/fusion_blend_v2 \
  --background

.venv/bin/python -B scripts/run_mri_nested_blend.py status \
  --workspace <external-workspace>/fusion_blend_v2
```

CUDA and access to the NVIDIA device are required. Background mode writes
`process.json` and `training.log`. It survives the launching terminal closing,
but does not automatically restart after shutdown. Resume with the same `run`
command: completed jobs are verified and skipped, while an interrupted job
restores its optimizer, scheduler and saved RNG state. Exact bitwise replay of
MONAI augmentation after interruption is not asserted.

Input/config/source hashes prevent silently changing an experiment during a
resume. Use a new external workspace for a changed protocol. Active jobs retain
resumable checkpoints; completed outer jobs retain probabilities, histories and
checkpoint hashes, while removing only their own large temporary checkpoints.
Final jobs also retain compact inference weights. At least 4 GiB free is
required before another CNN job starts. No original checkpoint is removed.

## Implementation and verification

- `src/mri/fusion/temporal_matching.py`: dated matching and missing-aware transform.
- `src/mri/fusion/nested_blend.py`: subject partitions, blend selection and freeze guards.
- `scripts/run_mri_nested_blend.py`: preparation, resumable GPU jobs and orchestration.
- `configs/mri_clinical_nested_blend_v2.yaml`: predeclared experiment.
- `tests/mri/test_nested_blend_v2.py`: temporal leakage, source dates, train-only
  statistics, nested subject isolation, identity alignment, MRI fallback, promotion,
  artifact tampering and end-to-end orchestration with stub CNN jobs.

The stub test exercises real clinical cross-fitting and freeze logic but is not
evidence of real MRI model quality. Real GPU training and nested results are
separate generated artifacts.

Methodological references: [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
and [cross-fitted stacking](https://scikit-learn.org/stable/modules/ensemble.html#stacking).
