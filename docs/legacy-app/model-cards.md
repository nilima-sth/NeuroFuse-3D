# Model Cards

Status: provisional documentation from repository artifacts and reports. These models have not demonstrated clinical safety or regulatory suitability.

## Voice XGBoost Ensemble

- Intended use: research decision support from acoustic/linguistic features for clinician review.
- Artifacts: plain JSON metadata/scaler statistics plus one native XGBoost JSON model per provider, with SHA-256 and runtime versions recorded in `configs/model_manifest.json`.
- Inputs: voice sample, MMSE, optional demographics/transcript; quality gates apply.
- Output: bounded probability, likely/unlikely/inconclusive label, reliability, feature coverage, and warnings.
- Limitations: trained from ADReSS-derived data and provider feature files not redistributed here; language, device, demographic, site, calibration, and external validity are not established. The label must not be treated as diagnosis.
- External boundary: configured transcription can send audio to a third party. No vendor approval or data-processing agreement is demonstrated.

## MRI CNN And Fusion Models

- Intended use: research triage support from T1-weighted NIfTI MRI plus optional OASIS-style clinical variables.
- Backbones: ResNet34 and DenseNet121 checkpoints with per-backbone joblib fusion models.
- Active web path: ResNet34, selected explicitly in `core/ml/mri_predictor.py`.
- Output classes: Non-Demented, Early Impairment, Moderate/Severe.
- Integrity: SHA-256 manifest verification; PyTorch checkpoints load with `weights_only=True`; joblib remains executable serialization and is accepted only after exact checksum verification.
- Compatibility: fusion artifacts identify XGBoost `3.1.2`; clean environments must use the manifest/`pyproject.toml` runtime pins.
- Limitations: the repository reports are internal evaluation artifacts, not independent clinical evidence. Scanner/site robustness, segmentation/preprocessing failure rates, calibration, subgroup behavior, longitudinal validity, and external prospective performance are not established. Early Impairment is documented as the weakest class in the current report/UI.

## Lifecycle Rules

1. Never replace a binary without a new immutable version, hash, model card, validation report, and migration/rollback plan.
2. CI and startup operations must run `python manage.py verify_model_artifacts`. Every artifact
   must verify before the app is considered healthy; a failure is a stop, not a warning.
3. Regenerate a manifest record whenever its artifact is rewritten, in the same commit
   as the artifact. `ml/voice/train_ensemble.py` only *prints* a reminder to do this,
   so the step is manual and easy to miss -- see "Manifest drift" below.
4.. Keep training data lineage and licenses outside source control but referenced by versioned metadata.
5.. A model promotion must define intended use, acceptance thresholds, abstention behavior, subgroup tests, approvers, and rollback criteria.
6.. Current artifacts are research-only. Real clinical trust requires independent multicenter validation and prospective shadow evaluation.

## Manifest Drift

`configs/model_manifest.json` records the exact `size` and `sha256` of every artifact and
the `xgboost` version expected to load it. `ml/artifacts.verified_artifact_file()` checks
both before any load, so a mismatch stops inference rather than silently producing output
from an unexpected binary. This is deliberate: an artifact that is not the one that was
validated must not reach a clinician-facing screen.

Two failure modes have occurred and are worth recognising:

**Stale record.** `metadata.json` was edited without its manifest record being regenerated,
so the committed manifest never matched the committed artifact (recorded 8024 bytes /
`0c56157e...`, actual 7744 / `131b5976...`). Voice inference failed on the hash check even in
a correctly pinned environment. Before regenerating a record, establish that the on-disk file
is the trusted one -- a hash mismatch means the file and the record disagree, and it is not
self-evident which of the two is wrong. Here the JSON artifacts were confirmed to be a faithful
conversion of the previous pickled ensemble (identical decision threshold, provider set, and
per-provider medians across all 14 features), so the artifact was trusted and the record rewritten.

**Runtime drift.** A virtualenv left with `xgboost==3.2.0` against the pinned `3.1.2` failed
every artifact load. The gate was correct to refuse: loading these artifacts under 3.2.0 emits
an XGBoost warning that a model serialized by an older version is being unpickled and should be
re-exported with `Booster.save_model`. Reconcile the environment with `pip install -e ".[ml]"`;
do not relax the manifest. If a pin ever has to move, re-export the artifacts under the new
version and regenerate their records rather than widening the check.

Note the asymmetry: the manifest pins `xgboost` but not `scikit-learn`, and the MRI fusion
models are joblib pickles that embed scikit-learn objects. A scikit-learn mismatch therefore
passes the gate silently. Keep `scikit-learn` pinned in `pyproject.toml`, and treat extending
the manifest's `runtime` map to cover it as open work.
