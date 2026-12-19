# Clinical timing and encoding development experiments

These experiments retain the existing randomly initialized ResNet34 MRI
predictions, all 17 clinical fields, and MMSE. They use only the 561 participants
in the original training partition. They do not replace the Django Fusion Model
or score the original validation/test partitions.

## Prediction-time policy

`src/mri/fusion/assessment_matching.py` implements the new retrospective
assessment policy:

- Decision time is the later of MRI acquisition and the selected reference
  MMSE/CDR assessment.
- Use the latest eligible whole cognitive/diagnosis visit within the preceding
  180 days, including decision day. Measurements after decision time are excluded.
- Preserve the exact reference MMSE, labels, reference age and static source
  codes. Missing measurements stay missing. No per-feature visit backfilling is
  performed.
- Record the source day, decision day and lag for each timed clinical value.

This classifies the participant at multimodal assessment time. Some eligible
measurements occur after MRI but before decision time; this is not a claim of
prediction at MRI acquisition or before the reference assessment. Demographic,
APOE and family-history fields remain undated source descriptors.

The development cohort's coverage of at least one non-MMSE cognitive measurement
increased from 114/561 to 448/561. Reference MMSE remained available for 560/561.
No selected timed measurement occurred after decision time.

## Controlled comparisons

Four arms cross the existing/new timing policies with the existing 52-column
encoding or `NativeNaNFusionTransform` (20 raw numeric inputs). The raw transform
preserves native NaNs and numeric source codes; it does not impute, standardize,
one-hot encode or add missingness indicators. The legacy APOE=0-to-NaN recoding
is deliberately excluded to isolate the representation comparison.

Within each evaluation scheme, arms share participants, reference visits,
labels, MRI predictions, folds, eight XGBoost candidates and selection rules.
Preprocessing is fitted inside each fusion training fold. Four-fold inner
selection uses mean macro-F1, then mean macro-AUC. A separate fixed-parameter
control holds the deployed XGBoost hyperparameters constant across arms.

| Timing and representation | Matched original OOF accuracy | Additional outer-held CNN accuracy |
|---|---:|---:|
| Current timing, current encoding | 69.52% | 69.52% |
| Assessment timing, current encoding | 70.05% | 73.08% |
| Current timing, raw/native NaNs | 68.27% | 70.94% |
| Assessment timing, raw/native NaNs | 70.94% | 70.94% |

Assessment timing with current encoding improved accuracy, macro-F1, Early
Impairment recall and Dementia recall in both checks. Raw/native-NaN inputs did
not consistently outperform the current representation. These development
results support further evaluation of the timing policy, not automatic model
promotion.

## Evaluation limits

The matched original OOF comparison reproduces the existing baseline's saved
probabilities within 1e-7, but retains its cross-fold CNN dependencies. The
additional check reuses cached predictions from CNNs whose gradient fitting and
checkpoint validation excluded each outer-held participant. It uses different
fold-specific CNNs and an ensemble, so its 73.08% does not establish that accuracy
for the deployed full R4 backbone. Inner fusion selection still reuses
cross-fitted probabilities, and development partitions were previously inspected.

Neither scheme is an untouched test evaluation. All four full-development
candidate models were saved, with transform round-trip checks and evidence that
MRI and MMSE features are active. The existing Django candidate remains unchanged;
its previously reported 68.33% result does not transfer to the new candidates.

## Reproduction and outputs

The runner is outside the repository:

`<external-workspace>/run_fusion_clinical_timing_encoding.py`

Run it with the repository's `.venv-django/bin/python` (XGBoost environment).
It refuses to overwrite an existing output directory. The completed run lives
beside the runner in `fusion_clinical_timing_encoding_v1/` and includes:

- `protocol_before_fitting.json`: declared policy, grid, controls and input hashes.
- `REPORT.md`, `comparison_metrics.csv`, `comparison_report.json`: results.
- Clinical coverage, rebuilt development rows and measurement provenance.
- Per-fold selections and saved predictions for both evaluation schemes.
- `candidate_artifacts/`: experimental UBJ models, JSON transforms and feature order.
- `artifact_hashes.json`: checksums of completed experiment outputs.

Focused validation:

```bash
PYTHONPATH=src:. .venv/bin/python -B -m pytest \
  tests/mri/test_assessment_matching.py tests/mri/test_nested_blend_v2.py -q
```

The 25 checks passed, covering temporal boundaries, source/reference identity,
training-only restrictions, missingness, serialization and existing temporal
fusion behavior. Independent output verification is recorded separately in the
experiment directory.
