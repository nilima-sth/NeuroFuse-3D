# External evaluation of the frozen binary model (ADNI)

Aggregate statistics and limitations only. No participant-level manifest, prediction, identifier or
scan is stored in this repository.

**Status:** one-time evaluation complete. 194 quality-approved participants: 97 Non-impaired (CDR = 0)
and 97 Impaired (CDR >= 0.5). The target is retrospective CDR-defined impairment. These results are
not a clinical diagnosis and not a prospective validation.

## Procedure

- 200 MRI acquisitions were downloaded; 199 passed source verification and one was held back.
- The original frozen preprocessing was applied. Five scans were excluded by the predeclared
  zero-brain-mask-loss rule. 194 were model-ready (185 QC PASS, 9 QC WARNING), with no technical failures.
- The cohort stayed 97/97 balanced and was fixed before any prediction.
- No retraining, threshold selection or preprocessing change used these results.
- A one-time access ledger recorded a single evaluation, and the frozen artifact hashes passed verification.
  The test cohort must not be reused for tuning.

## Results (positive class: Impaired)

Intervals are 95% stratified subject-bootstrap intervals, conditional on the frozen models.

- MRI only: accuracy 64.95% (59.28-70.62%), ROC AUC 0.758 (0.694-0.820), sensitivity 38.14%, specificity 91.75%.
- Clinical only (partial inputs): accuracy 78.87% (73.20-84.54%), ROC AUC 0.858 (0.802-0.908), sensitivity 76.29%, specificity 81.44%.
- MRI + clinical fusion (partial inputs): accuracy 79.90% (74.23-85.05%), ROC AUC 0.856 (0.800-0.904), sensitivity 73.20%, specificity 86.60%.

Frozen decision thresholds: MRI only 0.530208, clinical only 0.336547, fusion 0.400942.

## How to read these numbers

- The fusion model scored about the same as clinical data alone. In this cohort the clinical
  inputs, especially MMSE, carry most of the signal, and MRI adds little. Do not describe the
  fusion result as MRI-only accuracy.
- MMSE is closely related to the CDR-based outcome, which makes clinical and fusion scores easier
  than MRI-only prediction.

## Limitations

- Seven of the 17 clinical features (srt_free, srt_total, vegetable_fluency, digit_symbol,
  associative_memory, mental_control, depression) were absent from the ADNI data. The frozen
  preprocessor handled them; no new imputer was fitted. Clinical-only and fusion are therefore
  partial-feature transfer results.
- ADNI and OASIS use different identifier systems, so person-level independence between training
  and test data could not be proven.
- The cohort was selected to be class-balanced, so accuracy is not a prevalence-weighted deployment estimate.
- One external cohort of 194 participants. The intervals describe sampling uncertainty only, not
  uncertainty from retraining or site transfer.
- Nine processed scans carried QC warnings and one received scan remained held for a source mismatch.
