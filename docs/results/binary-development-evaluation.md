# Binary model development: OASIS-3

The primary model combines MRI with clinical measurements, including MMSE.

## Dataset preparation

| Preparation step | Count | Meaning |
| --- | ---: | --- |
| MRI scans initially identified | 915 | Candidate scans discovered during dataset preparation |
| Matched to eligible clinical assessments | 803 | Same-subject CDR alignment within a 180-day window |
| Excluded by preprocessing QC | 2 | The fixed crop could not retain the complete brain mask |
| Model-ready development cohort | **801** | One selected MRI per unique development participant |

Preprocessing applies orientation, HD-BET brain extraction, mask-guided N4 correction,
1.5 mm resampling, a mask-centred 128 × 128 × 128 crop/pad, intensity scaling, normalization,
and quality checks.

| Binary label | Definition | Participants |
| --- | --- | ---: |
| Non-impaired | CDR = 0 | 443 |
| Impaired | CDR ≥ 0.5 | 358 |
| Total | Both classes | **801** |

The target is CDR-defined impairment, including very mild impairment. It does not identify the
cause of impairment or establish an Alzheimer's diagnosis. Original source-folder names do not
set the binary target.

## Clinical inputs and timing

There are 17 raw clinical inputs: age, sex, education, APOE genotype, parental dementia history
(two fields), MMSE, animal fluency, Trail Making A/B, selective reminding free/total recall,
vegetable fluency, digit symbol, associative memory, mental control, and depression.

## How participants were separated

![Five-fold participant splitting: one group is evaluated in each round and the other four supply training and validation participants.](../diagrams/participant-splits.svg)


Detailed:
1. Five stratified outer folds are repeated three times. Each participant receives one held-out
   prediction per repeat; repeats do not create additional independent people.
2. Within each outer fitting partition, 20% is reserved for threshold validation.
3. The remaining meta-training participants are split into three inner CNN folds. Each inner
   fitting portion also reserves 20% for selecting its CNN checkpoint.
4. Each meta-training participant's MRI probability comes from a CNN that did not fit that
   participant. Those out-of-fold probabilities train the fusion model.
5. Three CNN probabilities are averaged for threshold-validation and outer-held participants.
   F1 selects a decision threshold on the separate validation participants; the highest threshold
   wins ties. Thresholds are saved before outer-held scoring.
6. Saved held-out results are summarized across the three repeats.

## Models and training settings

| Component | Recorded configuration |
| --- | --- |
| MRI backbone | MONAI 3D ResNet34, trained from scratch; one channel and two outputs |
| MRI tensor | Float32 128³ volume before runtime computation |
| CNN loss | Unweighted cross-entropy |
| Optimizer settings | Learning rate 0.0001; weight decay 0.0001 |
| Batch settings | Physical batch size 1; gradient accumulation over 2 steps |
| Training limit | At most 60 epochs; early-stopping patience 10 |
| Checkpoint rule | Higher validation ROC AUC, then lower validation loss |
| Clinical-only control | XGBoost on the saved clinical preprocessing output |
| Fusion | XGBoost on MRI probability plus clinical preprocessing output |
| XGBoost settings | 200 estimators; depth 3; learning rate 0.03; minimum child weight 5;

The protocol schedules **45 development CNN jobs** (5 outer folds × 3 repeats × 3 inner folds),
then **3 final-stage CNN jobs**, for 48 jobs in total.

## Saved development results

Positive class: **Impaired**. Values below are means of the three repeat-level metrics.
F1 and ROC AUC are shown on a 0–1 scale; the other metrics are percentages.

| Model | Accuracy | Precision | Recall / sensitivity | Specificity | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MRI only | 65.58% | 58.23% | 81.66% | 52.60% | 0.679 | 0.723 |
| Clinical only | 81.07% | 79.14% | 78.31% | 83.30% | 0.787 | 0.899 |
| MRI + clinical fusion | 80.36% | 78.72% | 77.75% | 82.47% | 0.779 | 0.901 |

### Uncertainty

| Model | Accuracy, 95% interval | ROC AUC, 95% interval |
| --- | ---: | ---: |
| MRI only | 63.13–68.33% | 0.693–0.753 |
| Clinical only | 78.61–83.44% | 0.877–0.918 |
| MRI + clinical fusion | 77.98–82.69% | 0.879–0.920 |

## Final bundle and interpretation

Clinical-only accuracy is slightly higher than fusion accuracy in development, while their ROC
AUCs are similar. These results do not establish that MRI adds useful predictive benefit over
clinical measurements. Comparisons with [ADNI](binary-external-evaluation.md) involve a different
cohort and incomplete clinical inputs, so a small accuracy difference does not prove the absence
of overfitting or underfitting. Training histories would be needed for a direct learning-curve analysis.
