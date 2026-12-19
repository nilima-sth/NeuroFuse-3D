# MRI model experiment history

**Historical summary.** This document consolidates the earlier three-class MRI and fusion work.
The current project model is **binary MRI + clinical fusion**. Its methods and results are in the
[current development report](../results/binary-development-evaluation.md) and
[external ADNI report](../results/binary-external-evaluation.md).

All numbers below retain their original evaluation context. They were transcribed from earlier
documents, not recomputed during consolidation. A protocol description is not evidence that a
planned experiment completed. Results from different datasets, splits, and model versions must
not be combined into one accuracy claim.

## 1. The approaches explored

| Stage | What was explored | Main outcome or lesson |
| --- | --- | --- |
| MRI training | Manifest-based labels, 128³ scans, ResNet34 training variants, and DenseNet comparison | R4 was selected by validation macro-F1; minority-class performance remained weak |
| Early fusion | MRI embeddings plus demographics; then a residual clinical correction | Did not improve the selected validation metrics; rejected for promotion |
| Initial late fusion | Subject-level MRI out-of-fold probabilities and clinical meta-models | Clinical inputs improved development estimates, especially with MMSE; stacking dependencies limited interpretation |
| Current binary approach | Two CDR-defined classes with repeated subject-level development and frozen ADNI evaluation | Documented separately as the active model |

| Legacy model | Saved CNN validation accuracy | Saved validation macro AUC | Stored epoch value |
| --- | ---: | ---: | ---: |
| 3D ResNet34 | 66.94% | 0.8366 | 19 |
| 3D DenseNet121 | 69.42% | 0.8622 | 25 |

## 3. Dataset and preprocessing foundation

The fellowship pipeline discovered 915 scans, matched 803 to eligible same-subject clinical
assessments within 180 days, and retained 801 after two crop-retention QC exclusions. Labels came
from the matched CDR assessment, not source-folder names. The older audit recorded 237 of 803
eligible folder labels disagreeing with the manifest mapping.

The original three-class split had one selected scan per participant:

| Partition | Non-Demented | Early Impairment | Dementia | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 309 | 166 | 86 | 561 |
| Validation | 67 | 35 | 18 | 120 |
| Internal test | 67 | 35 | 18 | 120 |
| Total | 443 | 236 | 122 | 801 |

The classes were CDR = 0, CDR = 0.5, and CDR ≥ 1. These original partitions later became part of
binary development after being inspected; the old 120-person test cannot be called a fresh test
of the binary model.

## 4. ResNet34 training variants

The earlier audit recorded the following validation results. Some rows are short pilots or
failed runs; they must not be presented as equally completed training experiments.

| Run | Main change | Recorded run status | Selected epoch | Validation accuracy | Macro-F1 | Macro AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| R1 | Original weighted-mean cross-entropy | 28 epochs; early stopped | 18 | 59.17% | 0.4666 | 0.6592 |
| DenseNet pilot | Architecture comparison | Two-epoch sanity run | 2 | 55.83% | 0.2389 | 0.4985 |
| R2 | Weighted sampling with plain cross-entropy | Two-epoch pilot | 1 | 29.17% | 0.1505 | 0.5666 |
| R3 | Stronger augmentation | Two-epoch pilot | 1 | 46.67% | 0.2972 | 0.4522 |
| R4 | Corrected weighted loss | Completed; stopped at epoch 22 | 12 | 66.67% | 0.5604 | 0.7210 |
| R5 | Corrected loss plus stronger augmentation | One-epoch pilot | 1 | 15.00% | 0.0870 | 0.5326 |
| R6 | Physical batch size two | Failed in attempted epoch 24; 23 saved epochs | 22 | 56.67% | 0.5098 | 0.6801 |
| R7 | Cosine scheduler | One-epoch pilot | 1 | 15.00% | 0.0870 | 0.4273 |

The important loss defect was weighted cross-entropy with mean reduction at physical batch size
one: the class weight cancelled in the weighted denominator. R4 used unreduced weighted losses
followed by a sample mean, making the intended weights effective. R2 addressed sampling instead.

R4 used a randomly initialized 3D ResNet34, AdamW at learning rate 0.0001/weight decay 0.0001,
physical batch one with two-step accumulation, AMP, and validation macro-F1 checkpoint selection.
The selected checkpoint's training accuracy was **59.18%** and validation accuracy **66.67%**.
Training used augmentation and training-mode behavior, so those figures were not directly comparable.

The audit also identified a partially filled last accumulation group being divided by the full
accumulation factor and an R6 non-finite-gradient failure. They are historical implementation
limitations, not a statement that the current binary implementation has the same behavior.

A subsequent regularization-screen protocol compared weight decay 0.0001 versus 0.001 and optional
0.2 classifier dropout, using 448 fitting/113 inner-validation participants from the original
561 training participants. Matched initialization and resume checks were specified. No completed
comparison scores were established by that document, so no winning result is claimed here.

Later evaluation documents recorded completed ResNet34 R4 and DenseNet121 checkpoints on the same
120-person internal test. This superseded the earlier audit's “DenseNet pilot only” snapshot.

| Measure | R4 ResNet34 | DenseNet121 |
| --- | ---: | ---: |
| Selected checkpoint epoch | 12 | 14 |
| Correct / total | 75 / 120 | 76 / 120 |
| Accuracy | 62.50% | 63.33% |
| Accuracy, 95% Wilson interval | 53.58–70.65% | 54.42–71.42% |
| Macro precision | 0.5430 | 0.5718 |
| Macro recall | 0.5091 | 0.4917 |
| Macro-F1 | 0.5181 | 0.4679 |
| Macro ROC AUC | 0.7238 | 0.7566 |

| True class | Participants | R4 correct | DenseNet correct |
| --- | ---: | ---: | ---: |
| Non-Demented | 67 | 55 | 53 |
| Early Impairment | 35 | 15 | 22 |
| Dementia | 18 | 5 | 1 |

## 7. Initial out-of-fold late fusion

Five subject-level CNN folds were trained from scratch using the original 561 training
participants. The full-development R4 checkpoint was not a valid OOF initializer because it had
seen those participants. The completed pooled MRI OOF result was 53.48% accuracy, macro-F1 0.4611,
and macro AUC 0.6652.

| Cross-fitted development comparison | Accuracy | Macro-F1 | Macro AUC |
| --- | ---: | ---: | ---: |
| MRI-only meta-model control | 49.20% | 0.4408 | 0.6121 |
| MRI + clinical inputs, excluding MMSE | 54.37% | 0.4681 | 0.7003 |
| MRI + clinical inputs including MMSE | 65.06% | 0.6008 | 0.8081 |
