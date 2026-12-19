# Stream 1 evaluation review

Review date: 2026-12-03, Asia/Kathmandu.

## Outcome

MRI-only internal evaluation is complete for ResNet34 R4 and DenseNet121.
Clinical late-fusion development is complete, but its independent final
evaluation cannot start from the currently established local cohort. No eligible
new evaluation cohort was established by the inventory below.

This review read existing aggregate reports and manifests, checked checkpoint
hashes, and inventoried NIfTI filenames. It did not run training, preprocessing,
inference, or another test-set evaluation. Original results remain unchanged.

## Existing internal test results

Both models were evaluated on the same 120-subject test split: 67 Non-Demented,
35 Early Impairment, and 18 Dementia. Their checkpoints were selected using
validation macro-F1 before their respective test evaluations.

| Measure | ResNet34 R4 | DenseNet121 |
|---|---:|---:|
| Selected checkpoint epoch | 12 | 14 |
| Correct / total | 75 / 120 | 76 / 120 |
| Accuracy | 62.50% | 63.33% |
| Accuracy: 95% Wilson interval | 53.58–70.65% | 54.42–71.42% |
| Macro precision | 0.5430 | 0.5718 |
| Macro recall / balanced accuracy | 0.5091 | 0.4917 |
| Macro-F1 | 0.5181 | 0.4679 |
| Macro ROC-AUC, from saved reports | 0.7238 | 0.7566 |

Accuracy, macro precision, macro recall, macro-F1, per-class metrics, and sample
counts were independently reconstructed from the saved confusion matrices and
matched the original reports. ROC-AUC was taken from those reports; a confusion
matrix cannot reconstruct probability rankings or a ROC curve.

R4 checkpoint, configuration, and split hashes match its frozen records.
DenseNet checkpoint and split hashes match its frozen records. DenseNet's
selection record does not provide an independent configuration hash, so this
review does not claim that check for DenseNet. Both best checkpoint files exist.

The R4 test evaluation was recorded on 2026-11-05 UTC; the DenseNet comparison
was recorded on 2026-11-06 UTC. These are existing results, not new experiments.

## Class-wise findings

| True class | Support | R4 correct | R4 recall | R4 F1 | DenseNet correct | DenseNet recall | DenseNet F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Non-Demented | 67 | 55 | 82.09% | 0.7746 | 53 | 79.10% | 0.7737 |
| Early Impairment | 35 | 15 | 42.86% | 0.4348 | 22 | 62.86% | 0.5301 |
| Dementia | 18 | 5 | 27.78% | 0.3448 | 1 | 5.56% | 0.1000 |

Confusion matrices use true classes as rows and predictions as columns, ordered
Non-Demented, Early Impairment, Dementia:

```text
R4                  DenseNet121
55  12   0          53  14   0
14  15   6          12  22   1
 6   7   5           5  12   1
```

DenseNet's accuracy advantage is one additional correct prediction. It
recognizes more Early Impairment cases but substantially fewer Dementia cases.
R4 remains the previously validation-selected MRI model. This review does not
select a new model or tune either model from the test outcomes.

Always predicting Non-Demented would score 55.83% accuracy on this test cohort,
with macro-F1 0.2389. This is a descriptive majority-class reference, not a new
trained comparator. R4's accuracy exceeds that reference by 6.67 percentage
points, while its Dementia recall remains low.

The 95% Wilson interval for R4 Dementia recall is 12.50–50.87%; for DenseNet it
is 0.99–25.76%. These wide intervals reflect only 18 Dementia subjects. Wilson
intervals assume independent subjects and describe sampling uncertainty; they
do not establish clinical validity or cross-site generalization. Aggregate
matrices alone also cannot establish a paired significance test between models.

## Fusion status

The model-lock record remains `locked_pending_external_cohort`, with zero
external evaluations. The three saved model files are present; this review did
not deserialize or evaluate them.

The official selected scope combines R4 MRI probabilities, demographics, and
timestamped cognitive inputs excluding MMSE. The fitted late-fusion classifier
is histogram gradient boosting with learning rate 0.05, 100 iterations, seven
maximum leaf nodes, minimum leaf size 20, and L2 regularization 0.1.

| Development estimate | Accuracy | Macro-F1 | Macro ROC-AUC |
|---|---:|---:|---:|
| MRI-only meta-model control | 49.20% | 0.4408 | 0.6121 |
| Official MRI + clinical model excluding MMSE | 54.37% | 0.4681 | 0.7003 |
| Separate MMSE-inclusive ablation | 65.06% | 0.6008 | 0.8081 |

These figures are cross-fitted development estimates with nested meta-model
selection. Base-CNN OOF predictions were reused across meta-model folds, so the
procedure is not a fully end-to-end nested stacking evaluation. The apparent
development gain needs independent confirmation. These scores cannot be
directly compared with the MRI-only 120-subject test scores above.

## Local cohort inventory

| Location | NIfTI files | Finding |
|---|---:|---|
| `mri_data_original/` | 915 | All belong to the original manifest; no newly identified subjects |
| `data/processed/` | 6,631 | Includes processed volumes, intermediate images, masks, and diagnostics; file count is not independent cohort size |
| `data/raw/` | 0 | No additional MRI cohort |
| `data/reference/` | 0 | No additional MRI cohort |
| `django_app/media/` | 50 | Two filenames identify original-split subjects; 48 have unidentified provenance |

Of the original 915 scans, 801 entered the split, 112 lacked an acceptable
clinical assessment within the temporal window, and two failed preprocessing
QC. The 114 exclusions cannot be treated as an approved new evaluation cohort
without resolving their original eligibility problems. Previously inspected
exclusions would also require transparent reporting of their selection history.

Filename inventory did not identify a new OASIS subject in these directories.
Unidentified uploads or intermediate images do not establish independent
patients, reference labels, or clinical-feature availability. Other drives and
unlisted storage locations were not searched.

## Next evaluation gate

Before running the locked fusion model, establish a cohort manifest with:

1. Dataset provenance and compatible participant identifiers, with verified
   separation from development, validation, and test subjects and duplicate
   checks for repackaged scans.
2. A predeclared same-task CDR reference-label and temporal-alignment policy.
   Clinical values used as inputs must meet the saved timing policy; target or
   diagnosis fields remain excluded from predictive features.
3. Compatible preprocessed single-channel 128³ MRI, documented preprocessing,
   and QC eligibility. Shape alone does not establish compatibility.
4. The required clinical-feature schema, a missingness audit, and application
   of the existing fitted preprocessors without refitting on the new cohort.
5. Frozen checkpoint/model identities, model and feature choices, decision rule,
   exclusions, and metrics before viewing final outcomes. Macro-F1 is the
   primary metric; report accuracy, macro precision/recall/AUC, class-wise
   results, confusion matrices, and uncertainty alongside it.
6. A matched comparison of the fixed R4 MRI-only model and the locked primary
   fusion model on the same eligible subjects. Declare the MMSE ablation
   separately before evaluation if it will be included.

An untouched additional OASIS subset would support additional internal
evaluation; claiming external validation requires an appropriately independent
external cohort. The saved fusion protocol currently calls for external
evaluation and prohibits reuse of the original validation and test cohorts.

If no new cohort is available, report R4/DenseNet as internally evaluated MRI
baselines and fusion as exploratory development. Do not present fusion's
development scores as a completed final evaluation.

## Reproduce this review

From the repository root:

```bash
.venv/bin/python scripts/review_mri_final_evaluation.py
.venv/bin/python -m pytest -q tests/mri/test_final_evaluation_review.py
```

The review command emits aggregate JSON to stdout and leaves source artifacts
unchanged. It reads checkpoint bytes only for SHA-256 verification; it never
loads a neural network or an MRI volume. A local JSON snapshot of this review
is stored under `data/processed/evaluation_review/stream1_review.json`.

Source evidence: the original R4 and DenseNet `final_test_evaluation.json` and
selection records, the MRI manifest/split, and the fusion model-lock and
selection JSON under `data/processed/.training_runs/`.
